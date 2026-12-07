//! Zig side of the int8 prefill expert GEMM: typed launches for
//! `kernels/expert_int8_mma.cu`.
//!
//! The arithmetic and its measured provenance are in that file's header and in
//! `weights/expert_int8.zig`; this module owns everything that decides. The
//! shapes are assertions (a tile that does not divide is a programming error),
//! and a buffer too small for the shape it is handed is an assertion too, since
//! every plane this path uses is a **borrowed** one: the engine reuses the FP4
//! fragment staging as the `Q8_1` activation plane, and the path that writes
//! FP4 fragments never runs in the same forward.
//!
//! Two things this module deliberately does not do. It does not allocate: the
//! planes are the state's. And it does not choose the grid's expert dimension:
//! a launch serves one expert's three projections, because the engine's expert
//! slabs are pool slots resolved by pointer rather than a uniform stride.

const std = @import("std");

const cuda_context = @import("../hw/api.zig").cuda_context;
const kernel = @import("../hw/kernel.zig");

const generated_cubins = @import("generated_cubins");

const assert = std.debug.assert;

/// Output rows one block computes (`kRowsPerTile` in the kernel).
pub const rows_per_tile: u32 = 64;

/// Output columns one block computes (`kColsPerTile` in the kernel).
pub const columns_per_tile: u32 = 64;

/// Threads per block (`kThreadsPerBlock` in the kernel).
pub const threads_per_block: u32 = 128;

/// Activation elements sharing one activation scale
/// (`expert_int8.activation_block_size`).
///
/// **One per weight block**, so the activation grid is as fine as the weight
/// grid it multiplies. At 32 the arm measured KLD 0.05604 against basalt's
/// 0.05568 bar (lane DR); the activation scale is the one lossy step in the
/// arithmetic, and its grid is `amax/254` wide per block, so an outlier in a
/// block coarsens the step its neighbours round to.
pub const activation_block: u32 = 16;

/// Activation elements one quantiser warp covers: two activation blocks, and a
/// 128-thread block covers four warps, i.e. 128 elements.
pub const activation_cluster: u32 = 2 * activation_block;

/// Contracted elements sharing one weight block scale
/// (`expert_int8.block_size`).
pub const weight_block: u32 = 16;

/// `Q8_1` clusters one quantiser block covers: one warp per cluster, four
/// warps (and so four clusters) per 128-thread block.
const blocks_per_thread_block: u32 = 4;

const f32_bytes: u32 = 4;

/// Bytes of one `int8` activation value, i.e. one byte.
const i8_bytes: u32 = 1;

/// The cubin's table name: `core/build.zig` names a kernel file's cubin after
/// the file without its extension.
const cubin_name = "expert_int8_mma";

/// Every entry point of `kernels/expert_int8_mma.cu`.
pub const Kernels = struct {
    module: kernel.Module,
    quantize_rows: kernel.Function,
    gate_up: kernel.Function,
    down: kernel.Function,
    silu_mul_quantize: kernel.Function,

    /// The cubin, embedded in the binary by `core/build.zig`'s kernel pass.
    pub fn cubinBytes() kernel.KernelError![]const u8 {
        assert(generated_cubins.cubins.len > 0);
        assert(cubin_name.len > 0);

        for (generated_cubins.cubins) |entry| {
            if (std.mem.eql(u8, std.mem.span(entry.name), cubin_name)) {
                const bytes = entry.bytes[0..entry.length];
                assert(bytes.len > 0);
                return bytes;
            } else {
                assert(!std.mem.eql(u8, std.mem.span(entry.name), cubin_name));
            }
        }
        return kernel.KernelError.module_load_failed;
    }

    /// Loads the module and resolves every entry point.
    pub fn load() kernel.KernelError!Kernels {
        const image = try cubinBytes();
        assert(image.len > 0);

        const module = try kernel.Module.load(image);
        errdefer module.unload();
        assert(module.handle != null);

        const loaded: Kernels = .{
            .module = module,
            .quantize_rows = try module.function("expert_int8_quantize_rows"),
            .gate_up = try module.function("expert_int8_mma_gate_up"),
            .down = try module.function("expert_int8_mma_down"),
            .silu_mul_quantize = try module.function("expert_int8_silu_mul_quantize"),
        };
        assert(loaded.module.handle != null);
        return loaded;
    }

    pub fn unload(kernels: *const Kernels) void {
        assert(kernels.module.handle != null);
        assert(@intFromPtr(kernels.module.handle) != 0);

        kernels.module.unload();
    }
};

/// Row tiles a launch of `rows` rows runs; the kernel bounds-checks the last
/// one, which may cover rows the matrix does not have.
fn rowTiles(rows: u32) u32 {
    assert(rows > 0);

    const tiles = (rows + rows_per_tile - 1) / rows_per_tile;
    assert(tiles > 0 and tiles <= rows);
    return tiles;
}

/// Blocks a `Q8_1` quantiser launch over `rows` rows of `columns` needs: one
/// warp per cluster, four clusters per 128-thread block, flattened.
fn quantizeBlocks(rows: u32, columns: u32) u32 {
    assert(rows > 0);
    assert(columns > 0);
    assert(columns % (activation_cluster * blocks_per_thread_block) == 0);

    const groups = columns / activation_cluster / blocks_per_thread_block;
    assert(groups > 0);
    const blocks = rows * groups;
    assert(blocks > 0);
    return blocks;
}

/// Player-facing alias so `exec` can name the arithmetic it selected without
/// reaching into the kernel module.
pub const Path = enum { int8_mma };

/// `Q8_1`-quantises one f32 activation plane row by row: `values` is
/// `[rows][columns]` int8 and `scales` is `[rows][columns / activation_block]`
/// f32.
///
/// This is `expert_int8.quantizeActivationRow` on the device, block for block
/// and op for op; the GEMM reads it through a row map, so a chunk quantises its
/// tokens once rather than every expert's gathered rows once per expert.
pub fn launchQuantizeRows(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    source: *const cuda_context.DeviceBuffer,
    values: *const cuda_context.DeviceBuffer,
    scales: *const cuda_context.DeviceBuffer,
    columns: u32,
    rows: u32,
) kernel.KernelError!void {
    assert(columns > 0 and rows > 0);
    assert(columns % activation_cluster == 0);
    assert(source.pointer != 0);
    assert(values.pointer != 0);
    assert(scales.pointer != 0);
    assert(source.bytes >= @as(u64, rows) * columns * f32_bytes);
    assert(values.bytes >= @as(u64, rows) * columns * i8_bytes);
    assert(scales.bytes >=
        @as(u64, rows) * (columns / activation_block) * f32_bytes);

    var source_arg = source.pointer;
    var values_arg = values.pointer;
    var scales_arg = scales.pointer;
    var columns_arg: c_int = @intCast(columns);
    var rows_arg: c_int = @intCast(rows);
    var parameters = [_]?*anyopaque{
        @ptrCast(&source_arg),
        @ptrCast(&values_arg),
        @ptrCast(&scales_arg),
        @ptrCast(&columns_arg),
        @ptrCast(&rows_arg),
    };
    assert(parameters.len == 5);

    try kernels.quantize_rows.launch(
        .{ quantizeBlocks(rows, columns), 1, 1 },
        .{ threads_per_block, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Gate and up for one expert into the interleaved `[row][gate | up]` product
/// `moe_silu_mul` reads.
///
/// `activation_rows` gathers the product's rows from the `Q8_1` plane: when it
/// is null the plane's first `rows` rows are the ones the launch reads, which
/// is the contiguous form the microbenchmark times.
pub fn launchGateUp(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    activations: *const cuda_context.DeviceBuffer,
    scales: *const cuda_context.DeviceBuffer,
    activation_rows: ?cuda_context.DeviceBuffer,
    gate_packed: *const cuda_context.DeviceBuffer,
    gate_scales: *const cuda_context.DeviceBuffer,
    gate_scale_2: f32,
    up_packed: *const cuda_context.DeviceBuffer,
    up_scales: *const cuda_context.DeviceBuffer,
    up_scale_2: f32,
    out: *const cuda_context.DeviceBuffer,
    contracted: u32,
    columns: u32,
    rows: u32,
) kernel.KernelError!void {
    assert(contracted > 0 and columns > 0 and rows > 0);
    assert(contracted % 32 == 0);
    assert(columns % columns_per_tile == 0);
    assert(activation_rows == null or activation_rows.?.bytes >=
        @as(u64, rows) * @sizeOf(u32));
    assert(activations.bytes >= @as(u64, contracted) * i8_bytes);
    assert(scales.bytes >=
        @as(u64, contracted / activation_block) * f32_bytes);
    assert(gate_packed.bytes >= @as(u64, columns) * (contracted / 2));
    assert(gate_scales.bytes >=
        @as(u64, columns) * (contracted / weight_block));
    assert(up_packed.bytes >= @as(u64, columns) * (contracted / 2));
    assert(up_scales.bytes >=
        @as(u64, columns) * (contracted / weight_block));
    assert(gate_scale_2 > 0 and up_scale_2 > 0);
    assert(out.bytes >= @as(u64, rows) * 2 * columns * f32_bytes);

    var activations_arg = activations.pointer;
    var scales_arg = scales.pointer;
    var rows_arg: u64 = if (activation_rows) |map| map.pointer else 0;
    var gate_packed_arg = gate_packed.pointer;
    var gate_scales_arg = gate_scales.pointer;
    var gate_scale_2_arg = gate_scale_2;
    var up_packed_arg = up_packed.pointer;
    var up_scales_arg = up_scales.pointer;
    var up_scale_2_arg = up_scale_2;
    var out_arg = out.pointer;
    var contracted_arg: c_int = @intCast(contracted);
    var columns_arg: c_int = @intCast(columns);
    var row_count_arg: c_int = @intCast(rows);
    var parameters = [_]?*anyopaque{
        @ptrCast(&activations_arg),
        @ptrCast(&scales_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&gate_packed_arg),
        @ptrCast(&gate_scales_arg),
        @ptrCast(&gate_scale_2_arg),
        @ptrCast(&up_packed_arg),
        @ptrCast(&up_scales_arg),
        @ptrCast(&up_scale_2_arg),
        @ptrCast(&out_arg),
        @ptrCast(&contracted_arg),
        @ptrCast(&columns_arg),
        @ptrCast(&row_count_arg),
    };
    assert(parameters.len == 13);

    try kernels.gate_up.launch(
        .{ rowTiles(rows), 2 * (columns / columns_per_tile), 1 },
        .{ threads_per_block, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// One expert's down projection, scattered into the combine layout by
/// `destination_rows` when the caller has one.
pub fn launchDown(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    activations: *const cuda_context.DeviceBuffer,
    scales: *const cuda_context.DeviceBuffer,
    activation_rows: ?cuda_context.DeviceBuffer,
    packed_weights: *const cuda_context.DeviceBuffer,
    weight_scales: *const cuda_context.DeviceBuffer,
    scale_2: f32,
    out: *const cuda_context.DeviceBuffer,
    destination_rows: ?cuda_context.DeviceBuffer,
    contracted: u32,
    columns: u32,
    rows: u32,
) kernel.KernelError!void {
    assert(contracted > 0 and columns > 0 and rows > 0);
    assert(contracted % 32 == 0);
    assert(columns % columns_per_tile == 0);
    assert(activation_rows == null or activation_rows.?.bytes >=
        @as(u64, rows) * @sizeOf(u32));
    assert(destination_rows == null or destination_rows.?.bytes >=
        @as(u64, rows) * @sizeOf(u32));
    assert(packed_weights.bytes >= @as(u64, columns) * (contracted / 2));
    assert(weight_scales.bytes >=
        @as(u64, columns) * (contracted / weight_block));
    assert(scale_2 > 0);

    var activations_arg = activations.pointer;
    var scales_arg = scales.pointer;
    var activation_rows_arg: u64 = if (activation_rows) |map| map.pointer else 0;
    var packed_arg = packed_weights.pointer;
    var weight_scales_arg = weight_scales.pointer;
    var scale_2_arg = scale_2;
    var out_arg = out.pointer;
    var destination_rows_arg: u64 =
        if (destination_rows) |map| map.pointer else 0;
    var contracted_arg: c_int = @intCast(contracted);
    var columns_arg: c_int = @intCast(columns);
    var row_count_arg: c_int = @intCast(rows);
    var parameters = [_]?*anyopaque{
        @ptrCast(&activations_arg),
        @ptrCast(&scales_arg),
        @ptrCast(&activation_rows_arg),
        @ptrCast(&packed_arg),
        @ptrCast(&weight_scales_arg),
        @ptrCast(&scale_2_arg),
        @ptrCast(&out_arg),
        @ptrCast(&destination_rows_arg),
        @ptrCast(&contracted_arg),
        @ptrCast(&columns_arg),
        @ptrCast(&row_count_arg),
    };
    assert(parameters.len == 11);

    try kernels.down.launch(
        .{ rowTiles(rows), columns / columns_per_tile, 1 },
        .{ threads_per_block, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// `silu(gate) * up` quantised to `Q8_1`: the down projection's activation.
///
/// `gate_up` is the interleaved product a `launchGateUp` wrote, so its row is
/// `2 * columns` wide and `columns` is the projection's own width.
pub fn launchSiluMulQuantize(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    gate_up: *const cuda_context.DeviceBuffer,
    values: *const cuda_context.DeviceBuffer,
    scales: *const cuda_context.DeviceBuffer,
    columns: u32,
    rows: u32,
) kernel.KernelError!void {
    assert(columns > 0 and rows > 0);
    assert(columns % (activation_cluster * blocks_per_thread_block) == 0);
    assert(gate_up.bytes >= @as(u64, rows) * 2 * columns * f32_bytes);
    assert(values.bytes >= @as(u64, rows) * columns * i8_bytes);
    assert(scales.bytes >=
        @as(u64, rows) * (columns / activation_block) * f32_bytes);

    var gate_up_arg = gate_up.pointer;
    var values_arg = values.pointer;
    var scales_arg = scales.pointer;
    var columns_arg: c_int = @intCast(columns);
    var quantized_columns_arg: c_int = @intCast(columns);
    var row_count_arg: c_int = @intCast(rows);
    var parameters = [_]?*anyopaque{
        @ptrCast(&gate_up_arg),
        @ptrCast(&values_arg),
        @ptrCast(&scales_arg),
        @ptrCast(&columns_arg),
        @ptrCast(&quantized_columns_arg),
        @ptrCast(&row_count_arg),
    };
    assert(parameters.len == 6);

    try kernels.silu_mul_quantize.launch(
        .{ quantizeBlocks(rows, columns), 1, 1 },
        .{ threads_per_block, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}
