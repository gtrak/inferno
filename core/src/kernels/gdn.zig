//! Launch wrappers and the acceptance suite for the Gated DeltaNet kernels.
//!
//! `core/src/kernels/gdn.cu` holds the four kernels; this file owns their
//! launch geometry, the dynamic shared-memory sizes they need, and the tests
//! that compare them against the fp32 CPU oracle (`core/src/ref/gdn.zig`) and
//! against the committed HF golden trace.
//!
//! Dtypes follow the reference: `query`, `key` and `value` are f32, because
//! `modeling_qwen4_exp.py:309-313` upcasts them before the delta rule and keeps
//! them f32 through `l2norm`; `beta`, `decay` and the recurrent state are the
//! rule's own f32 arithmetic; only activations that cross a kernel boundary (the
//! conv input and output, `out` and the gate `z`) are bf16.
//!
//! Layouts, all token-major unless the state is named:
//!
//!   conv     x, out         `[tokens][conv_dim]` bf16
//!            weight         `[conv_dim][kernel]` f32
//!            state          `[conv_dim][kernel - 1]` f32, the per-sequence ring
//!   prefill  query, key     `[tokens][num_k_heads][k_head]` f32, l2-normalised
//!                           and scaled by `k_head ** -0.5`
//!            value          `[tokens][num_v_heads][v_head]` f32
//!            out            `[tokens][num_v_heads][v_head]` bf16
//!            beta, decay    `[tokens][num_v_heads]` f32
//!            state          `[num_v_heads][k_head][v_head]` f32
//!   decode   query, key     `[num_k_heads][k_head]` f32, one token
//!            value          `[num_v_heads][v_head]` f32, one token
//!            gate           `[num_v_heads][v_head]` bf16, one token
//!            out            `[num_v_heads][v_head]` bf16, one token
//!            beta, decay    `[num_v_heads]` f32
//!            state          `[num_v_heads][k_head][v_head]` f32
//!   norm     values, gate   `[rows][v_head]` bf16; out `[rows][v_head]` bf16
//!            weight         `[v_head]` f32
//!
//! A layer costs three launches for prefill (`gdn_conv`, `gdn_prefill`,
//! `gdn_gate_norm`) and two for decode: `gdn_conv` with one token, then
//! `gdn_decode`, which applies the gated norm inside the block that owns the
//! value head. Decode is the hot path (36 layers per emitted token), so the
//! norm is fused there rather than launched again. `gdn_prefill` is the one of
//! the four that is split across blocks by value column (`prefill_v_cols_max`),
//! because it is the only one whose state does not fit a block twice over.

const std = @import("std");

const cuda_context = @import("../hw/api.zig").cuda_context;
const cuda_driver = @import("../hw/api.zig").cuda_driver;
const kernel = @import("../hw/kernel.zig");
const generated_cubins = @import("generated_cubins");

const assert = std.debug.assert;

/// Chunk of the UT transform; `ref/gdn.zig` fixes the same value.
const chunk_size: u32 = 64;

/// Largest head dimension the kernels are compiled for.
const head_dim_max: u32 = 128;

/// `gdn_conv` geometry, mirrored from `gdn.cu`: 32 channels, up to 8 tokens
/// per block. A single-token step launches one token slot, not eight.
const conv_channels_per_block: u32 = 32;
const conv_token_tile_max: u32 = 8;

/// Floats of scratch a row group's reduction in `gdn.cu` needs: one per warp
/// the group can have. `gdn_decode`'s group is its whole 1024-thread block (32
/// warps); `gdn_gate_norm`'s is four, and its own scratch is
/// `gate_norm_row_warps` a row.
const reduction_scratch_floats: u32 = 32;

/// Dynamic shared memory one block may opt into on this GPU: 99 KiB, read from
/// `cudaDeviceProp::sharedMemPerBlockOptin` (`sharedMemPerMultiprocessor` is
/// 100 KiB). The prefill and decode tiles are sized against it, so a layout
/// change that overflows is a load-time failure, not a launch-time one.
const dynamic_shared_bytes_max: u32 = 99 * 1024;

/// Block widths, mirrored from `gdn.cu`.
const prefill_threads: u32 = 4 * head_dim_max;
/// `gdn_gate_norm` is one row group of `gate_norm_threads_per_row` threads
/// (the row width is a value head, bounded by `head_dim_max`, so a group is one
/// value a thread) holding `gate_norm_rows_per_block` rows at once.
const gate_norm_threads_per_row: u32 = head_dim_max;
const gate_norm_rows_per_block: u32 = 6;
const gate_norm_threads: u32 = gate_norm_threads_per_row;
/// Warps of a `gdn_gate_norm` row group, i.e. the floats its cross-warp fold
/// needs each row.
const gate_norm_row_warps: u32 = gate_norm_threads_per_row / 32;

/// Value columns one `gdn_prefill` block owns (`gdn.cu`'s
/// `prefill_v_cols_max`). The production 128-wide value head is split across two
/// blocks, which turns 48 heads on 36 SMs into 96 blocks and halves the fp32
/// state a block has to hold in shared memory (64 KiB -> 32 KiB). That is what
/// makes room for the substitution history, which used to be a per-thread local
/// array of 512 bytes - the measured dominant cost of the old kernel (I-148).
const prefill_v_cols_max: u32 = 64;

/// Threads of a `gdn_prefill` block cooperating on one output column's
/// reduction over the key dimension (`gdn.cu`'s `prefill_lanes`).
const prefill_lanes: u32 = 8;

/// Bank pad on the staged key tile (`gdn.cu`'s `prefill_key_pad`).
const prefill_key_pad: u32 = 4;

/// Block width of `gdn_decode`.
///
/// One thread per value column does the delta rule, but the kernel's traffic is
/// the 128x128 fp32 state moving to and from global memory, so the block is
/// widened to eight columns' worth of threads: they take part in the
/// cooperative load and store and idle during the column phase, which lifts the
/// measured state bandwidth at the production shape from 125 GB/s at 128
/// threads to 330 GB/s (of the 427 GB/s the I-002 probe measured) at 1024.
/// Threads above `v_head` still reach every barrier, which is why the kernel
/// guards the column phase on `threadIdx.x`.
///
/// **That widening is what the register-state form pays back and then some.**
/// Staging the 64 KiB state in shared is what holds `gdn_decode` at one block a
/// multiprocessor, i.e. 48 heads on 36 SMs as two waves, and the 1024 threads
/// are there only to move the state; a thread that owns a value column can hold
/// its 128 state floats in registers instead, so `decode_reg_threads` threads
/// need 1.7 KiB of shared and two blocks fit a multiprocessor
/// (`tools/bench/gdn_decode_shape.cu`: 28.2 us -> 13.6 us, 463 GB/s).
const decode_threads: u32 = 8 * head_dim_max;

/// Block width of `gdn_decode_reg_state`: one thread per value column, and
/// nothing else. The state is a register this thread owns, so no other thread
/// can help move it.
const decode_reg_threads: u32 = head_dim_max;

/// Name `core/build.zig` gives the cubin compiled from `gdn.cu`.
const cubin_name = "gdn";

/// Kernel names, which are the `extern "C"` symbols inside the cubin.
const name_conv = "gdn_conv";
const name_prefill = "gdn_prefill";
const name_prefill_mma = "gdn_prefill_mma";
const name_prefill_mma_state = "gdn_prefill_mma_state";
const name_prefill_mma_blocked = "gdn_prefill_mma_blocked";
const name_prefill_mma_blocked_col = "gdn_prefill_mma_blocked_col";
const name_decode = "gdn_decode";
const name_decode_reg_state = "gdn_decode_reg_state";
const name_decode_reg_state_rows = "gdn_decode_reg_state_rows";
const name_gate_norm = "gdn_gate_norm";

/// Selects which `gdn_prefill` the engine binds. `gdn.cu`'s second and third
/// entry points are the same chunk-64 rule with its two largest FFMA
/// contractions - the state update and the intra-chunk dot matrix, 63.3 % of the
/// launch's measured phase time - on the tensor pipe instead
/// (`.agents/tasks/gdn-tensor-core.md` carries the price and the arm). They are
/// arithmetic changes, so they are gated by KLD and not by the digests; **the
/// tensor-pipe form is the shipped default** since both gates reported (KLD
/// 0.05490 -> 0.05491 and the four-card wall -3.594 %, `gdn-tensor-core.md` §3c,
/// §3d), and `ffma` is the escape hatch that still binds the old kernel.
///
/// **It serves one geometry**, which `prefillServes` states: the two contractions
/// are compiled for `k_head` and the value columns, and any other shape runs the
/// FFMA kernel inside the same launch. The variable is named by `prefillArm`'s own
/// `getenv` literal, which is where `host/build.rs` finds it: a switch read through
/// a `const` is invisible to that scan and the server refuses it as an unknown key.
/// Key dimension `gdn_prefill_mma`'s state update is compiled for: `M = 128` key
/// dimensions as eight m-tiles of 16, every one of them written.
const prefill_mma_k_head: u32 = head_dim_max;

/// Value dimension that makes a block's `prefill_v_cols_max` columns the head's
/// own rather than a masked remainder: two whole column halves.
const prefill_mma_v_head: u32 = 2 * prefill_v_cols_max;

/// Key heads the checkpoint has, i.e. the geometry the arm was measured at.
const prefill_mma_k_heads: u32 = 16;

/// Value heads the checkpoint has (`linear_num_value_heads`), three per key head.
const prefill_mma_v_heads: u32 = 48;

/// Shapes of one layer's delta rule.
pub const DeltaShape = struct {
    tokens: u32,
    num_k_heads: u32,
    num_v_heads: u32,
    k_head: u32,
    v_head: u32,

    /// Rejects the shapes the kernels cannot express.
    pub fn check(self: DeltaShape) void {
        assert(self.tokens > 0);
        assert(self.k_head > 0);
        assert(self.k_head <= head_dim_max);
        assert(self.v_head > 0);
        assert(self.v_head <= head_dim_max);
        assert(self.num_k_heads > 0);
        assert(self.num_v_heads % self.num_k_heads == 0);
    }
};

/// Device pointers of one `gdn_conv` launch.
pub const ConvTensors = struct {
    x: cuda_driver.DevicePtr,
    weight: cuda_driver.DevicePtr,
    state: cuda_driver.DevicePtr,
    out: cuda_driver.DevicePtr,

    fn check(self: ConvTensors) void {
        assert(self.x != 0);
        assert(self.weight != 0);
        assert(self.state != 0);
        assert(self.out != 0);
    }
};

/// Device pointers of one `gdn_prefill` launch.
pub const PrefillTensors = struct {
    query: cuda_driver.DevicePtr,
    key: cuda_driver.DevicePtr,
    value: cuda_driver.DevicePtr,
    beta: cuda_driver.DevicePtr,
    decay: cuda_driver.DevicePtr,
    state: cuda_driver.DevicePtr,
    out: cuda_driver.DevicePtr,

    fn check(self: PrefillTensors) void {
        assert(self.query != 0);
        assert(self.key != 0);
        assert(self.value != 0);
        assert(self.state != 0);
        assert(self.out != 0);
    }
};

/// Device pointers of one `gdn_decode` launch, gate and norm weight included
/// because the kernel applies the gated norm itself.
pub const DecodeTensors = struct {
    query: cuda_driver.DevicePtr,
    key: cuda_driver.DevicePtr,
    value: cuda_driver.DevicePtr,
    beta: cuda_driver.DevicePtr,
    decay: cuda_driver.DevicePtr,
    state: cuda_driver.DevicePtr,
    gate: cuda_driver.DevicePtr,
    norm_weight: cuda_driver.DevicePtr,
    out: cuda_driver.DevicePtr,

    fn check(self: DecodeTensors) void {
        assert(self.query != 0);
        assert(self.state != 0);
        assert(self.gate != 0);
        assert(self.out != 0);
    }
};

/// Device pointers of one `gdn_gate_norm` launch.
pub const GateNormTensors = struct {
    values: cuda_driver.DevicePtr,
    gate: cuda_driver.DevicePtr,
    weight: cuda_driver.DevicePtr,
    out: cuda_driver.DevicePtr,

    fn check(self: GateNormTensors) void {
        assert(self.values != 0);
        assert(self.gate != 0);
        assert(self.weight != 0);
        assert(self.out != 0);
    }
};

/// The kernel entry points of one loaded `gdn` module: two `gdn_prefill`s, because
/// which one serves a launch depends on its shape (`prefillEntry`).
pub const Kernels = struct {
    module: kernel.Module,
    conv: kernel.Function,
    /// The FFMA `gdn_prefill`, which serves every shape.
    prefill: kernel.Function,
    /// `gdn_prefill_mma`: the tensor-pipe form (`.agents/tasks/gdn-tensor-core.md`),
    /// loaded always and launched only for the shape it is compiled for.
    prefill_mma: kernel.Function,
    /// `gdn_prefill_mma_state`: the state update alone on the tensor pipe, an arm
    /// that ships no default and is reachable only through `INFERNO_GDN_MMA=state`.
    prefill_mma_state: kernel.Function,
    /// `gdn_prefill_mma_blocked`: `gdn_prefill_mma` with the forward substitution
    /// in four 16-row blocks and the intra-chunk output on the tensor pipe. A KLD
    /// arm, reachable only through `INFERNO_GDN_MMA=blocked`
    /// (`.agents/tasks/gdn-blocked-solve-2026-12-16.md`).
    prefill_mma_blocked: kernel.Function,
    /// `gdn_prefill_mma_blocked_col`: the blocked solve with the diagonal 16x16
    /// solved by one thread per value column (16 rows in registers), instead of
    /// the 8-lane shuffle loop. Another reassociation, so a KLD arm reachable
    /// only through `INFERNO_GDN_MMA=blocked_col`
    /// (`.agents/tasks/gdn-scan-diagonal-solve-2026-12-16.md`).
    prefill_mma_blocked_col: kernel.Function,
    /// Which `gdn_prefill` this process asked for; `prefillEntry` is what turns it
    /// into a function, gated on the launch's shape.
    prefill_arm: PrefillArm,
    decode: kernel.Function,
    /// `gdn_decode_reg_state`: the same rule and the same gated norm with the
    /// head's state in the column thread's registers, which is what makes all 48
    /// heads one wave. Serves `decodeRegServes` and nothing else.
    decode_reg_state: kernel.Function,
    /// `gdn_decode_reg_state_rows`: that kernel over `tokens` rows in one launch,
    /// the `k + 1`-row verify form. Serves `decodeRegServes` and rows > 1.
    decode_reg_state_rows: kernel.Function,
    gate_norm: kernel.Function,

    /// Loads the cubin `core/build.zig` embedded for `gdn.cu`.
    ///
    /// The context must be current. The dynamic shared-memory limit is raised
    /// once, here, to the production head size: the driver treats it as a
    /// per-function maximum, so every smaller request (the tiny fixture shapes
    /// this suite runs) stays legal and no launch pays for the call.
    pub fn load() !Kernels {
        const image = cubinImage() orelse return error.GdnCubinMissing;
        const module = try kernel.Module.load(image);
        errdefer module.unload();

        const entry = try loadEntryPoints(module);
        const kernels = Kernels{
            .module = module,
            .conv = entry.conv,
            .prefill = entry.prefill,
            .prefill_mma = entry.prefill_mma,
            .prefill_mma_state = entry.prefill_mma_state,
            .prefill_mma_blocked = entry.prefill_mma_blocked,
            .prefill_mma_blocked_col = entry.prefill_mma_blocked_col,
            .prefill_arm = try prefillArm(),
            .decode = entry.decode,
            .decode_reg_state = entry.decode_reg_state,
            .decode_reg_state_rows = entry.decode_reg_state_rows,
            .gate_norm = entry.gate_norm,
        };
        try kernels.prefill.setDynamicSharedBytes(maxPrefillSharedBytes());
        try kernels.prefill_mma.setDynamicSharedBytes(maxPrefillSharedBytes());
        try kernels.prefill_mma_state.setDynamicSharedBytes(maxPrefillSharedBytes());
        try kernels.prefill_mma_blocked.setDynamicSharedBytes(maxPrefillSharedBytes());
        try kernels.prefill_mma_blocked_col.setDynamicSharedBytes(maxPrefillSharedBytes());
        try kernels.decode.setDynamicSharedBytes(maxDecodeSharedBytes());
        try kernels.decode_reg_state.setDynamicSharedBytes(maxDecodeRegSharedBytes());
        try kernels.decode_reg_state_rows.setDynamicSharedBytes(maxDecodeRegSharedBytes());
        assert(kernels.module.handle != null);
        return kernels;
    }

    /// Unloads the module; the context must still be current.
    pub fn deinit(kernels: *const Kernels) void {
        assert(kernels.module.handle != null);
        assert(@intFromPtr(kernels.conv.handle) != 0);

        kernels.module.unload();
    }
};

/// The kernel entry points, looked up together so a partial load can be undone by
/// the caller's `errdefer`.
const EntryPoints = struct {
    conv: kernel.Function,
    prefill: kernel.Function,
    prefill_mma: kernel.Function,
    prefill_mma_state: kernel.Function,
    prefill_mma_blocked: kernel.Function,
    prefill_mma_blocked_col: kernel.Function,
    decode: kernel.Function,
    decode_reg_state: kernel.Function,
    decode_reg_state_rows: kernel.Function,
    gate_norm: kernel.Function,
};

/// Which `gdn_prefill` this process asked for. `tensor` is the shipped default
/// (`gdn-tensor-core.md` §3d); `ffma` is the kernel it replaced.
const PrefillArm = enum { ffma, state, tensor, blocked, blocked_col };

/// Reads `INFERNO_GDN_MMA`: unset or empty is `blocked` (the default: the blocked
/// tensor-pipe solve, bench 29.811 → 24.552 ms = 1.214× over `tensor` and KLD
/// T=66 0.05482 against 0.05504). `blocked_col` is the blocked solve with the
/// one-thread-per-column diagonal 16×16 solve — bench 20.495 ms = 1.204× over
/// `blocked` and T=512 +0.00005, but **T=66 0.05567 against 0.05482 = +0.00085**,
/// which leaves 0.00001 against the bar, so it is an arm and not the default
/// (digest `9d89cb410d9a9f00`; the default's is `0fbd2d6b82aea526`). `tensor` is
/// the previous default, `ffma` the FFMA form the tensor-pipe arm replaced,
/// `state` the state update alone on the tensor pipe. A value that is none of
/// those refuses at load rather than silently running some other kernel.
fn prefillArm() kernel.KernelError!PrefillArm {
    const value = std.posix.getenv("INFERNO_GDN_MMA") orelse return .blocked;
    if (value.len == 0 or std.mem.eql(u8, value, "blocked")) return .blocked;
    if (std.mem.eql(u8, value, "blocked_col")) return .blocked_col;
    if (std.mem.eql(u8, value, "tensor")) return .tensor;
    if (std.mem.eql(u8, value, "ffma")) return .ffma;
    if (std.mem.eql(u8, value, "state")) return .state;
    std.debug.print(
        "INFERNO_GDN_MMA: {s} is not an arm; takes ffma | state | tensor | blocked | blocked_col " ++
            "(.agents/tasks/gdn-tensor-core.md)\n",
        .{value},
    );
    return kernel.KernelError.invalid_value;
}

/// Whether the tensor-pipe form serves `shape`.
///
/// Both `gdn_prefill_mma` entries are the chunk-64 rule with two contractions on
/// the tensor pipe, and those contractions are compiled for one geometry, not for
/// any shape the FFMA form takes:
///
/// - the **state update** runs `M = 128` key dimensions as eight m-tiles of 16
///   (`m_tile = warp >> 1`) and writes every one of them, so a `k_head` below 128
///   would write past the state tile and read past the staged key row, which holds
///   only `prefill_key_pad` floats of pad;
/// - it stages **64 value columns a block** (`prefill_mma_cols` x two halves), so
///   `v_head` must be a whole multiple of `prefill_v_cols_max` for a block's
///   columns to be the head's rather than a masked remainder.
///
/// Its heads are the checkpoint's 16 key / 48 value, and **its length is free**: a
/// last chunk narrower than 64 is masked the way the FFMA form masks it, measured
/// word for word against that form at 1, 12, 63 and 64 tokens (max |d| 1.8e-05 of
/// max|state|). Any other geometry runs `gdn_prefill`, folded into the same launch
/// shape, because the tensor form is an arithmetic change and not a general one.
fn prefillServes(shape: DeltaShape) bool {
    assert(shape.tokens > 0);
    assert(shape.num_v_heads % shape.num_k_heads == 0);

    return shape.k_head == prefill_mma_k_head and
        shape.v_head == prefill_mma_v_head and
        shape.num_k_heads == prefill_mma_k_heads and
        shape.num_v_heads == prefill_mma_v_heads;
}

/// The `gdn_prefill` entry point one launch uses: the asked-for arm when the shape
/// is its own, and the FFMA kernel otherwise (`.agents/tasks/indexer-tensor-core.md`'s
/// selection, same reason).
fn prefillEntry(kernels: *const Kernels, shape: DeltaShape) kernel.Function {
    assert(kernels.module.handle != null);
    assert(shape.k_head > 0);

    if (!prefillServes(shape)) return kernels.prefill;
    return switch (kernels.prefill_arm) {
        .ffma => kernels.prefill,
        .state => kernels.prefill_mma_state,
        .tensor => kernels.prefill_mma,
        .blocked => kernels.prefill_mma_blocked,
        .blocked_col => kernels.prefill_mma_blocked_col,
    };
}

/// Looks every kernel up by its `extern "C"` name.
fn loadEntryPoints(module: kernel.Module) !EntryPoints {
    assert(module.handle != null);
    assert(name_conv.len > 0);
    assert(name_prefill_mma.len > 0);

    return .{
        .conv = try module.function(name_conv),
        .prefill = try module.function(name_prefill),
        .prefill_mma = try module.function(name_prefill_mma),
        .prefill_mma_state = try module.function(name_prefill_mma_state),
        .prefill_mma_blocked = try module.function(name_prefill_mma_blocked),
        .prefill_mma_blocked_col = try module.function(name_prefill_mma_blocked_col),
        .decode = try module.function(name_decode),
        .decode_reg_state = try module.function(name_decode_reg_state),
        .decode_reg_state_rows = try module.function(name_decode_reg_state_rows),
        .gate_norm = try module.function(name_gate_norm),
    };
}

test "the tensor-pipe prefill serves the checkpoint's geometry and no other" {
    // The shape the arm's KLD and wall were measured at: 16 key heads of 128 and
    // 48 value heads of 128.
    const production = DeltaShape{
        .tokens = 16_384,
        .num_k_heads = prefill_mma_k_heads,
        .num_v_heads = prefill_mma_v_heads,
        .k_head = prefill_mma_k_head,
        .v_head = prefill_mma_v_head,
    };
    try std.testing.expect(prefillServes(production));

    // The length is not part of the gate: the last chunk is masked the way the
    // FFMA form masks it, measured word for word at 1, 12, 63 and 64 tokens.
    var shortest = production;
    shortest.tokens = 1;
    try std.testing.expect(prefillServes(shortest));
    var remainder = production;
    remainder.tokens = 63;
    try std.testing.expect(prefillServes(remainder));

    // The tiny fixture the suite walks -- 2 key heads of 16 and 6 value heads of
    // 16 -- is what the ungated entry point was launched at.
    const fixture_shape = DeltaShape{
        .tokens = 12,
        .num_k_heads = 2,
        .num_v_heads = 6,
        .k_head = 16,
        .v_head = 16,
    };
    try std.testing.expect(!prefillServes(fixture_shape));

    // Each geometry term on its own sends the launch to the FFMA form: the state
    // update writes all 128 key dimensions, and a block owns 64 value columns.
    var short_key = production;
    short_key.k_head = 64;
    try std.testing.expect(!prefillServes(short_key));
    var short_value = production;
    short_value.v_head = 64;
    try std.testing.expect(!prefillServes(short_value));
    var fewer_key_heads = production;
    fewer_key_heads.num_k_heads = 8;
    fewer_key_heads.num_v_heads = 24;
    try std.testing.expect(!prefillServes(fewer_key_heads));
    var more_value_heads = production;
    more_value_heads.num_v_heads = 96;
    try std.testing.expect(!prefillServes(more_value_heads));
}

/// The `gdn` cubin image, or null when the build embedded no such kernel.
fn cubinImage() ?[]const u8 {
    assert(cubin_name.len > 0);
    assert(generated_cubins.cubins.len > 0);

    for (&generated_cubins.cubins) |*entry| {
        if (std.mem.eql(u8, std.mem.span(entry.name), cubin_name)) {
            const image = entry.bytes[0..entry.length];
            assert(image.len > 0);
            return image;
        }
    }
    return null;
}

/// Blocks `gdn_prefill` launches for `shape`: one per (value head, group of
/// `prefill_v_cols_max` value columns).
fn prefillGrid(shape: DeltaShape) u32 {
    shape.check();
    assert(shape.v_head > 0);
    assert(prefill_v_cols_max > 0);

    const splits = (shape.v_head + prefill_v_cols_max - 1) / prefill_v_cols_max;
    assert(splits > 0);
    return shape.num_v_heads * splits;
}

/// Value columns of the widest block `gdn_prefill` launches for `shape`, which
/// is the one the shared-memory request has to fit.
fn prefillWidestVCols(shape: DeltaShape) u32 {
    shape.check();
    assert(shape.v_head > 0);

    return @min(shape.v_head, prefill_v_cols_max);
}

/// Dynamic shared bytes `gdn_prefill` needs for `shape`: this block's slice of
/// the recurrent state, the chunk's staged keys, the substitution history (the
/// solved `v_new`), the buffer that holds the chunk's inter-chunk read and then
/// the intra-chunk dot matrix, and the two chunk vectors (`cum`, `beta`). Every
/// row is padded by one element, or by `prefill_lanes` for the key tile, so that
/// the lanes of one column reach different shared banks; `gdn.cu`'s layout
/// comment is the same arithmetic.
///
/// The dot matrix is `chunk x chunk` whatever the value-column count is, because
/// the UT system spans the whole chunk while a block owns `v_cols` value columns;
/// its buffer is the wider of the two.
fn prefillSharedBytes(shape: DeltaShape) u32 {
    shape.check();
    assert(shape.num_k_heads > 0);
    assert(chunk_size > 0);

    const v_cols = prefillWidestVCols(shape);
    const ut_stride = @max(v_cols, chunk_size);
    const floats = shape.k_head * (v_cols + 1) +
        chunk_size * (shape.k_head + prefill_key_pad) +
        chunk_size * (v_cols + 1) +
        chunk_size * ut_stride +
        2 * chunk_size;
    const bytes = floats * @sizeOf(f32);
    assert(bytes <= dynamic_shared_bytes_max);
    return bytes;
}

/// Dynamic shared bytes `gdn_decode` needs for `shape`: the state tile, the
/// query and key rows, the output row and the reduction scratch.
fn decodeSharedBytes(shape: DeltaShape) u32 {
    shape.check();
    assert(shape.v_head <= head_dim_max);

    // The recurrent state tile is 128 x 128 fp32 = 64 KiB at the production
    // head size, the largest single buffer of the four kernels.
    const floats = shape.k_head * shape.v_head +
        2 * shape.k_head +
        shape.v_head +
        reduction_scratch_floats;
    const bytes = floats * @sizeOf(f32);
    assert(bytes <= dynamic_shared_bytes_max);
    return bytes;
}

/// Dynamic shared bytes `gdn_decode_reg_state` needs for `shape`: the query and
/// key rows, the output row and the reduction scratch. The state is in the
/// column thread's registers, which is the whole point of the form.
fn decodeRegSharedBytes(shape: DeltaShape) u32 {
    shape.check();
    assert(shape.v_head <= head_dim_max);

    const floats = 2 * shape.k_head + shape.v_head + reduction_scratch_floats;
    const bytes = floats * @sizeOf(f32);
    assert(bytes <= dynamic_shared_bytes_max);
    return bytes;
}

/// Dynamic shared bytes `gdn_gate_norm` needs for `gate_norm_rows_per_block`
/// rows: one reduction scratch a row. The row itself is a register a thread, so
/// nothing is staged.
fn gateNormSharedBytes(width: u32) u32 {
    assert(width > 0);
    assert(width <= head_dim_max);

    const floats = gate_norm_rows_per_block * gate_norm_row_warps;
    return floats * @sizeOf(f32);
}

/// Largest `gdn_prefill` shared request, for the production head dimensions.
fn maxPrefillSharedBytes() u32 {
    assert(head_dim_max > 0);
    assert(chunk_size > 0);

    return prefillSharedBytes(.{
        .tokens = 1,
        .num_k_heads = 1,
        .num_v_heads = 1,
        .k_head = head_dim_max,
        .v_head = head_dim_max,
    });
}

/// Largest `gdn_decode` shared request, for the production head dimensions.
fn maxDecodeSharedBytes() u32 {
    assert(head_dim_max > 0);
    assert(chunk_size == 64);

    return decodeSharedBytes(.{
        .tokens = 1,
        .num_k_heads = 1,
        .num_v_heads = 1,
        .k_head = head_dim_max,
        .v_head = head_dim_max,
    });
}

/// Largest `gdn_decode_reg_state` shared request.
fn maxDecodeRegSharedBytes() u32 {
    assert(head_dim_max > 0);

    return decodeRegSharedBytes(.{
        .tokens = 1,
        .num_k_heads = 1,
        .num_v_heads = 1,
        .k_head = head_dim_max,
        .v_head = head_dim_max,
    });
}

/// Whether the register-state decode serves `shape`.
///
/// It holds one value column a thread, so `v_head` threads of a
/// `head_dim_max`-wide block: a wider head than the compile-time bound would
/// leave columns unowned. `k_head` is a predicate on each of the compile-time
/// `head_dim_max` steps, so a narrower head is served by the same kernel in its
/// own order - only `v_head` has to be the full width for the block to own a
/// column each. The production shape is `128 x 128`.
fn decodeRegServes(shape: DeltaShape) bool {
    shape.check();
    assert(head_dim_max > 0);

    return shape.v_head == head_dim_max;
}

/// The `gdn_decode` entry point one launch uses.
fn decodeEntry(kernels: *const Kernels, shape: DeltaShape) kernel.Function {
    assert(kernels.module.handle != null);
    assert(shape.v_head > 0);

    if (!decodeRegServes(shape)) return kernels.decode;
    return kernels.decode_reg_state;
}

/// Launches `gdn_conv` over `tokens` tokens of `conv_dim` channels.
///
/// One launch covers a whole prefill and a single-token decode; the kernel
/// keeps the history ring per channel, so the state is correct either way.
pub fn launchConv(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: ConvTensors,
    tokens: u32,
    conv_dim: u32,
) kernel.KernelError!void {
    tensors.check();
    assert(tokens > 0);
    assert(conv_dim > 0);

    var x = tensors.x;
    var weight = tensors.weight;
    var state = tensors.state;
    var out = tensors.out;
    var count: i32 = @intCast(tokens);
    var channels: i32 = @intCast(conv_dim);
    var parameters = [_]?*anyopaque{
        @ptrCast(&x),
        @ptrCast(&weight),
        @ptrCast(&state),
        @ptrCast(&out),
        @ptrCast(&count),
        @ptrCast(&channels),
    };
    assert(parameters.len == 6);

    const grid = [3]u32{
        std.math.divCeil(u32, conv_dim, conv_channels_per_block) catch unreachable,
        1,
        1,
    };
    const tile = @min(tokens, conv_token_tile_max);
    try kernels.conv.launch(
        grid,
        .{ conv_channels_per_block, tile, 1 },
        0,
        stream,
        parameters[0..],
    );
}

/// Launches `gdn_prefill` over the whole sequence, one block per (value head,
/// group of `prefill_v_cols_max` value columns).
pub fn launchPrefill(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: PrefillTensors,
    shape: DeltaShape,
) kernel.KernelError!void {
    tensors.check();
    shape.check();
    assert(shape.num_v_heads > 0);
    assert(shape.tokens > 0);

    var query = tensors.query;
    var key = tensors.key;
    var value = tensors.value;
    var beta = tensors.beta;
    var decay = tensors.decay;
    var state = tensors.state;
    var out = tensors.out;
    var tokens: i32 = @intCast(shape.tokens);
    var k_heads: i32 = @intCast(shape.num_k_heads);
    var v_heads: i32 = @intCast(shape.num_v_heads);
    var k_head: i32 = @intCast(shape.k_head);
    var v_head: i32 = @intCast(shape.v_head);
    var parameters = [_]?*anyopaque{
        @ptrCast(&query),
        @ptrCast(&key),
        @ptrCast(&value),
        @ptrCast(&beta),
        @ptrCast(&decay),
        @ptrCast(&state),
        @ptrCast(&out),
        @ptrCast(&tokens),
        @ptrCast(&k_heads),
        @ptrCast(&v_heads),
        @ptrCast(&k_head),
        @ptrCast(&v_head),
    };
    assert(parameters.len == 12);

    try prefillEntry(kernels, shape).launch(
        .{ prefillGrid(shape), 1, 1 },
        .{ prefill_threads, 1, 1 },
        prefillSharedBytes(shape),
        stream,
        parameters[0..],
    );
}

/// Launches `gdn_decode` for one token and one value head per block; the gated
/// norm of each head is part of the same launch.
pub fn launchDecode(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: DecodeTensors,
    shape: DeltaShape,
    epsilon: f32,
    activation: i32,
) kernel.KernelError!void {
    tensors.check();
    shape.check();
    assert(shape.tokens == 1);
    assert(epsilon > 0.0);

    var query = tensors.query;
    var key = tensors.key;
    var value = tensors.value;
    var beta = tensors.beta;
    var decay = tensors.decay;
    var state = tensors.state;
    var gate = tensors.gate;
    var norm_weight = tensors.norm_weight;
    var out = tensors.out;
    var k_heads: i32 = @intCast(shape.num_k_heads);
    var k_head: i32 = @intCast(shape.k_head);
    var v_head: i32 = @intCast(shape.v_head);
    var variance_epsilon = epsilon;
    var gate_activation = activation;
    var parameters = [_]?*anyopaque{
        @ptrCast(&query),
        @ptrCast(&key),
        @ptrCast(&value),
        @ptrCast(&beta),
        @ptrCast(&decay),
        @ptrCast(&state),
        @ptrCast(&gate),
        @ptrCast(&norm_weight),
        @ptrCast(&out),
        @ptrCast(&k_heads),
        @ptrCast(&k_head),
        @ptrCast(&v_head),
        @ptrCast(&variance_epsilon),
        @ptrCast(&gate_activation),
    };
    assert(parameters.len == 14);

    try launchDecodeEntry(
        decodeEntry(kernels, shape),
        decodeEntryThreads(shape),
        decodeEntrySharedBytes(shape),
        stream,
        parameters[0..],
        shape,
    );
}

/// Launches the recurrent decode rule over the `shape.tokens` token rows of
/// `shape`: **one** `gdn_decode_reg_state_rows` launch at the production head
/// width, one launch a row otherwise.
///
/// `gdn_decode` is a one-token kernel whose state argument is the head's
/// recurrent cache, which it reads and writes in place: applying it row by row
/// is the recurrence of `shape.tokens` single-token steps, bit for bit. That is
/// what lets a speculative verify - `k + 1` rows, 2..5 of them - run the
/// recurrent rule instead of the chunked UT-scan the prefill form takes
/// (I-058 scope item 4). Row widths are the layouts `model_gdn_prepare` and
/// `projectBf16Rows` write: `query`/`key` are `num_k_heads * k_head` wide a
/// token, `value` and the bf16 `gate`/`out` rows are `num_v_heads * v_head`
/// elements (`value` in f32, `gate`/`out` in bf16),
/// and the two gates are `num_v_heads`.
///
/// **The rows are a loop inside the head's block, not blocks of one grid**, for
/// two reasons: the recurrence is sequential in the row, and the head's state
/// is already in the column thread's registers (`gdn_decode_reg_state`'s own
/// argument). So the row-batched kernel is `gdn_decode_reg_state_rows` where
/// `decodeRegServes` and `tokens > 1`; a single token - the decode step the
/// k = 0 path takes - and a narrower head (the fixture shapes, where the
/// register form does not apply) keep the per-row loop below, so the one-token
/// decode launches the kernel it always did.
/// Where a multi-row decode writes the recurrence after each of its rows: the
/// verify's per-row restore points (`model/snapshot.zig`'s `RowPoints`).
///
/// Row `r`'s state starts `base + r * stride_bytes`; `base == 0` is no capture
/// and is the ordinary path. The store is folded into the update's own register
/// loop in `gdn_decode_reg_state_rows`, so a capture costs one store a register
/// per row. **Every row but the last is captured**: the state after the last
/// row is the live state the kernel writes in place, and a round never rewinds
/// to it (`gdn.cu`'s `gdn_decode_reg_state_rows`). The per-row loop below (a
/// shape the register form does not serve) still copies every row it runs.
pub const RowStateShadow = struct {
    base: cuda_driver.DevicePtr = 0,
    /// Bytes between one row's state and the next.
    stride_bytes: u64 = 0,

    pub fn check(self: RowStateShadow) void {
        assert((self.base == 0) == (self.stride_bytes == 0));
    }

    fn active(self: RowStateShadow) bool {
        self.check();
        return self.base != 0;
    }
};

pub fn launchDecodeRows(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: DecodeTensors,
    shape: DeltaShape,
    epsilon: f32,
    activation: i32,
    shadow: RowStateShadow,
) kernel.KernelError!void {
    tensors.check();
    shape.check();
    shadow.check();
    assert(shape.tokens > 0);
    assert(shape.num_v_heads > 0);
    if (decodeRegServes(shape) and shape.tokens > 1) {
        try launchDecodeRegRows(
            kernels,
            stream,
            tensors,
            shape,
            epsilon,
            activation,
            shadow,
        );
        return;
    }
    assert(!decodeRegServes(shape) or shape.tokens == 1);

    const key_row: u64 = @as(u64, shape.num_k_heads) * shape.k_head * @sizeOf(f32);
    const value_row: u64 = @as(u64, shape.num_v_heads) * shape.v_head * @sizeOf(f32);
    // `gate` and `out` are the kernel's only bf16 rows: the same width as
    // `value`, in two-byte elements.
    const bf16_row: u64 = @as(u64, shape.num_v_heads) * shape.v_head * @sizeOf(u16);
    const gate_row: u64 = @as(u64, shape.num_v_heads) * @sizeOf(f32);
    const state_bytes: u64 = value_row * shape.num_k_heads * shape.k_head / shape.num_v_heads;
    var row: u32 = 0;
    while (row < shape.tokens) : (row += 1) {
        const at = @as(u64, row);
        var single = shape;
        single.tokens = 1;
        try launchDecode(
            kernels,
            stream,
            .{
                .query = tensors.query + at * key_row,
                .key = tensors.key + at * key_row,
                .value = tensors.value + at * value_row,
                .beta = tensors.beta + at * gate_row,
                .decay = tensors.decay + at * gate_row,
                .state = tensors.state,
                .gate = tensors.gate + at * bf16_row,
                .norm_weight = tensors.norm_weight,
                .out = tensors.out + at * bf16_row,
            },
            single,
            epsilon,
            activation,
        );
        // This path launches a row at a time, so the row's state is in the
        // live buffer when its launch is queued: the shadow is one copy on a
        // stream `launchDecode` did not run on, so the copy waits for a fence.
        // Every row but the last, the rows kernel's own rule.
        if (shadow.active() and row + 1 < shape.tokens) {
            try copyRowState(stream, tensors.state, shadow, row, state_bytes);
        } else {
            assert(!shadow.active() or row + 1 == shape.tokens);
        }
    }
    assert(row == shape.tokens);
}

/// Copies the live state into `shadow`'s row `row`: the per-row path's capture,
/// where the state is in the buffer rather than in a register.
fn copyRowState(
    stream: kernel.StreamHandle,
    state: cuda_driver.DevicePtr,
    shadow: RowStateShadow,
    row: u32,
    state_bytes: u64,
) kernel.KernelError!void {
    assert(shadow.active());
    assert(state_bytes > 0);

    const live: cuda_context.DeviceBuffer = .{ .pointer = state, .bytes = state_bytes };
    const shadow_row: cuda_context.DeviceBuffer = .{
        .pointer = shadow.base + @as(u64, row) * shadow.stride_bytes,
        .bytes = state_bytes,
    };
    const ordered = cuda_context.Stream{ .handle = stream };
    ordered.copy_d_to_d(&shadow_row, &live, state_bytes) catch
        return error.launch_failed;
}

/// Launches `gdn_decode_reg_state_rows`: the recurrent rule over `shape.tokens`
/// rows in one launch, one block a value head.
fn launchDecodeRegRows(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: DecodeTensors,
    shape: DeltaShape,
    epsilon: f32,
    activation: i32,
    shadow: RowStateShadow,
) kernel.KernelError!void {
    tensors.check();
    shape.check();
    shadow.check();
    assert(decodeRegServes(shape));
    assert(shape.tokens > 1);
    assert(epsilon > 0.0);

    var query = tensors.query;
    var key = tensors.key;
    var value = tensors.value;
    var beta = tensors.beta;
    var decay = tensors.decay;
    var state = tensors.state;
    var gate = tensors.gate;
    var norm_weight = tensors.norm_weight;
    var out = tensors.out;
    var k_heads: i32 = @intCast(shape.num_k_heads);
    var k_head: i32 = @intCast(shape.k_head);
    var v_head: i32 = @intCast(shape.v_head);
    var row_count: i32 = @intCast(shape.tokens);
    var variance_epsilon = epsilon;
    var gate_activation = activation;
    var row_states = shadow.base;
    var row_stride: i64 = 0;
    if (shadow.active()) {
        assert(shadow.stride_bytes % @sizeOf(f32) == 0);
        row_stride = @intCast(shadow.stride_bytes / @sizeOf(f32));
    } else {
        assert(row_states == 0);
    }
    var parameters = [_]?*anyopaque{
        @ptrCast(&query),
        @ptrCast(&key),
        @ptrCast(&value),
        @ptrCast(&beta),
        @ptrCast(&decay),
        @ptrCast(&state),
        @ptrCast(&gate),
        @ptrCast(&norm_weight),
        @ptrCast(&out),
        @ptrCast(&k_heads),
        @ptrCast(&k_head),
        @ptrCast(&v_head),
        @ptrCast(&row_count),
        @ptrCast(&variance_epsilon),
        @ptrCast(&gate_activation),
        @ptrCast(&row_states),
        @ptrCast(&row_stride),
    };
    assert(parameters.len == 17);

    try kernels.decode_reg_state_rows.launch(
        .{ shape.num_v_heads, 1, 1 },
        .{ decode_reg_threads, 1, 1 },
        decodeRegSharedBytes(shape),
        stream,
        parameters[0..],
    );
}

/// Block width of the entry `decodeEntry` picks for `shape`.
fn decodeEntryThreads(shape: DeltaShape) u32 {
    shape.check();
    assert(decode_reg_threads <= decode_threads);

    return if (decodeRegServes(shape)) decode_reg_threads else decode_threads;
}

/// Dynamic shared bytes of the entry `decodeEntry` picks for `shape`.
fn decodeEntrySharedBytes(shape: DeltaShape) u32 {
    shape.check();
    assert(head_dim_max > 0);

    return if (decodeRegServes(shape)) decodeRegSharedBytes(shape) else decodeSharedBytes(shape);
}

/// Launches one `gdn_decode` entry point over `shape`: one block per value head.
///
/// Factored out of `launchDecode` so the suite can run two entries on the same
/// inputs and compare their bytes - which is how the register-state form is
/// shown to be bit-identical to the shared-one rather than argued to be.
fn launchDecodeEntry(
    entry: kernel.Function,
    threads: u32,
    shared_bytes: u32,
    stream: kernel.StreamHandle,
    parameters: []const ?*anyopaque,
    shape: DeltaShape,
) kernel.KernelError!void {
    shape.check();
    assert(threads > 0);
    assert(threads <= decode_threads);
    assert(parameters.len == 14);

    try entry.launch(
        .{ shape.num_v_heads, 1, 1 },
        .{ threads, 1, 1 },
        shared_bytes,
        stream,
        parameters,
    );
}

/// Launches `gdn_gate_norm` over `rows` rows of `width` values,
/// `gate_norm_rows_per_block` rows to a block.
pub fn launchGateNorm(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: GateNormTensors,
    rows: u32,
    width: u32,
    epsilon: f32,
    activation: i32,
) kernel.KernelError!void {
    tensors.check();
    assert(rows > 0);
    assert(width > 0);
    assert(width <= head_dim_max);

    var values = tensors.values;
    var gate = tensors.gate;
    var weight = tensors.weight;
    var out = tensors.out;
    var row_count: i32 = @intCast(rows);
    var row_width: i32 = @intCast(width);
    var variance_epsilon = epsilon;
    var gate_activation = activation;
    var parameters = [_]?*anyopaque{
        @ptrCast(&values),
        @ptrCast(&gate),
        @ptrCast(&weight),
        @ptrCast(&out),
        @ptrCast(&row_count),
        @ptrCast(&row_width),
        @ptrCast(&variance_epsilon),
        @ptrCast(&gate_activation),
    };
    assert(parameters.len == 8);

    try kernels.gate_norm.launch(
        .{
            std.math.divCeil(u32, rows, gate_norm_rows_per_block) catch unreachable,
            1,
            1,
        },
        .{ gate_norm_threads, 1, 1 },
        gateNormSharedBytes(width),
        stream,
        parameters[0..],
    );
}

// ---------------------------------------------------------------------------
// Acceptance suite.
//
// Every case runs the same three-stage chain the engine runs, in the dtypes the
// engine uses (f32 q/k/v, bf16 store, fp32 recurrent state), and compares it
// against the fp32 CPU oracle in `core/src/ref/gdn.zig`. The two
// reference-of-record checks are the per-stage error table against the oracle
// and the invariant that one `gdn_prefill` over S tokens and S `gdn_decode`
// calls agree at every position: the second is what catches chunking, decay and
// padding mistakes.
// ---------------------------------------------------------------------------

const fixtures = @import("../ref/fixtures.zig");
const ref_conv = @import("../ref/conv.zig");
const ref_gdn = @import("../ref/gdn.zig");
const ref_ops = @import("../ref/ops.zig");

/// Bytes of pinned host memory a suite stages uploads through. One
/// `dense_row_rows_max`-row restore-point shadow is 28.3 MiB, staged whole.
const staging_bytes: u64 = 32 * 1024 * 1024;

/// Bytes of device memory a suite allocates once and bumps within.
const device_bytes: u64 = 64 * 1024 * 1024;

/// Alignment of every tensor inside both arenas.
const tensor_alignment: u64 = 256;

/// The lengths the suite runs. The non-multiples of 64 walk the padding path
/// of the chunked form; 1024 covers sixteen chunks and the cross-chunk scan.
const tested_lengths = [_]u32{ 1, 63, 64, 65, 128, 1024 };

/// The issue's tolerance for a kernel against the oracle under the dtype
/// contract (f32 q/k/v, bf16 out and gate, fp32 state).
const value_tolerance: f64 = 4.0e-3;

/// The issue's tolerance for the final recurrent state, relative.
const state_tolerance: f64 = 1.0e-3;

/// bf16 bits of `value`, rounded to nearest even.
fn bf16Bits(value: f32) u16 {
    assert(value == value);
    assert(@abs(value) <= std.math.floatMax(f32));

    const bits: u32 = @bitCast(value);
    const rounded = bits +% 0x7fff +% ((bits >> 16) & 1);
    return @intCast(rounded >> 16);
}

/// The f32 value the bf16 encoding `bits` represents.
fn bf16Value(bits: u16) f32 {
    assert(@sizeOf(u16) == 2);
    assert(@sizeOf(f32) == 4);

    return @bitCast(@as(u32, bits) << 16);
}

/// Scaled difference between an oracle result and a kernel result.
///
/// `scaled` is the metric the issue gates on; `absolute` and `reference_max`
/// are printed with it because the scaled figure is dominated by rounding
/// whenever the tensor itself is small (the tiny fixture's `core_attn_out` is
/// about 1e-4, so an absolute error of 1e-7 already reads as 1e-3).
const Comparison = struct {
    absolute: f64,
    scaled: f64,
    reference_max: f64,
    index: u32,
    exact: u32,
    elements: u32,
};

/// Compares two equally shaped f32 views. `scaled` is the metric the issue
/// gates on: `max|expected - actual| / max(1e-6, max|expected|)`.
///
/// The oracle is expected to be finite; a non-finite kernel value scores an
/// infinite error. Without that, `NaN > largest` is false and a NaN out of the
/// triangular solve would contribute zero error and pass every gate.
fn compare(expected: []const f32, actual: []const f32) Comparison {
    assert(expected.len > 0);
    assert(actual.len == expected.len);
    for (expected) |want| {
        assert(std.math.isFinite(want));
    }

    var largest: f64 = 0.0;
    var magnitude: f64 = 0.0;
    var worst: u32 = 0;
    var exact: u32 = 0;
    for (expected, actual, 0..) |want, got, index| {
        const difference = if (std.math.isFinite(got))
            @abs(@as(f64, want) - @as(f64, got))
        else
            std.math.inf(f64);
        if (difference > largest) {
            largest = difference;
            worst = @intCast(index);
        }
        magnitude = @max(magnitude, @abs(@as(f64, want)));
        if (want == got) {
            exact += 1;
        }
    }
    const scaled = largest / @max(1e-6, magnitude);
    assert(scaled >= 0.0);
    assert(exact <= expected.len);
    return .{
        .absolute = largest,
        .scaled = scaled,
        .reference_max = magnitude,
        .index = worst,
        .exact = exact,
        .elements = @intCast(expected.len),
    };
}

test "compare scores a non-finite kernel value as an infinite error" {
    const expected = [_]f32{ 0.25, 0.5, -0.125 };
    const exact = [_]f32{ 0.25, 0.5, -0.125 };
    const poisoned = [_]f32{ 0.25, std.math.nan(f32), -0.125 };

    // `NaN > largest` is false, so without the finiteness test the NaN element
    // contributes zero error and the row stays under the 4e-3 gate.
    const clean = compare(expected[0..], exact[0..]);
    const broken = compare(expected[0..], poisoned[0..]);
    try std.testing.expect(clean.scaled == 0.0);
    try std.testing.expect(!(broken.scaled <= value_tolerance));
    try std.testing.expect(broken.index == 1);
}

/// Prints one comparison, with the absolute error and the reference magnitude
/// the scaled figure is divided by.
fn report(label: []const u8, tokens: u32, result: Comparison) void {
    assert(label.len > 0);
    assert(result.elements > 0);

    std.debug.print(
        "  {s:<11} S={d:<5} scaled {e:.3}  abs {e:.3}  ref {e:.3}  {d}/{d}\n",
        .{
            label,
            tokens,
            result.scaled,
            result.absolute,
            result.reference_max,
            result.exact,
            result.elements,
        },
    );
}

/// Prints one comparison and fails when it is over `tolerance`.
fn expectWithin(
    label: []const u8,
    tokens: u32,
    result: Comparison,
    tolerance: f64,
) !void {
    assert(label.len > 0);
    assert(tolerance > 0.0);

    report(label, tokens, result);
    try std.testing.expect(result.scaled <= tolerance);
}

/// A CUDA context with one stream and two bump arenas, reused by every case.
const Harness = struct {
    context: cuda_context.Context,
    stream: cuda_context.Stream,
    staging: cuda_context.PinnedHostBuffer,
    device: cuda_context.DeviceBuffer,
    kernels: Kernels,
    staged: u64,
    allocated: u64,

    /// Retains GPU 0 and loads the `gdn` cubin; skips on a host without a driver.
    fn init() !Harness {
        var devices: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
        const count = cuda_driver.query_devices(devices[0..]) catch |err| switch (err) {
            error.driver_library_missing => return error.SkipZigTest,
            else => return err,
        };
        try std.testing.expect(count > 0);

        const context = try cuda_context.Context.retain(&devices[0]);
        errdefer context.release();
        try context.set_current();
        const stream = try cuda_context.Stream.create();
        errdefer stream.destroy();
        const staging = try cuda_context.PinnedHostBuffer.allocate(
            staging_bytes,
        );
        errdefer staging.free();
        const device = try cuda_context.DeviceBuffer.allocate(device_bytes);
        errdefer device.free();
        const kernels = try Kernels.load();

        return .{
            .context = context,
            .stream = stream,
            .staging = staging,
            .device = device,
            .kernels = kernels,
            .staged = 0,
            .allocated = 0,
        };
    }

    /// Releases everything the harness owns.
    fn deinit(harness: *Harness) void {
        assert(harness.staging.bytes > 0);
        assert(harness.device.bytes > 0);

        harness.kernels.deinit();
        harness.device.free();
        harness.staging.free();
        harness.stream.destroy();
        harness.context.release();
    }

    /// Reserves `bytes` of device memory and returns its address.
    fn allocate(harness: *Harness, bytes: u64) !cuda_driver.DevicePtr {
        assert(bytes > 0);
        assert(harness.allocated <= harness.device.bytes);

        const aligned = std.mem.alignForward(u64, harness.allocated, tensor_alignment);
        if (aligned + bytes > harness.device.bytes) {
            return error.DeviceArenaFull;
        }
        harness.allocated = aligned + bytes;
        return harness.device.pointer + aligned;
    }

    /// Reserves `bytes` of the pinned arena and returns the slice to fill.
    fn stage(harness: *Harness, bytes: u64) ![]u8 {
        assert(bytes > 0);
        assert(harness.staged <= harness.staging.bytes);

        const aligned = std.mem.alignForward(u64, harness.staged, tensor_alignment);
        if (aligned + bytes > harness.staging.bytes) {
            return error.StagingArenaFull;
        }
        harness.staged = aligned + bytes;
        const region = harness.staging.slice()[@intCast(aligned)..][0..@intCast(bytes)];
        assert(region.len == bytes);
        return region;
    }

    /// Enqueues a host-to-device copy of a staged region.
    fn enqueue(
        harness: *Harness,
        destination: cuda_driver.DevicePtr,
        region: []u8,
    ) !void {
        assert(destination != 0);
        assert(region.len > 0);

        const sink = cuda_context.DeviceBuffer{
            .pointer = destination,
            .bytes = region.len,
        };
        const view = cuda_context.PinnedHostBuffer{
            .pointer = region.ptr,
            .bytes = region.len,
        };
        try harness.stream.copy_h_to_d(&sink, &view, region.len);
    }

    /// Stages `source` into an existing device buffer and starts its copy.
    fn write(
        harness: *Harness,
        destination: cuda_driver.DevicePtr,
        comptime Element: type,
        source: []const Element,
    ) !void {
        assert(destination != 0);
        assert(source.len > 0);
        assert(@sizeOf(Element) > 0);

        const bytes = std.mem.sliceAsBytes(source);
        const region = try harness.stage(bytes.len);
        @memcpy(region, bytes);
        try harness.enqueue(destination, region);
    }

    /// Stages `source`, allocates device memory for it and starts its copy.
    fn upload(
        harness: *Harness,
        comptime Element: type,
        source: []const Element,
    ) !cuda_driver.DevicePtr {
        assert(source.len > 0);
        assert(@sizeOf(Element) > 0);

        const destination = try harness.allocate(std.mem.sliceAsBytes(source).len);
        try harness.write(destination, Element, source);
        return destination;
    }

    /// Allocates `count` zeroed elements of the device arena.
    fn zeros(
        harness: *Harness,
        comptime Element: type,
        count: u32,
    ) !cuda_driver.DevicePtr {
        assert(count > 0);
        assert(@sizeOf(Element) > 0);

        const bytes: u64 = @as(u64, count) * @sizeOf(Element);
        const destination = try harness.allocate(bytes);
        const region = try harness.stage(bytes);
        @memset(region, 0);
        try harness.enqueue(destination, region);
        return destination;
    }

    /// Copies `source` back into `destination` and waits for it.
    fn download(
        harness: *Harness,
        comptime Element: type,
        source: cuda_driver.DevicePtr,
        destination: []Element,
    ) !void {
        assert(source != 0);
        assert(destination.len > 0);

        const bytes = std.mem.sliceAsBytes(destination);
        const region = try harness.stage(bytes.len);
        const view = cuda_context.PinnedHostBuffer{
            .pointer = region.ptr,
            .bytes = region.len,
        };
        const origin = cuda_context.DeviceBuffer{
            .pointer = source,
            .bytes = region.len,
        };
        try harness.stream.copy_d_to_h(&view, &origin, region.len);
        try harness.stream.synchronize();
        @memcpy(bytes, region);
    }

    /// Ends a case: waits for its work, then rewinds both arenas.
    fn reset(harness: *Harness) !void {
        assert(harness.staged <= harness.staging.bytes);
        assert(harness.allocated <= harness.device.bytes);

        try harness.stream.synchronize();
        harness.staged = 0;
        harness.allocated = 0;
    }

    /// Rewinds the pinned staging arena alone, after the copies that used it
    /// have completed: a case whose host reads or writes more than
    /// `staging_bytes` in total (one whole restore-point shadow) takes them in
    /// two acts rather than enlarging the arena every other case shares.
    fn resetStaging(harness: *Harness) !void {
        assert(harness.staged <= harness.staging.bytes);

        try harness.stream.synchronize();
        harness.staged = 0;
    }
};

/// Loads the tiny fixture config, raising its position cap to the longest
/// sequence this suite runs.
///
/// The field only sizes the reference's scratch buffers (the fixture caps them
/// at 512 tokens); no arithmetic reads it.
fn loadConfig(
    allocator: std.mem.Allocator,
    max_tokens: u32,
) !fixtures.RefConfig {
    assert(max_tokens > 0);
    assert(max_tokens >= tested_lengths[0]);

    var config = try fixtures.load_config(allocator);
    if (config.max_position_embeddings < max_tokens) {
        config.max_position_embeddings = max_tokens;
    } else {
        // Already long enough; keep the fixture's value.
    }
    assert(config.max_position_embeddings >= max_tokens);
    return config;
}

/// Views one linear-attention tensor of `layer` in the tiny checkpoint.
fn layerTensor(
    tensors: *const fixtures.Tensors,
    layer: u32,
    name: []const u8,
) !fixtures.Tensor {
    assert(name.len > 0);
    assert(layer < fixtures.layers_max);

    var buffer: [128]u8 = undefined;
    const full = try std.fmt.bufPrint(
        buffer[0..],
        "model.language_model.layers.{d}.linear_attn.{s}",
        .{ layer, name },
    );
    const tensor = try tensors.tensor(full);
    assert(tensor.values.len > 0);
    return tensor;
}

/// Loads one layer's linear-attention weights out of the tiny checkpoint.
fn loadGdnWeights(
    tensors: *const fixtures.Tensors,
    layer: u32,
) !ref_gdn.Weights {
    assert(layer < fixtures.layers_max);
    assert(tensors.entry_count > 0);

    const weights = ref_gdn.Weights{
        .in_proj_qkv = (try layerTensor(tensors, layer, "in_proj_qkv.weight")).values,
        .in_proj_z = (try layerTensor(tensors, layer, "in_proj_z.weight")).values,
        .in_proj_b = (try layerTensor(tensors, layer, "in_proj_b.weight")).values,
        .in_proj_a = (try layerTensor(tensors, layer, "in_proj_a.weight")).values,
        .conv = (try layerTensor(tensors, layer, "conv1d.weight")).values,
        .norm = (try layerTensor(tensors, layer, "norm.weight")).values,
        .out_proj = (try layerTensor(tensors, layer, "out_proj.weight")).values,
        .a_log = (try layerTensor(tensors, layer, "A_log")).values,
        .dt_bias = (try layerTensor(tensors, layer, "dt_bias")).values,
    };
    assert(weights.norm.len > 0);
    return weights;
}

/// Fills `input` with deterministic values in `[-1, 1)`: a small LCG, so a
/// failure is reproducible and the values exercise both signs.
fn fillInput(input: []f32, seed_init: u32) void {
    assert(input.len > 0);
    assert(seed_init != 0);

    var seed = seed_init;
    for (input) |*slot| {
        seed = seed *% 1_103_515_245 +% 12_345;
        slot.* = @as(f32, @floatFromInt(seed % 2000)) / 1000.0 - 1.0;
    }
}

/// Fills a bf16 buffer with the same deterministic pattern as `fillInput`.
fn fillBf16(bits: []u16, seed_init: u32) void {
    assert(bits.len > 0);
    assert(seed_init != 0);

    var seed = seed_init;
    for (bits) |*slot| {
        seed = seed *% 1_103_515_245 +% 12_345;
        const value = @as(f32, @floatFromInt(seed % 2000)) / 1000.0 - 1.0;
        slot.* = bf16Bits(value);
    }
}

/// The delta rule's inputs for one sequence, in the kernels' dtypes.
const DeltaInputs = struct {
    query: []f32,
    key: []f32,
    value: []f32,
    beta: []const f32,
    decay: []const f32,

    fn deinit(inputs: *const DeltaInputs, allocator: std.mem.Allocator) void {
        assert(inputs.query.len > 0);
        assert(inputs.value.len > 0);

        allocator.free(inputs.value);
        allocator.free(inputs.key);
        allocator.free(inputs.query);
    }
};

/// The delta-rule shape of a layer as the fixture config reports it.
fn deltaShape(config: *const fixtures.RefConfig, tokens: u32) DeltaShape {
    assert(tokens > 0);
    assert(config.linear_num_key_heads > 0);

    const shape = DeltaShape{
        .tokens = tokens,
        .num_k_heads = config.linear_num_key_heads,
        .num_v_heads = config.linear_num_value_heads,
        .k_head = config.linear_key_head_dim,
        .v_head = config.linear_value_head_dim,
    };
    shape.check();
    return shape;
}

/// q/k/v as the projections produced them: `[tokens][heads][dim]`, f32,
/// before l2-normalisation.
const RawDelta = struct {
    query: []const f32,
    key: []const f32,
    value: []const f32,
};

/// l2-normalises q and k (eps 1e-6), scales q by `k_head ** -0.5` and copies v,
/// exactly as `ref/gdn.zig`'s `load_head` does, leaving all three in f32 as the
/// reference does.
///
/// This is the layer's elementwise work (the projections and I-012 own it, not
/// the four kernels here); modelling it on the host keeps the prefill chain,
/// the decode chain and the oracle on byte-identical delta-rule inputs, which
/// is what makes the prefill-versus-decode invariant a test of the delta rule.
fn normaliseDelta(
    allocator: std.mem.Allocator,
    config: *const fixtures.RefConfig,
    raw: RawDelta,
    beta: []const f32,
    decay: []const f32,
    tokens: u32,
) !DeltaInputs {
    assert(tokens > 0);
    assert(raw.query.len == @as(usize, tokens) * config.key_dim());
    assert(raw.value.len == @as(usize, tokens) * config.value_dim());
    assert(beta.len >= @as(usize, tokens) * config.linear_num_value_heads);

    const k_heads = config.linear_num_key_heads;
    const k_head = config.linear_key_head_dim;
    const heads = config.linear_num_value_heads;
    const v_head = config.linear_value_head_dim;
    const key_dim = config.key_dim();
    const value_dim = config.value_dim();
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(k_head)));

    const query = try allocator.alloc(f32, @as(usize, tokens) * key_dim);
    errdefer allocator.free(query);
    const key = try allocator.alloc(f32, @as(usize, tokens) * key_dim);
    errdefer allocator.free(key);
    const value = try allocator.alloc(f32, @as(usize, tokens) * value_dim);
    errdefer allocator.free(value);
    const scratch_row = try allocator.alloc(f32, k_head);
    defer allocator.free(scratch_row);

    for (0..tokens) |t| {
        for (0..k_heads) |head| {
            const offset = (t * k_heads + head) * k_head;
            ref_ops.l2norm(raw.query[offset..][0..k_head], scratch_row, 1e-6);
            for (0..k_head) |dim| {
                query[offset + dim] = scratch_row[dim] * scale;
            }
            ref_ops.l2norm(raw.key[offset..][0..k_head], scratch_row, 1e-6);
            for (0..k_head) |dim| {
                key[offset + dim] = scratch_row[dim];
            }
        }
        @memcpy(
            value[t * value_dim ..][0..value_dim],
            raw.value[t * value_dim ..][0..value_dim],
        );
    }
    assert(value.len == @as(usize, tokens) * heads * v_head);
    return .{
        .query = query,
        .key = key,
        .value = value,
        .beta = beta,
        .decay = decay,
    };
}

/// Splits a token-major bf16 conv output into raw q/k/v and normalises it.
fn prepareDeltaInputs(
    allocator: std.mem.Allocator,
    config: *const fixtures.RefConfig,
    conv_out: []const u16,
    beta: []const f32,
    decay: []const f32,
    tokens: u32,
) !DeltaInputs {
    assert(tokens > 0);
    assert(conv_out.len == @as(usize, tokens) * config.conv_dim());

    const key_dim = config.key_dim();
    const value_dim = config.value_dim();
    const conv_dim = config.conv_dim();
    const total: usize = @as(usize, tokens) * conv_dim;
    const raw = try allocator.alloc(f32, total);
    defer allocator.free(raw);
    for (0..total) |index| {
        raw[index] = bf16Value(conv_out[index]);
    }
    const query = try allocator.alloc(f32, @as(usize, tokens) * key_dim);
    defer allocator.free(query);
    const key = try allocator.alloc(f32, @as(usize, tokens) * key_dim);
    defer allocator.free(key);
    const value = try allocator.alloc(f32, @as(usize, tokens) * value_dim);
    defer allocator.free(value);
    for (0..tokens) |t| {
        @memcpy(query[t * key_dim ..][0..key_dim], raw[t * conv_dim ..][0..key_dim]);
        @memcpy(
            key[t * key_dim ..][0..key_dim],
            raw[t * conv_dim + key_dim ..][0..key_dim],
        );
        @memcpy(
            value[t * value_dim ..][0..value_dim],
            raw[t * conv_dim + 2 * key_dim ..][0..value_dim],
        );
    }
    return try normaliseDelta(
        allocator,
        config,
        .{ .query = query, .key = key, .value = value },
        beta,
        decay,
        tokens,
    );
}

/// The reference's channel-major conv output as a token-major bf16 buffer.
fn tokenMajorConvOutput(
    allocator: std.mem.Allocator,
    config: *const fixtures.RefConfig,
    channel_major: []const f32,
    tokens: u32,
) ![]u16 {
    assert(tokens > 0);
    assert(channel_major.len == @as(usize, tokens) * config.conv_dim());

    const conv_dim: usize = config.conv_dim();
    const rows: usize = @as(usize, tokens) * conv_dim;
    const output = try allocator.alloc(u16, rows);
    for (0..tokens) |t| {
        for (0..conv_dim) |channel| {
            output[t * conv_dim + channel] = bf16Bits(channel_major[channel * tokens + t]);
        }
    }
    assert(output.len == rows);
    return output;
}

/// The reference conv over the same bf16-rounded input the kernel is given,
/// starting from an empty history ring: writes the expected token-major output
/// and the expected history ring.
fn referenceConv(
    allocator: std.mem.Allocator,
    config: *const fixtures.RefConfig,
    weights: *const ref_gdn.Weights,
    rounded: []const f32,
    tokens: u32,
    expected: []f32,
    expected_state: []f32,
) !void {
    assert(tokens > 0);
    assert(rounded.len == @as(usize, tokens) * config.conv_dim());

    const conv_dim: usize = config.conv_dim();
    const taps: usize = config.linear_conv_kernel_dim;
    const history: usize = taps - 1;
    const window_len: usize = @as(usize, tokens) + history;
    assert(expected.len == @as(usize, tokens) * conv_dim);
    assert(expected_state.len == conv_dim * history);

    const window = try allocator.alloc(f32, conv_dim * window_len);
    defer allocator.free(window);
    @memset(window, 0.0);
    for (0..conv_dim) |channel| {
        for (0..tokens) |t| {
            window[channel * window_len + history + t] =
                rounded[t * conv_dim + channel];
        }
    }

    const channel_major = try allocator.alloc(f32, conv_dim * tokens);
    defer allocator.free(channel_major);
    ref_conv.causal_conv1d(
        window,
        weights.conv,
        channel_major,
        .{
            .channels = @intCast(conv_dim),
            .kernel = @intCast(taps),
            .dilation = 1,
            .full_len = @intCast(window_len),
        },
        .silu,
    );
    ref_conv.store_state(
        expected_state,
        window,
        @intCast(conv_dim),
        @intCast(window_len),
        @intCast(history),
    );
    for (0..tokens) |t| {
        for (0..conv_dim) |channel| {
            expected[t * conv_dim + channel] = channel_major[channel * tokens + t];
        }
    }
}

/// Compares `gdn_conv` and its history ring against the reference conv.
///
/// Both sides start from the same bf16-rounded input, so what remains is the
/// f32 ordering inside the taps plus the kernel's bf16 output store. The ring
/// holds copies of input values, so it is compared bit for bit.
fn checkConv(
    harness: *Harness,
    allocator: std.mem.Allocator,
    config: *const fixtures.RefConfig,
    weights: *const ref_gdn.Weights,
    scratch: *const ref_gdn.Scratch,
    tokens: u32,
) !void {
    const conv_dim: usize = config.conv_dim();
    const history: usize = config.linear_conv_kernel_dim - 1;
    const elements: usize = @as(usize, tokens) * conv_dim;
    assert(scratch.mixed_qkv.len >= elements);

    const input = try allocator.alloc(u16, elements);
    defer allocator.free(input);
    const rounded = try allocator.alloc(f32, elements);
    defer allocator.free(rounded);
    const rings = try allocator.alloc(f32, 2 * conv_dim * history);
    defer allocator.free(rings);
    const expected_state = rings[0 .. conv_dim * history];
    const actual_state = rings[conv_dim * history ..];
    const expected = try allocator.alloc(f32, elements);
    defer allocator.free(expected);
    const actual = try allocator.alloc(f32, elements);
    defer allocator.free(actual);
    const actual_bits = try allocator.alloc(u16, elements);
    defer allocator.free(actual_bits);

    for (0..elements) |index| {
        input[index] = bf16Bits(scratch.mixed_qkv[index]);
        rounded[index] = bf16Value(input[index]);
    }
    try referenceConv(
        allocator,
        config,
        weights,
        rounded,
        tokens,
        expected,
        expected_state,
    );

    const device_input = try harness.upload(u16, input);
    const device_weight = try harness.upload(f32, weights.conv);
    const device_state = try harness.zeros(f32, @intCast(conv_dim * history));
    const device_out = try harness.zeros(u16, @intCast(elements));
    try launchConv(
        &harness.kernels,
        harness.stream.handle,
        .{
            .x = device_input,
            .weight = device_weight,
            .state = device_state,
            .out = device_out,
        },
        tokens,
        @intCast(conv_dim),
    );

    try harness.download(u16, device_out, actual_bits);
    for (actual_bits, 0..) |bits, index| actual[index] = bf16Value(bits);
    try expectWithin("conv", tokens, compare(expected, actual), value_tolerance);

    try harness.download(f32, device_state, actual_state);
    for (expected_state, actual_state) |want, got| {
        try std.testing.expectEqual(want, got);
    }
}

/// Compares `gdn_prefill` against the oracle's chunked scan, both starting from
/// a zeroed recurrent state.
fn checkPrefill(
    harness: *Harness,
    allocator: std.mem.Allocator,
    config: *const fixtures.RefConfig,
    state: *const ref_gdn.State,
    scratch: *const ref_gdn.Scratch,
    inputs: *const DeltaInputs,
    tokens: u32,
) !void {
    const shape = deltaShape(config, tokens);
    const value_rows: usize = @as(usize, tokens) * shape.num_v_heads * shape.v_head;
    const state_elements: usize = shape.num_v_heads * shape.k_head * shape.v_head;
    assert(state.recurrent.len == state_elements);
    assert(scratch.core_out.len >= value_rows);

    const device_query = try harness.upload(f32, inputs.query);
    const device_key = try harness.upload(f32, inputs.key);
    const device_value = try harness.upload(f32, inputs.value);
    const device_beta = try harness.upload(f32, inputs.beta[0 .. @as(usize, tokens) * shape.num_v_heads]);
    const device_decay = try harness.upload(f32, inputs.decay[0 .. @as(usize, tokens) * shape.num_v_heads]);
    const device_state = try harness.zeros(f32, @intCast(state_elements));
    const device_out = try harness.zeros(u16, @intCast(value_rows));
    try launchPrefill(
        &harness.kernels,
        harness.stream.handle,
        .{
            .query = device_query,
            .key = device_key,
            .value = device_value,
            .beta = device_beta,
            .decay = device_decay,
            .state = device_state,
            .out = device_out,
        },
        shape,
    );

    const bits = try allocator.alloc(u16, value_rows);
    defer allocator.free(bits);
    const actual = try allocator.alloc(f32, value_rows);
    defer allocator.free(actual);
    try harness.download(u16, device_out, bits);
    for (bits, 0..) |element, index| actual[index] = bf16Value(element);
    try expectWithin(
        "prefill",
        tokens,
        compare(scratch.core_out[0..value_rows], actual),
        value_tolerance,
    );

    const actual_state = try allocator.alloc(f32, state_elements);
    defer allocator.free(actual_state);
    try harness.download(f32, device_state, actual_state);
    try expectWithin(
        "state",
        tokens,
        compare(state.recurrent, actual_state),
        value_tolerance,
    );
}

/// Compares `gdn_gate_norm` against the oracle's own row function, fed with the
/// same bf16-rounded values the kernel reads.
fn checkGateNorm(
    harness: *Harness,
    allocator: std.mem.Allocator,
    config: *const fixtures.RefConfig,
    weights: *const ref_gdn.Weights,
    scratch: *const ref_gdn.Scratch,
    tokens: u32,
) !void {
    const width: usize = config.linear_value_head_dim;
    const rows: usize = @as(usize, tokens) * config.linear_num_value_heads;
    const elements: usize = rows * width;
    assert(scratch.normed.len >= elements);

    const values = try allocator.alloc(u16, elements);
    defer allocator.free(values);
    const gate = try allocator.alloc(u16, elements);
    defer allocator.free(gate);
    const actual = try allocator.alloc(f32, elements);
    defer allocator.free(actual);
    const bits = try allocator.alloc(u16, elements);
    defer allocator.free(bits);
    for (0..elements) |index| {
        values[index] = bf16Bits(scratch.core_out[index]);
        gate[index] = bf16Bits(scratch.z[index]);
    }

    // The oracle is the reference's own per-row `rmsnorm_gated`, applied to
    // exactly the values the kernel reads: the bf16 quantisation of the inputs
    // is the engine's dtype policy, not kernel error.
    const expected = try normedExpectation(
        allocator,
        config,
        weights,
        scratch.core_out,
        scratch.z,
        tokens,
    );
    defer allocator.free(expected);

    const device_values = try harness.upload(u16, values);
    const device_gate = try harness.upload(u16, gate);
    const device_weight = try harness.upload(f32, weights.norm);
    const device_out = try harness.zeros(u16, @intCast(elements));
    try launchGateNorm(
        &harness.kernels,
        harness.stream.handle,
        .{
            .values = device_values,
            .gate = device_gate,
            .weight = device_weight,
            .out = device_out,
        },
        @intCast(rows),
        @intCast(width),
        config.rms_norm_eps,
        @intFromEnum(config.output_gate_type),
    );
    try harness.download(u16, device_out, bits);
    for (bits, 0..) |element, index| actual[index] = bf16Value(element);
    try expectWithin(
        "gate_norm",
        tokens,
        compare(expected, actual),
        value_tolerance,
    );
}

/// Prints the `beta` and `g` ranges of the case and fails when either is
/// vacuous: a zeroed `g` would leave the whole decay path untested.
fn reportGates(
    config: *const fixtures.RefConfig,
    scratch: *const ref_gdn.Scratch,
    tokens: u32,
) !void {
    const used: usize = @as(usize, tokens) * config.linear_num_value_heads;
    assert(scratch.beta.len >= used);
    assert(scratch.decay.len >= used);

    var beta_low: f32 = 1.0;
    var beta_high: f32 = 0.0;
    var decay_low: f32 = 0.0;
    var decay_high: f32 = -std.math.floatMax(f32);
    for (0..used) |index| {
        beta_low = @min(beta_low, scratch.beta[index]);
        beta_high = @max(beta_high, scratch.beta[index]);
        decay_low = @min(decay_low, scratch.decay[index]);
        decay_high = @max(decay_high, scratch.decay[index]);
    }
    std.debug.print(
        "  beta    S={d:<5} [{d:.4}, {d:.4}]   g [{d:.4}, {d:.4}]\n",
        .{ tokens, beta_low, beta_high, decay_low, decay_high },
    );
    // `beta = sigmoid(b)` lives in (0, 1) and `g = -exp(A_log) * softplus(..)`
    // is strictly negative once `A_log` is finite and `softplus` is positive.
    try std.testing.expect(beta_low > 0.0);
    try std.testing.expect(beta_high < 1.0);
    try std.testing.expect(decay_high <= 0.0);
    try std.testing.expect(decay_low < -1.0e-4);
}

test "gdn kernels match the CPU reference at every tested length" {
    const allocator = std.testing.allocator;
    var harness = try Harness.init();
    defer harness.deinit();

    const longest = tested_lengths[tested_lengths.len - 1];
    const config = try loadConfig(allocator, longest);
    var tensors = try fixtures.open_checkpoint(allocator);
    defer tensors.close(allocator);
    const weights = try loadGdnWeights(&tensors, 0);

    var state = try ref_gdn.State.init(allocator, &config);
    defer state.deinit(allocator);
    var scratch = try ref_gdn.Scratch.init(allocator, &config);
    defer scratch.deinit(allocator);
    const input = try allocator.alloc(f32, @as(usize, longest) * config.hidden_size);
    defer allocator.free(input);
    const output = try allocator.alloc(f32, @as(usize, longest) * config.hidden_size);
    defer allocator.free(output);

    std.debug.print(
        "gdn vs the fp32 CPU oracle (f32 q/k/v, bf16 store, fp32 state)\n",
        .{},
    );
    for (tested_lengths) |tokens| {
        const rows: usize = @as(usize, tokens) * config.hidden_size;
        fillInput(input[0..rows], 7 + tokens);
        state.reset();
        ref_gdn.forward(
            input[0..rows],
            tokens,
            output[0..rows],
            &weights,
            &state,
            &scratch,
            &config,
            false,
        );

        try reportGates(&config, &scratch, tokens);
        try checkConv(&harness, allocator, &config, &weights, &scratch, tokens);
        const conv_elements: usize = @as(usize, tokens) * config.conv_dim();
        const conv_out = try tokenMajorConvOutput(
            allocator,
            &config,
            scratch.conv_out[0..conv_elements],
            tokens,
        );
        defer allocator.free(conv_out);
        const inputs = try prepareDeltaInputs(
            allocator,
            &config,
            conv_out,
            scratch.beta,
            scratch.decay,
            tokens,
        );
        defer inputs.deinit(allocator);
        // Re-run the oracle on the same dtype-rounded inputs before comparing,
        // so `scratch.core_out` and the recurrent state below are the oracle's
        // answer for the values the kernel actually reads.
        oracleDeltaRule(
            &scratch,
            &config,
            state.recurrent,
            conv_out,
            tokens,
            false,
        );
        try checkPrefill(&harness, allocator, &config, &state, &scratch, &inputs, tokens);
        try checkGateNorm(&harness, allocator, &config, &weights, &scratch, tokens);
        try checkLayer(&harness, allocator, &config, &weights, &scratch, &inputs, tokens);
        try harness.reset();
    }
}

/// The conv result of one chain, read back to the host.
const ConvResult = struct {
    output: []u16,
    ring: []f32,

    fn deinit(result: *const ConvResult, allocator: std.mem.Allocator) void {
        assert(result.output.len > 0);
        assert(result.ring.len > 0);

        allocator.free(result.ring);
        allocator.free(result.output);
    }
};

/// One `gdn_conv` launch over the whole sequence, starting from an empty ring.
fn convSequence(
    harness: *Harness,
    allocator: std.mem.Allocator,
    config: *const fixtures.RefConfig,
    weight: []const f32,
    input: []const u16,
    tokens: u32,
) !ConvResult {
    assert(tokens > 0);
    assert(input.len == @as(usize, tokens) * config.conv_dim());

    const conv_dim: usize = config.conv_dim();
    const history: usize = config.linear_conv_kernel_dim - 1;
    const elements: usize = @as(usize, tokens) * conv_dim;
    const device_input = try harness.upload(u16, input);
    const device_weight = try harness.upload(f32, weight);
    const device_ring = try harness.zeros(f32, @intCast(conv_dim * history));
    const device_out = try harness.zeros(u16, @intCast(elements));
    try launchConv(
        &harness.kernels,
        harness.stream.handle,
        .{
            .x = device_input,
            .weight = device_weight,
            .state = device_ring,
            .out = device_out,
        },
        tokens,
        @intCast(conv_dim),
    );

    const output = try allocator.alloc(u16, elements);
    errdefer allocator.free(output);
    const ring = try allocator.alloc(f32, conv_dim * history);
    errdefer allocator.free(ring);
    try harness.download(u16, device_out, output);
    try harness.download(f32, device_ring, ring);
    return .{ .output = output, .ring = ring };
}

/// The same conv as `tokens` single-token launches: the decode path, which has
/// to produce the identical output and the identical history ring.
fn convPerToken(
    harness: *Harness,
    allocator: std.mem.Allocator,
    config: *const fixtures.RefConfig,
    weight: []const f32,
    input: []const u16,
    tokens: u32,
) !ConvResult {
    assert(tokens > 0);
    assert(input.len == @as(usize, tokens) * config.conv_dim());

    const conv_dim: usize = config.conv_dim();
    const history: usize = config.linear_conv_kernel_dim - 1;
    const elements: usize = @as(usize, tokens) * conv_dim;
    const token_bytes: u64 = conv_dim * @sizeOf(u16);
    const device_input = try harness.upload(u16, input);
    const device_weight = try harness.upload(f32, weight);
    const device_ring = try harness.zeros(f32, @intCast(conv_dim * history));
    const device_out = try harness.zeros(u16, @intCast(elements));

    for (0..tokens) |token| {
        const offset = @as(u64, @intCast(token)) * token_bytes;
        try launchConv(
            &harness.kernels,
            harness.stream.handle,
            .{
                .x = device_input + offset,
                .weight = device_weight,
                .state = device_ring,
                .out = device_out + offset,
            },
            1,
            @intCast(conv_dim),
        );
    }

    const output = try allocator.alloc(u16, elements);
    errdefer allocator.free(output);
    const ring = try allocator.alloc(f32, conv_dim * history);
    errdefer allocator.free(ring);
    try harness.download(u16, device_out, output);
    try harness.download(f32, device_ring, ring);
    return .{ .output = output, .ring = ring };
}

/// One run of the layer's delta rule, in whichever form.
const ChainResult = struct {
    normed: []f32,
    state: []f32,

    fn deinit(result: *const ChainResult, allocator: std.mem.Allocator) void {
        assert(result.normed.len > 0);
        assert(result.state.len > 0);

        allocator.free(result.state);
        allocator.free(result.normed);
    }
};

/// Everything one chain run needs besides the harness.
const ChainInputs = struct {
    delta: *const DeltaInputs,
    gate: []const u16,
    norm_weight: []const f32,
    shape: DeltaShape,
    epsilon: f32,
    activation: i32,
};

/// Prefill chain: `gdn_prefill` over the sequence, then `gdn_gate_norm`.
fn prefillChain(
    harness: *Harness,
    allocator: std.mem.Allocator,
    inputs: ChainInputs,
) !ChainResult {
    const shape = inputs.shape;
    shape.check();
    assert(inputs.norm_weight.len == shape.v_head);
    assert(inputs.epsilon > 0.0);

    const rows: usize = @as(usize, shape.tokens) * shape.num_v_heads;
    const value_rows: usize = rows * shape.v_head;
    const state_elements: usize = shape.num_v_heads * shape.k_head * shape.v_head;
    const device_state = try harness.zeros(f32, @intCast(state_elements));
    const device_core = try harness.zeros(u16, @intCast(value_rows));
    try launchPrefill(
        &harness.kernels,
        harness.stream.handle,
        .{
            .query = try harness.upload(f32, inputs.delta.query),
            .key = try harness.upload(f32, inputs.delta.key),
            .value = try harness.upload(f32, inputs.delta.value),
            .beta = try harness.upload(f32, inputs.delta.beta[0..rows]),
            .decay = try harness.upload(f32, inputs.delta.decay[0..rows]),
            .state = device_state,
            .out = device_core,
        },
        shape,
    );
    const device_normed = try harness.zeros(u16, @intCast(value_rows));
    try launchGateNorm(
        &harness.kernels,
        harness.stream.handle,
        .{
            .values = device_core,
            .gate = try harness.upload(u16, inputs.gate),
            .weight = try harness.upload(f32, inputs.norm_weight),
            .out = device_normed,
        },
        @intCast(rows),
        shape.v_head,
        inputs.epsilon,
        inputs.activation,
    );

    return try readChain(harness, allocator, device_normed, device_state, value_rows, state_elements);
}

/// Decode chain: one `gdn_decode` per token, which applies the gated norm
/// itself, carrying the recurrent state across steps.
fn decodeChain(
    harness: *Harness,
    allocator: std.mem.Allocator,
    inputs: ChainInputs,
) !ChainResult {
    const shape = inputs.shape;
    shape.check();
    assert(shape.tokens > 0);
    assert(inputs.norm_weight.len == shape.v_head);

    const rows: usize = @as(usize, shape.tokens) * shape.num_v_heads;
    const value_rows: usize = rows * shape.v_head;
    const state_elements: usize = shape.num_v_heads * shape.k_head * shape.v_head;
    const query_width: usize = shape.num_k_heads * shape.k_head;
    const value_width: usize = shape.num_v_heads * shape.v_head;

    const device_state = try harness.zeros(f32, @intCast(state_elements));
    const device_query = try harness.zeros(f32, @intCast(query_width));
    const device_key = try harness.zeros(f32, @intCast(query_width));
    const device_value = try harness.zeros(f32, @intCast(value_width));
    const device_gate = try harness.zeros(u16, @intCast(value_width));
    const device_beta = try harness.zeros(f32, @intCast(shape.num_v_heads));
    const device_decay = try harness.zeros(f32, @intCast(shape.num_v_heads));
    const device_out = try harness.zeros(u16, @intCast(value_width));
    const device_weight = try harness.upload(f32, inputs.norm_weight);

    const normed = try allocator.alloc(f32, value_rows);
    errdefer allocator.free(normed);
    const bits = try allocator.alloc(u16, value_width);
    defer allocator.free(bits);
    const buffers = DecodeTokenBuffers{
        .query = device_query,
        .key = device_key,
        .value = device_value,
        .gate = device_gate,
        .beta = device_beta,
        .decay = device_decay,
        .state = device_state,
        .norm_weight = device_weight,
        .out = device_out,
    };
    const single = ChainInputs{
        .delta = inputs.delta,
        .gate = inputs.gate,
        .norm_weight = inputs.norm_weight,
        .shape = .{
            .tokens = 1,
            .num_k_heads = shape.num_k_heads,
            .num_v_heads = shape.num_v_heads,
            .k_head = shape.k_head,
            .v_head = shape.v_head,
        },
        .epsilon = inputs.epsilon,
        .activation = inputs.activation,
    };
    for (0..shape.tokens) |token| {
        const value_row = token * value_width;
        try writeDecodeToken(harness, buffers, inputs, token);
        try runDecodeStep(harness, buffers, single, bits);
        for (bits, 0..) |element, index| {
            normed[value_row + index] = bf16Value(element);
        }
    }

    const state = try allocator.alloc(f32, state_elements);
    errdefer allocator.free(state);
    try harness.download(f32, device_state, state);
    assert(normed.len == value_rows);
    return .{ .normed = normed, .state = state };
}

/// The device buffers one decode step reads and writes.
const DecodeTokenBuffers = struct {
    query: cuda_driver.DevicePtr,
    key: cuda_driver.DevicePtr,
    value: cuda_driver.DevicePtr,
    gate: cuda_driver.DevicePtr,
    beta: cuda_driver.DevicePtr,
    decay: cuda_driver.DevicePtr,
    state: cuda_driver.DevicePtr,
    norm_weight: cuda_driver.DevicePtr,
    out: cuda_driver.DevicePtr,

    fn tensors(buffers: DecodeTokenBuffers) DecodeTensors {
        assert(buffers.state != 0);
        assert(buffers.out != 0);

        return .{
            .query = buffers.query,
            .key = buffers.key,
            .value = buffers.value,
            .beta = buffers.beta,
            .decay = buffers.decay,
            .state = buffers.state,
            .gate = buffers.gate,
            .norm_weight = buffers.norm_weight,
            .out = buffers.out,
        };
    }
};

/// Launches one decode step and reads its output row back.
fn runDecodeStep(
    harness: *Harness,
    buffers: DecodeTokenBuffers,
    inputs: ChainInputs,
    bits: []u16,
) !void {
    assert(bits.len == @as(usize, inputs.shape.num_v_heads) * inputs.shape.v_head);
    assert(inputs.shape.tokens == 1);

    try launchDecode(
        &harness.kernels,
        harness.stream.handle,
        buffers.tensors(),
        inputs.shape,
        inputs.epsilon,
        inputs.activation,
    );
    try harness.download(u16, buffers.out, bits);
}

/// Writes one token's delta-rule and gate inputs into the decode buffers.
fn writeDecodeToken(
    harness: *Harness,
    buffers: DecodeTokenBuffers,
    inputs: ChainInputs,
    token: usize,
) !void {
    assert(token < inputs.shape.tokens);
    assert(inputs.shape.k_head > 0);

    const shape = inputs.shape;
    const query_width: usize = shape.num_k_heads * shape.k_head;
    const value_width: usize = shape.num_v_heads * shape.v_head;
    const value_row = token * value_width;
    const head_row = token * shape.num_v_heads;
    try harness.write(buffers.query, f32, inputs.delta.query[token * query_width ..][0..query_width]);
    try harness.write(buffers.key, f32, inputs.delta.key[token * query_width ..][0..query_width]);
    try harness.write(buffers.value, f32, inputs.delta.value[value_row..][0..value_width]);
    try harness.write(buffers.gate, u16, inputs.gate[value_row..][0..value_width]);
    try harness.write(buffers.beta, f32, inputs.delta.beta[head_row..][0..shape.num_v_heads]);
    try harness.write(buffers.decay, f32, inputs.delta.decay[head_row..][0..shape.num_v_heads]);
}

/// Reads a chain's output rows and final state back to the host.
fn readChain(
    harness: *Harness,
    allocator: std.mem.Allocator,
    device_normed: cuda_driver.DevicePtr,
    device_state: cuda_driver.DevicePtr,
    value_rows: usize,
    state_elements: usize,
) !ChainResult {
    assert(device_normed != 0);
    assert(device_state != 0);

    const normed = try allocator.alloc(f32, value_rows);
    errdefer allocator.free(normed);
    const bits = try allocator.alloc(u16, value_rows);
    defer allocator.free(bits);
    const state = try allocator.alloc(f32, state_elements);
    errdefer allocator.free(state);
    try harness.download(u16, device_normed, bits);
    for (bits, 0..) |element, index| normed[index] = bf16Value(element);
    try harness.download(f32, device_state, state);
    assert(state.len == state_elements);
    return .{ .normed = normed, .state = state };
}

/// Rounds the reference's gate projection (`z`) into the kernels' dtype.
fn bf16GateRows(
    allocator: std.mem.Allocator,
    config: *const fixtures.RefConfig,
    gate: []const f32,
    tokens: u32,
) ![]u16 {
    assert(tokens > 0);
    assert(gate.len >= @as(usize, tokens) * config.value_dim());

    const elements: usize = @as(usize, tokens) * config.value_dim();
    const rounded = try allocator.alloc(u16, elements);
    for (0..elements) |index| {
        rounded[index] = bf16Bits(gate[index]);
    }
    assert(rounded.len == elements);
    return rounded;
}

test "one gdn_prefill and repeated gdn_decode agree at every position" {
    const allocator = std.testing.allocator;
    var harness = try Harness.init();
    defer harness.deinit();

    const longest = tested_lengths[tested_lengths.len - 1];
    const config = try loadConfig(allocator, longest);
    var tensors = try fixtures.open_checkpoint(allocator);
    defer tensors.close(allocator);
    const weights = try loadGdnWeights(&tensors, 0);
    var state = try ref_gdn.State.init(allocator, &config);
    defer state.deinit(allocator);
    var scratch = try ref_gdn.Scratch.init(allocator, &config);
    defer scratch.deinit(allocator);
    const input = try allocator.alloc(f32, @as(usize, longest) * config.hidden_size);
    defer allocator.free(input);
    const output = try allocator.alloc(f32, @as(usize, longest) * config.hidden_size);
    defer allocator.free(output);

    std.debug.print(
        "prefill vs S decode steps (f32 q/k/v, bf16 store, fp32 state)\n",
        .{},
    );
    for (tested_lengths) |tokens| {
        const conv_elements: usize = @as(usize, tokens) * config.conv_dim();
        const rows: usize = @as(usize, tokens) * config.hidden_size;
        fillInput(input[0..rows], 7 + tokens);
        state.reset();
        ref_gdn.forward(
            input[0..rows],
            tokens,
            output[0..rows],
            &weights,
            &state,
            &scratch,
            &config,
            false,
        );

        const sequence = try allocator.alloc(u16, conv_elements);
        defer allocator.free(sequence);
        for (0..conv_elements) |index| {
            sequence[index] = bf16Bits(scratch.mixed_qkv[index]);
        }
        const conv = try checkConvRing(
            &harness,
            allocator,
            &config,
            &weights,
            sequence,
            tokens,
        );
        defer conv.deinit(allocator);
        try checkDeltaInvariant(
            &harness,
            allocator,
            &config,
            &weights,
            &scratch,
            conv.output,
            tokens,
        );
        try harness.reset();
    }
}

/// Runs the conv as one prefill and as one launch per token and requires both
/// to agree bit for bit, both in the output and in the history ring.
///
/// Returns the prefill conv result: that is the sequence the delta-rule chains
/// below consume, so the invariant test runs on the kernel's own conv output
/// rather than on a host recomputation of it.
fn checkConvRing(
    harness: *Harness,
    allocator: std.mem.Allocator,
    config: *const fixtures.RefConfig,
    weights: *const ref_gdn.Weights,
    sequence: []const u16,
    tokens: u32,
) !ConvResult {
    assert(tokens > 0);
    assert(sequence.len == @as(usize, tokens) * config.conv_dim());

    const one = try convSequence(harness, allocator, config, weights.conv, sequence, tokens);
    errdefer one.deinit(allocator);
    const many = try convPerToken(harness, allocator, config, weights.conv, sequence, tokens);
    defer many.deinit(allocator);

    for (one.output, many.output) |expected, actual| {
        try std.testing.expectEqual(expected, actual);
    }
    for (one.ring, many.ring) |expected, actual| {
        try std.testing.expectEqual(expected, actual);
    }
    std.debug.print(
        "  conv    S={d:<5} prefill and {d} decode steps identical, ring identical\n",
        .{ tokens, tokens },
    );
    return one;
}

/// Runs both delta-rule chains on identical inputs, compares them with each
/// other, and gates each against the oracle's matching scan — `gdn_prefill`
/// against the chunked form (in `checkPrefill`), `gdn_decode` against the
/// recurrent one below.
///
/// Consumes `scratch` mutably: the oracle's recurrent run overwrites
/// `scratch.core_out` (with the decoded sequence's rule output), so callers must
/// not read the chunked result out of it afterwards.
fn checkDeltaInvariant(
    harness: *Harness,
    allocator: std.mem.Allocator,
    config: *const fixtures.RefConfig,
    weights: *const ref_gdn.Weights,
    scratch: *ref_gdn.Scratch,
    conv_out: []const u16,
    tokens: u32,
) !void {
    assert(tokens > 0);
    assert(scratch.beta.len >= @as(usize, tokens) * config.linear_num_value_heads);

    const shape = deltaShape(config, tokens);
    const delta = try prepareDeltaInputs(
        allocator,
        config,
        conv_out,
        scratch.beta,
        scratch.decay,
        tokens,
    );
    defer delta.deinit(allocator);
    const gate = try bf16GateRows(allocator, config, scratch.z, tokens);
    defer allocator.free(gate);

    const inputs = ChainInputs{
        .delta = &delta,
        .gate = gate,
        .norm_weight = weights.norm,
        .shape = shape,
        .epsilon = config.rms_norm_eps,
        .activation = @intFromEnum(config.output_gate_type),
    };
    const prefill = try prefillChain(harness, allocator, inputs);
    defer prefill.deinit(allocator);
    const decode = try decodeChain(harness, allocator, inputs);
    defer decode.deinit(allocator);

    // Per position, because a chunk-boundary bug shows up as one bad row.
    const stride: usize = @as(usize, shape.num_v_heads) * shape.v_head;
    var worst_position: u32 = 0;
    var worst: f64 = 0.0;
    for (0..tokens) |token| {
        const result = compare(
            prefill.normed[token * stride ..][0..stride],
            decode.normed[token * stride ..][0..stride],
        );
        if (result.scaled > worst) {
            worst = result.scaled;
            worst_position = @intCast(token);
        }
    }
    const overall = compare(prefill.normed, decode.normed);
    const final_state = compare(prefill.state, decode.state);
    std.debug.print(
        "  output  S={d:<5} worst position {d:<5} scaled {e:.3}  (all {e:.3})\n",
        .{ tokens, worst_position, worst, overall.scaled },
    );
    std.debug.print(
        "  state   S={d:<5} scaled {e:.3}\n",
        .{ tokens, final_state.scaled },
    );
    try std.testing.expect(worst <= value_tolerance);
    try std.testing.expect(final_state.scaled <= state_tolerance);
    try checkDecode(allocator, config, weights, scratch, conv_out, &decode, tokens);
}

/// `gdn_decode` against the oracle's recurrent rule, on the same bf16-rounded
/// inputs the kernel reads. The contract names the decode kernel at
/// `value_tolerance`; the prefill-vs-decode rows above only bound it by two
/// tolerances together.
///
/// Overwrites `scratch.core_out` with the decoded sequence's rule output.
fn checkDecode(
    allocator: std.mem.Allocator,
    config: *const fixtures.RefConfig,
    weights: *const ref_gdn.Weights,
    scratch: *ref_gdn.Scratch,
    conv_out: []const u16,
    decode: *const ChainResult,
    tokens: u32,
) !void {
    assert(tokens > 0);
    assert(decode.normed.len > 0);

    const shape = deltaShape(config, tokens);
    const state_elements: usize = shape.num_v_heads * shape.k_head * shape.v_head;
    const oracle_state = try allocator.alloc(f32, state_elements);
    defer allocator.free(oracle_state);
    oracleDeltaRule(scratch, config, oracle_state, conv_out, tokens, true);
    const expected = try normedExpectation(
        allocator,
        config,
        weights,
        scratch.core_out,
        scratch.z,
        tokens,
    );
    defer allocator.free(expected);
    std.debug.print("  decode vs the oracle's recurrent rule\n", .{});
    try expectWithin(
        "decode",
        tokens,
        compare(expected, decode.normed),
        value_tolerance,
    );
    try expectWithin(
        "dec-state",
        tokens,
        compare(oracle_state, decode.state),
        state_tolerance,
    );
}

/// Compares the whole chain (`gdn_prefill` then `gdn_gate_norm`) against the
/// oracle's `normed`, which is what the layer's out_projection consumes.
///
/// This row is the well-conditioned one: `RMSNormGated` is scale invariant, so
/// the comparison is insensitive to the magnitude of `core_attn_out` (about
/// 1e-4 for the tiny fixture) in a way that comparing `core_out` alone is not.
fn checkLayer(
    harness: *Harness,
    allocator: std.mem.Allocator,
    config: *const fixtures.RefConfig,
    weights: *const ref_gdn.Weights,
    scratch: *const ref_gdn.Scratch,
    delta: *const DeltaInputs,
    tokens: u32,
) !void {
    const shape = deltaShape(config, tokens);
    const rows: usize = @as(usize, tokens) * shape.num_v_heads;
    const elements: usize = rows * shape.v_head;
    assert(scratch.normed.len >= elements);

    const gate = try bf16GateRows(allocator, config, scratch.z, tokens);
    defer allocator.free(gate);
    const inputs = ChainInputs{
        .delta = delta,
        .gate = gate,
        .norm_weight = weights.norm,
        .shape = shape,
        .epsilon = config.rms_norm_eps,
        .activation = @intFromEnum(config.output_gate_type),
    };
    const chain = try prefillChain(harness, allocator, inputs);
    defer chain.deinit(allocator);

    const expected = try normedExpectation(
        allocator,
        config,
        weights,
        scratch.core_out,
        scratch.z,
        tokens,
    );
    defer allocator.free(expected);
    try expectWithin(
        "chain",
        tokens,
        compare(expected, chain.normed),
        value_tolerance,
    );
    // Informational only, never a gate: `scratch.normed` is the oracle's own
    // end-to-end result from f32 (unquantised) activations, so this row carries
    // the whole engine dtype policy, not the kernel.
    report(
        "chain-f32",
        tokens,
        compare(scratch.normed[0..elements], chain.normed),
    );
}

/// The oracle's `RMSNormGated` over the rows it is given, on the bf16-rounded
/// inputs the kernel reads. `values` is the fp32 `core_attn_out`, `gate` the
/// fp32 gate projection; both are rounded per element, which is the engine's
/// activation dtype and not kernel error.
fn normedExpectation(
    allocator: std.mem.Allocator,
    config: *const fixtures.RefConfig,
    weights: *const ref_gdn.Weights,
    values: []const f32,
    gate: []const f32,
    tokens: u32,
) ![]f32 {
    const width: usize = config.linear_value_head_dim;
    const rows: usize = @as(usize, tokens) * config.linear_num_value_heads;
    assert(values.len >= rows * width);
    assert(gate.len >= rows * width);
    assert(weights.norm.len == width);

    const expected = try allocator.alloc(f32, rows * width);
    errdefer allocator.free(expected);
    const row_values = try allocator.alloc(f32, width);
    defer allocator.free(row_values);
    const row_gate = try allocator.alloc(f32, width);
    defer allocator.free(row_gate);
    for (0..rows) |row| {
        for (0..width) |dim| {
            row_values[dim] = bf16Value(bf16Bits(values[row * width + dim]));
            row_gate[dim] = bf16Value(bf16Bits(gate[row * width + dim]));
        }
        ref_ops.rmsnorm_gated(
            row_values,
            row_gate,
            weights.norm,
            expected[row * width ..][0..width],
            config.rms_norm_eps,
            config.output_gate_type,
        );
    }
    assert(expected.len == rows * width);
    return expected;
}

/// Re-runs the oracle's delta rule on exactly the delta-rule inputs the kernel
/// reads: the same bf16-rounded conv output (which the oracle then
/// l2-normalises itself), the same gates, and a zeroed recurrent state.
/// `recurrent_form` selects the decode-time rule, which is the only oracle path
/// `gdn_decode` can be gated against at all — comparing it against
/// `gdn_prefill` bounds it by two tolerances, not one.
///
/// This is the same-input comparison the review gate asks for: the engine's
/// activation dtype is on both sides, so what is left to disagree is the scan.
fn oracleDeltaRule(
    scratch: *ref_gdn.Scratch,
    config: *const fixtures.RefConfig,
    recurrent: []f32,
    conv_out: []const u16,
    tokens: u32,
    recurrent_form: bool,
) void {
    assert(tokens > 0);
    assert(conv_out.len == @as(usize, tokens) * config.conv_dim());

    const conv_dim: usize = config.conv_dim();
    const key_dim: usize = config.key_dim();
    const value_dim: usize = config.value_dim();
    for (0..tokens) |t| {
        for (0..key_dim) |lane| {
            const source = bf16Value(conv_out[t * conv_dim + lane]);
            scratch.query[t * key_dim + lane] = source;
            scratch.key[t * key_dim + lane] =
                bf16Value(conv_out[t * conv_dim + key_dim + lane]);
        }
        for (0..value_dim) |lane| {
            scratch.value[t * value_dim + lane] =
                bf16Value(conv_out[t * conv_dim + 2 * key_dim + lane]);
        }
    }
    @memset(recurrent, 0.0);
    if (recurrent_form) {
        ref_gdn.gated_delta_rule_recurrent(tokens, scratch, config, recurrent);
    } else {
        ref_gdn.gated_delta_rule_chunked(tokens, scratch, config, recurrent);
    }
    assert(recurrent.len > 0);
}

/// Hidden size of the synthetic layer the production-shape tests build.
///
/// Only the delta rule's dimensions are the model's; the projections are the
/// subject of other issues, so a 256-wide hidden keeps the oracle cheap without
/// changing a single dimension the four kernels see.
const production_hidden: u32 = 256;

/// Cursor over a synthetic weight buffer.
const Filler = struct {
    storage: []f32,
    cursor: usize,
    seed: u32,

    /// Takes `count` values with magnitude `scale` and advances the cursor.
    fn take(filler: *Filler, count: usize, scale: f32) []f32 {
        assert(count > 0);
        assert(filler.cursor + count <= filler.storage.len);

        const slice = filler.storage[filler.cursor..][0..count];
        filler.cursor += count;
        for (slice) |*slot| {
            filler.seed = filler.seed *% 1_103_515_245 +% 12_345;
            slot.* = (@as(f32, @floatFromInt(filler.seed % 2000)) / 1000.0 - 1.0) * scale;
        }
        assert(slice.len == count);
        return slice;
    }
};

/// A synthetic linear-attention layer at the model's delta-rule dimensions.
const ProductionLayer = struct {
    storage: []f32,
    weights: ref_gdn.Weights,
    config: fixtures.RefConfig,

    /// Builds the config and the weights of one layer.
    fn init(allocator: std.mem.Allocator, tokens_max: u32) !ProductionLayer {
        assert(tokens_max > 0);
        assert(production_hidden > 0);

        const config = productionConfig(tokens_max);
        const conv_dim: usize = config.conv_dim();
        const value_dim: usize = config.value_dim();
        const heads: usize = config.linear_num_value_heads;
        const hidden: usize = config.hidden_size;
        const total = conv_dim * hidden +
            value_dim * hidden +
            2 * heads * hidden +
            conv_dim * config.linear_conv_kernel_dim +
            config.linear_value_head_dim +
            hidden * value_dim +
            2 * heads;
        const storage = try allocator.alloc(f32, total);
        errdefer allocator.free(storage);

        var filler = Filler{ .storage = storage, .cursor = 0, .seed = 20_260_124 };
        const qkv_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hidden)));
        const weights = ref_gdn.Weights{
            .in_proj_qkv = filler.take(conv_dim * hidden, qkv_scale),
            .in_proj_z = filler.take(value_dim * hidden, qkv_scale),
            .in_proj_b = filler.take(heads * hidden, qkv_scale),
            .in_proj_a = filler.take(heads * hidden, qkv_scale),
            .conv = filler.take(conv_dim * config.linear_conv_kernel_dim, 0.5),
            .norm = filler.take(config.linear_value_head_dim, 1.0),
            .out_proj = filler.take(hidden * value_dim, qkv_scale),
            .a_log = filler.take(heads, 1.0),
            .dt_bias = filler.take(heads, 1.0),
        };
        assert(filler.cursor == total);
        assert(weights.in_proj_qkv.len == conv_dim * hidden);
        return .{ .storage = storage, .weights = weights, .config = config };
    }

    fn deinit(layer: *const ProductionLayer, allocator: std.mem.Allocator) void {
        assert(layer.storage.len > 0);
        assert(layer.weights.norm.len == 128);

        allocator.free(layer.storage);
    }
};

/// The model's delta-rule geometry with a small hidden size.
fn productionConfig(tokens_max: u32) fixtures.RefConfig {
    assert(tokens_max > 0);
    assert(production_hidden > 0);

    var config = fixtures.RefConfig{};
    config.hidden_size = production_hidden;
    config.num_hidden_layers = 1;
    config.linear_num_key_heads = 16;
    config.linear_num_value_heads = 48;
    config.linear_key_head_dim = 128;
    config.linear_value_head_dim = 128;
    config.linear_conv_kernel_dim = 4;
    config.rms_norm_eps = 1.0e-6;
    config.output_gate_type = .sigmoid;
    config.max_position_embeddings = tokens_max;
    assert(config.conv_dim() == 10240);
    return config;
}

test "gdn matches the oracle at the production head dimensions" {
    const allocator = std.testing.allocator;
    var harness = try Harness.init();
    defer harness.deinit();

    // Three real rows in a 64-row chunk: the padding path at the real head
    // size, where an indexing or decay bug actually shows.
    const tokens: u32 = 3;
    var layer = try ProductionLayer.init(allocator, 8);
    defer layer.deinit(allocator);
    const config = layer.config;
    var state = try ref_gdn.State.init(allocator, &config);
    defer state.deinit(allocator);
    var scratch = try ref_gdn.Scratch.init(allocator, &config);
    defer scratch.deinit(allocator);
    const input = try allocator.alloc(f32, @as(usize, tokens) * config.hidden_size);
    defer allocator.free(input);
    const output = try allocator.alloc(f32, @as(usize, tokens) * config.hidden_size);
    defer allocator.free(output);

    fillInput(input, 991);
    state.reset();
    ref_gdn.forward(input, tokens, output, &layer.weights, &state, &scratch, &config, false);

    std.debug.print(
        "gdn at the model's head dimensions (16x128 key, 48x128 value)\n",
        .{},
    );
    try reportGates(&config, &scratch, tokens);
    try checkConv(&harness, allocator, &config, &layer.weights, &scratch, tokens);
    try harness.reset();
    const conv_elements: usize = @as(usize, tokens) * config.conv_dim();
    const conv_out = try tokenMajorConvOutput(
        allocator,
        &config,
        scratch.conv_out[0..conv_elements],
        tokens,
    );
    defer allocator.free(conv_out);
    const inputs = try prepareDeltaInputs(
        allocator,
        &config,
        conv_out,
        scratch.beta,
        scratch.decay,
        tokens,
    );
    defer inputs.deinit(allocator);
    oracleDeltaRule(&scratch, &config, state.recurrent, conv_out, tokens, false);
    try checkPrefill(&harness, allocator, &config, &state, &scratch, &inputs, tokens);
    try checkGateNorm(&harness, allocator, &config, &layer.weights, &scratch, tokens);
    try checkLayer(&harness, allocator, &config, &layer.weights, &scratch, &inputs, tokens);
    try harness.reset();
    try checkDeltaInvariant(
        &harness,
        allocator,
        &config,
        &layer.weights,
        &scratch,
        conv_out,
        tokens,
    );
    try harness.reset();
}

test "gdn matches the HF golden trace at twelve tokens" {
    const allocator = std.testing.allocator;
    var harness = try Harness.init();
    defer harness.deinit();

    // Twelve tokens is one chunk: this ties the kernels to the trace the model
    // was exported with, independently of the fp32 oracle.
    const tokens: u32 = 12;
    const config = try loadConfig(allocator, tokens);
    var checkpoint = try fixtures.open_checkpoint(allocator);
    defer checkpoint.close(allocator);
    var trace = try fixtures.open_trace(allocator);
    defer trace.close(allocator);
    const weights = try loadGdnWeights(&checkpoint, 0);

    const raw = RawDelta{
        .query = (try trace.tensor("layer0/gdn/q")).values,
        .key = (try trace.tensor("layer0/gdn/k")).values,
        .value = (try trace.tensor("layer0/gdn/v")).values,
    };
    const beta = (try trace.tensor("layer0/gdn/beta")).values;
    const decay = (try trace.tensor("layer0/gdn/g")).values;
    const gate = try bf16GateRows(allocator, &config, (try trace.tensor("layer0/gdn/z")).values, tokens);
    defer allocator.free(gate);
    const expected = (try trace.tensor("layer0/gdn/normed")).values;
    const inputs = try normaliseDelta(allocator, &config, raw, beta, decay, tokens);
    defer inputs.deinit(allocator);

    const chain = try prefillChain(
        &harness,
        allocator,
        .{
            .delta = &inputs,
            .gate = gate,
            .norm_weight = weights.norm,
            .shape = deltaShape(&config, tokens),
            .epsilon = config.rms_norm_eps,
            .activation = @intFromEnum(config.output_gate_type),
        },
    );
    defer chain.deinit(allocator);

    // The golden is f32 end to end: every float tensor in
    // `tests/golden/tiny/trace.safetensors` is F32 (`layer0/gdn/normed`
    // included), so HF's `hidden_states.to(input_dtype)` inside
    // `RMSNormGated.forward` is a no-op, and `zig build refcheck` pins the fp32
    // oracle to this trace at 4.2e-7 scaled. The kernel, however, reads a bf16
    // gate `z` and stores its output in bf16, so comparing `normed` with the
    // kernel output directly would charge the engine's dtype policy to the
    // kernel: that is the 3.95e-3 to 5.35e-3 the `chain-f32` rows report.
    //
    // The gate below applies that policy to the expectation instead: it runs the
    // reference's own `RMSNormGated` over the golden's `core_out` and `z`
    // rounded to bf16 (the dtype the kernel reads) and puts the result through
    // the same bf16 store, so the only thing left to disagree is the f32
    // reduction order inside the two norms. `value_tolerance` is the contract
    // row's bound; the raw golden is reported underneath, never gated.
    std.debug.print("gdn vs the HF golden trace (layer 0, 12 tokens)\n", .{});
    const policy = try normedExpectation(
        allocator,
        &config,
        &weights,
        (try trace.tensor("layer0/gdn/core_out")).values,
        (try trace.tensor("layer0/gdn/z")).values,
        tokens,
    );
    defer allocator.free(policy);
    const stored = try allocator.alloc(f32, policy.len);
    defer allocator.free(stored);
    for (policy, stored) |value, *slot| {
        slot.* = bf16Value(bf16Bits(value));
    }
    try expectWithin(
        "hf-golden",
        tokens,
        compare(stored, chain.normed),
        value_tolerance,
    );
    report("hf-f32", tokens, compare(expected, chain.normed));
}

/// The delta-rule inputs and gate rows the oracle's `forward` implies for one
/// input sequence.
const PreparedCase = struct {
    delta: DeltaInputs,
    gate: []u16,

    fn deinit(prepared: *const PreparedCase, allocator: std.mem.Allocator) void {
        assert(prepared.gate.len > 0);
        assert(prepared.delta.query.len > 0);

        allocator.free(prepared.gate);
        prepared.delta.deinit(allocator);
    }
};

/// Runs the oracle's `forward` over `input` and derives the kernel's inputs from
// the conv output it produced.
fn prepareCase(
    allocator: std.mem.Allocator,
    config: *const fixtures.RefConfig,
    weights: *const ref_gdn.Weights,
    state: *ref_gdn.State,
    scratch: *ref_gdn.Scratch,
    input: []const f32,
    output: []f32,
    tokens: u32,
    seed: u32,
) !PreparedCase {
    assert(tokens > 0);
    assert(input.len == @as(usize, tokens) * config.hidden_size);

    fillInput(@constCast(input), seed);
    state.reset();
    ref_gdn.forward(input, tokens, output, weights, state, scratch, config, false);

    const conv_elements: usize = @as(usize, tokens) * config.conv_dim();
    const conv_out = try tokenMajorConvOutput(
        allocator,
        config,
        scratch.conv_out[0..conv_elements],
        tokens,
    );
    defer allocator.free(conv_out);
    const delta = try prepareDeltaInputs(
        allocator,
        config,
        conv_out,
        scratch.beta,
        scratch.decay,
        tokens,
    );
    errdefer delta.deinit(allocator);
    const gate = try bf16GateRows(allocator, config, scratch.z, tokens);
    return .{ .delta = delta, .gate = gate };
}

test "gdn_prefill output depends on the sequence it is given" {
    const allocator = std.testing.allocator;
    var harness = try Harness.init();
    defer harness.deinit();

    // Non-vacuity: two different sequences through the same weights must give
    // clearly different outputs, or the suite is comparing constants.
    const tokens: u32 = 64;
    const config = try loadConfig(allocator, tokens);
    var tensors = try fixtures.open_checkpoint(allocator);
    defer tensors.close(allocator);
    const weights = try loadGdnWeights(&tensors, 0);
    var state = try ref_gdn.State.init(allocator, &config);
    defer state.deinit(allocator);
    var scratch = try ref_gdn.Scratch.init(allocator, &config);
    defer scratch.deinit(allocator);
    const rows: usize = @as(usize, tokens) * config.hidden_size;
    const input = try allocator.alloc(f32, rows);
    defer allocator.free(input);
    const output = try allocator.alloc(f32, rows);
    defer allocator.free(output);
    const shape = deltaShape(&config, tokens);

    var difference: f64 = 0.0;
    var previous: ?ChainResult = null;
    defer if (previous) |chain| chain.deinit(allocator);
    for (0..2) |step| {
        const prepared = try prepareCase(
            allocator,
            &config,
            &weights,
            &state,
            &scratch,
            input,
            output,
            tokens,
            31 + @as(u32, @intCast(step)),
        );
        defer prepared.deinit(allocator);
        const chain = try prefillChain(
            &harness,
            allocator,
            .{
                .delta = &prepared.delta,
                .gate = prepared.gate,
                .norm_weight = weights.norm,
                .shape = shape,
                .epsilon = config.rms_norm_eps,
                .activation = @intFromEnum(config.output_gate_type),
            },
        );
        if (previous) |earlier| {
            const comparison = compare(earlier.normed, chain.normed);
            difference = comparison.scaled;
            std.debug.print(
                "  two inputs  S={d:<5} differ by scaled {e:.3}  abs {e:.3}\n",
                .{ tokens, comparison.scaled, comparison.absolute },
            );
            chain.deinit(allocator);
        } else {
            previous = chain;
        }
    }
    // Far above any rounding: the outputs are genuinely input dependent.
    try std.testing.expect(difference > 0.1);
}

// Bounds check of the padded chunk.
//
// A sequence that is not a multiple of the chunk leaves the tail rows of the
// last chunk as padding, and `gdn_prefill`'s UT-transform dot-product loop
// walks all 64 rows of a chunk whether they hold tokens or not. Every load of
// `query`, `key` and `value` there is behind a `row_valid` / `other_valid`
// test, so the kernel must never address element `tokens` of a sequence
// tensor. This is the only test that can see a regression of that guard:
// padding rows are discarded from the output and skipped by the state update,
// so an unguarded load changes no number the oracle can compare.
//
// `key` is therefore given a device allocation of its own whose last byte is
// the tensor's last byte, so a load past the tensor is a load past the
// allocation, which `compute-sanitizer --tool memcheck` reports as an
// out-of-bounds read. There is no per-kernel build step, so the tool is pointed
// at the unit-test binary the `test` step runs (`zig build test --verbose`
// prints its path). Without the `row_valid` guard that run reports
// `Invalid __global__ read of size 4` at the unguarded load; with it, the whole
// suite reports `ERROR SUMMARY: 0 errors`.
//
// The assertions below are what a plain `zig build test` sees on its own: the
// launch must not raise an illegal-address error, and the 56 real rows must
// come back finite and non-zero. A driver that maps the page after the
// allocation swallows the over-read, which is why the tool is the proof.
test "gdn_prefill over a padded chunk reads nothing past the key tensor" {
    const allocator = std.testing.allocator;
    var harness = try Harness.init();
    defer harness.deinit();

    // 56 tokens fill 56 rows of the single chunk; rows 56..63 are padding.
    const tokens: u32 = 56;
    const config = try loadConfig(allocator, tokens);
    const shape = deltaShape(&config, tokens);
    const key_elements: usize = @as(usize, tokens) * shape.num_k_heads * shape.k_head;
    const value_elements: usize = @as(usize, tokens) * shape.num_v_heads * shape.v_head;
    const state_elements: usize =
        @as(usize, shape.num_v_heads) * shape.k_head * shape.v_head;
    assert(key_elements > 0);
    assert(shape.tokens % chunk_size != 0);

    const query = try allocator.alloc(f32, key_elements);
    defer allocator.free(query);
    const key = try allocator.alloc(f32, key_elements);
    defer allocator.free(key);
    const value = try allocator.alloc(f32, value_elements);
    defer allocator.free(value);
    const beta = try allocator.alloc(f32, @as(usize, tokens) * shape.num_v_heads);
    defer allocator.free(beta);
    const decay = try allocator.alloc(f32, @as(usize, tokens) * shape.num_v_heads);
    defer allocator.free(decay);
    fillInput(query, 101);
    fillInput(key, 211);
    fillInput(value, 307);
    // `beta` in (0, 1) and a decay well away from zero: the substitution and the
    // chunk decay both do work, so the padding rows reach the guarded loads with
    // live numbers rather than with zeros that would hide an over-read.
    for (beta) |*slot| slot.* = 0.5;
    for (decay) |*slot| slot.* = -0.05;

    const device_query = try harness.upload(f32, query);
    const device_value = try harness.upload(f32, value);
    const device_beta = try harness.upload(f32, beta);
    const device_decay = try harness.upload(f32, decay);
    const device_state = try harness.zeros(f32, @intCast(state_elements));
    const device_out = try harness.zeros(u16, @intCast(value_elements));

    // The one allocation whose end is a tensor's end: `key` sits in the last
    // `key_bytes` of a page-aligned buffer, so element `tokens` of the tensor is
    // the first byte past the allocation.
    const key_bytes: u64 = @as(u64, key_elements) * @sizeOf(f32);
    const key_buffer = try cuda_context.DeviceBuffer.allocate(
        std.mem.alignForward(u64, key_bytes, 4096),
    );
    defer key_buffer.free();
    assert(key_buffer.bytes >= key_bytes);
    const device_key = key_buffer.pointer + (key_buffer.bytes - key_bytes);
    assert(device_key % @sizeOf(f32) == 0);
    try harness.write(device_key, f32, key);

    try launchPrefill(
        &harness.kernels,
        harness.stream.handle,
        .{
            .query = device_query,
            .key = device_key,
            .value = device_value,
            .beta = device_beta,
            .decay = device_decay,
            .state = device_state,
            .out = device_out,
        },
        shape,
    );
    // A load past the `key` allocation that the driver faults on fails here,
    // as an illegal-address error, instead of being absorbed by the slack of an
    // arena the way an in-arena over-read would be.
    try harness.stream.synchronize();

    const bits = try allocator.alloc(u16, value_elements);
    defer allocator.free(bits);
    try harness.download(u16, device_out, bits);
    var live: u32 = 0;
    for (bits) |element| {
        try std.testing.expect(std.math.isFinite(bf16Value(element)));
        if (element != 0) {
            live += 1;
        }
    }
    // The 56 real rows were written by the kernel, so the launch did the work
    // the bound above is meant to cover.
    try std.testing.expect(live > 0);

    const actual_state = try allocator.alloc(f32, state_elements);
    defer allocator.free(actual_state);
    try harness.download(f32, device_state, actual_state);
    for (actual_state) |element| {
        try std.testing.expect(std.math.isFinite(element));
    }
    std.debug.print(
        "  padded key  S={d:<5} {d} padding rows, {d} live outputs, no over-read\n",
        .{ tokens, chunk_size - (shape.tokens % chunk_size), live },
    );
    try harness.reset();
}

// --- the register-state decode against the shared-state one -----------------

/// Host inputs of one production-shape decode token, held as the kernel reads
/// them: `gdn.zig`'s header table's dtypes, not the reference's.
const DecodeTestInputs = struct {
    query: []const f32,
    key: []const f32,
    value: []const f32,
    beta: []const f32,
    decay: []const f32,
    state: []const f32,
    gate: []const u16,
    norm_weight: []const f32,
};

/// What one `gdn_decode` entry leaves behind: the output row and the state the
/// step wrote.
const DecodeTestResult = struct {
    out: []u16,
    state: []f32,

    fn deinit(self: *DecodeTestResult, allocator: std.mem.Allocator) void {
        assert(self.out.len > 0);
        allocator.free(self.out);
        allocator.free(self.state);
    }
};

/// Runs one `gdn_decode` entry over `shape` on `inputs` and reads its output and
/// final state back. The harness arenas are rewound, so two entries never share
/// a device buffer and one result cannot be the other's.
fn decodeTestRun(
    harness: *Harness,
    allocator: std.mem.Allocator,
    shape: DeltaShape,
    inputs: DecodeTestInputs,
    entry: kernel.Function,
    threads: u32,
    shared_bytes: u32,
) !DecodeTestResult {
    shape.check();
    assert(shape.tokens == 1);
    assert(inputs.state.len == @as(usize, shape.num_v_heads) * shape.k_head * shape.v_head);
    assert(inputs.norm_weight.len == shape.v_head);

    const value_elements: usize = @as(usize, shape.num_v_heads) * shape.v_head;
    var query = try harness.upload(f32, inputs.query);
    var key = try harness.upload(f32, inputs.key);
    var value = try harness.upload(f32, inputs.value);
    var beta = try harness.upload(f32, inputs.beta);
    var decay = try harness.upload(f32, inputs.decay);
    var state = try harness.upload(f32, inputs.state);
    var gate = try harness.upload(u16, inputs.gate);
    var norm_weight = try harness.upload(f32, inputs.norm_weight);
    const device_out = try harness.zeros(u16, @intCast(value_elements));

    var out = device_out;
    var k_heads: i32 = @intCast(shape.num_k_heads);
    var k_head: i32 = @intCast(shape.k_head);
    var v_head: i32 = @intCast(shape.v_head);
    var variance_epsilon: f32 = 1e-6;
    var gate_activation: i32 = @intFromEnum(ref_ops.Activation.sigmoid);
    var parameters = [_]?*anyopaque{
        @ptrCast(&query),
        @ptrCast(&key),
        @ptrCast(&value),
        @ptrCast(&beta),
        @ptrCast(&decay),
        @ptrCast(&state),
        @ptrCast(&gate),
        @ptrCast(&norm_weight),
        @ptrCast(&out),
        @ptrCast(&k_heads),
        @ptrCast(&k_head),
        @ptrCast(&v_head),
        @ptrCast(&variance_epsilon),
        @ptrCast(&gate_activation),
    };
    assert(parameters.len == 14);
    try launchDecodeEntry(entry, threads, shared_bytes, harness.stream.handle, parameters[0..], shape);

    const out_bits = try allocator.alloc(u16, value_elements);
    errdefer allocator.free(out_bits);
    const state_out = try allocator.alloc(f32, inputs.state.len);
    errdefer allocator.free(state_out);
    try harness.download(u16, device_out, out_bits);
    try harness.download(f32, state, state_out);
    try harness.reset();
    return .{ .out = out_bits, .state = state_out };
}

/// `A -> B` ramp over `len` elements, so two runs of this file build the same
/// bytes and no row is degenerate.
fn decodeTestRamp(allocator: std.mem.Allocator, len: usize, seed: u32, scale: f32) ![]f32 {
    assert(len > 0);
    assert(scale > 0.0);

    const values = try allocator.alloc(f32, len);
    for (values, 0..) |*value, index| {
        const mixed = (index *% 37 +% seed) % 251;
        value.* = @as(f32, @floatFromInt(mixed)) * scale - 0.5;
    }
    return values;
}

test "gdn_decode and gdn_decode_reg_state agree byte for byte" {
    const allocator = std.testing.allocator;
    var harness = try Harness.init();
    defer harness.deinit();

    // The production geometry the engine launches the register form at: 16 key
    // heads of 128 and 48 value heads of 128, one block per value head.
    const shape = DeltaShape{
        .tokens = 1,
        .num_k_heads = 16,
        .num_v_heads = 48,
        .k_head = head_dim_max,
        .v_head = head_dim_max,
    };
    shape.check();
    try std.testing.expect(decodeRegServes(shape));
    try std.testing.expectEqual(decode_reg_threads, decodeEntryThreads(shape));
    try std.testing.expectEqual(
        decodeRegSharedBytes(shape),
        decodeEntrySharedBytes(shape),
    );
    // The engine launches the register form at this shape, not the shipped one.
    const entry = decodeEntry(&harness.kernels, shape);
    try std.testing.expectEqual(harness.kernels.decode_reg_state.handle, entry.handle);
    try std.testing.expect(entry.handle != harness.kernels.decode.handle);

    const state_elements: usize = @as(usize, shape.num_v_heads) * shape.k_head * shape.v_head;
    const query_elements: usize = @as(usize, shape.num_k_heads) * shape.k_head;
    const value_elements: usize = @as(usize, shape.num_v_heads) * shape.v_head;

    const query = try decodeTestRamp(allocator, query_elements, 11, 0.0078125);
    defer allocator.free(query);
    const key = try decodeTestRamp(allocator, query_elements, 23, 0.0078125);
    defer allocator.free(key);
    const value = try decodeTestRamp(allocator, value_elements, 31, 0.0078125);
    defer allocator.free(value);
    const beta = try decodeTestRamp(allocator, shape.num_v_heads, 7, 0.02);
    defer allocator.free(beta);
    const decay = try decodeTestRamp(allocator, shape.num_v_heads, 41, 0.02);
    defer allocator.free(decay);
    const state = try decodeTestRamp(allocator, state_elements, 53, 0.00390625);
    defer allocator.free(state);
    const weight = try decodeTestRamp(allocator, shape.v_head, 61, 0.004);
    defer allocator.free(weight);
    const gate_values = try decodeTestRamp(allocator, value_elements, 67, 0.03125);
    defer allocator.free(gate_values);
    const gate = try allocator.alloc(u16, value_elements);
    defer allocator.free(gate);
    for (gate, gate_values) |*element, item| {
        element.* = bf16Bits(item);
    }

    const inputs = DecodeTestInputs{
        .query = query,
        .key = key,
        .value = value,
        .beta = beta,
        .decay = decay,
        .state = state,
        .gate = gate,
        .norm_weight = weight,
    };

    var shared = try decodeTestRun(
        &harness,
        allocator,
        shape,
        inputs,
        harness.kernels.decode,
        decode_threads,
        decodeSharedBytes(shape),
    );
    defer shared.deinit(allocator);
    var registers = try decodeTestRun(
        &harness,
        allocator,
        shape,
        inputs,
        harness.kernels.decode_reg_state,
        decode_reg_threads,
        decodeRegSharedBytes(shape),
    );
    defer registers.deinit(allocator);

    var differing: usize = 0;
    for (shared.out, registers.out) |left, right| {
        if (left != right) {
            differing += 1;
        }
    }
    var differing_state: usize = 0;
    for (shared.state, registers.state) |left, right| {
        if (@as(u32, @bitCast(left)) != @as(u32, @bitCast(right))) {
            differing_state += 1;
        }
    }
    std.debug.print(
        "  gdn_decode_reg_state  {d} blocks x {d} threads, {d} B shared  " ++
            "{d} of {d} output bits and {d} of {d} state bits differ\n",
        .{
            shape.num_v_heads,
            decode_reg_threads,
            decodeRegSharedBytes(shape),
            differing,
            value_elements,
            differing_state,
            state_elements,
        },
    );
    try std.testing.expectEqual(@as(usize, 0), differing);
    try std.testing.expectEqual(@as(usize, 0), differing_state);
}

/// Runs `shape.tokens` token rows of the recurrent decode rule, either as one
/// `gdn_decode_reg_state_rows` launch (`rows_launch`) or as one
/// `gdn_decode_reg_state` launch a row at the row views a single-token step
/// passes. Returns the output rows and the final state.
fn decodeRowsTestRun(
    harness: *Harness,
    allocator: std.mem.Allocator,
    shape: DeltaShape,
    inputs: DecodeTestInputs,
    rows_launch: bool,
) !DecodeTestResult {
    shape.check();
    assert(decodeRegServes(shape));
    assert(shape.tokens > 1);
    assert(inputs.state.len == @as(usize, shape.num_v_heads) * shape.k_head * shape.v_head);
    assert(inputs.norm_weight.len == shape.v_head);

    const value_elements: usize = @as(usize, shape.tokens) * shape.num_v_heads * shape.v_head;
    assert(inputs.value.len == value_elements);
    assert(inputs.gate.len == value_elements);
    const key_elements: usize = @as(usize, shape.tokens) * shape.num_k_heads * shape.k_head;
    assert(inputs.query.len == key_elements and inputs.key.len == key_elements);
    const gate_elements: usize = @as(usize, shape.tokens) * shape.num_v_heads;
    assert(inputs.beta.len == gate_elements and inputs.decay.len == gate_elements);

    const query = try harness.upload(f32, inputs.query);
    const key = try harness.upload(f32, inputs.key);
    const value = try harness.upload(f32, inputs.value);
    const beta = try harness.upload(f32, inputs.beta);
    const decay = try harness.upload(f32, inputs.decay);
    const state = try harness.upload(f32, inputs.state);
    const gate = try harness.upload(u16, inputs.gate);
    const norm_weight = try harness.upload(f32, inputs.norm_weight);
    const device_out = try harness.zeros(u16, @intCast(value_elements));

    const out = device_out;
    const epsilon: f32 = 1e-6;
    const activation: i32 = @intFromEnum(ref_ops.Activation.sigmoid);
    if (rows_launch) {
        try launchDecodeRows(
            &harness.kernels,
            harness.stream.handle,
            .{
                .query = query,
                .key = key,
                .value = value,
                .beta = beta,
                .decay = decay,
                .state = state,
                .gate = gate,
                .norm_weight = norm_weight,
                .out = out,
            },
            shape,
            epsilon,
            activation,
            // No per-row state shadow in this test: an inactive one is the
            // shipped path.
            .{},
        );
    } else {
        // The per-row form: the row views a `k + 1`-row verify issued before
        // the rows kernel existed, one `gdn_decode_reg_state` launch a row.
        const key_row: u64 = @as(u64, shape.num_k_heads) * shape.k_head * @sizeOf(f32);
        const value_row: u64 = @as(u64, shape.num_v_heads) * shape.v_head * @sizeOf(f32);
        const bf16_row: u64 = @as(u64, shape.num_v_heads) * shape.v_head * @sizeOf(u16);
        const gate_row: u64 = @as(u64, shape.num_v_heads) * @sizeOf(f32);
        var row: u32 = 0;
        while (row < shape.tokens) : (row += 1) {
            const at = @as(u64, row);
            var single = shape;
            single.tokens = 1;
            try launchDecode(
                &harness.kernels,
                harness.stream.handle,
                .{
                    .query = query + at * key_row,
                    .key = key + at * key_row,
                    .value = value + at * value_row,
                    .beta = beta + at * gate_row,
                    .decay = decay + at * gate_row,
                    .state = state,
                    .gate = gate + at * bf16_row,
                    .norm_weight = norm_weight,
                    .out = out + at * bf16_row,
                },
                single,
                epsilon,
                activation,
            );
        }
        assert(row == shape.tokens);
    }

    const out_bits = try allocator.alloc(u16, value_elements);
    errdefer allocator.free(out_bits);
    const state_out = try allocator.alloc(f32, inputs.state.len);
    errdefer allocator.free(state_out);
    try harness.download(u16, device_out, out_bits);
    try harness.download(f32, state, state_out);
    try harness.reset();
    return .{ .out = out_bits, .state = state_out };
}

test "the row-batched decode is bit-identical to one launch a row" {
    const allocator = std.testing.allocator;
    var harness = try Harness.init();
    defer harness.deinit();

    // The production geometry the engine launches both forms at, at the row
    // counts a `k + 1`-row verify runs (k = 1..8; the rows kernel's bound).
    const base = DeltaShape{
        .tokens = 2,
        .num_k_heads = 16,
        .num_v_heads = 48,
        .k_head = head_dim_max,
        .v_head = head_dim_max,
    };
    base.check();
    try std.testing.expect(decodeRegServes(base));

    const state_elements: usize = @as(usize, base.num_v_heads) * base.k_head * base.v_head;
    const state = try decodeTestRamp(allocator, state_elements, 53, 0.00390625);
    defer allocator.free(state);
    const weight = try decodeTestRamp(allocator, base.v_head, 61, 0.004);
    defer allocator.free(weight);
    const key_per_token: usize = @as(usize, base.num_k_heads) * base.k_head;
    const value_per_token: usize = @as(usize, base.num_v_heads) * base.v_head;

    for ([_]u32{ 2, 3, 5, 9 }) |tokens| {
        var shape = base;
        shape.tokens = tokens;
        const query = try decodeTestRamp(allocator, key_per_token * tokens, 11, 0.0078125);
        defer allocator.free(query);
        const key = try decodeTestRamp(allocator, key_per_token * tokens, 23, 0.0078125);
        defer allocator.free(key);
        const value = try decodeTestRamp(allocator, value_per_token * tokens, 31, 0.0078125);
        defer allocator.free(value);
        const beta = try decodeTestRamp(allocator, base.num_v_heads * tokens, 7, 0.02);
        defer allocator.free(beta);
        const decay = try decodeTestRamp(allocator, base.num_v_heads * tokens, 41, 0.02);
        defer allocator.free(decay);
        const gate_values = try decodeTestRamp(allocator, value_per_token * tokens, 67, 0.03125);
        defer allocator.free(gate_values);
        const gate = try allocator.alloc(u16, value_per_token * tokens);
        defer allocator.free(gate);
        for (gate, gate_values) |*element, item| {
            element.* = bf16Bits(item);
        }

        const inputs = DecodeTestInputs{
            .query = query,
            .key = key,
            .value = value,
            .beta = beta,
            .decay = decay,
            .state = state,
            .gate = gate,
            .norm_weight = weight,
        };
        var per_row = try decodeRowsTestRun(&harness, allocator, shape, inputs, false);
        defer per_row.deinit(allocator);
        var rows = try decodeRowsTestRun(&harness, allocator, shape, inputs, true);
        defer rows.deinit(allocator);

        var differing: usize = 0;
        for (per_row.out, rows.out) |left, right| {
            if (left != right) {
                differing += 1;
            }
        }
        var differing_state: usize = 0;
        for (per_row.state, rows.state) |left, right| {
            if (@as(u32, @bitCast(left)) != @as(u32, @bitCast(right))) {
                differing_state += 1;
            }
        }
        std.debug.print(
            "  gdn_decode_reg_state_rows  tokens={d}  {d} of {d} output bits and " ++
                "{d} of {d} state bits differ\n",
            .{ tokens, differing, rows.out.len, differing_state, rows.state.len },
        );
        try std.testing.expectEqual(@as(usize, 0), differing);
        try std.testing.expectEqual(@as(usize, 0), differing_state);
    }
}

/// What one row-batched decode with an active restore-point shadow leaves
/// behind: the live final state and the whole shadow region.
const DecodeShadowResult = struct {
    state: []f32,
    shadow: []f32,

    fn deinit(self: *DecodeShadowResult, allocator: std.mem.Allocator) void {
        assert(self.state.len > 0);
        assert(self.shadow.len >= self.state.len);
        allocator.free(self.state);
        allocator.free(self.shadow);
    }
};

/// Runs `gdn_decode_reg_state_rows` over `shape.tokens` rows with the verify's
/// per-row shadow active (`RowStateShadow`), and reads the live state and the
/// shadow back. The last slot starts at `canary`, so it is the canary on return
/// exactly when the kernel did not write it.
fn decodeRowsShadowRun(
    harness: *Harness,
    allocator: std.mem.Allocator,
    shape: DeltaShape,
    inputs: DecodeTestInputs,
    canary: f32,
) !DecodeShadowResult {
    shape.check();
    assert(decodeRegServes(shape));
    assert(shape.tokens > 1);
    assert(inputs.state.len == @as(usize, shape.num_v_heads) * shape.k_head * shape.v_head);
    assert(inputs.norm_weight.len == shape.v_head);

    const state_elements: usize = @as(usize, shape.num_v_heads) * shape.k_head * shape.v_head;
    const value_elements: usize = @as(usize, shape.tokens) * shape.num_v_heads * shape.v_head;
    const key_elements: usize = @as(usize, shape.tokens) * shape.num_k_heads * shape.k_head;
    const gate_elements: usize = @as(usize, shape.tokens) * shape.num_v_heads;
    assert(inputs.value.len == value_elements);
    assert(inputs.gate.len == value_elements);
    assert(inputs.query.len == key_elements and inputs.key.len == key_elements);
    assert(inputs.beta.len == gate_elements and inputs.decay.len == gate_elements);

    const query = try harness.upload(f32, inputs.query);
    const key = try harness.upload(f32, inputs.key);
    const value = try harness.upload(f32, inputs.value);
    const beta = try harness.upload(f32, inputs.beta);
    const decay = try harness.upload(f32, inputs.decay);
    const state = try harness.upload(f32, inputs.state);
    const gate = try harness.upload(u16, inputs.gate);
    const norm_weight = try harness.upload(f32, inputs.norm_weight);
    const shadow_values = @as(u64, shape.tokens) * state_elements * @sizeOf(f32);
    const shadow = try harness.allocate(shadow_values);
    // Only the last slot is prefilled: the slots below it are the kernel's to
    // write, and the canary is what tells a slot it left alone from one it
    // wrote.
    const canary_row = try allocator.alloc(f32, state_elements);
    defer allocator.free(canary_row);
    @memset(canary_row, canary);
    try harness.write(
        shadow + @as(u64, shape.tokens - 1) * state_elements * @sizeOf(f32),
        f32,
        canary_row,
    );
    const device_out = try harness.zeros(u16, @intCast(value_elements));

    try launchDecodeRows(
        &harness.kernels,
        harness.stream.handle,
        .{
            .query = query,
            .key = key,
            .value = value,
            .beta = beta,
            .decay = decay,
            .state = state,
            .gate = gate,
            .norm_weight = norm_weight,
            .out = device_out,
        },
        shape,
        1e-6,
        @intFromEnum(ref_ops.Activation.sigmoid),
        .{
            .base = shadow,
            .stride_bytes = @as(u64, state_elements) * @sizeOf(f32),
        },
    );

    const state_out = try allocator.alloc(f32, state_elements);
    errdefer allocator.free(state_out);
    const shadow_out = try allocator.alloc(f32, @as(usize, shape.tokens) * state_elements);
    errdefer allocator.free(shadow_out);
    try harness.download(f32, state, state_out);
    // The whole shadow is one read this case's uploads have already used the
    // staging arena for.
    try harness.resetStaging();
    try harness.download(f32, shadow, shadow_out);
    try harness.reset();
    return .{ .state = state_out, .shadow = shadow_out };
}

/// The state the one-launch-a-row form holds after `count` rows: `decodeTestRun`
/// for one row, the per-row form of `decodeRowsTestRun` for more.
fn decodePrefixStateRun(
    harness: *Harness,
    allocator: std.mem.Allocator,
    shape: DeltaShape,
    inputs: DecodeTestInputs,
    count: u32,
) !DecodeTestResult {
    assert(count >= 1 and count <= shape.tokens);
    var prefix_shape = shape;
    prefix_shape.tokens = count;
    const key_per_token: usize = @as(usize, shape.num_k_heads) * shape.k_head;
    const value_per_token: usize = @as(usize, shape.num_v_heads) * shape.v_head;
    const prefix = DecodeTestInputs{
        .query = inputs.query[0 .. key_per_token * count],
        .key = inputs.key[0 .. key_per_token * count],
        .value = inputs.value[0 .. value_per_token * count],
        .beta = inputs.beta[0 .. @as(usize, shape.num_v_heads) * count],
        .decay = inputs.decay[0 .. @as(usize, shape.num_v_heads) * count],
        .state = inputs.state,
        .gate = inputs.gate[0 .. value_per_token * count],
        .norm_weight = inputs.norm_weight,
    };
    if (count == 1) {
        return decodeTestRun(
            harness,
            allocator,
            prefix_shape,
            prefix,
            harness.kernels.decode_reg_state,
            decode_reg_threads,
            decodeRegSharedBytes(prefix_shape),
        );
    }
    return decodeRowsTestRun(harness, allocator, prefix_shape, prefix, false);
}

test "the row-batched decode captures the restore points and not the last row" {
    const allocator = std.testing.allocator;
    var harness = try Harness.init();
    defer harness.deinit();

    const base = DeltaShape{
        .tokens = 2,
        .num_k_heads = 16,
        .num_v_heads = 48,
        .k_head = head_dim_max,
        .v_head = head_dim_max,
    };
    base.check();
    try std.testing.expect(decodeRegServes(base));

    const state_elements: usize = @as(usize, base.num_v_heads) * base.k_head * base.v_head;
    const state = try decodeTestRamp(allocator, state_elements, 53, 0.00390625);
    defer allocator.free(state);
    const weight = try decodeTestRamp(allocator, base.v_head, 61, 0.004);
    defer allocator.free(weight);
    const key_per_token: usize = @as(usize, base.num_k_heads) * base.k_head;
    const value_per_token: usize = @as(usize, base.num_v_heads) * base.v_head;
    // Nowhere near any value the rule's inputs and state can reach, so a slot
    // the kernel wrote and one it left alone are told apart by one comparison.
    const canary: f32 = -4096.0;

    for ([_]u32{ 2, 3, 5, 9 }) |tokens| {
        var shape = base;
        shape.tokens = tokens;
        const query = try decodeTestRamp(allocator, key_per_token * tokens, 11, 0.0078125);
        defer allocator.free(query);
        const key = try decodeTestRamp(allocator, key_per_token * tokens, 23, 0.0078125);
        defer allocator.free(key);
        const value = try decodeTestRamp(allocator, value_per_token * tokens, 31, 0.0078125);
        defer allocator.free(value);
        const beta = try decodeTestRamp(allocator, base.num_v_heads * tokens, 7, 0.02);
        defer allocator.free(beta);
        const decay = try decodeTestRamp(allocator, base.num_v_heads * tokens, 41, 0.02);
        defer allocator.free(decay);
        const gate_values = try decodeTestRamp(allocator, value_per_token * tokens, 67, 0.03125);
        defer allocator.free(gate_values);
        const gate = try allocator.alloc(u16, value_per_token * tokens);
        defer allocator.free(gate);
        for (gate, gate_values) |*element, item| {
            element.* = bf16Bits(item);
        }
        const inputs = DecodeTestInputs{
            .query = query,
            .key = key,
            .value = value,
            .beta = beta,
            .decay = decay,
            .state = state,
            .gate = gate,
            .norm_weight = weight,
        };

        var captured = try decodeRowsShadowRun(&harness, allocator, shape, inputs, canary);
        defer captured.deinit(allocator);

        // Slots 0 .. tokens-2 are the state the one-launch-a-row form holds
        // after 1 .. tokens-1 rows.
        var slot: u32 = 0;
        while (slot + 1 < tokens) : (slot += 1) {
            var prefix = try decodePrefixStateRun(
                &harness,
                allocator,
                shape,
                inputs,
                slot + 1,
            );
            defer prefix.deinit(allocator);
            const shadow_slot = captured.shadow[@as(usize, slot) * state_elements ..][0..state_elements];
            var differing: usize = 0;
            for (prefix.state, shadow_slot) |left, right| {
                if (@as(u32, @bitCast(left)) != @as(u32, @bitCast(right))) differing += 1;
            }
            try std.testing.expectEqual(@as(usize, 0), differing);
        }
        // The last slot is untouched: the state after the last row is the live
        // state, and no round rewinds to it.
        const last_slot = captured.shadow[@as(usize, tokens - 1) * state_elements ..][0..state_elements];
        var untouched: usize = 0;
        for (last_slot) |word| {
            if (@as(u32, @bitCast(word)) != @as(u32, @bitCast(canary))) untouched += 1;
        }
        try std.testing.expectEqual(@as(usize, 0), untouched);

        // The live state is the state after every row.
        var full = try decodePrefixStateRun(&harness, allocator, shape, inputs, tokens);
        defer full.deinit(allocator);
        var live_differing: usize = 0;
        for (full.state, captured.state) |left, right| {
            if (@as(u32, @bitCast(left)) != @as(u32, @bitCast(right))) live_differing += 1;
        }
        try std.testing.expectEqual(@as(usize, 0), live_differing);
        std.debug.print(
            "  gdn_decode_reg_state_rows  tokens={d}  {d} restore points captured, last slot untouched, live state equal\n",
            .{ tokens, tokens - 1 },
        );
    }
}
