//! Device-initiated expert streaming: the launch wrappers and the measurement
//! that decides whether the mechanism is worth building the engine on.
//!
//! `src/kernels/fetch.cu` holds the device code. This file owns the work-item
//! contract, the launch geometry, and the one number the rest of the design
//! depends on: **a kernel reading device-mapped pinned host memory into VRAM
//! against `cuMemcpyHtoDAsync` doing the same bytes.**
//!
//! Why the comparison is the point and not a formality: a copy kernel and the
//! copy engine use the same link, and the engine has a DMA path a kernel cannot
//! have while the kernel has a conditional path the engine cannot have. If the
//! kernel loses badly, device-initiated fetch has to be re-designed (a
//! `cuMemcpyAsync` recorded per possible move, or a persistent engine) before a
//! single line is wired into the tier. If it holds the rate, the tier's
//! host-refilled bounce pipeline is replaceable by a work list a routing kernel
//! writes - which is what removes `exec.zig:4223`'s per-layer readback.
//!
//! **The work item is the ABI.** `SlabFetchWork` in the `.cu` is
//! `{src, dst, bytes, item, pad}` and `std.meta.sizeOf(SlabFetchWork) == 32` is
//! asserted on both sides, because a work list built by one and read by the
//! other cannot disagree about it silently.

const std = @import("std");

const cuda_context = @import("../hw/api.zig").cuda_context;
const cuda_driver = @import("../hw/api.zig").cuda_driver;
const kernel = @import("../hw/kernel.zig");
const generated_cubins = @import("generated_cubins");

const assert = std.debug.assert;

/// Cubin compiled from `src/kernels/fetch.cu`.
pub const cubin_name = "fetch";

/// Threads per copy block; the `.cu`'s `fetch_threads`.
pub const fetch_threads: u32 = 256;

/// Blocks per work item. A slab is 2.7 MB, i.e. 172,032 `uint4`s, so 48 blocks
/// give every block ~3,584 sixteen-byte reads - enough in flight to cover the
/// link's round trip without so many blocks that a short item's grid is mostly
/// idle. It is a parameter because a pool that fetches one slab at a time wants
/// a different shape than a stripe of them, and the rate is what picks it.
pub const blocks_per_item: u32 = 48;

/// One work item: copy `bytes` from a device-mapped pinned host image into the
/// VRAM slot that holds it now.
///
/// `bytes` is the **stride**, not the image: the destination is a slot in the
/// tier's pool and the padding past the slab image belongs to the slot, so a
/// short copy would leave the previous occupant's bytes in the tail.
/// `src` and `dst` are `DevicePtr` integers rather than Zig many-pointers: a
/// device address is not a host pointer, so the record carries the number and
/// the kernel casts once. The `comptime` block below pins the layout on both
/// sides of the ABI.
pub const SlabFetchWork = extern struct {
    src: cuda_driver.DevicePtr,
    dst: cuda_driver.DevicePtr,
    bytes: u64,
    item: u32,
    pad: u32,
};

// The ABI check: the kernel refuses this layout rather than reinterpreting it.
comptime {
    assert(@sizeOf(SlabFetchWork) == 32);
    assert(@offsetOf(SlabFetchWork, "dst") == 8);
    assert(@offsetOf(SlabFetchWork, "bytes") == 16);
    assert(@offsetOf(SlabFetchWork, "item") == 24);
}

pub const KernelError = kernel.KernelError || cuda_driver.DriverError;

/// The `fetch` cubin's two entry points.
pub const Kernels = struct {
    module: kernel.Module,
    slab_fetch: kernel.Function,
    slab_fetch_wait: kernel.Function,
    slab_fetch_one: kernel.Function,

    pub fn init(image: []const u8) KernelError!Kernels {
        assert(image.len > 0);
        assert(image.len % 4 == 0);

        const module = try kernel.Module.load(image);
        return .{
            .module = module,
            .slab_fetch = try module.function("slab_fetch"),
            .slab_fetch_wait = try module.function("slab_fetch_wait"),
            .slab_fetch_one = try module.function("slab_fetch_one"),
        };
    }

    pub fn deinit(kernels: *Kernels) void {
        assert(@intFromPtr(kernels.module.handle) != 0);

        kernels.module.unload();
    }
};

/// Finds the `fetch` cubin in the generated table.
pub fn cubinBytes() ![]const u8 {
    assert(generated_cubins.cubins.len > 0);
    assert(@sizeOf(generated_cubins.Cubin) > 0);

    for (generated_cubins.cubins) |entry| {
        if (std.mem.eql(u8, std.mem.span(entry.name), cubin_name)) {
            const bytes = entry.bytes[0..entry.length];
            assert(bytes.len > 0);
            return bytes;
        }
    }
    return error.FetchCubinMissing;
}

/// Launches the fetch over `items` work items.
///
/// `work` is the item array **on the device** - that is the whole point: a
/// routing kernel writes it and this call does not read it. `arrived` is one
/// counter per item, which the kernel increments once per block after
/// `__threadfence()`, so `slab_fetch_wait` (or any consumer) sees every byte of
/// an item before the counter reaches `blocks`.
pub fn launchSlabFetch(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    work: *const cuda_context.DeviceBuffer,
    items: u32,
    arrived: *const cuda_context.DeviceBuffer,
    blocks: u32,
) KernelError!void {
    assert(items > 0);
    assert(blocks > 0);
    assert(work.bytes >= @as(u64, items) * @sizeOf(SlabFetchWork));
    assert(arrived.bytes >= @as(u64, items) * @sizeOf(u32));

    var work_pointer = work.pointer;
    var arrived_pointer = arrived.pointer;
    var item_count: u32 = items;
    var arguments = [_]?*anyopaque{
        &work_pointer,
        &item_count,
        &arrived_pointer,
    };
    try kernels.slab_fetch.launch(
        .{ blocks, items, 1 },
        .{ fetch_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Copies **one** slab from a device-mapped pinned bounce into its VRAM slot,
/// on `stream`.
///
/// The tier calls this where it would otherwise call `cuMemcpyHtoDAsync`: same
/// stream, same bytes, same `landed` event recorded afterwards. What differs is
/// who moves them - the SMs instead of the copy engine - which is why it is an
/// arm and not a default: it measured 6.64 GB/s against the engine's 7.16 on the
/// same link, so it wins only if the copy engine is the contended resource.
pub fn launchSlabFetchOne(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    source: u64,
    destination: u64,
    bytes: u64,
    blocks: u32,
) KernelError!void {
    assert(bytes > 0);
    assert(bytes % 16 == 0);
    assert(blocks > 0);
    assert(source != 0 and destination != 0);

    var src: u64 = source;
    var dst: u64 = destination;
    var length: u64 = bytes;
    var arguments = [_]?*anyopaque{ &src, &dst, &length };
    try kernels.slab_fetch_one.launch(
        .{ blocks, 1, 1 },
        .{ fetch_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Parks the stream until every named item has arrived, or reports a timeout.
///
/// The timeout is a **returned count**, never a trap: this path is reachable
/// from the C ABI and a panic there aborts the server. A non-zero `timed_out`
/// value after the launch means the fetch never completed, which the caller
/// turns into a refusal code.
pub fn launchSlabFetchWait(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    arrived: *const cuda_context.DeviceBuffer,
    expected: *const cuda_context.DeviceBuffer,
    items: u32,
    spin_limit: u64,
    timed_out: *const cuda_context.DeviceBuffer,
) KernelError!void {
    assert(items > 0);
    assert(spin_limit > 0);
    assert(arrived.bytes >= @as(u64, items) * @sizeOf(u32));
    assert(expected.bytes >= @as(u64, items) * @sizeOf(u32));
    assert(timed_out.bytes >= @sizeOf(u32));

    var arrived_pointer = arrived.pointer;
    var expected_pointer = expected.pointer;
    var item_count: u32 = items;
    var limit: u64 = spin_limit;
    var timed_out_pointer = timed_out.pointer;
    var arguments = [_]?*anyopaque{
        &arrived_pointer,
        &expected_pointer,
        &item_count,
        &limit,
        &timed_out_pointer,
    };
    const blocks = (items + fetch_threads - 1) / fetch_threads;
    try kernels.slab_fetch_wait.launch(
        .{ blocks, 1, 1 },
        .{ fetch_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// The driver's allocator refuses a non-page-sized request, so the probe's
/// small scratch is rounded the same way every engine buffer is.
fn pageRounded(bytes: u64) u64 {
    assert(bytes > 0);
    assert(page_bytes > 0);
    return std.mem.alignForward(u64, bytes, page_bytes);
}

/// One page, the allocator's granularity.
const page_bytes: u64 = 4096;

/// Work items in the measurement, and bytes one item moves. Four items of one
/// slab stride each: the same bytes four times so the rate is a stripe of the
/// fetch a layer issues, not one warm copy.
const probe_items: u32 = 4;
/// The checkpoint slab image is 2,768,384 B, which is **not** page aligned; the
/// tier's slot stride is the image rounded up to a page, and that is what a
/// fetch moves (the padding belongs to the slot). The probe uses the stride, so
/// its item size is the one a real fetch would carry.
const probe_stride: u64 = 2_772_992;

test "a fetch kernel reads device-mapped pinned host memory at the link rate" {
    const allocator = std.testing.allocator;
    var devices: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
    const count = try cuda_driver.query_devices(devices[0..]);
    try std.testing.expect(count > 0);
    const context = try cuda_context.Context.retain(&devices[0]);
    defer context.release();
    try context.set_current();
    const stream = try cuda_context.Stream.create();
    defer stream.destroy();

    const kernels = try Kernels.init(try cubinBytes());
    defer {
        var owned = kernels;
        owned.deinit();
    }

    // The source: device-mapped pinned host memory, one slab stride per item,
    // filled with a pattern that differs per item so a crossed copy is visible.
    const source = try cuda_context.MappedHostBuffer.allocate(
        probe_stride * probe_items,
    );
    defer source.free();
    for (0..probe_items) |item| {
        const region = source.slice()[item * probe_stride ..][0..probe_stride];
        for (region, 0..) |*byte, index| {
            byte.* = @truncate(index *% 31 +% item *% 7);
        }
    }

    // The destination: a device pool of `probe_items` slots, one per item.
    const pool = try cuda_context.DeviceBuffer.allocate(probe_stride * probe_items);
    defer pool.free();

    const work_host = try allocator.alloc(SlabFetchWork, probe_items);
    defer allocator.free(work_host);
    for (work_host, 0..) |*entry, item| {
        entry.* = .{
            .src = @intFromPtr(source.device_pointer) + item * probe_stride,
            .dst = pool.pointer + item * probe_stride,
            .bytes = probe_stride,
            .item = @intCast(item),
            .pad = 0,
        };
    }
    const work = try cuda_context.DeviceBuffer.allocate(
        pageRounded(probe_items * @sizeOf(SlabFetchWork)),
    );
    defer work.free();
    try stream.copy_h_to_d(
        &work,
        &cuda_context.PinnedHostBuffer{
            .pointer = @ptrCast(work_host.ptr),
            .bytes = work.bytes,
        },
        work.bytes,
    );

    // The arrival counters start at zero and must reach `blocks_per_item`; the
    // expected counts and the timeout slot are uploaded once and never read by
    // the host inside the measured window.
    var zeros_host = [_]u32{0} ** probe_items;
    const arrived = try cuda_context.DeviceBuffer.allocate(
        pageRounded(probe_items * @sizeOf(u32)),
    );
    defer arrived.free();
    try stream.copy_h_to_d(
        &arrived,
        &cuda_context.PinnedHostBuffer{
            .pointer = @ptrCast(&zeros_host),
            .bytes = @sizeOf(u32) * probe_items,
        },
        @sizeOf(u32) * probe_items,
    );
    var expected_host = [_]u32{blocks_per_item} ** probe_items;
    const expected = try cuda_context.DeviceBuffer.allocate(
        pageRounded(probe_items * @sizeOf(u32)),
    );
    defer expected.free();
    try stream.copy_h_to_d(
        &expected,
        &cuda_context.PinnedHostBuffer{
            .pointer = @ptrCast(&expected_host),
            .bytes = @sizeOf(u32) * probe_items,
        },
        @sizeOf(u32) * probe_items,
    );
    var timeout_host = [_]u32{0};
    const timed_out = try cuda_context.DeviceBuffer.allocate(pageRounded(@sizeOf(u32)));
    defer timed_out.free();
    try stream.copy_h_to_d(
        &timed_out,
        &cuda_context.PinnedHostBuffer{
            .pointer = @ptrCast(&timeout_host),
            .bytes = @sizeOf(u32),
        },
        @sizeOf(u32),
    );
    try stream.synchronize();

    var timer = try std.time.Timer.start();
    try launchSlabFetch(&kernels, &stream, &work, probe_items, &arrived, blocks_per_item);
    try launchSlabFetchWait(
        &kernels,
        &stream,
        &arrived,
        &expected,
        probe_items,
        1 << 22,
        &timed_out,
    );
    try stream.synchronize();
    const kernel_ns = timer.read();

    const timeouts = try cuda_context.PinnedHostBuffer.allocate(4096);
    defer timeouts.free();
    try stream.copy_d_to_h(&timeouts, &timed_out, @sizeOf(u32));
    try stream.synchronize();
    const timeout_value = std.mem.bytesAsValue(
        u32,
        timeouts.slice()[0..@sizeOf(u32)],
    );
    try std.testing.expectEqual(@as(u32, 0), timeout_value.*);

    // The bytes: every item lands in its own slot with the pattern its own
    // source region carried, so a copied wrong slab is a mismatch and not a
    // tolerance.
    const back = try cuda_context.PinnedHostBuffer.allocate(
        probe_stride * probe_items,
    );
    defer back.free();
    try stream.copy_d_to_h(&back, &pool, probe_stride * probe_items);
    try stream.synchronize();
    try std.testing.expectEqualSlices(
        u8,
        source.slice(),
        back.slice()[0 .. probe_stride * probe_items],
    );

    // The control: the same bytes and the same slots through the copy engine, so
    // the two rates are the same link and the same destination.
    timer = try std.time.Timer.start();
    for (0..probe_items) |item| {
        const destination = cuda_context.DeviceBuffer{
            .pointer = pool.pointer + item * probe_stride,
            .bytes = probe_stride,
        };
        const origin = cuda_context.MappedHostBuffer{
            .pointer = source.pointer + item * probe_stride,
            .device_pointer = source.device_pointer + item * probe_stride,
            .bytes = probe_stride,
        };
        try stream.copy_h_to_d(&destination, &origin.pinned(), probe_stride);
    }
    try stream.synchronize();
    const engine_ns = timer.read();

    const moved: f64 = @floatFromInt(probe_stride * probe_items);
    const kernel_gbs = moved / @as(f64, @floatFromInt(kernel_ns));
    const engine_gbs = moved / @as(f64, @floatFromInt(engine_ns));
    std.debug.print(
        "fetch mechanism: {d} x {d} B, kernel {d:.3} GB/s ({d} us), " ++
            "copy engine {d:.3} GB/s ({d} us), kernel/engine {d:.2}\n",
        .{
            probe_items,
            probe_stride,
            kernel_gbs,
            kernel_ns / 1000,
            engine_gbs,
            engine_ns / 1000,
            kernel_gbs / engine_gbs,
        },
    );
    // A kernel that cannot keep up with the engine makes device-initiated fetch
    // the wrong mechanism and the design has to hear about it here rather than
    // after the tier is rewired. The bar is deliberately loose - this is the
    // same link, so anything above a third is a scheduling difference, not a
    // capability one - and the number beside it is the finding.
    try std.testing.expect(kernel_gbs > engine_gbs / 3.0);
}
