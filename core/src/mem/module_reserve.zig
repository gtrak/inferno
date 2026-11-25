//! The device bytes the engine's kernel modules occupy (I-017c stage L).
//!
//! The placement used to promise the forward a workspace without paying for
//! the cubins that run in it. On the real checkpoint that promise is spent
//! before the first kernel launch: `weights/shard.zig` plans the arena from
//! `cuMemGetInfo`, the model then loads its modules, and the free VRAM left
//! beside the arena is no longer the workspace the plan promised. That is the
//! third missing VRAM term this campaign found by measured shortfall, after
//! state and workspace - and the same class, so it is measured here and passed
//! to `placement.MeasuredSet` beside `workspace_bytes`.
//!
//! **Measured, not assumed.** On this machine, from a context that has never
//! loaded a cubin, loading the whole embedded table (ten cubins, 3,203,240 B of
//! images) costs **25,165,824 B = 24 MiB** of device memory; the same set from
//! a context that has loaded one before costs **2,097,152 B = 2 MiB**, because
//! the driver keeps the first 24 MiB pool. Unloading returns only 2 MiB, so
//! 23,068,672 B stays resident until the context dies. The footprint is a
//! per-context pool, not the sum of the cubin images, which is why it is a
//! measurement and not arithmetic on file sizes.
//!
//! **The whole table is the worst case.** The real-weight forward loads ple,
//! glue, elementwise, gdn, moe, gemv (twice: the model's and the head
//! scratch's) and attention. Measured in the same clean context, that set
//! costs the same 25,165,824 B as the whole table: every image fits in the one
//! pool, so a subset cannot cost more. Loading the table therefore reserves
//! the worst case and cannot drift when the forward's list changes.
//!
//! The reserve is taken *before* the arena is sized, and the probe unloads
//! everything it loaded. Its residual is inside the reserved number, so the
//! plan's `device + workspace + modules <= vram` remains the accounting even
//! when the driver does not hand the pool back.

const std = @import("std");

const cuda_context = @import("../hw/api.zig").cuda_context;
const generated_cubins = @import("generated_cubins");
const kernel = @import("../hw/kernel.zig");

const assert = std.debug.assert;

/// Loads every embedded cubin into `context` and returns the bytes the
/// context's free VRAM lost doing it. The context must be current on return.
///
/// Every module is unloaded before returning, so the caller holds nothing; the
/// driver's own retention of the pool is why the number is a reserve and not a
/// lend.
pub fn measure(context: *const cuda_context.Context) !u64 {
    assert(context.device_index < @import("../hw/api.zig").cuda_driver.device_count_max);
    assert(generated_cubins.cubins.len > 0);

    try context.set_current();
    const before = try context.free_bytes();
    var modules: [generated_cubins.cubins.len]kernel.Module = undefined;
    var loaded: u32 = 0;
    errdefer for (modules[0..loaded]) |*module| module.unload();
    for (&generated_cubins.cubins, 0..) |entry, index| {
        const image = entry.bytes[0..entry.length];
        assert(image.len > 0);
        modules[index] = try kernel.Module.load(image);
        loaded += 1;
    }
    const after = try context.free_bytes();
    for (modules[0..loaded]) |*module| module.unload();
    assert(loaded == generated_cubins.cubins.len);
    if (after > before) {
        return error.FreeBytesGrew;
    } else {
        assert(after <= before);
    }
    const footprint = before - after;
    assert(footprint > 0);
    return footprint;
}

test "the module reserve is measured from the driver, and covers a reload" {
    const cuda_driver = @import("../hw/api.zig").cuda_driver;
    var queried: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
    const count = cuda_driver.query_devices(queried[0..]) catch {
        std.debug.print("SKIP: no CUDA driver\n", .{});
        return error.SkipZigTest;
    };
    if (count == 0) {
        std.debug.print("SKIP: no CUDA device\n", .{});
        return error.SkipZigTest;
    } else {
        assert(count > 0);
    }
    const context = try cuda_context.Context.retain(&queried[0]);
    defer context.release();

    // The number the plan is handed. It is a pool: a context that has loaded
    // a cubin before reports the increment, not the whole 24 MiB.
    const first = try measure(&context);
    assert(first > 0);
    assert(first % 4096 == 0);
    // Whatever the state was, a second load of the same set must cost no more
    // than the number just measured: that is the reserve's contract.
    try context.set_current();
    const before = try context.free_bytes();
    var modules: [generated_cubins.cubins.len]kernel.Module = undefined;
    var loaded: u32 = 0;
    errdefer for (modules[0..loaded]) |*module| module.unload();
    for (&generated_cubins.cubins, 0..) |entry, index| {
        modules[index] = try kernel.Module.load(entry.bytes[0..entry.length]);
        loaded += 1;
    }
    const after = try context.free_bytes();
    for (modules[0..loaded]) |*module| module.unload();
    assert(after <= before);
    const reload = before - after;
    try std.testing.expect(reload <= first);
    std.debug.print(
        "module reserve: {d} B measured, {d} B to load it again\n",
        .{ first, reload },
    );
}
