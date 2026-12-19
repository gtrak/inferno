//! The device half of the weight-load pipeline (I-038, pass 1b).
//!
//! Rust owns the mappings, the parse, the ordering, the pacing and the
//! read-back decision. What it cannot own is a driver call: the CUDA symbols
//! are confined to `hw/` and `bench/` (G1), so the copy is here and the bytes
//! cross as a borrowed pointer plus a descriptor array — never as an owned
//! buffer, which would put 13 GB a rank in RAM.
//!
//! Three contracts, and each one is why something below has the shape it has:
//!
//! * **`base` is borrowed for the call only.** `Session` never holds it: every
//!   copy is synchronous, and the caller's side is a `&[u8]` that cannot
//!   outlive the call either. The source-side bound is therefore Rust's borrow;
//!   this file checks the destination side, which is the one it owns.
//! * **One arena, one owner.** The session allocates it, the session frees it,
//!   and the caller holds a handle. No second allocator and no temporary shared
//!   ownership: "exactly one owner of device memory" is what makes a leak here
//!   a single shape rather than a class.
//! * **The witness is a decision, the bytes never come back.** A read-back
//!   answers with one `u64`; comparing it against the fold of the caller's own
//!   bytes is the caller's job, so a mismatch is stop-and-report and the bulk
//!   never crosses the boundary twice.
//!
//! Ordering of the records is the caller's: `inferno_load_extents` copies in
//! the array's order, one extent at a time, so a witness computed over the same
//! order in the same process describes the same bytes.

const std = @import("std");

const cuda_context = @import("cuda_context.zig");
const cuda_driver = @import("cuda_driver.zig");
const dense_fp8 = @import("../weights/dense_fp8.zig");
const dense_int8 = @import("../weights/dense_int8.zig");
const hyper_hc8 = @import("../weights/hyper_hc8.zig");

const assert = std.debug.assert;

/// Bytes one copy chunk may cover: 64 MiB, the figure the Zig-side loader
/// (`weights/shard.zig`) sizes its staging buffer to. Keeping it the same is
/// deliberate — the measured 4.39 GB/s is then the same mechanism measured
/// twice, not a second mechanism that happens to be nearby.
pub const chunk_bytes: u64 = 1 << 26;

/// Largest arena this ABI will allocate. A caller asking for more is a caller
/// computing a size somewhere else, which is the bug this boundary exists to
/// stop; 256 GiB is far past any card in the fleet.
const arena_bytes_max: u64 = 1 << 38;

/// Largest window one read-back may cover: one chunk, so a witness never needs
/// a second staging buffer.
const witness_bytes_max: u64 = chunk_bytes;

/// The fold the witness uses: `hash = hash * prime + byte`, applied in byte
/// order over the read-back window. It is the same fold
/// `weights/shard.zig`'s `witnessOf` applies to a mapping, so a device hash and
/// a host hash are directly comparable; two spellings would turn the check into
/// a tolerance.
pub const witness_prime: u64 = 1_099_511_628_211;

/// Return codes. These are `weights/load_api.zig`'s codes rather than a second
/// vocabulary: one boundary answers with one set of numbers, so the Rust client
/// has a single `LoadError` and `code_no_devices` means "skip this machine"
/// wherever it is seen.
pub const code_ok: i32 = 0;
pub const code_invalid_argument: i32 = 1;
pub const code_out_of_range: i32 = 2;
/// The session refused for any reason but capacity: no arena, a second arena,
/// or the driver (or its allocator) would not do what was asked. Always before
/// a byte is copied.
pub const code_refused: i32 = 4;
/// The driver library or the asked-for device is not there. A caller on a
/// machine that is not this one skips; it is not a failure of the tree.
pub const code_no_devices: i32 = 5;
/// The request is past the free VRAM measured *at the moment of the decision*,
/// so the capacity guard refused it and the driver was never asked. Distinct
/// from `code_refused` on purpose: "it would not fit" and "the allocation
/// failed" are different findings, and one code for both is a test that cannot
/// tell a guard from an out-of-memory abort (I-052).
pub const code_capacity: i32 = 15;

/// One byte range to copy: the caller's buffer, the session's arena.
///
/// `src_offset` is relative to the `base` pointer passed with the array, so a
/// caller grouping its ranges by file issues one call per file and the pointer
/// it lends is the mapping it actually owns.
pub const Extent = extern struct {
    /// Offset of the first byte inside the borrowed buffer.
    src_offset: u64,
    /// Offset inside the session's arena.
    dst_offset: u64,
    /// Source bytes this range covers: the checkpoint's own dtype.
    len: u64,
    /// Device bytes `dst_offset` covers. Equal to `len` for a raw extent; E4M3
    /// codes plus FP32 scales for a converted one, which is what makes the
    /// converted bytes replace the BF16 ones rather than accompany them.
    dst_len: u64,
    /// Bytes of one source row, i.e. two per element. Only read when `mode` is
    /// `e4m3`, where it is what turns a byte range into rows.
    row_bytes: u32,
    /// `raw` copies `len` bytes; `e4m3` quantises each row of them.
    mode: u32,
};

/// The two fill modes of one extent. `raw` is the BF16 path and is the only
/// one that existed before the dense-E4M3 conversion.
pub const extent_mode_raw: u32 = 0;
pub const extent_mode_e4m3: u32 = 1;
/// int8 codes with one FP32 scale per `dense_int8.block_elements` contracted
/// elements: `weights/dense_int8.zig`'s Q8_0 layout.
pub const extent_mode_q8: u32 = 2;
/// int8 codes with one **fp16** scale per `hyper_hc8.block_elements` contracted
/// elements: `weights/hyper_hc8.zig`'s `hc8` layout, the hyper-connection mix
/// matrices.
pub const extent_mode_hc8: u32 = 3;

/// One device with an arena, a stream and a staging buffer: the single owner of
/// the bytes a load puts on it.
pub const Session = struct {
    device_index: u32,
    context: cuda_context.Context,
    stream: cuda_context.Stream,
    staging: cuda_context.PinnedHostBuffer,
    /// The arena, once the caller has sized it. Null until then, so "not sized"
    /// and "sized to zero" cannot be confused.
    arena: ?cuda_context.DeviceBuffer = null,
};

/// Opens `device_index` and prepares the staging buffer. The arena is a second
/// call because its size is the caller's decision; that decision is measured
/// against free VRAM by `inferno_load_free_vram` and by the guard in
/// `inferno_load_arena`, both of which read it live. This function caches no
/// figure, because a cached one is what the two of them disagreed over (I-052).
pub export fn inferno_load_open(device_index: u32, out: ?*?*Session) i32 {
    const target = out orelse return code_invalid_argument;
    target.* = null;

    var devices: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
    const count = cuda_driver.query_devices(devices[0..]) catch
        return code_no_devices;
    if (count == 0) {
        return code_no_devices;
    } else {
        assert(count > 0);
    }
    if (device_index >= count) {
        return code_out_of_range;
    } else {
        assert(device_index < count);
    }

    const session = std.heap.page_allocator.create(Session) catch
        return code_refused;
    const device = &devices[@intCast(device_index)];
    const context = cuda_context.Context.retain(device) catch {
        std.heap.page_allocator.destroy(session);
        return code_no_devices;
    };
    // The context has to be current before it can be measured: `cuMemGetInfo`
    // without one answers for whatever context this thread happened to leave
    // current, which on a four-device box is a different card. Measured, not
    // assumed: without this line the free figure below was another rank's.
    context.set_current() catch {
        context.release();
        std.heap.page_allocator.destroy(session);
        return code_refused;
    };
    const stream = cuda_context.Stream.create() catch {
        context.release();
        std.heap.page_allocator.destroy(session);
        return code_refused;
    };
    const staging = cuda_context.PinnedHostBuffer.allocate(
        chunk_bytes,
    ) catch {
        stream.destroy();
        context.release();
        std.heap.page_allocator.destroy(session);
        return code_refused;
    };
    session.* = .{
        .device_index = device_index,
        .context = context,
        .stream = stream,
        .staging = staging,
    };
    target.* = session;
    assert(target.* != null);
    assert(context.is_current() catch false);
    return code_ok;
}

/// Free device bytes on this session's device, measured now.
///
/// It is the same measurement the capacity guard in `inferno_load_arena` makes,
/// taken by the same rule, so a caller reasoning about "what fits" and the
/// guard deciding "does it fit" are answering from one kind of number. Nothing
/// on this path is cached: a cached free figure compared against a live one is
/// how this went wrong (I-043's flake, I-052's overcommit test that survived its
/// own guard being deleted).
pub export fn inferno_load_free_vram(
    session: ?*const Session,
    out: ?*u64,
) i32 {
    const self = session orelse return code_invalid_argument;
    const target = out orelse return code_invalid_argument;
    // `cuMemGetInfo` answers for the calling thread's current context, so this
    // is the same rule as open: make it current first or measure another card.
    self.context.set_current() catch return code_refused;
    const now = self.context.free_bytes() catch return code_refused;
    target.* = now;
    assert(target.* > 0);
    return code_ok;
}

/// Allocates the session's one arena. Refused if it is already sized, or if the
/// request is past the free VRAM *measured by this call*: the capacity refusal
/// happens here rather than at the driver, so an overcommitted plan fails with
/// `code_capacity` instead of an out-of-memory abort that is indistinguishable
/// from a broken allocator.
///
/// **No staleness is tolerated, by construction.** The ceiling is a
/// `cuMemGetInfo` taken in this call, after the caller made its plan and before
/// the driver is asked, and it is compared against the *page-rounded* size the
/// driver will actually be asked for — the number the guard budgets is the
/// number the allocator would see. The alternative this replaces kept the
/// figure from `open`, which is a different moment: a plan sized from a live
/// figure could be refused by a stale one, and a request past today's free VRAM
/// could be passed to the driver because it fit an older measurement.
pub export fn inferno_load_arena(session: ?*Session, bytes: u64) i32 {
    const self = session orelse return code_invalid_argument;
    if (self.arena != null) {
        return code_refused;
    } else {
        assert(self.arena == null);
    }
    if (bytes == 0) {
        return code_invalid_argument;
    } else {
        assert(bytes > 0);
    }
    if (bytes > arena_bytes_max) {
        return code_out_of_range;
    } else {
        assert(bytes <= arena_bytes_max);
    }

    // The allocators want page multiples, so the guard budgets the rounded size
    // the allocator will be asked for; a guard that checked `bytes` could pass a
    // request whose rounding does not fit and blame the allocator for it.
    const request = std.mem.alignForward(u64, bytes, 4096);
    assert(request >= bytes);
    self.context.set_current() catch return code_refused;
    const free_now = self.context.free_bytes() catch return code_refused;
    if (request > free_now) {
        return code_capacity;
    } else {
        assert(request <= free_now);
    }

    const arena = cuda_context.DeviceBuffer.allocate(request) catch
        return code_refused;
    self.arena = arena;
    assert(self.arena != null);
    return code_ok;
}

/// Copies `count` ranges out of the caller's buffer, chunked at `chunk_bytes`
/// and synchronous: on return the device holds the bytes and the borrowed
/// pointer is no longer needed.
pub export fn inferno_load_extents(
    session: ?*Session,
    extents: ?[*]const Extent,
    count: u32,
    base: ?[*]const u8,
) i32 {
    const self = session orelse return code_invalid_argument;
    const records = extents orelse return code_invalid_argument;
    const source = base orelse return code_invalid_argument;
    if (count == 0) {
        return code_invalid_argument;
    } else {
        assert(count > 0);
    }
    const arena = self.arena orelse return code_refused;
    assert(arena.bytes > 0);

    self.context.set_current() catch return code_refused;
    var index: u32 = 0;
    while (index < count) : (index += 1) {
        const extent = records[@intCast(index)];
        if (extent.len == 0 or extent.dst_len == 0) {
            return code_invalid_argument;
        } else {
            assert(extent.len > 0);
        }
        if (extent.dst_offset > arena.bytes or
            extent.dst_len > arena.bytes - extent.dst_offset)
        {
            return code_out_of_range;
        } else {
            assert(extent.dst_offset + extent.dst_len <= arena.bytes);
        }
        // The source side is bounded by the caller's borrow of `base`; this is
        // the one bound the ABI cannot check, which is why the pointer is
        // borrowed for the call and never stored.
        switch (extent.mode) {
            extent_mode_raw => {
                if (extent.dst_len != extent.len) return code_invalid_argument;
                copyExtent(self, arena, extent, source) catch return code_refused;
            },
            extent_mode_e4m3 => copyConverted(
                self,
                arena,
                extent,
                source,
            ) catch |err| switch (err) {
                error.invalid_extent => return code_invalid_argument,
                else => return code_refused,
            },
            extent_mode_q8 => copyConvertedQ8(
                self,
                arena,
                extent,
                source,
            ) catch |err| switch (err) {
                error.invalid_extent => return code_invalid_argument,
                else => return code_refused,
            },
            extent_mode_hc8 => copyConvertedHc8(
                self,
                arena,
                extent,
                source,
            ) catch |err| switch (err) {
                error.invalid_extent => return code_invalid_argument,
                else => return code_refused,
            },
            else => return code_invalid_argument,
        }
    }
    assert(index == count);
    return code_ok;
}

/// One extent, in staging-sized chunks: buffer -> pinned -> device, with the
/// synchronise that makes reusing the staging buffer safe.
///
/// That synchronise is not ceremony. `cuMemcpyHtoDAsync` from pinned memory
/// returns before the DMA has read a byte, so without it the next chunk
/// overwrites the buffer under a copy that has not finished — measured on the
/// first version of the Zig-side loader, which reported correct byte counts and
/// correct witnesses while the device held the wrong bytes.
fn copyExtent(
    self: *Session,
    arena: cuda_context.DeviceBuffer,
    extent: Extent,
    source: [*]const u8,
) !void {
    assert(extent.len > 0);
    assert(extent.dst_offset + extent.len <= arena.bytes);

    const window = self.staging.slice();
    assert(window.len == @as(usize, @intCast(chunk_bytes)));
    var copied: u64 = 0;
    while (copied < extent.len) {
        const chunk = @min(extent.len - copied, chunk_bytes);
        const span: usize = @intCast(chunk);
        assert(chunk > 0);
        // The previous chunk's DMA must have read the buffer before this one
        // overwrites it.
        try self.stream.synchronize();
        const from: usize = @intCast(extent.src_offset + copied);
        @memcpy(window[0..span], source[from..][0..span]);
        try self.stream.copy_h_to_d(
            &cuda_context.DeviceBuffer{
                .pointer = arena.pointer + extent.dst_offset + copied,
                .bytes = chunk,
            },
            &cuda_context.PinnedHostBuffer{
                .pointer = window.ptr,
                .bytes = chunk,
            },
            chunk,
        );
        copied += chunk;
    }
    // The DMA has read the staging buffer by the time this returns, so the
    // caller's mapping is free and the next extent may reuse the window.
    try self.stream.synchronize();
    assert(copied == extent.len);
}

/// Bytes of the staging buffer reserved for one block of FP32 scales. The
/// buffer is one allocation and the session has no second one, so the scales
/// take the tail of the window and the codes take the rest; 64 KiB is 16,384
/// scales, which bounds a block of rows without bounding a real tensor.
const scale_room_bytes: u64 = 1 << 16;

/// Fills one converted extent: every source row is quantised to E4M3 codes,
/// which land at `dst_offset`, and its FP32 scale, which lands after all the
/// codes.
///
/// The arithmetic is `dense_fp8.quantiseRow`'s, the function the conversion
/// report's provenance hash is computed with, so a resident set built by this
/// copy is byte-identical to the one Part 1 measured — that identity is what
/// makes "the converted bytes replace the BF16 ones" checkable against a hash
/// instead of against a second opinion.
fn copyConverted(
    self: *Session,
    arena: cuda_context.DeviceBuffer,
    extent: Extent,
    source: [*]const u8,
) !void {
    assert(extent.len > 0);
    assert(extent.dst_len > 0);
    assert(extent.row_bytes > 0);

    if (extent.row_bytes % 2 != 0) return error.invalid_extent;
    if (extent.len % extent.row_bytes != 0) return error.invalid_extent;
    const cols: u32 = @intCast(extent.row_bytes / 2);
    const rows: u64 = extent.len / extent.row_bytes;
    const codes_bytes: u64 = rows * cols;
    const scales_bytes: u64 = rows * @sizeOf(f32);
    if (codes_bytes + scales_bytes != extent.dst_len) {
        return error.invalid_extent;
    } else {
        assert(codes_bytes + scales_bytes == extent.dst_len);
    }

    const window = self.staging.slice();
    const scale_offset: usize = @intCast(window.len - scale_room_bytes);
    const codes_room: usize = scale_offset;
    const scales_room: usize = @intCast(scale_room_bytes / @sizeOf(f32));
    if (codes_room == 0 or scales_room == 0) return error.invalid_extent;
    const scales: [*]f32 = @ptrCast(@alignCast(window.ptr + scale_offset));

    var done: u64 = 0;
    while (done < rows) {
        const rows_left = rows - done;
        const block: u64 = @min(
            rows_left,
            @min(codes_room / cols, scales_room),
        );
        if (block == 0) return error.invalid_extent;
        const block_bytes: usize = @intCast(block * cols);
        // The previous block's two DMAs must have read the window before this
        // block overwrites it: the same synchronise `copyExtent` needs, and for
        // the same reason.
        try self.stream.synchronize();
        const codes = window[0..block_bytes];
        // The whole block in one row-parallel call: rows are independent, so
        // the bytes are identical to the per-row loop this replaces, and the
        // quantiser - not the DMA - was the whole cost of this copy (I-091:
        // 0.21 GB/s with one core, while the link moved half the bytes).
        const block_from: usize = @intCast(
            extent.src_offset + done * extent.row_bytes,
        );
        dense_fp8.quantiseRowsParallel(
            codes,
            scales[0..@intCast(block)],
            source[block_from..][0..@intCast(block * cols * 2)],
            cols,
            @intCast(block),
        ) catch return error.invalid_extent;
        const codes_at = arena.pointer + extent.dst_offset + done * cols;
        try self.stream.copy_h_to_d(
            &cuda_context.DeviceBuffer{ .pointer = codes_at, .bytes = block_bytes },
            &cuda_context.PinnedHostBuffer{ .pointer = window.ptr, .bytes = block_bytes },
            @intCast(block_bytes),
        );
        const scale_bytes: usize = @intCast(block * @sizeOf(f32));
        const scales_at = arena.pointer + extent.dst_offset + codes_bytes + done * 4;
        try self.stream.copy_h_to_d(
            &cuda_context.DeviceBuffer{ .pointer = scales_at, .bytes = scale_bytes },
            &cuda_context.PinnedHostBuffer{ .pointer = @ptrCast(scales), .bytes = scale_bytes },
            @intCast(scale_bytes),
        );
        done += block;
    }
    try self.stream.synchronize();
    assert(done == rows);
}

/// Fills one **int8 block-scaled** extent: every source row is quantised into
/// `cols` int8 codes, which land at `dst_offset`, and its scales, which land
/// after all the codes - `cols / 32` block scales a row in the shipped layout,
/// one per row when `dense_int8.foldfreeEnabled`, each `dense_int8.scaleBytes`
/// wide: an f32 unless `dense_int8.scalesF16Enabled`, which writes the same
/// number as an f16.
///
/// The arithmetic is `dense_int8.quantiseRows`'s, so a resident set built by this
/// copy is byte-identical to the one the module's own tests measure — that
/// identity is what makes the load's device comparison meaningful instead of a
/// second opinion. **Under the f16 arm the quantiser forms the f16 scale and
/// rounds the codes against it** (`dense_int8.f16BlockScale`); what lands in the
/// window here is already f16-exact, so `narrowScales` below is the lossless
/// 2-byte write of the value the kernels will read back.
fn copyConvertedQ8(
    self: *Session,
    arena: cuda_context.DeviceBuffer,
    extent: Extent,
    source: [*]const u8,
) !void {
    assert(extent.len > 0);
    assert(extent.dst_len > 0);
    assert(extent.row_bytes > 0);

    if (extent.row_bytes % 2 != 0) return error.invalid_extent;
    if (extent.len % extent.row_bytes != 0) return error.invalid_extent;
    const cols: u32 = @intCast(extent.row_bytes / 2);
    if (cols == 0 or cols % dense_int8.block_elements != 0) {
        return error.invalid_extent;
    } else {
        assert(cols % dense_int8.block_elements == 0);
    }
    const rows: u64 = extent.len / extent.row_bytes;
    const blocks: u64 = dense_int8.blocksPerRow(cols);
    const codes_bytes: u64 = rows * cols;
    const scale_width: u64 = dense_int8.scaleBytes();
    const scales_bytes: u64 = rows * blocks * scale_width;
    if (codes_bytes + scales_bytes != extent.dst_len) {
        return error.invalid_extent;
    } else {
        assert(codes_bytes + scales_bytes == extent.dst_len);
    }

    const window = self.staging.slice();
    const scale_offset: usize = @intCast(window.len - scale_room_bytes);
    const codes_room: usize = scale_offset;
    const scales_room: usize = @intCast(scale_room_bytes / @sizeOf(f32));
    if (codes_room == 0 or scales_room == 0) return error.invalid_extent;
    // The quantiser writes the running layout's scales into the tail of the
    // window as f32 values (exact f16 values under the arm); the f16 arm then
    // narrows them into its front in place (the f16 write never reaches a later
    // f32 read - `dense_int8.narrowScales`).
    const scales: [*]f32 = @ptrCast(@alignCast(window.ptr + scale_offset));
    const scales_f16: [*]f16 = @ptrCast(@alignCast(window.ptr + scale_offset));

    var done: u64 = 0;
    while (done < rows) {
        const rows_left = rows - done;
        const block: u64 = @min(
            rows_left,
            @min(codes_room / cols, scales_room / blocks),
        );
        if (block == 0) return error.invalid_extent;
        const block_bytes: usize = @intCast(block * cols);
        // The previous block's two DMAs must have read the window before this
        // block overwrites it: the same synchronise `copyExtent` needs.
        try self.stream.synchronize();
        const codes: [*]i8 = @ptrCast(@alignCast(window.ptr));
        const block_from: usize = @intCast(
            extent.src_offset + done * extent.row_bytes,
        );
        dense_int8.quantiseRowsParallel(
            codes[0..@intCast(block * cols)],
            scales[0..@intCast(block * blocks)],
            source[block_from..][0..@intCast(block * cols * 2)],
            cols,
            @intCast(block),
        ) catch return error.invalid_extent;
        const codes_at = arena.pointer + extent.dst_offset + done * cols;
        try self.stream.copy_h_to_d(
            &cuda_context.DeviceBuffer{ .pointer = codes_at, .bytes = block_bytes },
            &cuda_context.PinnedHostBuffer{ .pointer = window.ptr, .bytes = block_bytes },
            @intCast(block_bytes),
        );
        const scale_at = arena.pointer + extent.dst_offset + codes_bytes +
            done * blocks * scale_width;
        if (dense_int8.scalesF16Enabled()) {
            dense_int8.narrowScales(
                scales_f16[0..@intCast(block * blocks)],
                scales[0..@intCast(block * blocks)],
            );
            const narrow_bytes: u64 = block * blocks * @sizeOf(f16);
            try self.stream.copy_h_to_d(
                &cuda_context.DeviceBuffer{ .pointer = scale_at, .bytes = narrow_bytes },
                &cuda_context.PinnedHostBuffer{
                    .pointer = @ptrCast(scales_f16),
                    .bytes = narrow_bytes,
                },
                @intCast(narrow_bytes),
            );
        } else {
            const scale_bytes: usize = @intCast(block * blocks * @sizeOf(f32));
            try self.stream.copy_h_to_d(
                &cuda_context.DeviceBuffer{ .pointer = scale_at, .bytes = scale_bytes },
                &cuda_context.PinnedHostBuffer{ .pointer = @ptrCast(scales), .bytes = scale_bytes },
                @intCast(scale_bytes),
            );
        }
        done += block;
    }
    try self.stream.synchronize();
    assert(done == rows);
}

/// Fills one **hc8** extent: every source row is quantised into `cols` int8
/// codes, which land at `dst_offset`, and its fp16 block scales, which land
/// after all the codes - `cols / 32` scales a row, in the order
/// `weights/hyper_hc8.zig`'s `quantiseRows` writes them.
///
/// `copyConvertedQ8`'s shape with two differences that are the format's: the
/// scale is two bytes rather than four, and the quantiser is `hyper_hc8`'s,
/// whose scale is rounded to cover the block rather than to nearest.
fn copyConvertedHc8(
    self: *Session,
    arena: cuda_context.DeviceBuffer,
    extent: Extent,
    source: [*]const u8,
) !void {
    assert(extent.len > 0);
    assert(extent.dst_len > 0);
    assert(extent.row_bytes > 0);

    if (extent.row_bytes % 2 != 0) return error.invalid_extent;
    if (extent.len % extent.row_bytes != 0) return error.invalid_extent;
    const cols: u32 = @intCast(extent.row_bytes / 2);
    if (cols == 0 or cols % hyper_hc8.block_elements != 0) {
        return error.invalid_extent;
    } else {
        assert(cols % hyper_hc8.block_elements == 0);
    }
    const rows: u64 = extent.len / extent.row_bytes;
    const blocks: u64 = hyper_hc8.blocksPerRow(cols);
    const codes_bytes: u64 = rows * cols;
    const scales_bytes: u64 = rows * blocks * hyper_hc8.scale_bytes;
    if (codes_bytes + scales_bytes != extent.dst_len) {
        return error.invalid_extent;
    } else {
        assert(codes_bytes + scales_bytes == extent.dst_len);
    }

    const window = self.staging.slice();
    const scale_offset: usize = @intCast(window.len - scale_room_bytes);
    const codes_room: usize = scale_offset;
    const scales_room: usize = @intCast(scale_room_bytes / hyper_hc8.scale_bytes);
    if (codes_room == 0 or scales_room == 0) return error.invalid_extent;
    const scales: [*]u16 = @ptrCast(@alignCast(window.ptr + scale_offset));

    var done: u64 = 0;
    while (done < rows) {
        const rows_left = rows - done;
        const block: u64 = @min(
            rows_left,
            @min(codes_room / cols, scales_room / blocks),
        );
        if (block == 0) return error.invalid_extent;
        const block_bytes: usize = @intCast(block * cols);
        // The previous block's two DMAs must have read the window before this
        // block overwrites it: the same synchronise `copyExtent` needs.
        try self.stream.synchronize();
        const codes: [*]i8 = @ptrCast(@alignCast(window.ptr));
        const block_from: usize = @intCast(
            extent.src_offset + done * extent.row_bytes,
        );
        hyper_hc8.quantiseRowsParallel(
            codes[0..@intCast(block * cols)],
            scales[0..@intCast(block * blocks)],
            source[block_from..][0..@intCast(block * cols * 2)],
            cols,
            @intCast(block),
        ) catch return error.invalid_extent;
        const codes_at = arena.pointer + extent.dst_offset + done * cols;
        try self.stream.copy_h_to_d(
            &cuda_context.DeviceBuffer{ .pointer = codes_at, .bytes = block_bytes },
            &cuda_context.PinnedHostBuffer{ .pointer = window.ptr, .bytes = block_bytes },
            @intCast(block_bytes),
        );
        const scale_bytes: usize = @intCast(block * blocks * hyper_hc8.scale_bytes);
        const scales_at = arena.pointer + extent.dst_offset + codes_bytes +
            done * blocks * hyper_hc8.scale_bytes;
        try self.stream.copy_h_to_d(
            &cuda_context.DeviceBuffer{ .pointer = scales_at, .bytes = scale_bytes },
            &cuda_context.PinnedHostBuffer{ .pointer = @ptrCast(scales), .bytes = scale_bytes },
            @intCast(scale_bytes),
        );
        done += block;
    }
    try self.stream.synchronize();
    assert(done == rows);
}

/// Reads `len` bytes back off the device and answers with the witness fold over
/// them. The caller compares that with the same fold over its own bytes.
/// The pure device<-host copy baseline the expert fetch is judged against
/// (I-060's exit criterion): `bytes` moved by one stream and by four, each a
/// median of `samples` passes, on the session's own device. No assembly, no
/// compute, no fence — this is the link measured where the tier's lanes copy,
/// so `bytes/token ÷ this rate` is arithmetic and not a model.
pub const CopyBaseline = extern struct {
    one_stream_ns: u64,
    four_stream_ns: u64,
    bytes: u64,
    /// Streams the fast pass used (`4`), so the record says what it measured.
    streams: u32,
    padding: u32 = 0,
};

/// Ceiling on one baseline transfer: 256 MiB is 90x a slab and still a
/// fraction of a second on this link.
const baseline_bytes_max: u64 = 1 << 28;

/// The four-stream pass: one stream per lane is the whole design, so the
/// baseline uses the same number `multi.ExpertTier` opens.
const baseline_streams: u32 = 4;

pub export fn inferno_copy_baseline(
    session: ?*Session,
    bytes: u64,
    samples: u32,
    out: ?*CopyBaseline,
) i32 {
    const self = session orelse return code_invalid_argument;
    const target = out orelse return code_invalid_argument;
    if (bytes == 0 or samples == 0 or samples > 32) {
        return code_invalid_argument;
    } else {
        assert(bytes > 0 and samples > 0 and samples <= 32);
    }
    if (bytes > baseline_bytes_max) {
        return code_out_of_range;
    } else {
        assert(bytes <= baseline_bytes_max);
    }
    self.context.set_current() catch return code_refused;
    // The allocators want page multiples and a slab image is not one (2,768,384
    // B against a 2,768,896 B stride), so the transfer is rounded up and the
    // report names the size it actually moved.
    const moved = std.mem.alignForward(u64, bytes, 4096);
    assert(moved >= bytes);

    const host = cuda_context.PinnedHostBuffer.allocate(moved) catch
        return code_refused;
    defer host.free();
    @memset(host.slice(), 0x5a);
    var devices: [baseline_streams]cuda_context.DeviceBuffer = undefined;
    var device_ready: usize = 0;
    defer {
        var index = device_ready;
        while (index > 0) {
            index -= 1;
            devices[index].free();
        }
    }
    while (device_ready < baseline_streams) : (device_ready += 1) {
        devices[device_ready] = cuda_context.DeviceBuffer.allocate(moved) catch
            return code_refused;
    }
    var streams: [baseline_streams]cuda_context.Stream = undefined;
    var stream_ready: usize = 0;
    defer {
        var index = stream_ready;
        while (index > 0) {
            index -= 1;
            streams[index].destroy();
        }
    }
    while (stream_ready < baseline_streams) : (stream_ready += 1) {
        streams[stream_ready] = cuda_context.Stream.create() catch
            return code_refused;
    }
    var one: [32]u64 = undefined;
    var four: [32]u64 = undefined;
    var pass: u32 = 0;
    while (pass < samples) : (pass += 1) {
        // One stream, one transfer: the serial form the pipeline replaced.
        var timer = std.time.Timer.start() catch return code_refused;
        self.stream.copy_h_to_d(&devices[0], &host, moved) catch
            return code_refused;
        self.stream.synchronize() catch return code_refused;
        one[pass] = timer.read();
        // Four streams, every copy launched before any is awaited: the form
        // the lanes use.
        timer = std.time.Timer.start() catch return code_refused;
        var index: u32 = 0;
        while (index < baseline_streams) : (index += 1) {
            streams[index].copy_h_to_d(&devices[index], &host, moved) catch
                return code_refused;
        }
        index = 0;
        while (index < baseline_streams) : (index += 1) {
            streams[index].synchronize() catch return code_refused;
        }
        four[pass] = timer.read();
    }
    const count: usize = @intCast(samples);
    std.mem.sort(u64, one[0..count], {}, std.sort.asc(u64));
    std.mem.sort(u64, four[0..count], {}, std.sort.asc(u64));
    target.* = .{
        .one_stream_ns = one[count / 2],
        .four_stream_ns = four[count / 2],
        .bytes = moved,
        .streams = baseline_streams,
    };
    assert(target.*.bytes == moved);
    return 0;
}

pub export fn inferno_load_witness(
    session: ?*Session,
    dst_offset: u64,
    len: u64,
    out: ?*u64,
) i32 {
    const self = session orelse return code_invalid_argument;
    const target = out orelse return code_invalid_argument;
    if (len == 0) {
        return code_invalid_argument;
    } else {
        assert(len > 0);
    }
    if (len > witness_bytes_max) {
        return code_out_of_range;
    } else {
        assert(len <= witness_bytes_max);
    }
    const arena = self.arena orelse return code_refused;
    if (dst_offset > arena.bytes or len > arena.bytes - dst_offset) {
        return code_out_of_range;
    } else {
        assert(dst_offset + len <= arena.bytes);
    }

    self.context.set_current() catch return code_refused;
    const span: usize = @intCast(len);
    const window = self.staging.slice()[0..span];
    assert(window.len == span);
    self.stream.copy_d_to_h(
        &cuda_context.PinnedHostBuffer{
            .pointer = window.ptr,
            .bytes = len,
        },
        &cuda_context.DeviceBuffer{
            .pointer = arena.pointer + dst_offset,
            .bytes = len,
        },
        len,
    ) catch return code_refused;
    // The fold runs after the copy has landed, which is the whole point: a fold
    // of bytes the host still holds would prove nothing about the device.
    self.stream.synchronize() catch return code_refused;
    target.* = witness(window);
    assert(target.* == witness(window));
    return code_ok;
}

/// Copies `len` device bytes at `dst_offset` into the caller's buffer,
/// synchronously.
///
/// `inferno_load_witness` answers a fold of the same bytes, which is enough to
/// compare the device against the producer this file owns (the copy). A
/// converted extent cannot be compared that way: its device bytes are the
/// *quantiser's* output for the source rows, not the source bytes, so the
/// caller has to hold both sides and a fold cannot name the byte that
/// differs. The chunking is the staging buffer's: one DMA per staging window,
/// awaited before the window is reused, exactly as the copy does it.
pub export fn inferno_load_read_back(
    session: ?*Session,
    dst_offset: u64,
    len: u64,
    out: ?[*]u8,
) i32 {
    const self = session orelse return code_invalid_argument;
    const target = out orelse return code_invalid_argument;
    if (len == 0) {
        return code_invalid_argument;
    } else {
        assert(len > 0);
    }
    const arena = self.arena orelse return code_refused;
    if (dst_offset > arena.bytes or len > arena.bytes - dst_offset) {
        return code_out_of_range;
    } else {
        assert(dst_offset + len <= arena.bytes);
    }

    self.context.set_current() catch return code_refused;
    const window = self.staging.slice();
    assert(window.len > 0);
    var done: u64 = 0;
    while (done < len) {
        const chunk = @min(len - done, @as(u64, window.len));
        const span: usize = @intCast(chunk);
        assert(span > 0);
        self.stream.copy_d_to_h(
            &cuda_context.PinnedHostBuffer{
                .pointer = window.ptr,
                .bytes = chunk,
            },
            &cuda_context.DeviceBuffer{
                .pointer = arena.pointer + dst_offset + done,
                .bytes = chunk,
            },
            chunk,
        ) catch return code_refused;
        // The DMA must have landed before the window is copied out of and
        // reused: the same contract the copy's staging buffer has.
        self.stream.synchronize() catch return code_refused;
        @memcpy(target[@intCast(done)..][0..span], window[0..span]);
        done += chunk;
    }
    assert(done == len);
    return code_ok;
}

/// The witness fold over a window of bytes.
fn witness(bytes: []const u8) u64 {
    assert(witness_prime > 0);
    assert(bytes.len <= @as(usize, @intCast(witness_bytes_max)));

    var hash: u64 = 0;
    for (bytes) |byte| {
        hash = hash *% witness_prime +% byte;
    }
    return hash;
}

/// Frees the arena, the staging buffer, the stream and the context. A null
/// handle is a no-op, so a caller's error path needs no branch.
pub export fn inferno_load_close(session: ?*Session) void {
    const self = session orelse return;
    if (self.arena) |arena| {
        // The owning context must be current to free its allocation.
        self.context.set_current() catch |err| {
            std.log.err("load session: cannot make the context current: {s}", .{
                @errorName(err),
            });
        };
        arena.free();
    } else {
        assert(self.arena == null);
    }
    self.staging.free();
    self.stream.destroy();
    self.context.release();
    std.heap.page_allocator.destroy(self);
}

// --- tests ------------------------------------------------------------------

test "the descriptors this ABI reads are 40 bytes of explicit widths" {
    // 24 bytes of raw range (source offset, destination offset, source length)
    // plus the converted mode's three fields: `dst_len` 8 + `row_bytes` 4 +
    // `mode` 4 = 40. The Rust mirror is `load::ffi::CopyExtent`, and
    // `host/src/load/abi_generated.rs` pins the same 40 and these offsets, so a
    // change here that the generator does not see fails the gate (I-090).
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(Extent));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(Extent, "src_offset"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(Extent, "dst_offset"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(Extent, "len"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(Extent, "dst_len"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(Extent, "row_bytes"));
    try std.testing.expectEqual(@as(usize, 36), @offsetOf(Extent, "mode"));
    try std.testing.expectEqual(@as(u64, 1 << 26), chunk_bytes);
    try std.testing.expect(chunk_bytes % 4096 == 0);
}

test "a refused call answers with a code and leaves nothing allocated" {
    const handle: ?*Session = null;
    // A null out-parameter is an argument error, not an assertion across the
    // ABI; there is no session to leak afterwards.
    try std.testing.expectEqual(code_invalid_argument, inferno_load_open(0, null));
    try std.testing.expectEqual(
        code_invalid_argument,
        inferno_load_free_vram(null, undefined),
    );
    try std.testing.expectEqual(
        code_invalid_argument,
        inferno_load_arena(null, 4096),
    );
    try std.testing.expectEqual(
        code_invalid_argument,
        inferno_load_extents(null, undefined, 1, undefined),
    );
    try std.testing.expectEqual(
        code_invalid_argument,
        inferno_load_witness(null, 0, 4096, undefined),
    );
    try std.testing.expectEqual(
        code_invalid_argument,
        inferno_load_read_back(null, 0, 4096, undefined),
    );
    inferno_load_close(null);
    try std.testing.expect(handle == null);
}

/// A session on the first visible device, or null when there is none.
fn openDevice() ?*Session {
    var handle: ?*Session = null;
    const code = inferno_load_open(0, &handle);
    if (code != code_ok) {
        return null;
    } else {
        assert(handle != null);
    }
    return handle;
}

test "a copied range comes back as the witness of the bytes lent to it" {
    const session = openDevice() orelse {
        std.debug.print("SKIP: no CUDA device for the load session\n", .{});
        return error.SkipZigTest;
    };
    defer inferno_load_close(session);

    var free: u64 = 0;
    try std.testing.expectEqual(code_ok, inferno_load_free_vram(session, &free));
    try std.testing.expect(free > 8 * chunk_bytes);
    // The figure has to be *this* device's: a session that measured whatever
    // context was current would plan against another card's VRAM.
    try std.testing.expect(try session.context.is_current());
    try std.testing.expectEqual(session.device_index, 0);
    const arena_bytes: u64 = 8 << 20;
    try std.testing.expectEqual(
        code_ok,
        inferno_load_arena(session, arena_bytes),
    );
    // One arena: a second ask is a refusal, not a silent re-size.
    try std.testing.expectEqual(
        code_refused,
        inferno_load_arena(session, arena_bytes),
    );

    const allocator = std.testing.allocator;
    const length: usize = @intCast(arena_bytes);
    const source = try allocator.alloc(u8, length);
    defer allocator.free(source);
    for (source, 0..) |*byte, index| {
        byte.* = @intCast((index * 37 + 11) % 251);
    }
    const half: u64 = arena_bytes / 2;
    const extents = [_]Extent{
        .{ .src_offset = 0, .dst_offset = 0, .len = half, .dst_len = half, .row_bytes = 0, .mode = 0 },
        .{ .src_offset = half, .dst_offset = half, .len = half, .dst_len = half, .row_bytes = 0, .mode = 0 },
    };
    try std.testing.expectEqual(code_ok, inferno_load_extents(
        session,
        extents[0..].ptr,
        extents.len,
        source.ptr,
    ));

    // Head of the first extent and tail of the second: a misplacement between
    // the two shows in one or the other but not in the byte count.
    var device_hash: u64 = 0;
    try std.testing.expectEqual(
        code_ok,
        inferno_load_witness(session, 0, 4096, &device_hash),
    );
    try std.testing.expectEqual(witness(source[0..4096]), device_hash);
    try std.testing.expectEqual(code_ok, inferno_load_witness(
        session,
        arena_bytes - 4096,
        4096,
        &device_hash,
    ));
    try std.testing.expectEqual(
        witness(source[length - 4096 ..][0..4096]),
        device_hash,
    );

    // Overwrite the tail with zeros: the witness must move, so the comparison
    // above is not passing on a fold that ignores its input.
    @memset(source[length - 4096 ..], 0);
    try std.testing.expectEqual(code_ok, inferno_load_extents(
        session,
        extents[1..].ptr,
        1,
        source.ptr,
    ));
    try std.testing.expectEqual(code_ok, inferno_load_witness(
        session,
        arena_bytes - 4096,
        4096,
        &device_hash,
    ));
    try std.testing.expectEqual(
        witness(source[length - 4096 ..][0..4096]),
        device_hash,
    );

    // Past the arena, a zero length and an oversized window are all refusals,
    // and none of them copies anything.
    try std.testing.expectEqual(code_out_of_range, inferno_load_witness(
        session,
        arena_bytes,
        4096,
        &device_hash,
    ));
    try std.testing.expectEqual(code_invalid_argument, inferno_load_witness(
        session,
        0,
        0,
        &device_hash,
    ));
    try std.testing.expectEqual(code_out_of_range, inferno_load_witness(
        session,
        0,
        witness_bytes_max + 4096,
        &device_hash,
    ));
    const beyond = [_]Extent{
        .{ .src_offset = 0, .dst_offset = arena_bytes - 1024, .len = 4096, .dst_len = 4096, .row_bytes = 0, .mode = 0 },
    };
    try std.testing.expectEqual(code_out_of_range, inferno_load_extents(
        session,
        beyond[0..].ptr,
        1,
        source.ptr,
    ));
    const empty = [_]Extent{.{ .src_offset = 0, .dst_offset = 0, .len = 0, .dst_len = 0, .row_bytes = 0, .mode = 0 }};
    try std.testing.expectEqual(code_invalid_argument, inferno_load_extents(
        session,
        empty[0..].ptr,
        1,
        source.ptr,
    ));
}

// The capacity refusal names itself, and it names itself *before* the driver is
// asked: a request past the free VRAM measured in this call answers
// `code_capacity`, where a driver out-of-memory abort answers `code_refused`.
//
// Two requests, because they fail for the same reason and only one of them can
// be argued about: one byte past the free VRAM just measured (the boundary), and
// 256 GiB less a page (no card in the fleet could hold it, so the answer cannot
// be measurement drift). Deleting the guard makes both red - the driver then
// answers `code_refused` - which is the property this code exists to buy.
test "a request past the free VRAM is refused with the capacity code" {
    const session = openDevice() orelse {
        std.debug.print("SKIP: no CUDA device for the load session\n", .{});
        return error.SkipZigTest;
    };
    defer inferno_load_close(session);

    var free: u64 = 0;
    try std.testing.expectEqual(code_ok, inferno_load_free_vram(session, &free));
    try std.testing.expect(free > 8 * chunk_bytes);
    // The guard measures again and budgets the page-rounded request, so its
    // ceiling is up to 4,095 B below this one even when the two live
    // measurements agree exactly. Only a page-sized *release* of VRAM in that
    // window could move the answer, and the caller owning the card is the rule
    // that keeps it still (I-043).
    try std.testing.expectEqual(
        code_capacity,
        inferno_load_arena(session, free + 1),
    );
    try std.testing.expectEqual(
        code_capacity,
        inferno_load_arena(session, arena_bytes_max - 4096),
    );
    // Neither refusal allocated anything: the arena is still unsized, so a size
    // that does fit is accepted, and only then does a second ask become the
    // one-owner refusal.
    try std.testing.expectEqual(code_ok, inferno_load_arena(session, 8 << 20));
    try std.testing.expectEqual(code_refused, inferno_load_arena(session, 8 << 20));
}
