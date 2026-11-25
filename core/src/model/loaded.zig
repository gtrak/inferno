//! The real checkpoint's weights bound for the forward pass (I-017c, stage A).
//!
//! Loading belongs to Rust now (`host/src/load/`), and the arena it fills lives
//! inside the Zig device session (`hw/load_session.zig`). This module is the
//! other half of that bridge: it re-walks the manifest with
//! `weights/shard.zig`'s own walk, binds each tensor the forward reads to the
//! arena offset that walk named, and proves that the offsets the loader copied
//! to are exactly those — tensor by tensor, in the walk's order.
//!
//! **One source of offsets.** No byte offset is computed here. The walk visits
//! the tensors in order (`shard.walkRank`), and each visit is matched
//! positionally against the extent list the loader was handed
//! (`shard.collectExtents`, stored on the plan session). A tensor's arena slot
//! is read off that list; the loader's own copy instruction for the same
//! position must name the same destination and the same source range. Two
//! spellings of an offset would make the check a tolerance, so there is one.
//!
//! **What this is today, plainly.** Stage A of the issue: `embed_tokens`
//! (bf16, host-mapped, gather-only) and `lm_head` (bf16, this rank's
//! tensor-parallel row slice) bound and run. That is real inference on real
//! bytes — real dtype, real offsets, real kernel — but it is *not* the model's
//! answer: there are no decoder layers and no final mixer, so the logits below
//! are the head applied to the raw embedding row, without the final RMSNorm.
//! They must be finite and deterministic; they are not a quality statement.
//!
//! **Where the next lane plugs in.** `Binder.add` is the seam: every role the
//! forward reads gets its view there, and `exec.zig`'s forward becomes the only
//! layer loop reading those views (target state invariant 1). Stage B adds the
//! GDN and indexed-attention roles to `add`; nothing else in this file changes.

const std = @import("std");

const cuda_context = @import("../hw/api.zig").cuda_context;
const device = @import("../hw/api.zig").load_session;
const gemv = @import("../kernels/gemv.zig");
const load_api = @import("../weights/load_api.zig");
const manifest = @import("../weights/manifest.zig");
const shard = @import("../weights/shard.zig");

const assert = std.debug.assert;

/// Bytes per BF16 element, the dtype of both tensors this stage binds.
const bf16_bytes: u64 = 2;

/// Return codes, taken from the load boundary rather than restated: one
/// boundary answers with one vocabulary.
pub const code_ok: i32 = load_api.code_ok;
pub const code_invalid_argument: i32 = load_api.code_invalid_argument;
pub const code_out_of_range: i32 = load_api.code_out_of_range;
pub const code_refused: i32 = load_api.code_refused;
/// The arena and the walk disagree about where a tensor lives, or the loader's
/// copy instructions are not the walk's. Never a tolerance: stop and report.
pub const code_offset_mismatch: i32 = 6;
/// A tensor the forward needs is missing, or its dtype or shape is not the one
/// the checkpoint's own header declares.
pub const code_tensor: i32 = 7;
/// A device call or a kernel refused.
pub const code_device: i32 = 8;

/// Everything this module can refuse, as a closed set.
pub const BindError = error{
    NotPlanned,
    NoArena,
    NotCurrent,
    OffsetMismatch,
    CopyMismatch,
    MissingTensor,
    WrongDtype,
    WrongShape,
    OutOfRange,
    Kernel,
    Driver,
};

/// One bf16 device matrix in `nn.Linear` layout: `[rows, cols]`, row-major, a
/// view into the session's arena. `data.bytes` is `rows * cols * 2` exactly,
/// because a view longer than its matrix would let a kernel read the next
/// tensor.
pub const Matrix = struct {
    data: cuda_context.DeviceBuffer,
    rows: u32,
    cols: u32,

    fn check(self: Matrix) void {
        assert(self.rows > 0);
        assert(self.cols > 0);
        assert(self.data.bytes == bytesFor(self.rows, self.cols));
    }
};

/// Bytes one bf16 `[rows, cols]` matrix occupies.
fn bytesFor(rows: u32, cols: u32) u64 {
    assert(rows > 0);
    assert(cols > 0);

    return @as(u64, rows) * cols * bf16_bytes;
}

/// What one head-only pass did, for the caller to report and to hold to the
/// "finite, deterministic, sane magnitude" acceptance without gating on it.
pub const Stats = extern struct {
    rank: u32,
    device_index: u32,
    /// Token ids the pass covered.
    tokens: u32,
    /// Logit rows this rank computed: the vocabulary divided by the ranks.
    rows: u32,
    /// The whole vocabulary, so a reader can see what the slice is a slice of.
    vocab: u32,
    hidden: u32,
    /// First vocabulary row of this rank's `lm_head` slice.
    first_row: u32,
    padding: u32,
    /// Bytes gathered out of the embedding mapping.
    embed_bytes: u64,
    /// Bytes of `lm_head` the kernels read.
    head_bytes: u64,
    elapsed_ns: u64,
};

/// The real checkpoint's weights, bound to one rank's loaded arena.
pub const Model = struct {
    /// The plan session: the manifest, the walk's extent list and the mapping
    /// the gather-only tensors are read out of. Borrowed, not owned.
    plan: *const load_api.Session,
    /// The device session owning the arena. Borrowed, not owned.
    session: *device.Session,
    rank: u32,
    arena: cuda_context.DeviceBuffer,
    /// `[vocab, hidden]` bf16, straight out of the read-only mapping: the
    /// placement keeps the table host-side and the gather is one row.
    embed: []const u8 = &.{},
    /// `[vocab / ranks, hidden]` bf16: this rank's output-row slice.
    head: ?Matrix = null,
    /// First vocabulary row of `head`.
    head_first: u32 = 0,
    vocab: u32,
    hidden: u32,
    /// bf16 `[hidden]`: one activation row.
    x: ?cuda_context.DeviceBuffer = null,
    /// bf16 `[head.rows]`: one logit row.
    y: ?cuda_context.DeviceBuffer = null,
    /// Host side of `x` and of `y`; page-locked so the copies are real DMA.
    x_host: ?cuda_context.PinnedHostBuffer = null,
    y_host: ?cuda_context.PinnedHostBuffer = null,
    kernels: ?gemv.Kernels = null,

    /// Binds this rank's view of the real checkpoint.
    ///
    /// `copies` are the loader's own copy instructions, in the walk's order:
    /// destination offsets as it wrote them, source range as it read it. They
    /// are the evidence that the arena holds what the walk names.
    pub fn open(
        plan: *const load_api.Session,
        session: *device.Session,
        rank: u32,
        copies: []const device.Extent,
    ) !Model {
        assert(rank < shard.rank_count);
        assert(session.arena != null);

        const shards = plan.shards orelse return BindError.NotPlanned;
        const arena = session.arena orelse return BindError.NoArena;
        if (arena.bytes == 0) {
            return BindError.NoArena;
        } else {
            assert(arena.bytes > 0);
        }
        try setCurrent(session);
        const extents = shards.ranks[rank].extents;
        try verifyCopies(extents, copies);
        const config = plan.loaded.manifest.text.config;
        var model = Model{
            .plan = plan,
            .session = session,
            .rank = rank,
            .arena = arena,
            .vocab = config.vocab_size,
            .hidden = config.hidden_size,
        };
        errdefer model.release();
        try model.bind(extents);
        try model.allocate();
        assert(model.head != null);
        return model;
    }

    /// Frees the buffers and the kernel module. The arena belongs to the load
    /// session and is not touched here.
    pub fn deinit(self: *Model) void {
        assert(self.session.arena != null);
        assert(self.head != null);

        self.release();
        self.head = null;
    }

    /// Walks the manifest and binds every tensor stage A reads, asserting that
    /// each visit is the extent at the same position.
    fn bind(self: *Model, extents: []const shard.Extent) !void {
        assert(extents.len > 0);
        assert(self.vocab > 0);

        const shards = self.plan.shards orelse return BindError.NotPlanned;
        var binder = Binder{
            .model = self,
            .extents = extents,
            .hot_slabs = shards.ranks[self.rank].placement.hot_slab_count,
        };
        try shard.walkRank(
            &self.plan.loaded.manifest,
            self.rank,
            binder.sink(),
        );
        if (binder.next != extents.len) {
            std.debug.print(
                "loaded: the walk visited {d} copied tensors, the plan " ++
                    "named {d}\n",
                .{ binder.next, extents.len },
            );
            return BindError.OffsetMismatch;
        } else {
            assert(binder.next == extents.len);
        }
        if (self.embed.len == 0) {
            return BindError.MissingTensor;
        } else {
            assert(self.embed.len > 0);
        }
        const head = self.head orelse return BindError.MissingTensor;
        head.check();
        assert(self.head_first + head.rows <= self.vocab);
    }

    /// The device buffers one head-only pass needs, and the kernel module.
    fn allocate(self: *Model) !void {
        assert(self.hidden > 0);
        assert(self.head != null);

        const head = self.head.?;
        self.kernels = gemv.Kernels.load() catch return BindError.Kernel;
        errdefer self.release();
        const x_bytes = alignTo4096(@as(u64, self.hidden) * bf16_bytes);
        // One logit row, not the matrix: `gemv_bf16` writes `n` bf16 values.
        const y_bytes = alignTo4096(@as(u64, head.rows) * bf16_bytes);
        self.x = cuda_context.DeviceBuffer.allocate(x_bytes) catch
            return BindError.Driver;
        self.y = cuda_context.DeviceBuffer.allocate(y_bytes) catch
            return BindError.Driver;
        self.x_host = cuda_context.PinnedHostBuffer.allocate(x_bytes) catch
            return BindError.Driver;
        self.y_host = cuda_context.PinnedHostBuffer.allocate(y_bytes) catch
            return BindError.Driver;
        assert(self.y.?.bytes >= @as(u64, head.rows) * bf16_bytes);
        assert(self.x.?.bytes >= @as(u64, self.hidden) * bf16_bytes);
    }

    /// One head-only pass: gather every id's embedding row, project it through
    /// this rank's `lm_head` slice, and write the logits as f32.
    ///
    /// `out` is `[ids.len][head.rows]` row-major: token `t`'s logits for
    /// vocabulary rows `head_first .. head_first + head.rows`.
    pub fn runHead(
        self: *Model,
        ids: []const u32,
        out: []f32,
        stats: *Stats,
    ) !void {
        const head = self.head orelse return BindError.MissingTensor;
        assert(ids.len > 0);
        assert(out.len >= ids.len * head.rows);

        try setCurrent(self.session);
        const rows: usize = @intCast(head.rows);
        var timer = std.time.Timer.start() catch return BindError.Driver;
        var gathered: u64 = 0;
        for (ids, 0..) |id, token| {
            const row = embeddingRow(self.embed, id, self.hidden) orelse
                return BindError.OutOfRange;
            gathered += row.len;
            try self.projectRow(row, out[token * rows ..][0..rows]);
        }
        stats.* = .{
            .rank = self.rank,
            .device_index = self.session.device_index,
            .tokens = @intCast(ids.len),
            .rows = head.rows,
            .vocab = self.vocab,
            .hidden = self.hidden,
            .first_row = self.head_first,
            .padding = 0,
            .embed_bytes = gathered,
            .head_bytes = head.data.bytes * ids.len,
            .elapsed_ns = timer.read(),
        };
        assert(stats.tokens == ids.len);
        assert(stats.rows == head.rows);
    }

    /// One activation row through the head: upload, `gemv_bf16`, read back, and
    /// widen the kernel's bf16 outputs to f32 (exact: bf16 is the high half of
    /// f32, so no value changes here).
    fn projectRow(self: *Model, row: []const u8, out: []f32) !void {
        const head = self.head orelse return BindError.MissingTensor;
        const x = self.x orelse return BindError.MissingTensor;
        const y = self.y orelse return BindError.MissingTensor;
        const x_host = self.x_host orelse return BindError.MissingTensor;
        const y_host = self.y_host orelse return BindError.MissingTensor;
        const kernels = &(self.kernels orelse return BindError.MissingTensor);
        assert(row.len == @as(u64, self.hidden) * bf16_bytes);
        assert(out.len == head.rows);

        const width: u64 = @intCast(row.len);
        const window = x_host.slice();
        @memcpy(window[0..row.len], row);
        const stream = &self.session.stream;
        stream.copy_h_to_d(&x, &x_host, width) catch return BindError.Driver;
        gemv.launchGemvBf16(
            kernels,
            stream,
            &head.data,
            &x,
            &y,
            head.rows,
            self.hidden,
        ) catch return BindError.Kernel;
        const bytes = @as(u64, head.rows) * bf16_bytes;
        stream.copy_d_to_h(&y_host, &y, bytes) catch return BindError.Driver;
        stream.synchronize() catch return BindError.Driver;
        toF32(out, y_host.slice()[0..@intCast(bytes)]);
        assert(out.len == head.rows);
    }

    /// Releases whatever `allocate` may have built, in reverse order. Every
    /// field it touches is an optional, so a half-built model is safe.
    fn release(self: *Model) void {
        assert(@sizeOf(Model) > 0);
        assert(self.vocab > 0);

        if (self.kernels) |*kernels| {
            gemv.Kernels.unload(kernels);
            self.kernels = null;
        } else {
            assert(self.kernels == null);
        }
        if (self.y_host) |buffer| {
            buffer.free();
            self.y_host = null;
        } else {
            assert(self.y_host == null);
        }
        if (self.x_host) |buffer| {
            buffer.free();
            self.x_host = null;
        } else {
            assert(self.x_host == null);
        }
        if (self.y) |buffer| {
            buffer.free();
            self.y = null;
        } else {
            assert(self.y == null);
        }
        if (self.x) |buffer| {
            buffer.free();
            self.x = null;
        } else {
            assert(self.x == null);
        }
    }
};

/// The walk's sink: one visit per tensor, matched to the extent at the same
/// position, and a view built for the roles stage A reads.
const Binder = struct {
    model: *Model,
    extents: []const shard.Extent,
    /// Slabs the placement kept on the device. The walk also visits the cold
    /// ones, which have no arena slot and therefore no extent.
    hot_slabs: u32,
    next: u64 = 0,

    fn sink(self: *Binder) shard.Sink {
        assert(self.extents.len > 0);
        assert(@intFromPtr(self) != 0);

        return .{ .user = @ptrCast(self), .add = add };
    }

    fn add(user: *anyopaque, item: shard.Item) anyerror!void {
        assert(@intFromPtr(user) != 0);
        assert(item.rows > 0);

        const self: *Binder = @ptrCast(@alignCast(user));
        if (item.storage == .device_slab and item.slab >= self.hot_slabs) {
            // Cold: the tier holds it, the arena has no slot for it. This is
            // the same skip `shard.collectExtents` applies, and the only rule
            // in this file that is not a lookup.
            return;
        } else {
            assert(item.storage != .device_slab or item.slab < self.hot_slabs);
        }
        if (item.storage == .mapping) {
            try self.bindMapping(item);
        } else {
            try self.bindExtent(item);
        }
    }

    /// A gather-only tensor: its bytes come from the plan session's mapping,
    /// and the walk's ref is the only statement of where they are.
    fn bindMapping(self: *Binder, item: shard.Item) !void {
        assert(item.storage == .mapping);
        assert(item.first_row == 0);

        if (item.role == .embed_tokens) {
            const bytes = self.model.plan.loaded.tensorBytes(item.ref);
            try checkTensor(item.ref, self.model.vocab, self.model.hidden);
            self.model.embed = bytes;
        } else {
            assert(item.role != .embed_tokens);
        }
    }

    /// A device tensor: the extent at this position is the walk's own statement
    /// of where the loader put it, so every field of the two must agree.
    fn bindExtent(self: *Binder, item: shard.Item) !void {
        assert(item.role != .embed_tokens or item.storage != .mapping);
        assert(item.rows > 0);

        if (self.next >= self.extents.len) {
            return BindError.OffsetMismatch;
        } else {
            assert(self.next < self.extents.len);
        }
        const extent = self.extents[@intCast(self.next)];
        const row_bytes = shard.rowBytes(item.ref);
        if (!sameVisit(item, extent)) {
            reportVisit(item, extent, self.next);
            return BindError.OffsetMismatch;
        } else {
            assert(extent.rows * row_bytes == item.rows * row_bytes);
        }
        if (item.role == .lm_head) {
            try self.bindHead(item, extent);
        } else {
            assert(item.role != .lm_head or extent.role != .lm_head);
        }
        self.next += 1;
        assert(self.next <= self.extents.len);
    }

    /// `lm_head`, tensor parallel: this rank's rows, in the arena at the slot
    /// the walk named.
    fn bindHead(self: *Binder, item: shard.Item, extent: shard.Extent) !void {
        assert(item.role == .lm_head);
        assert(item.layer == null);

        const model = self.model;
        const row_bytes = shard.rowBytes(item.ref);
        try checkTensor(item.ref, model.vocab, model.hidden);
        const per_rank = model.vocab / shard.rank_count;
        if (item.rows != per_rank or
            item.first_row != @as(u64, per_rank) * model.rank)
        {
            return BindError.WrongShape;
        } else {
            assert(item.rows == per_rank);
        }
        model.head = .{
            .data = viewOf(model.arena, extent.slot, item.rows * row_bytes),
            .rows = @intCast(item.rows),
            .cols = model.hidden,
        };
        model.head_first = @intCast(item.first_row);
    }
};

/// True when one walk visit and one extent describe the same bytes.
fn sameVisit(item: shard.Item, extent: shard.Extent) bool {
    assert(item.rows > 0);
    assert(extent.rows > 0);

    if (extent.role != item.role or extent.layer != item.layer) {
        return false;
    } else {
        assert(extent.role == item.role);
    }
    if (extent.first_row != item.first_row or extent.rows != item.rows) {
        return false;
    } else {
        assert(extent.rows == item.rows);
    }
    if (extent.slab != item.slab) {
        return false;
    } else {
        assert(extent.slab == item.slab);
    }
    assert(extent.ref.byte_len == item.ref.byte_len);
    return extent.ref.file_offset == item.ref.file_offset;
}

/// Prints the two visits that disagreed, so a stop names the tensor.
fn reportVisit(item: shard.Item, extent: shard.Extent, index: u64) void {
    assert(index < std.math.maxInt(u32));
    assert(item.rows > 0);

    std.debug.print(
        "loaded: walk says {s} layer {any} rows {d} at file offset {d}; " ++
            "extent {d} says {s} layer {any} rows {d} at {d}\n",
        .{
            @tagName(item.role),
            item.layer,
            item.rows,
            item.ref.file_offset,
            index,
            @tagName(extent.role),
            extent.layer,
            extent.rows,
            extent.ref.file_offset,
        },
    );
}

/// Binds one tensor's dtype and full shape against the checkpoint's own header,
/// so a matrix view can never be built for the wrong dtype.
fn checkTensor(ref: manifest.TensorRef, rows: u32, cols: u32) !void {
    assert(rows > 0);
    assert(cols > 0);

    if (ref.dtype != .bf16) {
        return BindError.WrongDtype;
    } else {
        assert(ref.dtype == .bf16);
    }
    if (ref.dims.rank != 2 or ref.dims.values[0] != rows or
        ref.dims.values[1] != cols)
    {
        return BindError.WrongShape;
    } else {
        assert(ref.dims.values[1] == cols);
    }
    if (ref.byte_len != bytesFor(rows, cols)) {
        return BindError.WrongShape;
    } else {
        assert(ref.byte_len == bytesFor(rows, cols));
    }
}

/// The loader's copy instructions must be the walk's extents, position for
/// position: same source byte range, same destination slot.
fn verifyCopies(
    extents: []const shard.Extent,
    copies: []const device.Extent,
) !void {
    assert(extents.len > 0);
    assert(extents.len <= std.math.maxInt(u32));

    if (copies.len != extents.len) {
        std.debug.print(
            "loaded: the loader issued {d} copies, the walk named {d}\n",
            .{ copies.len, extents.len },
        );
        return BindError.CopyMismatch;
    } else {
        assert(copies.len == extents.len);
    }
    for (extents, copies, 0..) |extent, copy, index| {
        const row_bytes = shard.rowBytes(extent.ref);
        const source = extent.ref.file_offset + extent.first_row * row_bytes;
        const bytes = extent.rows * row_bytes;
        if (copy.dst_offset != extent.slot or copy.src_offset != source or
            copy.len != bytes)
        {
            std.debug.print(
                "loaded: copy {d} wrote {d}+{d} from {d}; the walk says " ++
                    "{s} layer {any} slot {d}+{d} from {d}\n",
                .{
                    index,
                    copy.dst_offset,
                    copy.len,
                    copy.src_offset,
                    @tagName(extent.role),
                    extent.layer,
                    extent.slot,
                    bytes,
                    source,
                },
            );
            return BindError.CopyMismatch;
        } else {
            assert(copy.dst_offset == extent.slot);
        }
    }
}

/// A sub-view of the arena: `bytes` at `offset`, checked inside it and on the
/// 16-byte boundary every bf16 weight buffer must sit on.
fn viewOf(
    arena: cuda_context.DeviceBuffer,
    offset: u64,
    bytes: u64,
) cuda_context.DeviceBuffer {
    assert(bytes > 0);
    assert(offset % 16 == 0);

    if (offset + bytes > arena.bytes) {
        @panic("loaded: an extent lies outside the arena");
    } else {
        assert(offset + bytes <= arena.bytes);
    }
    const view: cuda_context.DeviceBuffer = .{
        .pointer = arena.pointer + offset,
        .bytes = bytes,
    };
    assert(view.bytes == bytes);
    return view;
}

/// Makes the arena's context current, so every call below names one device.
fn setCurrent(session: *device.Session) !void {
    assert(session.arena != null);
    assert(session.device_index < 64);

    session.context.set_current() catch return BindError.Driver;
    const current = session.context.is_current() catch return BindError.Driver;
    if (!current) {
        return BindError.NotCurrent;
    } else {
        assert(current);
    }
}

/// Rounds a byte count up to the allocation granularity the driver demands.
fn alignTo4096(bytes: u64) u64 {
    assert(bytes > 0);
    assert(@sizeOf(u64) == 8);

    const granularity: u64 = 4096;
    const aligned = std.mem.alignForward(u64, bytes, granularity);
    assert(aligned % granularity == 0);
    return aligned;
}

/// The row-slice arithmetic every embedding gather applies: null when the id is
/// past the table or the table is shorter than its shape claims.
fn embeddingRow(table: []const u8, id: u32, width: u32) ?[]const u8 {
    assert(width > 0);
    assert(width <= std.math.maxInt(u32) / 4);

    const row_bytes = @as(u64, width) * bf16_bytes;
    const start = @as(u64, id) * row_bytes;
    if (start + row_bytes > table.len) {
        return null;
    } else {
        assert(start + row_bytes <= table.len);
    }
    const at: usize = @intCast(start);
    const span: usize = @intCast(row_bytes);
    return table[at..][0..span];
}

/// BF16 bytes to f32 values. Exact: bf16 is the high half of an f32, so this
/// widens and never rounds — the only rounding in the path is the kernel's own
/// bf16 output, which is what the checkpoint's dtype asks for.
fn toF32(out: []f32, bytes: []const u8) void {
    assert(out.len * bf16_bytes == bytes.len);
    assert(bytes.len % bf16_bytes == 0);

    for (out, 0..) |*value, index| {
        const at = index * bf16_bytes;
        const word = std.mem.readInt(u16, bytes[at..][0..2], .little);
        value.* = bf16ToF32(word);
    }
    assert(out.len * bf16_bytes == bytes.len);
}

/// One bf16 bit pattern as f32.
fn bf16ToF32(word: u16) f32 {
    assert(@sizeOf(u16) == 2);
    assert(@sizeOf(u32) == 4);

    const bits: u32 = @as(u32, word) << 16;
    const value: f32 = @bitCast(bits);
    assert(@sizeOf(f32) == 4);
    return value;
}

// --- the C ABI --------------------------------------------------------------

/// Opens the real checkpoint's model on one rank: `plan` is the session
/// `inferno_plan_open` built (manifest plus the walk's extents), `session` the
/// device session `inferno_load_open` built and the loader filled.
///
/// `copies` are the loader's copy instructions, in the walk's order.
pub export fn inferno_model_open_loaded(
    plan: ?*const load_api.Session,
    session: ?*device.Session,
    rank: u32,
    copies: ?[*]const device.Extent,
    count: u64,
    out: ?*?*Model,
) i32 {
    const target = out orelse return code_invalid_argument;
    target.* = null;
    const plan_session = plan orelse return code_invalid_argument;
    const device_session = session orelse return code_invalid_argument;
    const records = copies orelse return code_invalid_argument;
    if (count == 0 or count > std.math.maxInt(u32)) {
        return code_out_of_range;
    } else {
        assert(count > 0);
    }
    if (rank >= shard.rank_count) {
        return code_out_of_range;
    } else {
        assert(rank < shard.rank_count);
    }
    const handle = std.heap.page_allocator.create(Model) catch
        return code_refused;
    handle.* = Model.open(
        plan_session,
        device_session,
        rank,
        records[0..@intCast(count)],
    ) catch |err| {
        std.debug.print(
            "inferno_model_open_loaded: {s}\n",
            .{@errorName(err)},
        );
        std.heap.page_allocator.destroy(handle);
        return codeFor(err);
    };
    target.* = handle;
    assert(target.* != null);
    return code_ok;
}

/// Frees a model from `inferno_model_open_loaded`. A null handle is a no-op.
pub export fn inferno_model_close_loaded(model: ?*Model) void {
    const self = model orelse return;
    self.deinit();
    std.heap.page_allocator.destroy(self);
}

/// Runs the head over `count` token ids and writes `[count][rows]` f32 logits.
/// `capacity` is bytes; a short buffer is refused, never truncated.
pub export fn inferno_model_logits_loaded(
    model: ?*Model,
    ids: ?[*]const u32,
    count: u32,
    out: ?[*]f32,
    capacity: u64,
    stats: ?*Stats,
) i32 {
    const self = model orelse return code_invalid_argument;
    const target = out orelse return code_invalid_argument;
    const summary = stats orelse return code_invalid_argument;
    const source = ids orelse return code_invalid_argument;
    const head = self.head orelse return code_refused;
    if (count == 0) {
        return code_invalid_argument;
    } else {
        assert(count > 0);
    }
    const values: u64 = @as(u64, count) * head.rows;
    if (capacity < values * @sizeOf(f32)) {
        return code_out_of_range;
    } else {
        assert(capacity >= values * @sizeOf(f32));
    }
    const f32_count: usize = @intCast(values);
    self.runHead(source[0..count], target[0..f32_count], summary) catch |err| {
        std.debug.print(
            "inferno_model_logits_loaded: {s}\n",
            .{@errorName(err)},
        );
        return codeFor(err);
    };
    return code_ok;
}

/// The ABI's answer for one refusal: a code, never a panic.
fn codeFor(err: anyerror) i32 {
    assert(err != error.NoError);
    assert(@sizeOf(i32) == 4);

    return switch (err) {
        BindError.OutOfRange => code_out_of_range,
        BindError.NotPlanned, BindError.NoArena => code_refused,
        BindError.OffsetMismatch,
        BindError.CopyMismatch,
        => code_offset_mismatch,
        BindError.MissingTensor => code_tensor,
        BindError.WrongDtype => code_tensor,
        BindError.WrongShape => code_tensor,
        BindError.NotCurrent => code_device,
        BindError.Kernel => code_device,
        BindError.Driver => code_device,
        else => code_device,
    };
}

// --- tests ------------------------------------------------------------------

test "a bf16 bit pattern widens to f32 exactly" {
    try std.testing.expectEqual(@as(f32, 1.0), bf16ToF32(0x3F80));
    try std.testing.expectEqual(@as(f32, -2.0), bf16ToF32(0xC000));
    try std.testing.expectEqual(@as(f32, 0.0), bf16ToF32(0x0000));
    // A whole row through the same path the head uses: 1.0 and then 2.5.
    var bytes: [4]u8 = undefined;
    std.mem.writeInt(u16, bytes[0..2], 0x3F80, .little);
    std.mem.writeInt(u16, bytes[2..4], 0x4020, .little);
    var values: [2]f32 = undefined;
    toF32(values[0..], bytes[0..]);
    try std.testing.expectEqual(@as(f32, 1.0), values[0]);
    try std.testing.expectEqual(@as(f32, 2.5), values[1]);
}

test "the copy check agrees on a matching list and refuses a shifted slot" {
    const extents = [_]shard.Extent{
        fakeExtent(.lm_head, 0, 4, 0, 16384),
        fakeExtent(.q_proj, 7, 8, 1024, 49152),
    };
    // row_bytes is 32: a fake `[rows, 16]` bf16 tensor.
    const copies = [_]device.Extent{
        .{ .src_offset = 16384, .dst_offset = 0, .len = 128 },
        .{ .src_offset = 49152, .dst_offset = 1024, .len = 256 },
    };
    try verifyCopies(extents[0..], copies[0..]);

    // One byte of destination drift is a finding, not a tolerance.
    const shifted = [_]device.Extent{
        copies[0],
        .{ .src_offset = copies[1].src_offset, .dst_offset = 1025, .len = 256 },
    };
    try std.testing.expectError(
        BindError.CopyMismatch,
        verifyCopies(extents[0..], shifted[0..]),
    );
    // A short copy: the byte total alone would not catch it.
    const short = [_]device.Extent{
        .{ .src_offset = copies[0].src_offset, .dst_offset = 0, .len = 64 },
        copies[1],
    };
    try std.testing.expectError(
        BindError.CopyMismatch,
        verifyCopies(extents[0..], short[0..]),
    );
    // A source range that names another tensor.
    const other = [_]device.Extent{
        .{ .src_offset = 8192, .dst_offset = 0, .len = 128 },
        copies[1],
    };
    try std.testing.expectError(
        BindError.CopyMismatch,
        verifyCopies(extents[0..], other[0..]),
    );
    // And a loader that copied every byte but one record.
    try std.testing.expectError(
        BindError.CopyMismatch,
        verifyCopies(extents[0..], copies[0..1]),
    );
}

/// An extent of a made-up bf16 `[16, 16]` tensor at `file_offset`.
fn fakeExtent(
    role: manifest.Role,
    layer: u32,
    rows: u64,
    slot: u64,
    file_offset: u64,
) shard.Extent {
    assert(rows > 0);
    assert(file_offset > 0);

    const ref = manifest.TensorRef{
        .dtype = .bf16,
        .dims = .{ .values = .{ 16, 16, 0, 0, 0 }, .rank = 2 },
        .file_index = 0,
        .file_offset = file_offset,
        .byte_len = 16 * 16 * bf16_bytes,
    };
    const extent = shard.Extent{
        .ref = ref,
        .role = role,
        .layer = layer,
        .first_row = 0,
        .rows = rows,
        .slot = slot,
    };
    assert(extent.role == role);
    return extent;
}

test "an embedding row is the id-th bf16 row and nothing else" {
    // Three rows of four bf16 values, each row a distinguishable pattern.
    var table: [3 * 4 * 2]u8 = undefined;
    for (0..3) |row| {
        for (0..4) |column| {
            const at = (row * 4 + column) * 2;
            const word: u16 = @intCast(0x3F80 + row);
            std.mem.writeInt(u16, table[at..][0..2], word, .little);
        }
    }
    const row_bytes: usize = @intCast(4 * bf16_bytes);
    const row = embeddingRow(table[0..], 1, 4) orelse {
        return error.NoRow;
    };
    try std.testing.expectEqual(row_bytes, row.len);
    try std.testing.expectEqualSlices(
        u8,
        table[row_bytes..][0..row_bytes],
        row,
    );
    // Past the last row, and a table one row short of its declared shape.
    try std.testing.expect(embeddingRow(table[0..], 3, 4) == null);
    const short = table[0 .. table.len - 8];
    try std.testing.expect(embeddingRow(short, 2, 4) == null);
}
