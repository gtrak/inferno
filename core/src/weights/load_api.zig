//! The load pipeline seen from Rust (I-038, pass 1a).
//!
//! Rust is taking over the mappings, the production parse, the load ordering,
//! the H2D pacing and the read-back verification. What it must never own is a
//! number: the placement algebra is `mem/placement.zig`'s (the kernels' own
//! contract) and the walk that turns the typed checkpoint into per-rank byte
//! ranges is `weights/shard.zig`'s. This file is the seam between them, and it
//! does one thing — it runs that walk once and hands Rust the result as plain
//! records.
//!
//! Three rules, and each one is why something below has the shape it has:
//!
//! * **No panic crosses the ABI.** Every export answers with a code, and a null
//!   handle is an argument error, not an assertion (plan.md §8 rule 1b).
//! * **No pointer into this file's memory outlives the call.** Records are
//!   copied into the caller's buffer, so the caller's mapping lifetime and this
//!   session's lifetime are independent.
//! * **Nothing here re-derives a size.** Every number in a record is read
//!   straight off `placement`/`shard`, including the alignment and the slab
//!   stride, so the two sizing formulas bug class #1 was about cannot drift
//!   across the language boundary.
//!
//! The plan is built from the caller's measured free VRAM, never from a default:
//! a rank whose entry is zero is measured here (the same `shard.Devices` the
//! load itself uses), so "0" cannot be confused with "a small card".
//!
//! These exports are the **CPU side** and are named `inferno_plan_*` on
//! purpose: `inferno_load_*` is reserved for the device session that owns the
//! arena and takes the borrowed byte range in pass 1b, and one function name
//! cannot mean two things across the boundary.

const std = @import("std");

const cuda_context = @import("../hw/api.zig").cuda_context;
const cuda_driver = @import("../hw/api.zig").cuda_driver;
const dense_fp8 = @import("dense_fp8.zig");
const dense_int8 = @import("dense_int8.zig");
const hyper_hc8 = @import("hyper_hc8.zig");
const device = @import("../hw/api.zig").load_session;
const manifest = @import("manifest.zig");
const module_reserve = @import("../mem/module_reserve.zig");
const placement = @import("../mem/placement.zig");
const shard = @import("shard.zig");

const assert = std.debug.assert;

/// Return codes. The ones the device session also answers
/// (`hw/load_session.zig`) are taken from it rather than restated: one boundary
/// answers with one vocabulary, so the Rust client has a single error enum and
/// `code_no_devices` means "skip this machine" wherever it is seen.
/// `code_refused` is the capacity refusal: it is reported before anything is
/// allocated or copied.
pub const code_ok: i32 = device.code_ok;
pub const code_invalid_argument: i32 = device.code_invalid_argument;
pub const code_out_of_range: i32 = device.code_out_of_range;
pub const code_no_checkpoint: i32 = 3;
pub const code_refused: i32 = device.code_refused;
/// `model/loaded.zig`'s tensor code, restated here so a tensor that cannot be
/// converted answers with the vocabulary the Rust client already maps rather
/// than with a new number nobody handles.
pub const code_tensor: i32 = 7;
/// Fewer devices than ranks: the caller skips rather than fails a machine that
/// is not this one.
pub const code_no_devices: i32 = device.code_no_devices;

/// `Item.layer` for a tensor that belongs to no layer.
pub const no_layer: i32 = -1;

/// Ranks this engine plans for. Answered rather than assumed: the Rust side
/// has no second copy of this number.
pub export fn inferno_plan_rank_count() u32 {
    assert(shard.rank_count > 0);
    assert(shard.rank_count <= cuda_device_count_max());
    return shard.rank_count;
}

/// `cuda_driver.device_count_max`, without putting a CUDA name in this file's
/// own right: `hw/` is the only place that names the driver.
fn cuda_device_count_max() u32 {
    assert(cuda_driver.device_count_max > 0);
    return cuda_driver.device_count_max;
}

/// One weights file of the checkpoint, in the order `file_index` refers to.
///
/// `name` points into the session and lives exactly as long as it does; it is
/// the file's own name, not the joined path, because Rust owns the directory.
pub const inferno_load_file = extern struct {
    name: [*]const u8,
    name_bytes: u64,
    /// Size of the file on disk.
    file_bytes: u64,
    /// Length of the JSON header, excluding its 8 byte prefix.
    header_bytes: u64,
    /// Offset of the first tensor byte: the prefix plus the header.
    data_start: u64,
    /// 1 when the header's data section is fully on disk.
    data_complete: u8,
    padding: [7]u8,
};

/// One rank's placement decision, as data.
///
/// This is `placement.RankPlacement` plus the arena arithmetic `shard` did for
/// that rank. Rust decides *what* to load and *when*; every byte count here is
/// answered by Zig.
pub const inferno_rank_plan = extern struct {
    rank: u32,
    /// Slabs this rank keeps on the device.
    hot_slabs: u32,
    /// Slabs that live in the host tier instead.
    cold_slabs: u32,
    /// Slabs this rank owns, hot and cold.
    slab_count: u32,
    context_tokens: u32,
    /// `placement.DenseMode`'s code: 0 TP=4, 1 replica. One number for the
    /// whole run, reported per rank so a caller cannot read a plan without it.
    dense_mode: u32,
    /// Free VRAM the decision was made against (measured or supplied).
    vram_bytes: u64,
    /// Free VRAM left once the decision is applied: `vram - device_bytes`.
    headroom_bytes: u64,
    /// Weights this rank holds on the device, hot slabs included.
    weights_bytes: u64,
    /// The part of `weights_bytes` that cannot move.
    fixed_bytes: u64,
    /// Bytes this rank gathers out of the read-only mapping instead.
    mapping_bytes: u64,
    /// Bytes of one shipped expert slab.
    slab_bytes: u64,
    /// Bytes one slab occupies in an arena.
    slab_stride_bytes: u64,
    kv_bytes: u64,
    state_bytes: u64,
    /// Pinned host bytes the cold slabs need.
    tier_bytes: u64,
    /// Bytes of this rank's device arena: fixed region plus hot slabs.
    arena_bytes: u64,
    /// Bytes of that arena a copy actually writes.
    resident_bytes: u64,
    /// Byte ranges this rank copies.
    extents: u64,
    /// Alignment of one tensor inside the arena.
    alignment_bytes: u64,
    /// Page size the fixed region is rounded to.
    page_bytes: u64,
};

/// The checkpoint totals the report prints, once for all ranks.
pub const inferno_load_total = extern struct {
    rank_count: u32,
    files: u32,
    context_tokens: u32,
    /// Slabs one rank owns.
    slab_count: u32,
    /// Tensor payload of the whole checkpoint.
    tensor_bytes: u64,
    /// One rank's device set: one copy of every text tensor in TP mode, plus
    /// the replicated dense copies in replica mode.
    device_bytes_checkpoint: u64,
    /// One copy of every gather-only tensor, shared by the mappings.
    mapping_bytes_checkpoint: u64,
    /// Bytes the engine does not load (MTP head, vision tower).
    deferred_bytes: u64,
    /// Shipped slab bytes, against the planned requant.
    slab_bytes: u64,
    slab_bytes_planned: u64,
    /// Bytes one slab occupies in an arena.
    slab_stride_bytes: u64,
};

/// One byte range this rank copies into its arena.
///
/// `file_offset` is absolute inside the file and is where the extent starts;
/// `rows * (byte_len / rows) == byte_len` by construction, and
/// `file_offset == tensor.file_offset + first_row * row_bytes`, which is what
/// lets the Rust parser prove the range against its own parse of the header.
pub const inferno_load_extent = extern struct {
    /// Offset inside the rank's device arena.
    slot: u64,
    /// Absolute offset of the first byte inside its file.
    file_offset: u64,
    /// Bytes this extent covers.
    byte_len: u64,
    /// First row of the tensor this rank opens.
    first_row: u64,
    /// Rows of the tensor this extent covers.
    rows: u64,
    file_index: u32,
    /// Expert slab, or `shard.no_slab`.
    slab: u32,
    /// `manifest.Role`, as its tag value.
    role: u32,
    /// Layer the tensor belongs to, or `no_layer`.
    layer: i32,
    /// Bytes of `slot` this extent occupies on the device. Equal to `byte_len`
    /// for a raw extent; E4M3 codes plus FP32 scales for a converted one, which
    /// is how a converted tensor's device range is smaller than its source.
    slot_bytes: u64,
    /// `shard.ExtentMode`: raw bytes or the dense-E4M3 conversion.
    mode: u32,
    /// Explicit padding: the record stays 8-byte aligned.
    padding: u32,
};

/// One built plan and the typed checkpoint behind it.
pub const Session = struct {
    allocator: std.heap.DebugAllocator(.{}) = .{},
    arena: std.heap.ArenaAllocator = undefined,
    loaded: manifest.Loaded = undefined,
    /// True once `loaded` is a live checkpoint; `loaded` is `undefined`
    /// before that, so this is what the accessors test.
    mapped: bool = false,
    shards: ?*shard.Shards = null,
    context_tokens: u32 = 0,
    /// The dense placement every rank's plan was sized for; `plan_build` takes
    /// it from the caller and the plan reports it back.
    dense_mode: placement.DenseMode = .tensor_parallel,
    directory_bytes: u32 = 0,
};

/// Typed every weights file under `directory` and holds them mapped until
/// `inferno_plan_close`. The plan is a second call because the free VRAM is the
/// caller's measurement, not this file's assumption.
pub export fn inferno_plan_open(
    directory: [*]const u8,
    length: u32,
    context_tokens: u32,
    out: ?*?*Session,
) i32 {
    if (out == null) {
        return code_invalid_argument;
    } else {
        assert(out != null);
    }
    out.?.* = null;
    if (length == 0 or context_tokens == 0) {
        return code_invalid_argument;
    } else {
        assert(length > 0 and context_tokens > 0);
    }
    if (@intFromPtr(directory) == 0) {
        return code_invalid_argument;
    } else {
        assert(@intFromPtr(directory) != 0);
    }

    const session = std.heap.page_allocator.create(Session) catch {
        return code_refused;
    };
    session.* = .{};
    session.arena = std.heap.ArenaAllocator.init(session.allocator.allocator());
    const allocator = session.arena.allocator();
    session.loaded = manifest.build(allocator, directory[0..length]) catch |err| {
        std.debug.print("load: cannot type the checkpoint: {s}\n", .{
            @errorName(err),
        });
        release(session);
        return code_no_checkpoint;
    };
    if (session.loaded.files.len == 0) {
        release(session);
        return code_no_checkpoint;
    } else {
        assert(session.loaded.files.len > 0);
    }
    if (dense_fp8.enabled()) {
        // I-071 Part 1: the converted set is a load-time pass with no consumer
        // yet, so it is converted, hashed, measured and released rather than
        // kept. `page_allocator`, not the session arena: an arena keeps what it
        // is handed, and the report's peak is one tensor, not the set.
        const report = dense_fp8.convertAtLoad(
            std.heap.page_allocator,
            &session.loaded,
        ) catch |err| {
            std.debug.print("load: dense fp8 conversion failed: {s}\n", .{
                @errorName(err),
            });
            release(session);
            return code_tensor;
        };
        dense_fp8.printReport(report);
    }
    session.mapped = true;
    session.context_tokens = context_tokens;
    session.directory_bytes = length;
    out.?.* = session;
    return code_ok;
}

/// Unmaps everything and frees the session. A null handle is a no-op, so a
/// caller's error path does not need a branch.
pub export fn inferno_plan_close(session: ?*Session) void {
    const self = session orelse return;
    release(self);
}

/// Releases the typed checkpoint, the plan and the session itself.
fn release(self: *Session) void {
    assert(@intFromPtr(self) != 0);
    if (self.mapped) {
        if (self.shards) |plan| {
            plan.free(self.arena.allocator());
            self.shards = null;
        } else {
            assert(self.shards == null);
        }
        manifest.unload(&self.loaded);
        self.loaded = undefined;
        self.mapped = false;
    } else {
        // `manifest.build` failed before it mapped anything.
        assert(!self.mapped);
    }
    self.arena.deinit();
    _ = self.allocator.deinit();
    std.heap.page_allocator.destroy(self);
}

/// How many weights files the checkpoint has; `file_index` runs over these.
pub export fn inferno_plan_file_count(session: ?*const Session) u32 {
    const self = session orelse return 0;
    if (!self.mapped) {
        return 0;
    } else {
        assert(self.mapped);
    }
    assert(self.loaded.files.len <= std.math.maxInt(u32));
    return @intCast(self.loaded.files.len);
}

/// Copies one file record into `out`. The name is borrowed from the session.
pub export fn inferno_plan_file_at(
    session: ?*const Session,
    index: u32,
    out: ?*inferno_load_file,
) i32 {
    const self = session orelse return code_invalid_argument;
    const target = out orelse return code_invalid_argument;
    if (!self.mapped) {
        return code_refused;
    } else {
        assert(self.mapped);
    }
    if (index >= self.loaded.files.len) {
        return code_out_of_range;
    } else {
        assert(index < self.loaded.files.len);
    }

    const report = &self.loaded.manifest.files[index];
    const file = &self.loaded.files[index];
    target.* = .{
        .name = report.name.ptr,
        .name_bytes = report.name.len,
        .file_bytes = report.file_bytes,
        .header_bytes = report.header_bytes,
        .data_start = file.dataStart(),
        .data_complete = @intFromBool(report.data_present),
        .padding = [_]u8{0} ** 7,
    };
    assert(target.data_start > 0);
    assert(target.name_bytes > 0);
    return code_ok;
}

/// Builds every rank's plan against `vram_bytes`, which is the caller's
/// measurement in rank order. A zero entry is measured here instead.
///
/// `modules_bytes` is the measured modules term in rank order, or null to
/// measure it here by loading every embedded cubin into each rank's context.
/// The production caller passes null: Rust cannot name a CUDA call, and a
/// modules figure it made up would be the constant this term must never be.
///
/// `dense_mode` is `placement.DenseMode`'s code: 0 is the design's TP=4, 1
/// makes every non-expert tensor whole on every rank (replica mode). The
/// expert tier is the same in both; only the walk's two dense rows change.
pub export fn inferno_plan_build(
    session: ?*Session,
    vram_bytes: ?[*]const u64,
    modules_bytes: ?[*]const u64,
    count: u32,
    dense_mode: u32,
) i32 {
    const self = session orelse return code_invalid_argument;
    if (count != shard.rank_count) {
        return code_invalid_argument;
    } else {
        assert(count == shard.rank_count);
    }
    const mode = placement.DenseMode.fromCode(dense_mode) orelse
        return code_invalid_argument;
    const supplied = vram_bytes orelse return code_invalid_argument;
    if (self.shards != null) {
        return code_refused;
    } else {
        assert(self.shards == null);
    }

    // A caller that measured the modules itself (`modules_bytes`) keeps the
    // plan runnable on a machine that cannot see four cards; a null pointer
    // asks the core to measure, which needs every rank's context. The
    // production path passes null: Rust cannot name a CUDA call.
    var devices: ?shard.Devices = null;
    defer if (devices) |*open| open.close();
    const needs_devices = modules_bytes == null or
        entriesContainZero(supplied[0..shard.rank_count]);
    if (needs_devices) {
        devices = (shard.Devices.open() catch |err| {
            std.debug.print("plan: cannot open the devices: {s}\n", .{
                @errorName(err),
            });
            return code_no_devices;
        }) orelse return code_no_devices;
    } else {
        assert(devices == null);
    }
    const vrams = if (devices) |*open|
        measuredVram(supplied[0..shard.rank_count], open) catch |err| {
            std.debug.print("plan: cannot measure free VRAM: {s}\n", .{
                @errorName(err),
            });
            return code_no_devices;
        }
    else
        supplied[0..shard.rank_count].*;
    // The modules term is measured before the arena exists: every embedded
    // cubin is loaded into the rank's context and the free-VRAM delta is
    // handed to the placement beside the workspace (I-017c stage L). It was
    // never free: the load failed at the first slab without it.
    var modules: [shard.rank_count]u64 = undefined;
    if (modules_bytes) |supplied_modules| {
        for (0..shard.rank_count) |index| {
            if (supplied_modules[index] == 0) {
                return code_invalid_argument;
            } else {
                assert(supplied_modules[index] > 0);
            }
            modules[index] = supplied_modules[index];
        }
    } else {
        modules = devices.?.module_bytes;
    }
    self.dense_mode = mode;
    const plan = shard.plan(
        self.arena.allocator(),
        &self.loaded,
        vrams,
        modules,
        self.context_tokens,
        mode,
    ) catch |err| {
        std.debug.print("load: the checkpoint does not fit: {s}\n", .{
            @errorName(err),
        });
        return code_refused;
    };
    // The tier is what the real checkpoint needs; `verify` is the same refusal
    // that stops a run which would not fit, before a byte is uploaded.
    shard.verify(plan, true) catch |err| {
        std.debug.print("load: refused by placement: {s}\n", .{
            @errorName(err),
        });
        plan.free(self.arena.allocator());
        return code_refused;
    };
    self.shards = plan;
    return code_ok;
}

/// Whether any supplied figure is zero, which asks for a measurement.
fn entriesContainZero(entries: []const u64) bool {
    assert(entries.len == shard.rank_count);
    assert(entries.len > 0);

    for (entries) |entry| {
        if (entry == 0) {
            return true;
        } else {
            assert(entry > 0);
        }
    }
    return false;
}

/// The per-rank free VRAM to decide against: the caller's figure, or the one
/// measured now for an entry that is zero. The figures are read before the
/// module probe, so they are the same pre-module free VRAM the caller saw.
fn measuredVram(
    supplied: []const u64,
    devices: *const shard.Devices,
) ![shard.rank_count]u64 {
    assert(supplied.len == shard.rank_count);
    assert(supplied.len > 0);
    assert(devices.ready == shard.rank_count);

    var out: [shard.rank_count]u64 = undefined;
    for (0..shard.rank_count) |index| {
        if (supplied[index] == 0) {
            out[index] = devices.free_bytes[index];
        } else {
            out[index] = supplied[index];
        }
        assert(out[index] > 0);
    }
    return out;
}

/// Writes one rank's decision into `out`.
pub export fn inferno_plan_rank(
    session: ?*const Session,
    rank: u32,
    out: ?*inferno_rank_plan,
) i32 {
    const self = session orelse return code_invalid_argument;
    const target = out orelse return code_invalid_argument;
    const plan = self.shards orelse return code_refused;
    if (rank >= shard.rank_count) {
        return code_out_of_range;
    } else {
        assert(rank < shard.rank_count);
    }

    const shard_plan = &plan.ranks[rank];
    const record = &shard_plan.placement;
    target.* = .{
        .rank = rank,
        .hot_slabs = record.hot_slab_count,
        .cold_slabs = record.cold_slab_count,
        .slab_count = shard_plan.accounting.slab_count,
        .context_tokens = plan.context_tokens,
        .dense_mode = @intFromEnum(plan.mode),
        .vram_bytes = record.vram_bytes,
        .headroom_bytes = record.capacityBytes() - record.device_bytes,
        .weights_bytes = record.weights_bytes,
        .fixed_bytes = shard_plan.accounting.fixed_bytes,
        .mapping_bytes = shard_plan.accounting.mapping_bytes,
        .slab_bytes = plan.slab_bytes,
        .slab_stride_bytes = plan.slab_stride_bytes,
        .kv_bytes = record.kv_bytes,
        .state_bytes = record.state_bytes,
        .tier_bytes = record.tier_bytes,
        .arena_bytes = shard_plan.arena_bytes,
        .resident_bytes = shard_plan.resident_bytes,
        .extents = shard_plan.extents.len,
        .alignment_bytes = shard.alignment_bytes,
        .page_bytes = placement.page_bytes,
    };
    assert(target.extents > 0);
    return code_ok;
}

/// Fills `codes` (`rows * cols` bytes) and `scales` (`rows` f32) with what the
/// quantiser produces for `rows` BF16 rows of `row_bytes` source bytes.
///
/// This is the **reference producer** the load's converted extents are compared
/// against (`host/src/load/pipeline.rs`): the copy that fills a converted slot
/// applies `dense_fp8.quantiseRow`, and a comparison that reimplemented the
/// arithmetic on the Rust side would be a second quantiser agreeing with
/// itself. The buffers are the caller's, sized by `rows * cols` and `rows` —
/// the same borrowed-pointer contract `inferno_load_extents` uses.
pub export fn inferno_dense_fp8_quantise_rows(
    source: ?[*]const u8,
    row_bytes: u32,
    rows: u32,
    codes: ?[*]u8,
    scales: ?[*]f32,
) i32 {
    const from = source orelse return code_invalid_argument;
    const to_codes = codes orelse return code_invalid_argument;
    const to_scales = scales orelse return code_invalid_argument;
    if (row_bytes == 0 or rows == 0 or row_bytes % 2 != 0) {
        return code_invalid_argument;
    } else {
        assert(row_bytes > 0 and rows > 0);
    }
    const cols: u32 = row_bytes / 2;
    assert(cols > 0);
    for (0..rows) |row| {
        const span: usize = row_bytes;
        dense_fp8.quantiseRow(
            to_codes[row * cols ..][0..cols],
            &to_scales[row],
            from[row * span ..][0..span],
            cols,
        ) catch return code_tensor;
    }
    return code_ok;
}

/// Fills `codes` (`rows * cols` bytes) and `scales` (`rows * blocksPerRow(cols)`
/// f32) with what the int8 quantiser produces for `rows` BF16 rows of
/// `row_bytes` source bytes. The scale count is the layout's own: one per 32
/// contracted elements, or one per row when `dense_int8.foldfreeEnabled`.
///
/// The **reference producer** for the `.q8` extents, the sibling of
/// `inferno_dense_fp8_quantise_rows`: the copy applies `dense_int8.quantiseRows`,
/// and a comparison that reimplemented the arithmetic on the Rust side would be a
/// second quantiser agreeing with itself.
pub export fn inferno_dense_int8_quantise_rows(
    source: ?[*]const u8,
    row_bytes: u32,
    rows: u32,
    codes: ?[*]i8,
    scales: ?[*]f32,
) i32 {
    const from = source orelse return code_invalid_argument;
    const to_codes = codes orelse return code_invalid_argument;
    const to_scales = scales orelse return code_invalid_argument;
    if (row_bytes == 0 or rows == 0 or row_bytes % 2 != 0) {
        return code_invalid_argument;
    } else {
        assert(row_bytes > 0 and rows > 0);
    }
    const cols: u32 = row_bytes / 2;
    if (cols == 0 or cols % dense_int8.block_elements != 0) {
        return code_invalid_argument;
    } else {
        assert(cols % dense_int8.block_elements == 0);
    }
    dense_int8.quantiseRows(
        to_codes[0 .. @as(usize, rows) * cols],
        to_scales[0 .. @as(usize, rows) * dense_int8.blocksPerRow(cols)],
        from[0 .. @as(usize, rows) * row_bytes],
        cols,
        rows,
    ) catch return code_tensor;
    return code_ok;
}

/// Fills `codes` (`rows * cols` bytes) and `scales` (`rows *
/// blocksPerRow(cols)` **fp16**, as raw `u16` bits) with what the hc8 quantiser
/// produces for `rows` BF16 rows of `row_bytes` source bytes.
///
/// The **reference producer** for the `.hc8` extents, the sibling of
/// `inferno_dense_int8_quantise_rows`: the copy applies
/// `hyper_hc8.quantiseRows`, and a comparison that reimplemented the arithmetic
/// on the Rust side would be a second quantiser agreeing with itself.
pub export fn inferno_hc8_quantise_rows(
    source: ?[*]const u8,
    row_bytes: u32,
    rows: u32,
    codes: ?[*]i8,
    scales: ?[*]u16,
) i32 {
    const from = source orelse return code_invalid_argument;
    const to_codes = codes orelse return code_invalid_argument;
    const to_scales = scales orelse return code_invalid_argument;
    if (row_bytes == 0 or rows == 0 or row_bytes % 2 != 0) {
        return code_invalid_argument;
    } else {
        assert(row_bytes > 0 and rows > 0);
    }
    const cols: u32 = row_bytes / 2;
    if (cols == 0 or cols % hyper_hc8.block_elements != 0) {
        return code_invalid_argument;
    } else {
        assert(cols % hyper_hc8.block_elements == 0);
    }
    hyper_hc8.quantiseRows(
        to_codes[0 .. @as(usize, rows) * cols],
        to_scales[0 .. @as(usize, rows) * hyper_hc8.blocksPerRow(cols)],
        from[0 .. @as(usize, rows) * row_bytes],
        cols,
        rows,
    ) catch return code_tensor;
    return code_ok;
}

/// Writes the checkpoint totals into `out`./// Writes the checkpoint totals into `out`.
pub export fn inferno_plan_totals(
    session: ?*const Session,
    out: ?*inferno_load_total,
) i32 {
    const self = session orelse return code_invalid_argument;
    const target = out orelse return code_invalid_argument;
    const plan = self.shards orelse return code_refused;
    assert(plan.ranks.len == shard.rank_count);

    target.* = .{
        .rank_count = shard.rank_count,
        .files = @intCast(self.loaded.files.len),
        .context_tokens = plan.context_tokens,
        .slab_count = plan.slab_count,
        .tensor_bytes = plan.tensor_bytes,
        .device_bytes_checkpoint = plan.device_bytes_checkpoint,
        .mapping_bytes_checkpoint = plan.mapping_bytes_checkpoint,
        .deferred_bytes = plan.deferred_bytes,
        .slab_bytes = plan.slab_bytes,
        .slab_bytes_planned = plan.slab_bytes_planned,
        .slab_stride_bytes = plan.slab_stride_bytes,
    };
    assert(target.files > 0);
    return code_ok;
}

/// Byte ranges this rank copies. The return value is the count the buffer must
/// hold: with a smaller capacity nothing is written, so a caller that guessed
/// small learns the size without a second call after a failing one.
pub export fn inferno_plan_extents(
    session: ?*const Session,
    rank: u32,
    out: ?[*]inferno_load_extent,
    capacity: u64,
) u64 {
    const self = session orelse return 0;
    const plan = self.shards orelse return 0;
    if (rank >= shard.rank_count) {
        return 0;
    } else {
        assert(rank < shard.rank_count);
    }

    const extents = plan.ranks[rank].extents;
    const buffer = out orelse return extents.len;
    if (capacity < extents.len) {
        return extents.len;
    } else {
        assert(capacity >= extents.len);
    }
    for (extents, 0..) |extent, index| {
        const row_bytes = shard.rowBytes(extent.ref);
        buffer[index] = .{
            .slot = extent.slot,
            .file_offset = extent.ref.file_offset +
                extent.first_row * row_bytes,
            .byte_len = extent.rows * row_bytes,
            .first_row = extent.first_row,
            .rows = extent.rows,
            .file_index = extent.ref.file_index,
            .slab = extent.slab,
            .role = @intFromEnum(extent.role),
            .layer = if (extent.layer) |layer| @intCast(layer) else no_layer,
            .slot_bytes = extent.slot_bytes,
            .mode = @intFromEnum(extent.mode),
            .padding = 0,
        };
    }
    return extents.len;
}

// --- tests ------------------------------------------------------------------

test "the records a Rust #[repr(C)] parse reads are these records" {
    // Pinned so a field added without the other side changes this test rather
    // than silently reinterpreting a Rust struct.
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(inferno_load_file));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(
        inferno_load_file,
        "name",
    ));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(
        inferno_load_file,
        "data_complete",
    ));
    try std.testing.expectEqual(@as(usize, 144), @sizeOf(inferno_rank_plan));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(
        inferno_rank_plan,
        "vram_bytes",
    ));
    try std.testing.expectEqual(@as(usize, 136), @offsetOf(
        inferno_rank_plan,
        "page_bytes",
    ));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(inferno_load_total));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(inferno_load_extent));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(
        inferno_load_extent,
        "file_index",
    ));
    try std.testing.expectEqual(@as(usize, 52), @offsetOf(
        inferno_load_extent,
        "layer",
    ));
}

test "a refused call answers with a code and touches nothing" {
    var handle: ?*Session = null;
    // An empty directory is not a checkpoint; the call must say so rather than
    // assert across the ABI.
    try std.testing.expectEqual(
        code_invalid_argument,
        inferno_plan_open("".ptr, 0, 4096, &handle),
    );
    try std.testing.expect(handle == null);
    const empty = "no-such-checkpoint-directory";
    try std.testing.expectEqual(
        code_no_checkpoint,
        inferno_plan_open(empty.ptr, empty.len, 4096, &handle),
    );
    try std.testing.expect(handle == null);
    try std.testing.expectEqual(@as(u32, 0), inferno_plan_file_count(null));
    try std.testing.expectEqual(@as(i32, code_invalid_argument), inferno_plan_file_at(
        null,
        0,
        undefined,
    ));
    try std.testing.expectEqual(@as(u64, 0), inferno_plan_extents(
        null,
        0,
        null,
        0,
    ));
    inferno_plan_close(null);
}

/// Ascending slot order, for the disjointness check above.
fn slotAscending(_: void, lhs: inferno_load_extent, rhs: inferno_load_extent) bool {
    assert(lhs.byte_len > 0);
    assert(rhs.byte_len > 0);
    return lhs.slot < rhs.slot;
}

/// The checkpoint's directory, or null when the variable names no checkpoint.
///
/// There is no default path: a 132 GB artifact is named by whoever asks for it.
fn checkpointDirectory() ?[]const u8 {
    const directory = std.posix.getenv("INFERNO_MODEL_DIR") orelse return null;
    if (directory.len == 0) {
        return null;
    } else {
        assert(directory.len > 0);
    }
    var path_buffer: [4_096]u8 = undefined;
    const index = std.fmt.bufPrint(&path_buffer, "{s}/model.safetensors.index.json", .{
        directory,
    }) catch return null;
    const handle = std.fs.cwd().openFile(index, .{}) catch return null;
    handle.close();
    return directory;
}

test "the session view of the real checkpoint is the walk's own view" {
    const directory = checkpointDirectory() orelse {
        std.debug.print(
            "SKIP: set INFERNO_MODEL_DIR to run the real-checkpoint test\n",
            .{},
        );
        return error.SkipZigTest;
    };
    // This shard runs with `CUDA_VISIBLE_DEVICES` pinned to one card, so the
    // core cannot measure four ranks' free VRAM. The test plans against a
    // fixed free figure for all four and measures the modules term on the card
    // it can see: every rank loads the same cubins, so one measurement is the
    // fleet's, and a guessed modules figure is exactly the defect stage L
    // removed.
    var queried: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
    const count = cuda_driver.query_devices(queried[0..]) catch 0;
    if (count == 0) {
        std.debug.print("SKIP: no CUDA device to measure modules on\n", .{});
        return error.SkipZigTest;
    } else {
        assert(count > 0);
    }
    const context = try cuda_context.Context.retain(&queried[0]);
    defer context.release();
    const measured = try module_reserve.measure(&context);
    assert(measured > 0);
    const vram = [_]u64{16 * 1024 * 1024 * 1024} ** shard.rank_count;
    const modules = [_]u64{measured} ** shard.rank_count;
    return try sessionView(directory, vram, modules);
}

/// The body of the test above, so both the measured and the fixed-VRAM path run
/// exactly the same assertions.
fn sessionView(
    directory: []const u8,
    vram: [shard.rank_count]u64,
    modules: [shard.rank_count]u64,
) !void {
    var handle: ?*Session = null;
    try std.testing.expectEqual(
        code_ok,
        inferno_plan_open(directory.ptr, @intCast(directory.len), 4_096, &handle),
    );
    defer inferno_plan_close(handle);
    const self = handle.?;
    try std.testing.expect(inferno_plan_file_count(handle) > 0);
    try std.testing.expectEqual(
        code_ok,
        inferno_plan_build(
            handle,
            vram[0..].ptr,
            modules[0..].ptr,
            shard.rank_count,
            0,
        ),
    );
    var totals: inferno_load_total = undefined;
    try std.testing.expectEqual(code_ok, inferno_plan_totals(handle, &totals));
    try std.testing.expectEqual(
        @as(u32, @intCast(self.loaded.files.len)),
        totals.files,
    );
    var copied: u64 = 0;
    var in_arena: u64 = 0;
    var converted_total: u32 = 0;
    for (0..shard.rank_count) |index| {
        const rank: u32 = @intCast(index);
        var record: inferno_rank_plan = undefined;
        try std.testing.expectEqual(
            code_ok,
            inferno_plan_rank(handle, rank, &record),
        );
        const required = inferno_plan_extents(handle, rank, null, 0);
        try std.testing.expectEqual(record.extents, required);
        try std.testing.expect(required > 0);
        // A short buffer reports the size and writes nothing.
        const short = self.arena.allocator().alloc(
            inferno_load_extent,
            @intCast(required - 1),
        ) catch return error.OutOfMemory;
        try std.testing.expectEqual(
            required,
            inferno_plan_extents(handle, rank, short.ptr, required - 1),
        );
        const extents = self.arena.allocator().alloc(
            inferno_load_extent,
            @intCast(required),
        ) catch return error.OutOfMemory;
        try std.testing.expectEqual(
            required,
            inferno_plan_extents(handle, rank, extents.ptr, required),
        );
        // The extents arrive in the walk's order, which interleaves the fixed
        // region with the slabs, so the slots are not ascending. What must hold
        // is that every range lands inside the arena and no two share a byte.
        //
        // The range a slot owns is `slot_bytes`, not `byte_len`: they are equal
        // for a raw extent, and for a dense-E4M3 extent `byte_len` is the BF16
        // source it replaces, which is *larger* than what the arena holds. The
        // arena is packed and sized by `slot_bytes`, so a source length must
        // never be used to ask where an extent ends — that arithmetic was wrong
        // here, and it is only observable with a checkpoint on disk, because
        // without one this test never runs (I-101).
        var source: u64 = 0;
        var slot_total: u64 = 0;
        var converted: u32 = 0;
        for (extents) |extent| {
            try std.testing.expect(extent.byte_len > 0);
            try std.testing.expect(extent.file_index < totals.files);
            try std.testing.expect(extent.slot_bytes > 0);
            try std.testing.expect(extent.slot_bytes <= extent.byte_len);
            try std.testing.expect(
                extent.slot + extent.slot_bytes <= record.arena_bytes,
            );
            if (extent.rows == 0) {
                return error.ExtentWithoutRows;
            } else {
                assert(extent.rows > 0);
            }
            source += extent.byte_len;
            slot_total += extent.slot_bytes;
            if (extent.slot_bytes != extent.byte_len) {
                converted += 1;
            }
        }
        std.mem.sort(inferno_load_extent, extents, {}, slotAscending);
        for (extents[1..], 1..) |extent, position| {
            const previous = extents[position - 1];
            try std.testing.expect(
                previous.slot + previous.slot_bytes <= extent.slot,
            );
        }
        // The record's total is the extents' *source* total: `resident_bytes`
        // goes through the boundary as the bytes a rank reads out of the files
        // (`host/tests/load_conformance.rs` pins that reading rank by rank), so
        // a converted extent contributes its BF16 length, not its E4M3 slot.
        try std.testing.expectEqual(record.resident_bytes, source);
        try std.testing.expectEqual(record.mapping_bytes, totals.mapping_bytes_checkpoint);
        copied += source;
        in_arena += slot_total;
        converted_total += converted;
    }
    std.debug.print(
        "plan api: {d} B copied into {d} B of arena ({d} converted extents), " ++
            "{d} slabs, {d} B mapping, slab {d} B, {d} B deferred\n",
        .{
            copied,
            in_arena,
            converted_total,
            totals.slab_count,
            totals.mapping_bytes_checkpoint,
            totals.slab_bytes,
            totals.deferred_bytes,
        },
    );
}
