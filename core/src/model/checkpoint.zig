//! Block checkpoints: a handle-addressed restore point for one sequence's
//! recurrent state (SRV-3, the device half of the prefix cache).
//!
//! A checkpoint is `model/snapshot.zig`'s `Snapshot` — the Gated DeltaNet
//! recurrence, the PLE conv ring, the n-gram stream and the logical length —
//! given two things that module does not: a **handle**, so a caller can hold
//! several at once and restore one into a later sequence, and a **reserve**,
//! so the shadow bytes are already in the card before the expert tier takes
//! every free byte at open (W6-MTP1 §4.3: a reserve taken after the tier opens
//! finds the card full).
//!
//! **What a checkpoint captures.** The two recurrent buffers of every
//! GatedDeltaNet layer this rank owns (`GdnCache.conv`, `GdnCache.recurrent`),
//! the PLE block's conv ring on the rank that owns it, the PLE n-gram
//! `IdStream`, the logical length (`State.length`, i.e. the sequence's
//! position) and the pooled indexer block count. It does **not** capture the KV
//! or indexer rows: those are addressed by absolute position, so a restore only
//! has to rewind the length, and the rows come from `kv_export`/`kv_import`
//! (`loaded.zig`) or from the sequence's own forwards.
//!
//! **Where a restore rewinds to.** The captured length, exactly: after it the
//! sequence's position is the checkpoint's, its own append path writes over
//! whatever a diverged run left past it, and the rows below it must be valid —
//! which is `loaded.zig`'s `SequenceSlot.kv_rows_valid` guard, and the reason a
//! restore past the imported or written rows is refused rather than answered
//! with stale bytes.
//!
//! **Why the reserve belongs to the model, not to the handle.** A checkpoint
//! outlives the sequence that captured it (that is what a prefix cache is for),
//! so its shadows cannot be the sequence's. They cannot be a fresh allocation
//! either: the model has one expert tier and it took the card. So the plan pays
//! for `placement.checkpoints` sets beside the arena
//! (`placement.checkpointBytesPerRank`), the model allocates them once at the
//! first sequence open, and `release` returns a set to the reserve instead of
//! to the driver. Releasing the reserve is the model's close, which is also
//! what orphans every handle still pointing at it.

const std = @import("std");

const exec = @import("exec.zig");
const generate = @import("generate.zig");
const placement = @import("../mem/placement.zig");
const snapshot = @import("snapshot.zig");

const assert = std.debug.assert;

/// Checkpoint handles live at once, over every model in the process: a model
/// holds at most `placement.checkpoints_max`, and a four-rank deployment holds
/// four models in one process.
pub const live_max: u32 = placement.checkpoints_max * placement.rank_count;

/// Handles issued before a pool cell is reused, as `handles.zig` states it: a
/// pointer handle cannot remove the ABA hazard past this many issuances while a
/// caller keeps the old pointer, and the count is stated rather than pretended
/// away.
pub const cells_max: u32 = 64;

/// A cell that is not any slot's newest issuance.
const no_cell: u32 = std.math.maxInt(u32);

/// The caller-visible handle: one cell of a static pool. Only these two numbers
/// cross the C ABI; the address is range-checked before anything is loaded
/// through it, and the numbers must be the slot's newest issuance, so a closed,
/// forged or reused handle is refused before a model is dereferenced.
pub const Checkpoint = extern struct {
    slot: u32,
    generation: u32,
};

/// What a checkpoint result reports: where it is, and what it costs.
pub const Report = extern struct {
    /// The checkpoint's logical position: the KV rows its state assumed. On a
    /// capture it is where the checkpoint was taken, on a restore it is where
    /// the sequence now stands.
    position: u32,
    /// Explicit padding, so the record is the ABI's size exactly.
    padding: u32,
    /// Bytes one checkpoint's shadows occupy on this rank: the GDN recurrence
    /// and the PLE conv ring, at the model's own layer scope.
    bytes: u64,
};

/// One model's checkpoint reserve: the shadow sets the plan paid for
/// (`placement.checkpoints`), allocated once and kept for the model's life.
///
/// `issued` is what makes one set one handle: a live checkpoint owns a set
/// until it is released, and a model can never hand out more set-handles at
/// once than the bytes it reserved for them.
pub const Reserve = struct {
    /// Reserved sets the plan asked for (`RankPlacement.checkpoints`). Zero is
    /// no checkpoint: `open` allocates nothing.
    planned: u32 = 0,
    /// How many sets `open` has actually allocated. A deployed plan's count is
    /// the ceiling on both.
    opened: u32 = 0,
    sets: [placement.checkpoints_max]?snapshot.Snapshot =
        [_]?snapshot.Snapshot{null} ** placement.checkpoints_max,
    issued: [placement.checkpoints_max]bool =
        [_]bool{false} ** placement.checkpoints_max,

    /// Allocates the shadow sets, `planned` of them, and no more.
    ///
    /// Called at sequence open and **before the prompt's forward**: the first
    /// forward opens the expert tier, and the tier sizes its pool to every free
    /// byte (`loaded.openTier`). A reserve taken after that is a
    /// `driver_out_of_memory` on the first capture, which is the defect
    /// W6-MTP1 §4.3 paid ~15 slabs a rank for.
    ///
    /// Idempotent: a second call allocates only the sets still missing.
    pub fn open(
        self: *Reserve,
        planned: u32,
        sequence: *const generate.Sequence,
    ) !void {
        assert(sequence.model.state.layer_count > 0);
        assert(planned <= placement.checkpoints_max);
        assert(!@import("builtin").is_test or self.opened <= planned);

        if (planned > placement.checkpoints_max) {
            return error.CheckpointBudgetTooLarge;
        }
        self.planned = planned;
        while (self.opened < planned) {
            const index = self.opened;
            assert(self.sets[index] == null);
            self.sets[index] = snapshot.Snapshot.init(
                std.heap.page_allocator,
                sequence,
            ) catch |err| return err;
            self.opened += 1;
        }
        assert(self.opened == planned);
    }

    /// Frees every shadow set this reserve allocated. The model's close path.
    pub fn close(self: *Reserve) void {
        for (&self.sets) |*entry| {
            if (entry.*) |*point| {
                point.deinit();
                entry.* = null;
            } else {
                assert(entry.* == null);
            }
        }
        for (&self.issued) |*flag| flag.* = false;
        self.opened = 0;
        self.planned = 0;
    }

    /// The index of a free set, or null when every reserved set is issued.
    fn take(self: *Reserve) ?u32 {
        assert(self.opened <= placement.checkpoints_max);
        assert(self.planned <= placement.checkpoints_max);

        for (self.issued[0..self.opened], 0..) |flag, index| {
            if (!flag) {
                self.issued[index] = true;
                return @intCast(index);
            } else {
                assert(flag);
            }
        }
        return null;
    }

    /// Returns `index` to the reserve: the shadows stay allocated for the next
    /// capture, and the set's captured state is void from here on.
    fn give(self: *Reserve, index: u32) void {
        assert(index < placement.checkpoints_max);
        assert(index < self.opened);
        assert(self.issued[index]);

        self.issued[index] = false;
    }

    /// The set `index` names: a reserved, allocated shadow set.
    fn pointAt(self: *Reserve, index: u32) ?*snapshot.Snapshot {
        assert(index < placement.checkpoints_max);
        if (index >= self.opened) return null;
        return if (self.sets[index]) |*point| point else null;
    }
};

/// One issued checkpoint: the model it belongs to, the reserve set it owns and
/// the generation its handle carries.
const Slot = struct {
    /// The forward the shadows mirror. `&Model.exec_model` is the model's
    /// identity for the whole time a checkpoint can be restored: the reserve is
    /// freed at `Model.deinit`, which also orphans every slot pointing here.
    model: ?*exec.Model = null,
    reserve: ?*Reserve = null,
    /// Which of the model's reserved sets this handle owns.
    index: u32 = 0,
    generation: u32 = 0,
    cell: u32 = no_cell,
};

var slots: [live_max]Slot = [_]Slot{.{}} ** live_max;
var cells: [cells_max]Checkpoint =
    [_]Checkpoint{.{ .slot = no_cell, .generation = 0 }} ** cells_max;
var next_cell: u32 = 0;

/// Guards the pool's bookkeeping: a four-rank deployment creates checkpoints
/// from four threads, and "find a free slot and claim it" has to be one step.
var pool_mutex: std.Thread.Mutex = .{};

/// The cell index `handle` names, or null when the address is outside the pool,
/// misaligned, or no longer the slot's newest issuance. Reads two numbers of a
/// cell inside the static pool and nothing else, so a forged pointer is a
/// refusal rather than a load.
fn cellIndex(handle: *const Checkpoint) ?u32 {
    const base = @intFromPtr(&cells[0]);
    const bytes = @sizeOf([cells_max]Checkpoint);
    const address = @intFromPtr(handle);
    if (address < base or address >= base + bytes) {
        return null;
    } else {
        assert(address >= base and address < base + bytes);
    }
    const offset = address - base;
    if (offset % @sizeOf(Checkpoint) != 0) {
        return null;
    } else {
        assert(offset % @sizeOf(Checkpoint) == 0);
    }
    const index: u32 = @intCast(offset / @sizeOf(Checkpoint));
    pool_mutex.lock();
    defer pool_mutex.unlock();
    const cell = cells[index];
    if (cell.slot >= live_max) {
        return null;
    } else {
        assert(cell.slot < live_max);
    }
    const slot = slots[cell.slot];
    if (slot.cell != index or slot.generation != cell.generation) {
        return null;
    } else {
        assert(slot.cell == index);
    }
    return index;
}

/// The slot `handle` names, or null when the handle is stale.
fn resolve(handle: *const Checkpoint) ?*Slot {
    assert(live_max > 0);
    assert(cells_max > 0);

    const index = cellIndex(handle) orelse return null;
    const slot = &slots[cells[index].slot];
    if (slot.model == null) return null;
    return slot;
}

/// The first slot no handle owns, or null when the pool is full.
fn freeSlot() ?u32 {
    assert(live_max > 0);

    for (slots, 0..) |slot, index| {
        if (slot.model == null) {
            return @intCast(index);
        } else {
            assert(slot.model != null);
        }
    }
    return null;
}

/// Issues a checkpoint for `model`'s reserve: takes one reserved shadow set and
/// returns the handle that owns it.
///
/// The set is already allocated (`Reserve.open` at sequence open); this call
/// allocates no device memory and cannot fail for room, which is the point of
/// the reserve.
pub fn create(
    model: *exec.Model,
    reserve: *Reserve,
    sequence: *const generate.Sequence,
) !*Checkpoint {
    assert(model.state.layer_count > 0);
    assert(sequence.model == model);

    // One identity for the model, so a handle issued here cannot be restored
    // into a sequence of another one: `&Model.exec_model` is stable for the
    // model's life, and the reserve is freed when that life ends.
    if (reserve.opened == 0) {
        return error.NoCheckpointReserved;
    } else {
        assert(reserve.opened > 0);
    }
    pool_mutex.lock();
    defer pool_mutex.unlock();
    const slot_index = freeSlot() orelse return error.OutOfCheckpoints;
    const set_index = reserve.take() orelse return error.OutOfCheckpoints;
    const slot = &slots[slot_index];
    slot.model = model;
    slot.reserve = reserve;
    slot.index = set_index;
    const cell_number: u32 = next_cell % cells_max;
    next_cell +%= 1;
    slot.generation +%= 1;
    const cell = &cells[cell_number];
    cell.slot = slot_index;
    cell.generation = slot.generation;
    slot.cell = cell_number;
    assert(slot.generation > 0);
    return cell;
}

/// Captures `sequence`'s recurrent state into `handle`'s shadow set.
///
/// The sequence's position and the state's length must agree: a checkpoint of a
/// sequence whose own bookkeeping is inconsistent would restore a position the
/// bytes do not describe.
pub fn capture(
    handle: *const Checkpoint,
    sequence: *const generate.Sequence,
) !Report {
    assert(sequence.model.state.layer_count > 0);

    const slot = resolve(handle) orelse return error.StaleCheckpoint;
    const model = slot.model orelse return error.StaleCheckpoint;
    if (model != sequence.model) {
        return error.CheckpointModelMismatch;
    } else {
        assert(model == sequence.model);
    }
    if (sequence.cached != model.state.length) {
        return error.SequenceState;
    } else {
        assert(sequence.cached == model.state.length);
    }
    const reserve = slot.reserve orelse return error.StaleCheckpoint;
    const point = reserve.pointAt(slot.index) orelse return error.NoCheckpointReserved;
    var view = sequence.*;
    view.model = model;
    point.capture(&view) catch |err| return err;
    assert(point.captured);
    return .{
        .position = point.cached,
        .padding = 0,
        .bytes = shadowBytes(point),
    };
}

/// Restores `handle`'s shadow set into `sequence` and rewinds its position to
/// the captured one.
///
/// The rows a diverged run wrote past the captured position stay in the KV and
/// indexer arenas; they cannot be read while the length is rewound, and the
/// ordinary append path writes over them. That is the position-as-meaning
/// contract `snapshot.zig` documents, and it is why `loaded.zig` refuses a
/// restore past the rows this sequence has actually written or imported.
pub fn restore(
    handle: *const Checkpoint,
    sequence: *generate.Sequence,
) !Report {
    assert(sequence.model.state.layer_count > 0);

    const slot = resolve(handle) orelse return error.StaleCheckpoint;
    const model = slot.model orelse return error.StaleCheckpoint;
    if (model != sequence.model) {
        return error.CheckpointModelMismatch;
    } else {
        assert(model == sequence.model);
    }
    const reserve = slot.reserve orelse return error.StaleCheckpoint;
    const point = reserve.pointAt(slot.index) orelse return error.NoCheckpointReserved;
    if (!point.captured) {
        return error.NoSnapshot;
    } else {
        assert(point.captured);
    }
    var view = sequence.*;
    view.model = model;
    point.restore(&view) catch |err| return err;
    // The restore rewound the model's length and the view's cached position
    // together; the caller's own position mirror is the view's, so hand it
    // back rather than making the caller read the state.
    sequence.cached = view.cached;
    assert(sequence.model.state.length == sequence.cached);
    return .{
        .position = point.cached,
        .padding = 0,
        .bytes = shadowBytes(point),
    };
}

/// The position `handle`'s shadow set was captured at, without restoring it.
///
/// The guard a caller needs **before** a restore: the rows below the rewind
/// point must be valid, and asking afterwards would already have moved the
/// model's length (`loaded.zig`'s `restoreSequenceCheckpoint`).
pub fn positionOf(handle: *const Checkpoint) !u32 {
    assert(live_max > 0);
    assert(cells_max > 0);

    const slot = resolve(handle) orelse return error.StaleCheckpoint;
    const reserve = slot.reserve orelse return error.StaleCheckpoint;
    const point = reserve.pointAt(slot.index) orelse return error.NoCheckpointReserved;
    if (!point.captured) return error.NoSnapshot;
    assert(point.captured);
    return point.cached;
}

/// Releases a checkpoint: its shadow set returns to the model's reserve and its
/// handle stops resolving. Idempotent — a stale handle releases nothing.
pub fn release(handle: *const Checkpoint) void {
    assert(live_max > 0);
    assert(cells_max > 0);

    pool_mutex.lock();
    defer pool_mutex.unlock();
    const index = cellIndexLocked(handle) orelse return;
    const slot = &slots[cells[index].slot];
    if (slot.reserve) |reserve| {
        reserve.give(slot.index);
    } else {
        assert(slot.reserve == null);
    }
    slot.model = null;
    slot.reserve = null;
    slot.index = 0;
    slot.cell = no_cell;
    slot.generation +%= 1;
}

/// The model's close path: every handle pointing at it stops resolving, and
/// every shadow set it issued returns to its reserve before the reserve is
/// freed.
pub fn orphan(model: *exec.Model) void {
    assert(live_max > 0);
    assert(cells_max > 0);

    pool_mutex.lock();
    defer pool_mutex.unlock();
    for (&slots) |*slot| {
        if (slot.model == model) {
            if (slot.reserve) |reserve| {
                reserve.give(slot.index);
            } else {
                assert(slot.reserve == null);
            }
            slot.model = null;
            slot.reserve = null;
            slot.index = 0;
            slot.cell = no_cell;
            slot.generation +%= 1;
        } else {
            assert(slot.model != model);
        }
    }
}

/// Bytes the shadows of one set occupy: the sum of the guarded allocations
/// `snapshot.zig` made for it.
fn shadowBytes(point: *const snapshot.Snapshot) u64 {
    assert(point.entries.len > 0);

    var total: u64 = 0;
    for (point.entries) |entry| {
        assert(entry.shadow.size() > 0);
        total += entry.shadow.size();
    }
    assert(total > 0);
    return total;
}

/// `cellIndex` under the pool lock already held.
fn cellIndexLocked(handle: *const Checkpoint) ?u32 {
    assert(live_max > 0);
    assert(cells_max > 0);

    const base = @intFromPtr(&cells[0]);
    const bytes = @sizeOf([cells_max]Checkpoint);
    const address = @intFromPtr(handle);
    if (address < base or address >= base + bytes) return null;
    const offset = address - base;
    if (offset % @sizeOf(Checkpoint) != 0) return null;
    const index: u32 = @intCast(offset / @sizeOf(Checkpoint));
    const cell = cells[index];
    if (cell.slot >= live_max) return null;
    const slot = slots[cell.slot];
    if (slot.cell != index or slot.generation != cell.generation) return null;
    return index;
}

/// The counters the tests read: how many slots a model's handles occupy.
pub fn liveCount() u32 {
    assert(live_max > 0);
    assert(cells_max > 0);

    pool_mutex.lock();
    defer pool_mutex.unlock();
    var count: u32 = 0;
    for (slots) |slot| {
        if (slot.model != null) count += 1;
    }
    return count;
}

// --- tests ------------------------------------------------------------------

/// The committed tiny prompt (`tests/golden/tiny/greedy_ids.json`): the only
/// forward these tests have, and a real one - the fixture model's four layers
/// are three GatedDeltaNet stages and one indexed one.
const tiny_prompt = [_]i64{ 13, 4, 199, 42, 7, 88, 211, 30, 96, 155, 61, 240 };

/// The view `loaded.zig`'s `checkpointView` builds: the loaded path's position,
/// and the model's own identity as the epoch, so a checkpoint is restorable
/// into a later sequence over the same model.
fn viewOf(model: *exec.Model, position: u32) generate.Sequence {
    assert(model.state.layer_count > 0);
    assert(position <= model.state.arena_length);

    return .{
        .model = model,
        .cached = position,
        .generated = @max(position, 1),
        .pending = 0,
        .epoch = @intFromPtr(model),
    };
}

test "a checkpoint restores the recurrence at the position it was captured" {
    const allocator = std.testing.allocator;
    var model: exec.Model = undefined;
    try model.init(allocator);
    defer model.deinit();

    var sequence = generate.Sequence.init(&model);
    try sequence.begin(tiny_prompt[0..]);
    const captured_position: u32 = sequence.cached;
    var view = viewOf(&model, captured_position);

    // The reserve is the plan's count, and it is what bounds the handles: two
    // sets open, two handles exist, the third is refused rather than allocated
    // behind the expert tier's back.
    var reserve = Reserve{};
    defer reserve.close();
    try reserve.open(2, &view);
    try std.testing.expectEqual(@as(u32, 2), reserve.opened);
    try std.testing.expectEqual(@as(u32, 2), reserve.planned);

    const first = try create(&model, &reserve, &view);
    const report = try capture(first, &view);
    try std.testing.expectEqual(captured_position, report.position);
    // Three GatedDeltaNet layers x (conv ring + recurrent) at this fixture's
    // geometry: the shadows are the model's own buffer list, so the byte count
    // is `snapshot.zig`'s and not a second formula here.
    try std.testing.expect(report.bytes > 0);
    const digest_at_capture = try snapshot.digest(allocator, &view);

    const second = try create(&model, &reserve, &view);
    try std.testing.expectError(
        error.OutOfCheckpoints,
        create(&model, &reserve, &view),
    );
    // A set nothing has captured into answers `NoSnapshot`: a restore of void
    // shadows is refused rather than answered with whatever the allocation held.
    try std.testing.expectError(error.NoSnapshot, restore(second, &view));
    release(second);
    try std.testing.expectEqual(@as(u32, 1), liveCount());

    // Advance the sequence: the recurrence moves and the position moves.
    _ = try sequence.step();
    _ = try sequence.step();
    view = viewOf(&model, sequence.cached);
    try std.testing.expect(sequence.cached > captured_position);
    // The control: the compare above can fail - the moved recurrence really
    // does hash differently, so an equality after the restore is a result.
    try std.testing.expect(try snapshot.digest(allocator, &view) != digest_at_capture);

    // The restore rewinds both the bytes and the position, and the digest is
    // the one taken at capture - a missed buffer, or a rewound position with
    // the bytes left behind, would answer something else.
    const restored = try restore(first, &view);
    try std.testing.expectEqual(captured_position, restored.position);
    try std.testing.expectEqual(captured_position, model.state.length);
    try std.testing.expectEqual(captured_position, view.cached);
    try std.testing.expectEqual(digest_at_capture, try snapshot.digest(allocator, &view));

    std.debug.print(
        "block checkpoint: {d} bytes at position {d}; restored bit-identically " ++
            "after 2 steps, reserve of {d} honoured\n",
        .{ report.bytes, report.position, reserve.planned },
    );
    // Releasing returns the set to the reserve: the same count can be issued
    // again without a device allocation.
    release(first);
    try std.testing.expectEqual(@as(u32, 0), liveCount());
    const again = try create(&model, &reserve, &view);
    try std.testing.expectEqual(@as(u32, 1), liveCount());
    release(again);
    try std.testing.expectEqual(@as(u32, 0), liveCount());
}

test "a stale or forged checkpoint handle is a refusal, never a load" {
    const allocator = std.testing.allocator;
    var model: exec.Model = undefined;
    try model.init(allocator);
    defer model.deinit();

    var sequence = generate.Sequence.init(&model);
    try sequence.begin(tiny_prompt[0..]);
    var view = viewOf(&model, sequence.cached);
    var reserve = Reserve{};
    defer reserve.close();
    try reserve.open(1, &view);
    const handle = try create(&model, &reserve, &view);

    // A handle the pool never issued is refused by the address test before
    // anything is loaded through it, in both directions.
    var forged = Checkpoint{ .slot = 0, .generation = 1 };
    try std.testing.expectError(error.StaleCheckpoint, capture(&forged, &view));
    try std.testing.expectError(error.StaleCheckpoint, restore(&forged, &view));
    // Releasing a forged handle frees nothing, and the live one is untouched.
    release(&forged);
    try std.testing.expectEqual(@as(u32, 1), liveCount());
    std.debug.print(
        "block checkpoint handles: a forged handle and a released one are both " ++
            "refusals, and neither moves the live count\n",
        .{},
    );
    // A released handle is stale: the same address no longer resolves, which is
    // what keeps a double release from returning one set to the reserve twice.
    release(handle);
    try std.testing.expectError(error.StaleCheckpoint, capture(handle, &view));
    release(handle);
    try std.testing.expectEqual(@as(u32, 0), liveCount());
    try std.testing.expect(!reserve.issued[0]);
}

test "a checkpoint of one model is refused by another model's sequence" {
    const allocator = std.testing.allocator;
    var first_model: exec.Model = undefined;
    try first_model.init(allocator);
    defer first_model.deinit();
    var second_model: exec.Model = undefined;
    // A second device: two contexts on one card is the measured 2-of-5 flake,
    // and this shard sees one card, so the case skips rather than risks it.
    second_model.initOnDevice(allocator, 1) catch return error.SkipZigTest;
    defer second_model.deinit();

    var sequence = generate.Sequence.init(&first_model);
    try sequence.begin(tiny_prompt[0..]);
    var view = viewOf(&first_model, sequence.cached);
    var reserve = Reserve{};
    defer reserve.close();
    try reserve.open(1, &view);
    const handle = try create(&first_model, &reserve, &view);

    // The same position over another model is not the same sequence: the
    // shadows mirror one model's live buffers and must not be written into
    // another's recurrence.
    var other = generate.Sequence.init(&second_model);
    try other.begin(tiny_prompt[0..]);
    var other_view = viewOf(&second_model, other.cached);
    try std.testing.expectError(
        error.CheckpointModelMismatch,
        capture(handle, &other_view),
    );
    try std.testing.expectError(
        error.CheckpointModelMismatch,
        restore(handle, &other_view),
    );
    release(handle);
    try std.testing.expectEqual(@as(u32, 0), liveCount());
}
