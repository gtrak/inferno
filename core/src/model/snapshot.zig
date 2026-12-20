//! A restorable copy of one sequence's recurrent state.
//!
//! The Gated DeltaNet state is the expensive half of a rollback: 36 linear
//! layers x 48 value heads x 128 x 128 f32 is about 113 MB per sequence in
//! production. This is the **whole-sequence** copy that the prefix cache's
//! block checkpoints (`model/checkpoint.zig`) hold, and it must stay on the
//! device (a host round trip would be four milliseconds of PCIe per direction)
//! and it must belong to the sequence, not to `State`: `State.reset` starts a
//! *new* sequence and must not free or invalidate a snapshot the caller still
//! owns.
//!
//! **Speculation does not use it.** A draft round's rollback is `RowPoints`
//! below: the verify forward writes the state after each of its rows and a
//! rejection copies one row back, where a whole-sequence snapshot would have
//! been a 36 MB capture per round and a 20-39 ms re-append per rejection
//! (MTP-3). The loaded path reserved one of these per open sequence until
//! MTP-4 removed the reservation, with nothing reading it.
//!
//! The KV and indexer caches are deliberately **not** copied. They are
//! addressed by absolute position: a restore only has to rewind the logical
//! length (`State.length`) and every later append overwrites the rows a
//! diverged draft wrote. Copying them would be the wrong ownership — those
//! rows are the arena's, and their meaning is the position the snapshot
//! restores. The GDN conv ring and the PLE conv ring *are* copied: they shift
//! in place, so position alone cannot reconstruct them.
//!
//! Ownership: `Snapshot` owns one shadow device buffer per captured live
//! buffer and a host copy of the PLE n-gram stream. It borrows the live
//! buffers' addresses from the model; the model must outlive the snapshot and
//! must not be re-initialised in place. `deinit` frees only the shadows.

const std = @import("std");

const cuda_context = @import("../hw/api.zig").cuda_context;
const epochs = @import("../hw/epochs.zig");
const generate = @import("generate.zig");
const guards = @import("../hw/buffer.zig");
const placement = @import("../mem/placement.zig");
const ple = @import("../kernels/ple.zig");
const state_module = @import("state.zig");

const assert = std.debug.assert;

/// One live cache buffer and the shadow that holds its captured bytes.
///
/// The shadow is `Sealed`, not a raw `DeviceBuffer`: it goes through
/// `guards.allocate` so the guard band and write epoch cover the snapshot too.
/// A restore of a shadow no capture has written fails the epoch check instead
/// of copying whatever the allocation happened to hold.
const Entry = struct {
    live: cuda_context.DeviceBuffer,
    shadow: epochs.Sealed,
};

/// The per-sequence state a speculation round must be able to rewind.
pub const Snapshot = struct {
    allocator: std.mem.Allocator,
    entries: []Entry,
    /// The PLE n-gram history, which is host state with no device buffer.
    id_stream: ple.IdStream,
    /// `State.length` at capture: the KV/indexer append position.
    length: u32,
    /// `State.pooled_blocks` at capture.
    pooled_blocks: u32,
    /// The sequence's own position, so a restore rewinds more than the model.
    generated: u32,
    cached: u32,
    pending: i64,
    /// The sequence epoch at capture; a restore across a `begin` is refused.
    epoch: u64,
    captured: bool,

    /// Allocates the shadows for `sequence`'s model. No allocation after this.
    pub fn init(
        allocator: std.mem.Allocator,
        sequence: *const generate.Sequence,
    ) !Snapshot {
        assert(allocator.vtable != undefined);
        assert(sequence.model.state.layer_count > 0);
        assert(sequence.model.plan.layer_count > 0);

        const count = entryCount(sequence);
        const entries = try allocator.alloc(Entry, count);
        errdefer allocator.free(entries);
        var filled: usize = 0;
        errdefer {
            for (entries[0..filled]) |entry| {
                freeShadow(entry.shadow);
            }
        }
        const stream = &sequence.model.ple.stream;
        // The PLE conv ring exists only on the rank that owns the PLE layer: a
        // layer split's other stages open no block (`exec.Model.ple_open`), so
        // there is no ring to shadow and no n-gram history to carry.
        if (sequence.model.ple_open) {
            try appendEntry(
                entries,
                &filled,
                sequence.model.ple_block.buffers.conv_state,
                stream,
            );
        } else {
            assert(!sequence.model.ple_open);
        }
        var owned: [placement.layer_count]u32 = undefined;
        for (ownedLayers(sequence, &owned)) |index| {
            if (sequence.model.state.layers[index].gdn) |*cache| {
                try appendEntry(entries, &filled, cache.conv, stream);
                try appendEntry(entries, &filled, cache.recurrent, stream);
            } else {
                assert(sequence.model.state.layers[index].attention != null);
            }
        }
        if (filled != entries.len) {
            return error.SnapshotLayoutMismatch;
        }
        return .{
            .allocator = allocator,
            .entries = entries,
            .id_stream = undefined,
            .length = 0,
            .pooled_blocks = 0,
            .generated = 0,
            .cached = 0,
            .pending = 0,
            .epoch = 0,
            .captured = false,
        };
    }

    /// Frees the shadows; the live buffers belong to the model.
    pub fn deinit(self: *Snapshot) void {
        assert(self.allocator.vtable != undefined);

        const entries = self.entries;
        self.entries = entries[0..0];
        for (entries) |entry| {
            freeShadow(entry.shadow);
        }
        self.allocator.free(entries);
    }

    /// Copies the sequence's recurrent state into the shadows.
    pub fn capture(self: *Snapshot, sequence: *generate.Sequence) !void {
        assert(sequence.model.plan.layer_count > 0);
        assert(sequence.cached == sequence.model.state.length);
        assert(sequence.epoch > 0);
        try self.verify(sequence);

        const stream = &sequence.model.ple.stream;
        for (self.entries) |entry| {
            assert(entry.shadow.size() >= entry.live.bytes);
            const shadow = entry.shadow.device();
            try stream.copy_d_to_d(&shadow, &entry.live, entry.live.bytes);
        }
        try stream.synchronize();
        for (self.entries) |entry| {
            epochs.markWritten(entry.shadow.device().pointer);
        }
        if (sequence.model.ple_open) {
            self.id_stream = sequence.model.id_stream;
        } else {
            assert(!sequence.model.ple_open);
        }
        self.length = sequence.model.state.length;
        self.pooled_blocks = sequence.model.state.pooled_blocks;
        self.generated = sequence.generated;
        self.cached = sequence.cached;
        self.pending = sequence.pending;
        self.epoch = sequence.epoch;
        self.captured = true;
        assert(self.captured);
    }

    /// Copies the shadows back and rewinds the sequence's logical position.
    ///
    /// The rows a diverged run wrote past `length` stay in the KV/indexer
    /// arenas; they cannot be read while the length is restored, and the
    /// ordinary append path overwrites them when the continuation reaches
    /// them. That is the position-as-meaning contract this restore relies on.
    pub fn restore(self: *Snapshot, sequence: *generate.Sequence) !void {
        assert(self.captured);
        if (sequence.epoch != self.epoch) {
            return error.SnapshotSequenceMismatch;
        }
        try self.verify(sequence);

        const stream = &sequence.model.ple.stream;
        for (self.entries) |entry| {
            assert(entry.live.bytes <= entry.shadow.size());
            assert(entry.shadow.written() == .written);
            const shadow = entry.shadow.device();
            try stream.copy_d_to_d(&entry.live, &shadow, entry.live.bytes);
        }
        try stream.synchronize();
        if (sequence.model.ple_open) {
            sequence.model.id_stream = self.id_stream;
        } else {
            assert(!sequence.model.ple_open);
        }
        sequence.model.state.length = self.length;
        sequence.model.state.pooled_blocks = self.pooled_blocks;
        sequence.generated = self.generated;
        sequence.cached = self.cached;
        sequence.pending = self.pending;
        assert(sequence.model.state.length == self.length);
        assert(sequence.cached == sequence.model.state.length);
    }

    /// Rejects a snapshot taken from another model or after a re-layout.
    fn verify(
        self: *const Snapshot,
        sequence: *const generate.Sequence,
    ) !void {
        assert(sequence.model.plan.layer_count > 0);

        if (self.entries.len != entryCount(sequence)) {
            return error.SnapshotLayoutMismatch;
        }
        var index: usize = 0;
        if (sequence.model.ple_open) {
            if (self.entries[index].live.pointer !=
                sequence.model.ple_block.buffers.conv_state.pointer)
            {
                return error.SnapshotLayoutMismatch;
            }
            index += 1;
        } else {
            assert(!sequence.model.ple_open);
        }
        var owned: [placement.layer_count]u32 = undefined;
        for (ownedLayers(sequence, &owned)) |layer| {
            if (sequence.model.state.layers[layer].gdn) |*cache| {
                if (self.entries[index].live.pointer != cache.conv.pointer) {
                    return error.SnapshotLayoutMismatch;
                }
                index += 1;
                if (self.entries[index].live.pointer != cache.recurrent.pointer) {
                    return error.SnapshotLayoutMismatch;
                }
                index += 1;
            }
        }
        if (index != self.entries.len) {
            return error.SnapshotLayoutMismatch;
        }
        assert(index == self.entries.len);
    }
};

/// Per-row restore points of one **verify** forward: the recurrent state after
/// each of its rows, so a rejected round restores row `m` in place instead of
/// re-appending the rows that stood (`verify(kept)`: 20 ms for one row, 29-39 ms
/// for three — the whole cost the reject-free rollback removes).
///
/// **Why per row, not per round.** A `k + 1`-row verify runs the Gated DeltaNet
/// recurrence through its rows in order, so the state after row `m` exists only
/// inside that pass (`gdn_decode_reg_state_rows` holds it in registers; the
/// prologue holds the conv ring in a window). Both kernels therefore write the
/// state they hold at each row boundary into this region when it is asked for;
/// nothing is recomputed on a restore.
///
/// **Every row but the last.** A round restores only when a draft failed, to the
/// row its last standing draft ended on (`host/src/engine/mtp.rs`'s
/// `run_round`), so the row it never asks for is the last one: the state after
/// the last row is the live state the forward leaves in place. No shadow is
/// written for it — one full recurrent tile a head a layer of traffic nothing
/// reads (118 MB a verify forward across the 36 layers).
///
/// **What a row holds.** One contiguous slot per owned GatedDeltaNet layer — its
/// conv ring and its recurrent state in `Snapshot`'s own order — and, on the
/// rank that owns the PLE block, its conv ring. The n-gram stream is host state
/// and is kept per row beside the device bytes. The KV and indexer rows are not
/// copied: they are addressed by absolute position, so a restore only rewinds
/// `State.length` and the ordinary append path overwrites what a rejected draft
/// wrote (`Snapshot`'s contract, unchanged).
///
/// **Where it lives.** One allocation of `rows * row_bytes`, taken at sequence
/// open before the expert tier sizes its pool (`reserveSequenceSnapshot`'s
/// reason, W6-MTP1 §4.3): 36 MB a row on rank 0 at the production shape, so
/// 144 MB at `k = 3` (four rows). It is a raw allocation, not a guarded one:
/// `captured` and `start` bound every read to a row the verify wrote, and the
/// wrong-draft verify gate compares the restored digest against the unassisted
/// sequence's at the same position.
pub const RowPoints = struct {
    /// Rows one capture can hold: `mtp_k_max + 1`.
    pub const rows_max: u32 = placement.mtp_k_max + 1;

    /// `rows_max` rows of `row_bytes` each: the region every row's state is
    /// written into, `row * row_bytes` apart.
    region: cuda_context.DeviceBuffer,
    rows: u32 = 0,
    row_bytes: u64 = 0,
    /// One slot per owned GatedDeltaNet layer, in walk order: the layer's plan
    /// index and its conv / recurrent offsets inside a row.
    slots: [placement.layer_count]Slot = undefined,
    slot_count: u32 = 0,
    /// The PLE conv ring's bytes inside a row, on the rank that owns the block
    /// (it is placed at offset 0).
    ple_conv_bytes: u64 = 0,
    /// The n-gram stream after each row (host state), when the block is owned.
    streams: [rows_max]ple.IdStream = undefined,
    /// Rows the last verify captured (its row count minus the last row), and
    /// the position its first row was appended at: row `m` is the state at
    /// `start + m + 1`.
    captured: u32 = 0,
    start: u32 = 0,

    pub const Slot = struct {
        index: u32,
        conv: u64,
        conv_bytes: u64,
        recurrent: u64,
        recurrent_bytes: u64,
    };

    /// Allocates the region for `rows` rows of `sequence`'s own state.
    pub fn init(
        allocator: std.mem.Allocator,
        sequence: *const generate.Sequence,
        rows: u32,
    ) !RowPoints {
        assert(allocator.vtable != undefined);
        assert(rows >= 1 and rows <= rows_max);
        assert(sequence.model.plan.layer_count > 0);

        var points: RowPoints = .{
            .region = .{ .pointer = 0, .bytes = 0 },
            .rows = rows,
        };
        var offset: u64 = 0;
        if (sequence.model.ple_open) {
            const bytes = sequence.model.ple_block.buffers.conv_state.bytes;
            assert(bytes > 0);
            points.ple_conv_bytes = bytes;
            offset += slotBytes(bytes);
        } else {
            assert(!sequence.model.ple_open);
        }
        var owned: [placement.layer_count]u32 = undefined;
        for (ownedLayers(sequence, &owned)) |index| {
            if (sequence.model.state.layers[index].gdn) |cache| {
                assert(points.slot_count < points.slots.len);
                assert(cache.conv.bytes > 0 and cache.recurrent.bytes > 0);
                var slot: Slot = .{
                    .index = index,
                    .conv = offset,
                    .conv_bytes = cache.conv.bytes,
                    .recurrent = 0,
                    .recurrent_bytes = cache.recurrent.bytes,
                };
                offset += slotBytes(slot.conv_bytes);
                slot.recurrent = offset;
                offset += slotBytes(slot.recurrent_bytes);
                points.slots[points.slot_count] = slot;
                points.slot_count += 1;
            } else {
                assert(sequence.model.state.layers[index].attention != null);
            }
        }
        if (points.slot_count == 0) return error.SnapshotLayoutMismatch;
        points.row_bytes = offset;
        assert(points.row_bytes > 0);
        points.region = try cuda_context.DeviceBuffer.allocate(
            state_module.allocationBytes(points.row_bytes * rows),
        );
        points.captured = 0;
        return points;
    }

    pub fn deinit(self: *RowPoints) void {
        assert(self.row_bytes > 0);
        assert(self.region.bytes >= self.row_bytes);
        self.region.free();
        self.region = .{ .pointer = 0, .bytes = 0 };
        self.row_bytes = 0;
        self.slot_count = 0;
        self.captured = 0;
    }

    /// One slot's byte length, rounded to 256 so every shadow starts aligned.
    fn slotBytes(bytes: u64) u64 {
        assert(bytes > 0);
        return (bytes + 255) / 256 * 256;
    }

    /// The slot a plan layer's state lives in, or null when this rank owns no
    /// such GatedDeltaNet layer.
    pub fn slotOf(self: *const RowPoints, layer: u32) ?Slot {
        for (self.slots[0..self.slot_count]) |slot| {
            if (slot.index == layer) return slot;
        } else {
            assert(self.slot_count <= self.slots.len);
        }
        return null;
    }

    /// The state buffer of `row` at `offset`, `bytes` long.
    pub fn view(
        self: *const RowPoints,
        row: u32,
        offset: u64,
        bytes: u64,
    ) cuda_context.DeviceBuffer {
        assert(row < rows_max);
        assert(offset + bytes <= self.row_bytes);
        assert((row + 1) * self.row_bytes <= self.region.bytes);
        return .{
            .pointer = self.region.pointer + row * self.row_bytes + offset,
            .bytes = bytes,
        };
    }

    /// The PLE conv ring's shadow for `row`, when this rank owns the block.
    pub fn pleConvOf(self: *const RowPoints, row: u32) ?cuda_context.DeviceBuffer {
        assert(row < rows_max);
        if (self.ple_conv_bytes == 0) return null;
        return self.view(row, 0, self.ple_conv_bytes);
    }

    /// Bytes one row holds.
    pub fn bytesPerRow(self: *const RowPoints) u64 {
        return self.row_bytes;
    }
};

/// A 64-bit digest of a sequence's recurrent state and logical position.
///
/// This is the checksum a rollback test compares through the ABI: if a restore
/// misses one buffer, or rewinds the position without the bytes, the digest
/// after the restore differs from the digest at capture. It copies to the host,
/// so it is a diagnostic and never a hot path. The buffer list is the
/// snapshot's own, so a buffer added to the snapshot is hashed without an edit
/// here.
pub fn digest(
    allocator: std.mem.Allocator,
    sequence: *const generate.Sequence,
) !u64 {
    assert(allocator.vtable != undefined);
    assert(sequence.model.plan.layer_count > 0);

    const buffers = try liveBuffers(allocator, sequence);
    defer allocator.free(buffers);
    var max_bytes: u64 = 1;
    for (buffers) |buffer| {
        max_bytes = @max(max_bytes, buffer.bytes);
    }
    const scratch = try allocator.alloc(u8, @intCast(max_bytes));
    defer allocator.free(scratch);

    var hasher = std.hash.Fnv1a_64.init();
    if (sequence.model.ple_open) {
        hasher.update(std.mem.asBytes(&sequence.model.id_stream));
    } else {
        assert(!sequence.model.ple_open);
    }
    hasher.update(std.mem.asBytes(&sequence.model.state.length));
    hasher.update(std.mem.asBytes(&sequence.model.state.pooled_blocks));
    for (buffers) |*buffer| {
        const width: u64 = buffer.bytes;
        hasher.update(std.mem.asBytes(&width));
        const bytes = scratch[0..@intCast(buffer.bytes)];
        try sequence.model.state.downloadRaw(buffer, bytes);
        hasher.update(bytes);
    }
    return hasher.final();
}

/// The live buffers a snapshot covers, in snapshot order.
fn liveBuffers(
    allocator: std.mem.Allocator,
    sequence: *const generate.Sequence,
) ![]cuda_context.DeviceBuffer {
    assert(allocator.vtable != undefined);
    assert(sequence.model.plan.layer_count > 0);

    const buffers = try allocator.alloc(cuda_context.DeviceBuffer, entryCount(sequence));
    var filled: usize = 0;
    if (sequence.model.ple_open) {
        buffers[filled] = sequence.model.ple_block.buffers.conv_state;
        filled += 1;
    } else {
        assert(!sequence.model.ple_open);
    }
    var owned: [placement.layer_count]u32 = undefined;
    for (ownedLayers(sequence, &owned)) |layer| {
        if (sequence.model.state.layers[layer].gdn) |cache| {
            buffers[filled] = cache.conv;
            filled += 1;
            buffers[filled] = cache.recurrent;
            filled += 1;
        } else {
            assert(sequence.model.state.layers[layer].attention != null);
        }
    }
    assert(filled == buffers.len);
    return buffers;
}

/// Buffers one snapshot shadows: the PLE conv ring plus each GDN pair.
fn entryCount(sequence: *const generate.Sequence) usize {
    assert(sequence.model.plan.layer_count > 0);
    assert(sequence.model.state.layer_count > 0);

    var owned: [placement.layer_count]u32 = undefined;
    var count: usize = if (sequence.model.ple_open) 1 else 0;
    for (ownedLayers(sequence, &owned)) |index| {
        if (sequence.model.state.layers[index].gdn != null) {
            count += 2;
        }
    }
    assert(count <= 1 + 2 * placement.layer_count);
    return count;
}

/// The decoder layers this sequence's model holds state for, in walk order.
///
/// The state's **scope** is every layer on the tiny fixture and this rank's own
/// range in a layer split, so a snapshot shadows the layers the model holds and
/// no others: a four-rank split's ranks each shadow their own, and the entry
/// list is the same on every rank that has the same layer kinds. The plan's
/// `layer_count` is the model's (48) and is not the set this state owns.
fn ownedLayers(
    sequence: *const generate.Sequence,
    buf: *[placement.layer_count]u32,
) []u32 {
    assert(sequence.model.state.layer_count > 0);
    assert(sequence.model.plan.layer_count > 0);

    const scope = sequence.model.state.scope;
    scope.check(sequence.model.config.num_hidden_layers);
    const list = scope.layers(buf);
    assert(list.len == sequence.model.state.layer_count);
    return list;
}

/// Allocates one shadow for `live` and records the pair.
fn appendEntry(
    entries: []Entry,
    filled: *usize,
    live: cuda_context.DeviceBuffer,
    stream: *const cuda_context.Stream,
) !void {
    assert(filled.* < entries.len);
    assert(live.bytes > 0);

    const writable = try guards.allocate(
        "snapshot.shadow",
        state_module.allocationBytes(live.bytes),
        stream,
        .must_write,
    );
    entries[filled.*] = .{ .live = live, .shadow = writable.seal() };
    filled.* += 1;
    assert(filled.* <= entries.len);
}

/// Releases a shadow allocated through `guards`.
fn freeShadow(shadow: epochs.Sealed) void {
    assert(shadow.size() > 0);
    assert(shadow.pointer != 0);

    const payload = shadow.device();
    guards.free(&payload) catch |err| {
        std.log.err(
            "cannot free a snapshot shadow: {s}",
            .{@errorName(err)},
        );
    };
}
