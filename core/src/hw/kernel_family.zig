//! `INFERNO_LAYER_COST`'s **family** attribution: where a layer's device time
//! goes, in the ten families the peer engine prints beside its own wall.
//!
//! The per-layer table answers *which layer* costs what (`moe` / `attention` /
//! `rest`); it lumps an indexed layer's whole 1,100 ms attention block into one
//! number. That lump is the reason every decision after the per-layer table was
//! aimed blind: our `attention` is 3,009 ms per rank at 262 k and the peer
//! engine's is six families (`QSA projections`, `indexer`, `QSA attention`,
//! `hyper read`, ...) of which the largest is 297 ms. Which of ours is the
//! 3,009 is not a question a kernel-name table can answer on its own either,
//! because the same entry point serves several families: `gemv_q8_rows_mma_staged`
//! is the QSA projections, the GDN projections, the shared expert and the router.
//!
//! So the bucket is the **phase**, named by `model/exec.zig` at the seam the
//! phase begins (`gdnBlock`, `indexer`, `attend`, `moeRoutedSlab`, ...), and the
//! kernel name is recorded **inside** the bucket so a reader can check that the
//! bucket holds what its label claims. The mechanism is the one
//! `kernel_audit.zig` uses: an event pair around every launch, read once.
//! Unlike that instrument this one is neither a stride sample nor a dump of an
//! early forward: it records **one whole forward** past
//! `INFERNO_LAYER_COST_SKIP` and then stops, so every launch in that forward is
//! attributed and the arm's other forwards keep an uninstrumented wall.
//!
//! **One table per model, not one per process.** A layer split runs four ranks
//! as four threads of one process, each walking twelve disjoint layers of the
//! same table's row space; the state below therefore lives in `Table`, owned by
//! the model that walks it, and the launch hook reaches it through the
//! thread-local `bound` pointer. A process-global did work for one rank and
//! raced for four (it panicked on the second rank's first forward).
//!
//! **What the numbers are, and the one thing they are not.** A launch's elapsed
//! time between its two events is that kernel's device time. The sum over a
//! family is therefore *compute*, and it excludes everything the host waits
//! for: the tier's exposed fetch, the route readback, the hop. That is
//! deliberate - it is the quantity the peer engine's table states - and it
//! means the family total is less than the layer lap it sits inside. The
//! difference is the exposed fetch plus the host's own time, and the arm's
//! `exposed_ms` column is the number it must roughly match.
//!
//! The event pair is not free: each record is a small quantity of device work,
//! so a family made of many tiny launches reads high by up to ~1-2 us per
//! launch. A launch count is printed with every family so that inflation is
//! visible rather than assumed away.

const std = @import("std");

const context = @import("cuda_context.zig");

const assert = std.debug.assert;

/// The families a layer's cost is attributed to, in the order the peer engine
/// prints them, plus `other` for a launch that reached the device outside any
/// named phase. `other` is not a bucket to be tolerated: a phase seam missing
/// from `model/exec.zig` shows up there, and it is printed when nonzero.
pub const Family = enum(u8) {
    inputs,
    ple,
    hyper_read,
    gdn,
    qsa_projections,
    indexer,
    qsa_attention,
    router,
    shared_expert,
    routed_experts,
    hyper_write,
    other,
};

pub const family_count: usize = @typeInfo(Family).@"enum".fields.len;

/// Rows the table holds: one per model layer (`placement.layer_count` is 48)
/// plus the `outside` row that holds the work *between* layers - the embedding
/// gather or the residual receive, the final mixer, the head. A model wider
/// than 127 layers trips the assert in `beginLayer` rather than folding two
/// layers' cost into one row.
pub const rows_max: usize = 128;
pub const outside_row: u16 = rows_max - 1;

/// One row: nanoseconds and launches per family.
const Row = struct {
    ns: [family_count]u64 = @splat(0),
    launches: [family_count]u32 = @splat(0),
};

/// Distinct kernel names one family keeps before the rest are summed into its
/// `other` entry. A forward launches ~40 distinct entry points over twelve
/// families; this is wide enough that a family's top name is always its own.
const names_per_family: usize = 12;
const NameRow = struct {
    name: [*:0]const u8 = "",
    ns: u64 = 0,
    launches: u32 = 0,
};

/// Launches one recorded forward may hold. A 16,384-token chunk issues ~35,000
/// launches over 48 layers on one rank, so a twelve-layer stage of four
/// 4,096-token walks is ~11,000 (measured, 11,288 for the whole 48 layers at a
/// 4,096-token chunk); this bound is 3x that and a forward past it reports
/// `dropped` rather than shortening the table silently.
pub const pending_max: usize = 32_768;

/// One bracketed launch: where it belongs and the two events around it.
const Pending = struct {
    name: [*:0]const u8 = "",
    start: ?context.Event = null,
    end: ?context.Event = null,
    row: u16 = outside_row,
    family: Family = .other,
};

/// One rank's table: the switch, the row being filled, the launches bracketed
/// and the totals they read back into. Owned by the model that walks it, so
/// four ranks' tables are four objects and a rank's own thread binds the one it
/// is filling (`bind`).
pub const Table = struct {
    /// Whether the operator asked for the table (`INFERNO_LAYER_COST`), set
    /// from the forward's own read of the switch.
    enabled: bool = false,
    /// Whether this forward's launches are being bracketed. One forward per
    /// table, so the arm's other forwards keep an uninstrumented wall.
    recording: bool = false,
    /// Whether the one recorded forward has been read and is printable.
    ready: bool = false,
    printed: bool = false,
    /// `INFERNO_LAYER_COST_SKIP`: forwards to pass before the recorded one, so
    /// the table is not the arm's cold first forward.
    skip_forwards: u32 = 0,
    forwards_seen: u32 = 0,
    /// The rank this table belongs to, printed with it.
    rank: u32 = 0,

    /// The bucket a launch lands in: the phase last named and the row (a layer,
    /// or `outside_row`) that phase runs for.
    phase: Family = .other,
    row: u16 = outside_row,

    rows: [rows_max]Row = [_]Row{.{}} ** rows_max,
    names: [family_count][names_per_family]NameRow = [_][names_per_family]NameRow{
        [_]NameRow{.{}} ** names_per_family,
    } ** family_count,
    name_counts: [family_count]u8 = @splat(0),
    /// Launches of each family whose name did not fit `names_per_family`.
    name_other_ns: [family_count]u64 = @splat(0),
    name_other_launches: [family_count]u32 = @splat(0),

    pending: [pending_max]Pending = undefined,
    pending_count: usize = 0,
    /// Launches issued while recording, including the ones that took no event
    /// pair (`dropped`, `untimed`). The launches the table holds against this is
    /// its coverage.
    issued: u64 = 0,
    dropped: u64 = 0,
    /// Launches on the driver's legacy (null) stream, which `Event.record`
    /// cannot bracket. Counted so the table names the omission, not panics.
    untimed: u64 = 0,
    /// Whether the launch in flight took an event pair, so `endLaunch` closes
    /// the right entry.
    open_launch: bool = false,

    /// Starts a forward: reads the switch once, counts forwards, and decides
    /// whether this is the one that gets attributed. Rows, names and the pending
    /// buffer are cleared only when a recording actually begins, so a forward
    /// that is not recorded costs a branch and a counter bump. Binding is what
    /// makes the launches of this thread reach this table.
    pub fn beginForward(self: *Table, requested: bool, rank: u32) void {
        assert(!self.recording);
        assert(self.row == outside_row);

        self.enabled = requested;
        self.rank = rank;
        self.forwards_seen +%= 1;
        bind(self);
        if (!self.enabled or self.ready) return;
        if (self.skip_forwards == 0) self.skip_forwards = skipRequest();
        if (self.skip_forwards > 0 and self.forwards_seen <= self.skip_forwards) return;
        self.recording = true;
        self.phase = .other;
        self.rows = [_]Row{.{}} ** rows_max;
        self.names = [_][names_per_family]NameRow{
            [_]NameRow{.{}} ** names_per_family,
        } ** family_count;
        self.name_counts = @splat(0);
        self.name_other_ns = @splat(0);
        self.name_other_launches = @splat(0);
        self.pending_count = 0;
        self.issued = 0;
        self.dropped = 0;
        self.untimed = 0;
        self.open_launch = false;
    }

    /// Names the family the next launches belong to. Called at the seam a phase
    /// begins and **unconditionally** (it is one store), because a phase
    /// labelled only when the table is on is a phase whose label can be wrong
    /// in the run that prints it.
    pub fn setPhase(self: *Table, next: Family) void {
        assert(@intFromEnum(next) < family_count);
        assert(@intFromEnum(self.phase) < family_count);

        self.phase = next;
    }

    /// Names the layer whose launches follow. `index` is the **global** layer
    /// index, so a layer split's four ranks write disjoint rows of one table.
    pub fn beginLayer(self: *Table, index: u32) void {
        assert(index < outside_row);
        assert(index < rows_max);

        self.row = @intCast(index);
        self.phase = .other;
    }

    /// Ends a layer walk: everything after this and before the next
    /// `beginLayer` is the outside row (embedding or receive, mixer, head).
    pub fn endLayerWalk(self: *Table) void {
        assert(self.row != outside_row);
        assert(self.row < rows_max);

        self.row = outside_row;
        self.phase = .inputs;
    }

    /// Reads the recorded forward: waits each end event out, adds its elapsed
    /// time to its family and row, and frees the events.
    pub fn endForward(self: *Table) void {
        if (!self.recording) {
            unbind(self);
            return;
        }
        self.recording = false;
        self.open_launch = false;
        self.readPending();
        self.destroyPending();
        self.row = outside_row;
        self.phase = .other;
        self.ready = true;
        unbind(self);
    }

    /// Drops a recorded forward without reading it: the forward failed, so the
    /// launches after the failure may never complete and their events cannot be
    /// waited on.
    pub fn abandonForward(self: *Table) void {
        if (self.recording) {
            self.recording = false;
            self.open_launch = false;
            self.destroyPending();
        } else {
            assert(!self.recording);
        }
        self.row = outside_row;
        self.phase = .other;
        unbind(self);
    }

    /// Records the start event of one launch. Events are created per launch and
    /// destroyed when the forward is read, because only a bounded window of them
    /// can be live: one pair per launch of the one recorded forward.
    fn beginLaunch(self: *Table, name: [*:0]const u8, stream: context.Stream) void {
        assert(name[0] != 0);
        assert(@intFromEnum(self.phase) < family_count);

        self.open_launch = false;
        if (!self.recording) return;
        self.issued += 1;
        if (@intFromPtr(stream.handle) == 0) {
            // Some long-context paths launch on the driver's legacy stream, and
            // `Event.record` refuses a zero handle: counted, never attempted.
            self.untimed += 1;
            return;
        }
        if (self.pending_count == pending_max) {
            self.dropped += 1;
            return;
        }
        self.open_launch = true;
        self.recordStart(name, stream);
    }

    /// Brackets one launch: takes the next slot, writes the entry and records
    /// the start event on the launch's own stream.
    fn recordStart(self: *Table, name: [*:0]const u8, stream: context.Stream) void {
        assert(self.recording);
        assert(self.open_launch);
        assert(self.pending_count < pending_max);

        const index = self.pending_count;
        self.pending_count += 1;
        self.pending[index] = .{ .name = name, .row = self.row, .family = self.phase };
        self.pending[index].start = context.Event.create() catch {
            self.abandon();
            return;
        };
        self.pending[index].start.?.record(&stream) catch {
            self.abandon();
        };
        assert(self.pending[index].row < rows_max);
    }

    /// Records the end event of the launch `beginLaunch` opened, if any.
    fn endLaunch(self: *Table, stream: context.Stream) void {
        if (!self.open_launch) return;
        self.open_launch = false;
        if (!self.recording or self.pending_count == 0) return;
        const index = self.pending_count - 1;
        if (self.pending[index].end != null) return;
        self.pending[index].end = context.Event.create() catch {
            self.abandon();
            return;
        };
        self.pending[index].end.?.record(&stream) catch {
            self.abandon();
        };
    }

    /// Stops recording and says why. The table is dropped rather than printed
    /// short: a partial attribution is not a smaller table, it is a different
    /// one.
    fn abandon(self: *Table) void {
        assert(self.recording);
        assert(self.pending_count <= pending_max);

        self.recording = false;
        self.open_launch = false;
        std.debug.print(
            "layer cost families: rank {d} stopped at launch {d}\n",
            .{ self.rank, self.pending_count },
        );
        self.destroyPending();
    }

    /// Waits out and files every bracketed launch.
    fn readPending(self: *Table) void {
        assert(!self.recording);
        assert(self.pending_count <= pending_max);

        var index: usize = 0;
        while (index < self.pending_count) : (index += 1) {
            const entry = &self.pending[index];
            if (entry.start == null or entry.end == null) {
                self.dropped += 1;
                continue;
            }
            entry.end.?.synchronize() catch {
                self.dropped += 1;
                continue;
            };
            const ns = context.Event.elapsed_nanoseconds(
                &entry.start.?,
                &entry.end.?,
            ) catch {
                self.dropped += 1;
                continue;
            };
            self.rows[entry.row].ns[@intFromEnum(entry.family)] += ns;
            self.rows[entry.row].launches[@intFromEnum(entry.family)] += 1;
            self.noteName(entry.family, entry.name, ns);
        }
    }

    /// Files one launch's time under its kernel name inside its family.
    fn noteName(self: *Table, family: Family, name: [*:0]const u8, ns: u64) void {
        const slot = @intFromEnum(family);
        assert(slot < family_count);
        assert(name[0] != 0);

        var index: u8 = 0;
        while (index < self.name_counts[slot]) : (index += 1) {
            const known = std.mem.span(self.names[slot][index].name);
            if (std.mem.eql(u8, known, std.mem.span(name))) {
                self.names[slot][index].ns += ns;
                self.names[slot][index].launches += 1;
                return;
            }
        }
        if (self.name_counts[slot] == names_per_family) {
            self.name_other_ns[slot] += ns;
            self.name_other_launches[slot] += 1;
            return;
        }
        assert(self.name_counts[slot] < names_per_family);
        const count = self.name_counts[slot];
        self.names[slot][count] = .{ .name = name, .ns = ns, .launches = 1 };
        self.name_counts[slot] += 1;
    }

    fn destroyPending(self: *Table) void {
        assert(self.pending_count <= pending_max);
        assert(!self.recording);

        for (self.pending[0..self.pending_count]) |*entry| {
            if (entry.start) |event| event.destroy();
            if (entry.end) |event| event.destroy();
            entry.start = null;
            entry.end = null;
        }
        self.pending_count = 0;
    }

    /// Says once that the table is ready and over which forward. The numbers
    /// themselves are printed where a reader wants them: the per-layer columns
    /// on `layer cost`'s own row line and the per-rank totals on its footer,
    /// both in `model/loaded.zig`, so a family and the laps it sits inside are
    /// read side by side.
    pub fn print(self: *Table) void {
        if (!self.enabled or !self.ready or self.printed) return;
        self.printed = true;
        std.debug.print(
            "layer cost families rank={d} recorded_forward={d} " ++
                "launches={d} issued={d} dropped={d} untimed={d}\n",
            .{
                self.rank,
                self.forwards_seen,
                self.familyLaunches(),
                self.issued,
                self.dropped,
                self.untimed,
            },
        );
        self.printNames();
    }

    /// One line per kernel name inside a family: the device milliseconds and the
    /// launch count that family is made of.
    ///
    /// The family columns say *which* family a layer's device time went to and
    /// the seam table in the task doc says which kernels a family holds, but a
    /// family of six kernels is not actionable until the split inside it is
    /// printed - `gdn` holds four input projections beside `gdn_prefill`, and a
    /// kernel target chosen from the family total can therefore be aimed at the
    /// smaller half. The names are recorded by `noteName` on every recorded
    /// launch already; this is the readout of that record, printed once with the
    /// table and only when the table is on.
    fn printNames(self: *const Table) void {
        assert(self.printed);
        assert(!self.recording);

        var slot: usize = 0;
        while (slot < family_count) : (slot += 1) {
            const count = self.name_counts[slot];
            assert(count <= names_per_family);
            var index: u8 = 0;
            while (index < count) : (index += 1) {
                const entry = self.names[slot][index];
                if (entry.launches == 0) continue;
                std.debug.print(
                    "layer cost kernel rank={d} family={s} name={s} " ++
                        "launches={d} device_ms={d:.3}\n",
                    .{
                        self.rank,
                        @tagName(@as(Family, @enumFromInt(slot))),
                        std.mem.span(entry.name),
                        entry.launches,
                        @as(f64, @floatFromInt(entry.ns)) / 1e6,
                    },
                );
            }
            if (self.name_other_launches[slot] > 0) {
                std.debug.print(
                    "layer cost kernel rank={d} family={s} name=other " ++
                        "launches={d} device_ms={d:.3}\n",
                    .{
                        self.rank,
                        @tagName(@as(Family, @enumFromInt(slot))),
                        self.name_other_launches[slot],
                        @as(f64, @floatFromInt(self.name_other_ns[slot])) / 1e6,
                    },
                );
            }
        }
    }

    /// Nanoseconds one family cost this rank over every row, for the footer.
    pub fn totalNs(self: *const Table, family: Family) u64 {
        return self.familyNs(outside_row, family) + self.layerTotalNs(family);
    }

    /// Milliseconds one family cost one row: the column `layer cost` carries
    /// beside the layer's own laps, so a family and the lap it sits inside are
    /// read on one line. Zero for a layer this rank does not walk.
    pub fn familyMs(self: *const Table, row_index: u16, family: Family) f64 {
        assert(row_index < rows_max);
        assert(@intFromEnum(family) < family_count);

        return @as(f64, @floatFromInt(self.familyNs(row_index, family))) / 1e6;
    }

    /// Milliseconds one family cost this rank over every row, for the footer,
    /// whose denominator is `deviceMs` - the share is `totalMs / deviceMs`.
    pub fn totalMs(self: *const Table, family: Family) f64 {
        assert(@intFromEnum(family) < family_count);
        assert(self.totalNs(family) <= self.deviceNs());

        return @as(f64, @floatFromInt(self.totalNs(family))) / 1e6;
    }

    /// The device time the recorded forward holds in milliseconds: the
    /// denominator of every family's share, and the number a reader checks the
    /// family columns sum to.
    pub fn deviceMs(self: *const Table) f64 {
        assert(self.rows.len == rows_max);
        return @as(f64, @floatFromInt(self.deviceNs())) / 1e6;
    }

    /// Whether this forward's rows are **the recorded forward's**: true on
    /// exactly the forward whose launches were bracketed, and false on every
    /// other forward of the arm and after `print` has run. The per-layer line
    /// and the footer carry the family columns only when this is true, so a
    /// column is never a lap of one forward beside a family of another.
    pub fn attributable(self: *const Table) bool {
        assert(self.rows.len == rows_max);
        assert(!self.recording or !self.ready);

        return self.enabled and self.ready and !self.printed;
    }

    /// Nanoseconds one family cost one row: the column the per-layer table
    /// carries. A layer this rank does not walk reads 0, which is what a layer
    /// split's four ranks printing four tables means.
    pub fn familyNs(self: *const Table, row_index: u16, family: Family) u64 {
        assert(row_index < rows_max);
        assert(@intFromEnum(family) < family_count);

        return self.rows[row_index].ns[@intFromEnum(family)];
    }

    fn layerTotalNs(self: *const Table, family: Family) u64 {
        assert(@intFromEnum(family) < family_count);

        var sum: u64 = 0;
        var index: u16 = 0;
        while (index < outside_row) : (index += 1) {
            sum += self.rows[index].ns[@intFromEnum(family)];
        }
        return sum;
    }

    /// Launches the recorded forward's table holds.
    fn familyLaunches(self: *const Table) u64 {
        var sum: u64 = 0;
        for (self.rows) |table| {
            for (table.launches) |count| sum += count;
        }
        return sum;
    }

    /// The device time the recorded forward holds, over every row and family.
    pub fn deviceNs(self: *const Table) u64 {
        var sum: u64 = 0;
        for (self.rows) |table| {
            for (table.ns) |ns| sum += ns;
        }
        return sum;
    }

    /// Whether the table has been printed, so a caller can skip its own copy.
    pub fn reported(self: *const Table) bool {
        return self.printed;
    }
};

/// The table the launching thread is filling. A layer split runs the ranks as
/// four threads of one process, so this is the one piece of state that must be
/// per thread: each thread walks its own model and binds its own table for the
/// duration of a forward, and unbinds it when the forward ends.
threadlocal var bound: ?*Table = null;

/// Binds this thread's launches to `table`.
fn bind(table: *Table) void {
    assert(table.rows.len == rows_max);
    bound = table;
}

/// Releases the binding, if it is this table's: a model that abandoned a
/// forward must not unbind a table another one has since bound.
fn unbind(table: *Table) void {
    assert(table.rows.len == rows_max);
    if (bound) |held| {
        if (held == table) bound = null;
    }
}

/// Whether launches are being bracketed right now: the launch hook's one
/// branch in a normal run.
pub fn active() bool {
    const table = bound orelse return false;
    return table.recording;
}

/// Records the start event of one launch on the bound table, if there is one.
/// Called by `hw/kernel.zig` for every launch; with no table bound and no
/// recording it is one pointer load and a branch.
pub fn beginLaunch(name: [*:0]const u8, stream: context.Stream) void {
    assert(name[0] != 0);
    const table = bound orelse return;
    if (!table.recording) return;
    table.beginLaunch(name, stream);
}

/// Records the end event of the launch `beginLaunch` opened.
pub fn endLaunch(stream: context.Stream) void {
    const table = bound orelse return;
    if (!table.recording) return;
    table.endLaunch(stream);
}

/// `INFERNO_LAYER_COST_SKIP` as a forward count.
fn skipRequest() u32 {
    const text = std.posix.getenv("INFERNO_LAYER_COST_SKIP") orelse return 0;
    return std.fmt.parseInt(u32, text, 10) catch 0;
}

/// The state a test moves, so it can put it back: the table is per model, but
/// the binding is per thread and a test that left it set would attribute the
/// next launch of this thread.
const Saved = struct {
    bound_table: ?*Table,
    row: u16,
    phase: Family,

    fn capture(table: *const Table) Saved {
        return .{ .bound_table = bound, .row = table.row, .phase = table.phase };
    }

    fn restore(self: Saved, table: *Table) void {
        bound = self.bound_table;
        table.row = self.row;
        table.phase = self.phase;
    }
};

// The classification is the label, not the kernel name: one entry point serves
// several families (the row-batched GEMV is the QSA projections, the GDN
// projections, the shared expert and the router), so a name table alone cannot
// say which launch it was. This is the property the table relies on.
test "the phase and the row a launch is filed under are the ones last named" {
    var table = Table{};
    const saved = Saved.capture(&table);
    defer saved.restore(&table);

    table.setPhase(.ple);
    table.beginLayer(27);
    try std.testing.expect(table.row == 27);
    try std.testing.expect(table.phase == .other);
    table.setPhase(.indexer);
    try std.testing.expect(table.phase == .indexer);
    table.setPhase(.qsa_attention);
    try std.testing.expect(table.phase == .qsa_attention);
    table.endLayerWalk();
    try std.testing.expect(table.row == outside_row);
    try std.testing.expect(table.phase == .inputs);
}

test "a table nobody asked for records nothing, and binding is per thread" {
    var table = Table{};
    const saved = Saved.capture(&table);
    defer saved.restore(&table);

    table.beginForward(false, 3);
    try std.testing.expect(!table.recording);
    try std.testing.expect(!table.enabled);
    try std.testing.expect(bound == &table);
    try std.testing.expect(!active());
    table.endForward();
    try std.testing.expect(bound == null);
    try std.testing.expect(table.row == outside_row);
}

test "a family's nanosecond columns are per row, and the footer sums every row" {
    var table = Table{};
    const saved = Saved.capture(&table);
    defer saved.restore(&table);

    table.rows[7].ns[@intFromEnum(Family.gdn)] = 5_000;
    table.rows[7].ns[@intFromEnum(Family.indexer)] = 900;
    table.rows[outside_row].ns[@intFromEnum(Family.inputs)] = 40;
    try std.testing.expectEqual(table.familyNs(7, .gdn), 5_000);
    try std.testing.expectEqual(table.familyNs(7, .indexer), 900);
    // A layer another rank walks reads 0 in this rank's table.
    try std.testing.expectEqual(table.familyNs(8, .gdn), 0);
    try std.testing.expectEqual(table.totalNs(.gdn), 5_000);
    try std.testing.expectEqual(table.totalNs(.inputs), 40);
    try std.testing.expectEqual(table.deviceNs(), 5_940);
}

test "the printed columns are the recorded forward's, and only then" {
    var table = Table{};
    const saved = Saved.capture(&table);
    defer saved.restore(&table);

    // A table nobody asked for has no columns to print, whatever it holds.
    table.rows[3].ns[@intFromEnum(Family.routed_experts)] = 1_500_000;
    try std.testing.expect(!table.attributable());
    try std.testing.expectEqual(table.familyMs(3, .routed_experts), 1.5);
    try std.testing.expectEqual(table.totalMs(.routed_experts), 1.5);
    try std.testing.expectEqual(table.deviceMs(), 1.5);

    // An enabled table that has not read a forward back has nothing either: its
    // rows are mid-bracket, and `printing` one forward's families beside
    // another's laps is the defect the gate is `ready and !printed`.
    table.enabled = true;
    try std.testing.expect(!table.attributable());
    table.ready = true;
    try std.testing.expect(table.attributable());
    // `print` takes the columns away from every forward after the recorded one.
    table.print();
    try std.testing.expect(!table.attributable());
    try std.testing.expect(table.reported());
}
