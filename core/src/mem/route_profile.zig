//! The routing profile: **how often each (layer, expert) was actually routed**,
//! measured on real forwards and read back by the residency policy.
//!
//! The tier's residency has two halves on every card: the pinned hot region the
//! loader fills, and an LRU fetch pool for everything else. Before this file the
//! hot region was the **first `hot` slabs of the walk's own numbering**, which in
//! a layer split is the first layer's experts `0 .. hot` - an arbitrary block,
//! independent of what the router selects. A card that routes the tail of the
//! distribution pays a cold fetch for the experts it actually needs while its
//! pinned slabs go unread. This instrument is what lets the policy spend the
//! same slabs on the experts the measurement names.
//!
//! **The currency is appearances, not tokens.** One cold slab costs exactly one
//! fetch however many tokens route to it, so the value of pinning a slab is how
//! often it would otherwise appear in a batch (`TierProvider.prepare` hands the
//! tier one batch at a time, and a pin removes every one of its fetches). A
//! slab routed by 1,000 tokens of one chunk and a slab routed by 10 both cost
//! one fetch; a slab that appears in all eight slices of a chunk costs up to
//! eight. Counting entries therefore measures the right thing for both shapes -
//! entries are distinct (layer, expert) pairs in a prefill batch and one token's
//! route in a decode step.
//!
//! The file is text and one row per nonzero (layer, expert): the profile is read
//! by the planner of a *later* process, so it has to be inspectable by hand and
//! diffable. `INFERNO_ROUTE_PROFILE=<prefix>` turns it on: rank `r` writes
//! `<prefix>.rank<r>` at the end of every forward, so the last write of a run is
//! that run's cumulative profile.

const std = @import("std");

const placement = @import("placement.zig");

const assert = std.debug.assert;

/// The environment variable that turns the instrument on. Rank `r` writes
/// `<value>.rank<r>`; the planner reads the same files back.
pub const variable = "INFERNO_ROUTE_PROFILE";

/// First line of the file, so a reader that finds something else refuses it
/// rather than parsing a stranger's numbers as route mass.
pub const tag = "inferno-route-profile 1";

/// Rows the counter has: one per `(layer, expert)` of the whole schedule, which
/// is the address space `TierProvider` reports selections in.
pub const rows: u32 = placement.layer_count * placement.experts_total;

/// Counts one route entry of `layer`'s `expert`. Callers pass the forward's own
/// global ids: a rank in a layer split sees only its own layers, and an
/// expert-parallel rank only its own 128 experts, so a profile is that rank's
/// view and is read back as one.
fn recordCounts(counts: []u32, layer: u32, expert: u32) void {
    assert(counts.len == rows);
    assert(layer < placement.layer_count);
    assert(expert < placement.experts_total);

    const index = layer * placement.experts_total + expert;
    assert(index < rows);
    counts[index] +|= 1;
}

/// One rank's profile while it is being measured, and the file it is written to.
pub const Writer = struct {
    /// One count per `layer * experts_total + expert`.
    counts: []u32,
    /// Forwards recorded so far: what the counts cover.
    forwards: u32,
    /// The file `dump` writes.
    path: []const u8,
    rank: u32,

    /// Opens the counter for `rank`, writing `<prefix>.rank<rank>`.
    pub fn init(
        allocator: std.mem.Allocator,
        prefix: []const u8,
        rank: u32,
    ) !Writer {
        assert(prefix.len > 0);
        assert(rank < placement.rank_count);

        const path = try std.fmt.allocPrint(allocator, "{s}.rank{d}", .{
            prefix,
            rank,
        });
        errdefer allocator.free(path);
        const counts = try allocator.alloc(u32, rows);
        @memset(counts, 0);
        return .{
            .counts = counts,
            .forwards = 0,
            .path = path,
            .rank = rank,
        };
    }

    pub fn deinit(self: *Writer, allocator: std.mem.Allocator) void {
        assert(self.counts.len == rows);
        assert(self.path.len > 0);

        allocator.free(self.counts);
        allocator.free(self.path);
        self.counts = &.{};
        self.path = &.{};
    }

    /// One route entry: `expert` was in a batch of `layer`.
    pub fn record(self: *Writer, layer: u32, expert: u32) void {
        assert(self.counts.len == rows);
        assert(self.rank < placement.rank_count);

        recordCounts(self.counts, layer, expert);
    }

    /// Counts are cumulative over the process's forwards, so the number of
    /// forwards they cover is part of the file.
    pub fn endForward(self: *Writer) void {
        assert(self.counts.len == rows);
        assert(self.forwards < std.math.maxInt(u32));

        self.forwards += 1;
    }

    /// Writes the whole counter, overwriting the file: a run's last dump is its
    /// cumulative profile, and a reader never sees two runs interleaved.
    pub fn dump(self: *const Writer) !void {
        assert(self.counts.len == rows);
        assert(self.path.len > 0);

        var file = try std.fs.cwd().createFile(self.path, .{});
        defer file.close();
        var buffered = std.io.bufferedWriter(file.writer());
        const writer = buffered.writer();
        try writer.print("{s}\nrank {d} forwards {d}\n", .{
            tag,
            self.rank,
            self.forwards,
        });
        for (self.counts, 0..) |count, index| {
            if (count == 0) continue;
            const layer = index / placement.experts_total;
            const expert = index % placement.experts_total;
            try writer.print("{d} {d} {d}\n", .{ layer, expert, count });
        }
        try buffered.flush();
    }
};

/// One rank's profile as the planner reads it back.
pub const Measured = struct {
    /// One count per `layer * experts_total + expert`, zero for a pair the
    /// recorded forwards never routed.
    counts: []u32,
    /// Forwards the counts cover.
    forwards: u32,
    /// The rank the file named.
    rank: u32,

    pub fn deinit(self: *Measured, allocator: std.mem.Allocator) void {
        assert(self.counts.len == rows);
        assert(self.rank < placement.rank_count);

        allocator.free(self.counts);
        self.counts = &.{};
    }

    /// Route entries recorded in total: the denominator of a mass share.
    pub fn entries(self: *const Measured) u64 {
        assert(self.counts.len == rows);
        assert(self.forwards <= std.math.maxInt(u32));

        var total: u64 = 0;
        for (self.counts) |count| total += count;
        return total;
    }
};

/// Bytes a profile file may occupy before the planner refuses it. The bound is
/// a refusal rather than an allocation: 48 x 512 rows of three decimal numbers
/// is ~0.5 MB, and a file that needs more is not one of ours.
pub const bytes_max: usize = 64 << 20;

/// Reads `<prefix>.rank<rank>` and returns the profile the planner derives a
/// residency map from. A missing file is `error.RouteProfileMissing`: a demand
/// policy with no measurement is a refusal, never a fallback to the even split.
pub fn load(
    allocator: std.mem.Allocator,
    prefix: []const u8,
    rank: u32,
) !Measured {
    assert(prefix.len > 0);
    assert(rank < placement.rank_count);

    const path = try std.fmt.allocPrint(allocator, "{s}.rank{d}", .{
        prefix,
        rank,
    });
    defer allocator.free(path);
    const text = std.fs.cwd().readFileAlloc(
        allocator,
        path,
        bytes_max,
    ) catch |err| switch (err) {
        error.FileNotFound => return Error.RouteProfileMissing,
        else => return err,
    };
    defer allocator.free(text);
    return parse(allocator, text, rank);
}

pub const Error = error{
    /// The prefix names no file for this rank.
    RouteProfileMissing,
    /// The file is not a profile this tree wrote.
    RouteProfileMalformed,
    /// The file names a rank other than the one asked for: two ranks' counts
    /// are not interchangeable.
    RouteProfileRankMismatch,
};

/// Parses a profile's text. The first line is the tag, the second the rank and
/// the forwards it covers, and every later line is `layer expert count`.
pub fn parse(
    allocator: std.mem.Allocator,
    text: []const u8,
    rank: u32,
) !Measured {
    assert(text.len > 0);
    assert(rank < placement.rank_count);

    var lines = std.mem.splitScalar(u8, text, '\n');
    const header = lines.next() orelse return Error.RouteProfileMalformed;
    if (!std.mem.eql(u8, std.mem.trimRight(u8, header, "\r"), tag)) {
        return Error.RouteProfileMalformed;
    }
    const summary = lines.next() orelse return Error.RouteProfileMalformed;
    const counts = try allocator.alloc(u32, rows);
    var measured = Measured{ .counts = counts, .forwards = 0, .rank = rank };
    errdefer measured.deinit(allocator);
    @memset(counts, 0);
    var fields = std.mem.tokenizeAny(u8, summary, " \t\r");
    if (!std.mem.eql(u8, fields.next() orelse "", "rank")) {
        return Error.RouteProfileMalformed;
    }
    const file_rank = std.fmt.parseInt(u32, fields.next() orelse "", 10) catch
        return Error.RouteProfileMalformed;
    if (file_rank != rank) return Error.RouteProfileRankMismatch;
    if (!std.mem.eql(u8, fields.next() orelse "", "forwards")) {
        return Error.RouteProfileMalformed;
    }
    measured.forwards = std.fmt.parseInt(u32, fields.next() orelse "", 10) catch
        return Error.RouteProfileMalformed;
    while (lines.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0) continue;
        var row = std.mem.tokenizeAny(u8, trimmed, " \t");
        const layer = std.fmt.parseInt(u32, row.next() orelse "", 10) catch
            return Error.RouteProfileMalformed;
        const expert = std.fmt.parseInt(u32, row.next() orelse "", 10) catch
            return Error.RouteProfileMalformed;
        const count = std.fmt.parseInt(u32, row.next() orelse "", 10) catch
            return Error.RouteProfileMalformed;
        if (layer >= placement.layer_count or
            expert >= placement.experts_total or count == 0)
        {
            return Error.RouteProfileMalformed;
        } else {
            assert(layer < placement.layer_count);
        }
        counts[layer * placement.experts_total + expert] = count;
    }
    return measured;
}

test "a profile round-trips through its file, and the reader refuses a stranger's" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const prefix = try tmp.dir.realpathAlloc(allocator, ".");
    defer allocator.free(prefix);

    var writer = try Writer.init(allocator, prefix, 2);
    defer writer.deinit(allocator);
    writer.record(24, 0);
    writer.record(24, 0);
    writer.record(35, 511);
    writer.endForward();
    try writer.dump();

    var measured = try load(allocator, prefix, 2);
    defer measured.deinit(allocator);
    try std.testing.expectEqual(@as(u32, 1), measured.forwards);
    try std.testing.expectEqual(@as(u64, 3), measured.entries());
    try std.testing.expectEqual(
        @as(u32, 2),
        measured.counts[24 * placement.experts_total],
    );
    try std.testing.expectEqual(
        @as(u32, 1),
        measured.counts[35 * placement.experts_total + 511],
    );
    // A file the tree did not write is refused by name, not read as mass.
    try std.testing.expectError(
        Error.RouteProfileRankMismatch,
        load(allocator, prefix, 3),
    );
    var text = try std.fs.cwd().readFileAlloc(allocator, writer.path, bytes_max);
    defer allocator.free(text);
    text[0] = 'x';
    var file = try std.fs.cwd().createFile(writer.path, .{});
    defer file.close();
    try file.writeAll(text);
    try std.testing.expectError(
        Error.RouteProfileMalformed,
        load(allocator, prefix, 2),
    );
}
