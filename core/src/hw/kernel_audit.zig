//! I-065 kernel audit: per-launch device-event time for one decode step.
//!
//! `kernel.Function.launch` brackets every launch with an event pair while a
//! forward is in flight, and `exec.Model.forward` dumps the aggregate for the
//! first one-token forward, then switches the recorder off. Enabled only by
//! `INFERNO_KERNEL_AUDIT=1`; with the variable unset the hook is one
//! `getenv`-cached branch per launch.
//!
//! It is diagnostic, not a harness: recording an event costs GPU time, so the
//! numbers it reports are inflated relative to a clean run and the ranked
//! order, not the absolute total, is what it is for.

const std = @import("std");

const context = @import("cuda_context.zig");

/// Launches one step may record before the rest are dropped. A 48-layer decode
/// step is ~1,400 launches; the bound leaves room and the drop count is
/// printed so a truncated audit cannot be mistaken for a complete one.
pub const entry_max: usize = 8192;

const Entry = struct {
    name: [*:0]const u8,
    grid: [3]u32,
    block: [3]u32,
    start: ?context.Event = null,
    end: ?context.Event = null,
    ns: u64 = 0,
};

/// 0 = the environment has not been read yet, 1 = off, 2 = on.
var status: u8 = 0;
/// Whether launches are being recorded right now (false after the dump).
var recording = false;
/// Whether the one dump has happened.
var dumped = false;
var entries: [entry_max]Entry = undefined;
var count: usize = 0;
var dropped: usize = 0;

fn active() bool {
    if (status == 0) {
        status = if (std.posix.getenv("INFERNO_KERNEL_AUDIT") != null) 2 else 1;
        recording = status == 2;
    }
    return recording;
}

/// Starts a fresh buffer for one forward. Does nothing unless auditing is on
/// and the single dump has not happened yet.
pub fn beginStep() void {
    if (!active()) return;
    count = 0;
    dropped = 0;
}

/// Records the start event of one launch.
pub fn begin(
    name: [*:0]const u8,
    grid: [3]u32,
    block: [3]u32,
    stream: context.Stream,
) void {
    if (!active()) return;
    if (count == entry_max) {
        dropped += 1;
        return;
    }
    const index = count;
    count += 1;
    entries[index] = .{ .name = name, .grid = grid, .block = block };
    entries[index].start = context.Event.create() catch {
        recording = false;
        return;
    };
    entries[index].start.?.record(&stream) catch {
        recording = false;
    };
}

/// Records the end event of the launch `begin` most recently opened.
pub fn end(stream: context.Stream) void {
    if (!active()) return;
    if (count == 0) return;
    const index = count - 1;
    if (entries[index].end != null) return;
    entries[index].end = context.Event.create() catch {
        recording = false;
        return;
    };
    entries[index].end.?.record(&stream) catch {
        recording = false;
    };
}

/// Dumps the aggregate of the step that just ran, when `tokens` is one and the
/// audit has not dumped yet.
pub fn endStep(tokens: u32) void {
    if (!active() or dumped or tokens != 1) return;
    dumped = true;
    recording = false;
    defer destroyAll();

    // Every elapsed pair needs both its events complete; the streams are each
    // in order, so waiting on every end event costs one wait and then returns.
    for (entries[0..count]) |entry| {
        if (entry.end) |event| event.synchronize() catch {
            recording = false;
        };
    }
    for (entries[0..count]) |*entry| {
        if (entry.start == null or entry.end == null) continue;
        entry.ns = context.Event.elapsed_nanoseconds(
            &entry.start.?,
            &entry.end.?,
        ) catch 0;
    }

    // Aggregate by (name, grid, block): one line per distinct launch shape.
    var groups = [_]usize{0} ** entry_max;
    var totals = [_]u64{0} ** entry_max;
    var launches = [_]u32{0} ** entry_max;
    var group_count: usize = 0;
    for (entries[0..count], 0..) |entry, i| {
        var found: ?usize = null;
        for (groups[0..group_count]) |g| {
            const other = entries[g];
            if (!std.mem.eql(u8, std.mem.span(entry.name), std.mem.span(other.name))) continue;
            if (!std.meta.eql(entry.grid, other.grid)) continue;
            if (!std.meta.eql(entry.block, other.block)) continue;
            found = g;
            break;
        }
        const g = found orelse blk: {
            groups[group_count] = i;
            group_count += 1;
            break :blk i;
        };
        totals[g] += entries[i].ns;
        launches[g] += 1;
    }

    if (std.posix.getenv("INFERNO_KERNEL_AUDIT_ORDER")) |limit_text| {
        const limit = std.fmt.parseInt(usize, limit_text, 10) catch 120;
        std.debug.print("kernel audit order (first {d}):\n", .{limit});
        for (entries[0..@min(count, limit)], 0..) |entry, i| {
            std.debug.print(
                "  {d:>4} {s:<30} grid {d:>5}x{d}x{d} {d:>8.4}ms\n",
                .{
                    i,
                    std.mem.span(entry.name),
                    entry.grid[0],
                    entry.grid[1],
                    entry.grid[2],
                    @as(f64, @floatFromInt(entry.ns)) / 1e6,
                },
            );
        }
    }
    std.debug.print(
        "kernel audit: {d} launches recorded, {d} dropped\n",
        .{ count, dropped },
    );
    const totals_slice: []const u64 = totals[0..];
    std.sort.insertion(usize, groups[0..group_count], totals_slice, greaterTotal);
    for (groups[0..group_count]) |g| {
        const entry = entries[g];
        std.debug.print(
            "{s:<30} grid {d:>5}x{d}x{d} block {d:>3}x{d}x{d} n={d:>3} total={d:>9.3}ms each={d:>8.4}ms\n",
            .{
                std.mem.span(entry.name),
                entry.grid[0],
                entry.grid[1],
                entry.grid[2],
                entry.block[0],
                entry.block[1],
                entry.block[2],
                launches[g],
                @as(f64, @floatFromInt(totals[g])) / 1e6,
                @as(f64, @floatFromInt(totals[g])) /
                    (@as(f64, @floatFromInt(launches[g])) * 1e6),
            },
        );
    }
}

/// Descending total order for the dump's selection sort.
fn greaterTotal(totals: []const u64, a: usize, b: usize) bool {
    return totals[a] > totals[b];
}

fn destroyAll() void {
    for (entries[0..count]) |*entry| {
        if (entry.start) |event| event.destroy();
        if (entry.end) |event| event.destroy();
        entry.start = null;
        entry.end = null;
    }
}
