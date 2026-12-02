//! I-065 kernel audit: per-launch device-event time for one decode step.
//!
//! `kernel.Function.launch` brackets every launch with an event pair while a
//! forward is in flight, and `exec.Model.forward` dumps the aggregate for the
//! first forward of `INFERNO_KERNEL_AUDIT_TOKENS` tokens (one by default — a
//! decode step), then switches the recorder off. Enabled only by
//! `INFERNO_KERNEL_AUDIT=1`; with the variable unset the hook is one
//! `getenv`-cached branch per launch.
//!
//! It is diagnostic, not a harness: recording an event costs GPU time, so the
//! numbers it reports are inflated relative to a clean run and the ranked
//! order, not the absolute total, is what it is for.
//!
//! Two widenings keep it usable on a prefill chunk, which launches ~1.3 M
//! kernels in one forward (measured, 448 tokens):
//!
//! * `INFERNO_KERNEL_AUDIT_STRIDE=N` records every Nth launch. A 1.3 M-launch
//!   forward cannot hold an event pair per launch, and a uniform stride is a
//!   sample of the whole chunk rather than the first few layers.
//! * `INFERNO_KERNEL_AUDIT_HOST=1` counts launches and accumulates the **host**
//!   time inside the driver's launch call, with no device events at all. That
//!   is the term a host-paced forward is paced by, and it can be measured on
//!   the full forward.

const std = @import("std");

const context = @import("cuda_context.zig");

const assert = std.debug.assert;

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
/// The forward length the dump is for: one token (a decode step) unless
/// `INFERNO_KERNEL_AUDIT_TOKENS` names a prefill chunk. Read once with the
/// status, so the hook stays one branch per launch.
var dump_tokens: u32 = 1;
/// `INFERNO_KERNEL_AUDIT_STRIDE`: record every Nth launch (`0` = the next one
/// takes no event pair). One means every launch, the only setting a decode
/// step needs.
var sample_stride: u32 = 1;
var since_record: u32 = 0;
/// Whether the launch currently in flight took an event pair, so `end` closes
/// the right entry when a launch was skipped by the stride.
var open_record = false;
/// Whether launches are being recorded right now (false after the dump).
var recording = false;
/// Whether the one dump has happened.
var dumped = false;
var entries: [entry_max]Entry = undefined;
var count: usize = 0;
var dropped: usize = 0;

/// Reads the environment once: how long a forward the dump is for, the event
/// stride, and whether the host side is on. Both entry points call it, because
/// the host side must be able to name a 448-token forward with the event audit
/// switched off.
fn readSettings() void {
    if (status != 0) return;
    status = if (std.posix.getenv("INFERNO_KERNEL_AUDIT") != null) 2 else 1;
    recording = status == 2;
    if (std.posix.getenv("INFERNO_KERNEL_AUDIT_TOKENS")) |text| {
        dump_tokens = std.fmt.parseInt(u32, text, 10) catch 1;
    }
    if (std.posix.getenv("INFERNO_KERNEL_AUDIT_STRIDE")) |text| {
        sample_stride = std.fmt.parseInt(u32, text, 10) catch 1;
        if (sample_stride == 0) sample_stride = 1;
    }
    host_status = if (std.posix.getenv(host_variable) != null) 2 else 1;
}

fn active() bool {
    readSettings();
    return recording;
}

/// Host issue accounting, independent of the event audit: one timer on each
/// side of the driver's launch call while `INFERNO_KERNEL_AUDIT_HOST=1`. It is
/// the only term measurable on a 1.3 M-launch forward, and it needs no GPU
/// memory at all.
const host_variable = "INFERNO_KERNEL_AUDIT_HOST";
/// 0 = unread, 1 = off, 2 = on.
var host_status: u8 = 0;
var host_launches: u64 = 0;
var host_ns: u64 = 0;
var host_reported = false;

/// One entry of the per-kernel host tally: launches and host time under that
/// `extern "C"` name, so the totals above can be read as *which* projections
/// the launches are rather than only how many.
const HostName = struct {
    name: [*:0]const u8,
    launches: u64 = 0,
    ns: u64 = 0,
};

/// Distinct kernel names one forward may launch before the rest are counted as
/// `other`. A 48-layer chunk launches ~40 distinct entry points.
const host_names_max: usize = 64;
var host_names: [host_names_max]HostName = undefined;
var host_name_count: usize = 0;
var host_other_launches: u64 = 0;
var host_other_ns: u64 = 0;

/// Whether the host side of the hook is on.
pub fn hostActive() bool {
    readSettings();
    return host_status == 2;
}

/// Adds one launch's host time; the caller owns the timer and only calls this
/// when `hostActive` is true. The name buckets the launch so the dump can rank
/// the families.
pub fn noteHostLaunch(name: [*:0]const u8, nanoseconds: u64) void {
    assert(hostActive());
    assert(name[0] != 0);

    host_launches += 1;
    host_ns += nanoseconds;
    for (host_names[0..host_name_count]) |*entry| {
        if (std.mem.eql(u8, std.mem.span(entry.name), std.mem.span(name))) {
            entry.launches += 1;
            entry.ns += nanoseconds;
            return;
        }
    }
    if (host_name_count == host_names_max) {
        host_other_launches += 1;
        host_other_ns += nanoseconds;
        return;
    }
    host_names[host_name_count] = .{
        .name = name,
        .launches = 1,
        .ns = nanoseconds,
    };
    host_name_count += 1;
}

/// Starts a fresh buffer for one forward. Does nothing unless auditing is on
/// and the single dump has not happened yet.
pub fn beginStep() void {
    if (hostActive()) {
        host_launches = 0;
        host_ns = 0;
        host_name_count = 0;
        host_other_launches = 0;
        host_other_ns = 0;
    } else {
        assert(!hostActive());
    }
    if (!active()) return;
    count = 0;
    dropped = 0;
    since_record = 0;
    open_record = false;
}

/// Records the start event of one launch.
pub fn begin(
    name: [*:0]const u8,
    grid: [3]u32,
    block: [3]u32,
    stream: context.Stream,
) void {
    open_record = false;
    if (!active()) return;
    since_record += 1;
    if (sample_stride > 1 and since_record % sample_stride != 0) {
        // Outside the sample: not a drop, a stride. The dump's `dropped`
        // count is launches the event budget could not hold, which is a
        // different and much smaller number.
        return;
    }
    if (count == entry_max) {
        dropped += 1;
        return;
    }
    const index = count;
    open_record = true;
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
    if (!open_record) return;
    open_record = false;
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
    if (hostActive() and tokens == dump_tokens and !host_reported) {
        host_reported = true;
        std.debug.print(
            "kernel audit host: {d} launches issued, host launch time {d} us ({d} ns each)\n",
            .{
                host_launches,
                host_ns / 1000,
                if (host_launches == 0) 0 else host_ns / host_launches,
            },
        );
        // Rank the names by launch count: the batching target is whichever
        // family is issuing the most calls, and that is a count, not a time.
        const order = host_names[0..host_name_count];
        std.sort.insertion(HostName, order, {}, greaterHostLaunches);
        for (order) |entry| {
            std.debug.print(
                "kernel audit host name: {s:<30} {d:>9} launches, {d:>10} us\n",
                .{
                    std.mem.span(entry.name),
                    entry.launches,
                    entry.ns / 1000,
                },
            );
        }
        if (host_other_launches > 0) {
            std.debug.print(
                "kernel audit host name: {s:<30} {d:>9} launches, {d:>10} us\n",
                .{ "other", host_other_launches, host_other_ns / 1000 },
            );
        }
    }
    if (!active() or dumped or tokens != dump_tokens) return;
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

/// Descending launch order for the host tally's insertion sort.
fn greaterHostLaunches(_: void, a: HostName, b: HostName) bool {
    return a.launches > b.launches;
}

fn destroyAll() void {
    for (entries[0..count]) |*entry| {
        if (entry.start) |event| event.destroy();
        if (entry.end) |event| event.destroy();
        entry.start = null;
        entry.end = null;
    }
}
