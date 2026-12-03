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
//! Two widenings keep it usable on a prefill chunk, which launches ~1.8 M
//! kernels in one forward (measured, 448 tokens):
//!
//! * `INFERNO_KERNEL_AUDIT_STRIDE=N` records every Nth launch. A 1.8 M-launch
//!   forward cannot hold an event pair per launch, and a uniform stride is a
//!   sample of the whole chunk rather than the first few layers. The dump
//!   prints the sampled sum, the stride and the extrapolation, so a sample can
//!   be checked against the run's own wall time rather than trusted.
//! * `INFERNO_KERNEL_AUDIT_HOST=1` counts launches and accumulates the **host**
//!   time inside the driver's launch call, with no device events at all. That
//!   is the term a host-paced forward is paced by, and it can be measured on
//!   the full forward.
//!
//! `INFERNO_KERNEL_AUDIT_SKIP=N` lets the first N forwards that match
//! `dump_tokens` pass unrecorded. A decode step is cold for its first
//! positions — the expert tier is filling and every slab is a miss — so the
//! steady-state token is the seventeenth one-token forward of a burst, not the
//! first, and a table over the first would attribute the cold start.
//!
//! **The instrument reports why it is silent (I-082).** Every attribution since
//! stage 46 was made with this file, and a lane that saw it print nothing had no
//! way to tell a broken hook from a wrong `_TOKENS`, a switch set without
//! `INFERNO_KERNEL_AUDIT=1`, or a recorder that stopped itself when
//! `cuEventCreate` was refused — all three used to be indistinguishable from a
//! run with the audit off. Each now prints one line naming the cause, and a
//! recorder that stopped mid-forward still dumps the launches it holds rather
//! than dropping the table.

const std = @import("std");

const context = @import("cuda_context.zig");

const assert = std.debug.assert;

/// Launches one step may record before the rest are dropped. A 48-layer decode
/// step is ~4,100 launches (measured, I-070); the bound covers it with room and
/// the drop count is printed so a truncated audit cannot be mistaken for a
/// complete one.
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
/// takes no event pair). One means every launch, which a decode step fits.
var sample_stride: u32 = 1;
var since_record: u32 = 0;
/// `INFERNO_KERNEL_AUDIT_SKIP`: matching forwards to pass unrecorded.
var skip_forwards: u32 = 0;
/// Matching forwards seen so far, skipped or recorded.
var matched_forwards: u32 = 0;
/// Whether the forward in flight is the one being recorded. A forward whose
/// token count does not match `dump_tokens` is not it (a decode scenario's
/// prompt prefill, for instance).
var in_target = false;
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
/// Whether the one-line "this is not the forward you named" note has been
/// printed. The instrument used to answer a mismatched `_TOKENS` with silence,
/// which is indistinguishable from an audit that found nothing to say.
var mismatch_reported = false;
/// Whether the note about a switch without `INFERNO_KERNEL_AUDIT=1` has been
/// printed.
var switch_reported = false;
/// Whether the note about the recorder stopping itself has been printed.
var abandon_reported = false;

/// Reads the environment once: how long a forward the dump is for, the event
/// stride, and whether the host side is on. Both entry points call it, because
/// the host side must be able to name a 448-token forward with the event audit
/// switched off.
fn readSettings() void {
    if (status != 0) return;
    assert(status == 0);
    status = if (std.posix.getenv("INFERNO_KERNEL_AUDIT") != null) 2 else 1;
    recording = status == 2;
    if (std.posix.getenv("INFERNO_KERNEL_AUDIT_TOKENS")) |text| {
        dump_tokens = std.fmt.parseInt(u32, text, 10) catch 1;
    }
    if (std.posix.getenv("INFERNO_KERNEL_AUDIT_STRIDE")) |text| {
        sample_stride = std.fmt.parseInt(u32, text, 10) catch 1;
        if (sample_stride == 0) sample_stride = 1;
    }
    if (std.posix.getenv("INFERNO_KERNEL_AUDIT_SKIP")) |text| {
        skip_forwards = std.fmt.parseInt(u32, text, 10) catch 0;
    }
    host_status = if (std.posix.getenv(host_variable) != null) 2 else 1;
    reportSwitchesWithoutMaster();
}

/// The three widening switches are read whether or not the master switch is on,
/// so `INFERNO_KERNEL_AUDIT_TOKENS=448 INFERNO_KERNEL_AUDIT_STRIDE=9` on its own
/// reads as a configured audit and records nothing at all. It says so instead.
fn reportSwitchesWithoutMaster() void {
    assert(status != 0);
    assert(!switch_reported);

    if (status == 2) return;
    const named = std.posix.getenv("INFERNO_KERNEL_AUDIT_TOKENS") != null or
        std.posix.getenv("INFERNO_KERNEL_AUDIT_STRIDE") != null or
        std.posix.getenv("INFERNO_KERNEL_AUDIT_SKIP") != null;
    if (!named) return;
    switch_reported = true;
    std.debug.print(
        "kernel audit: INFERNO_KERNEL_AUDIT_TOKENS/STRIDE/SKIP are set but " ++
            "INFERNO_KERNEL_AUDIT is not, so no launch is being recorded; " ++
            "set INFERNO_KERNEL_AUDIT=1 as well\n",
        .{},
    );
}

/// Turns the recorder off and says why, once. An instrument that stops
/// recording without a word is the failure I-082 exists to fix: the dump would
/// then never appear and nothing would distinguish it from a run with the audit
/// switched off.
fn abandon(reason: []const u8, name: [*:0]const u8) void {
    assert(reason.len > 0);
    assert(name[0] != 0);

    recording = false;
    if (abandon_reported) return;
    abandon_reported = true;
    std.debug.print(
        "kernel audit: stopped recording at {s}: {s}; the dump below is short\n",
        .{ std.mem.span(name), reason },
    );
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
/// and the single dump has not happened yet, and does nothing for a forward
/// that is not the recorded one: `tokens` is the forward's own token count, so
/// a decode scenario's prompt prefill (16 tokens) cannot be mistaken for its
/// decode step (1 token) and `INFERNO_KERNEL_AUDIT_SKIP` can pass the cold
/// forwards at the start of a burst.
pub fn beginStep(tokens: u32) void {
    assert(tokens > 0);

    if (hostActive()) {
        host_launches = 0;
        host_ns = 0;
        host_name_count = 0;
        host_other_launches = 0;
        host_other_ns = 0;
    } else {
        assert(!hostActive());
    }
    if (!active() and !hostActive()) return;
    in_target = false;
    if (tokens != dump_tokens) {
        reportMismatch(tokens);
        return;
    }
    if (!active()) return;
    matched_forwards += 1;
    if (matched_forwards <= skip_forwards) return;
    in_target = true;
    count = 0;
    dropped = 0;
    since_record = 0;
    open_record = false;
}

/// Names the forward the audit waited for against the one that arrived, once.
/// The dump is gated on an exact token count, so a wrong `_TOKENS` produces a
/// run with no audit in it and no error; this is the line that says which.
fn reportMismatch(tokens: u32) void {
    assert(tokens > 0);
    assert(dump_tokens > 0);

    if (mismatch_reported) return;
    mismatch_reported = true;
    std.debug.print(
        "kernel audit: this forward is {d} tokens, not the {d} " ++
            "INFERNO_KERNEL_AUDIT_TOKENS names; no event dump yet\n",
        .{ tokens, dump_tokens },
    );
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
    if (!in_target) return;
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
        abandon("cuEventCreate refused", name);
        return;
    };
    entries[index].start.?.record(&stream) catch {
        abandon("cuEventRecord refused", name);
    };
}

/// Records the end event of the launch `begin` most recently opened.
pub fn end(stream: context.Stream) void {
    if (!open_record) return;
    open_record = false;
    if (!active()) return;
    if (!in_target) return;
    if (count == 0) return;
    const index = count - 1;
    if (entries[index].end != null) return;
    entries[index].end = context.Event.create() catch {
        abandon("cuEventCreate refused", entries[index].name);
        return;
    };
    entries[index].end.?.record(&stream) catch {
        abandon("cuEventRecord refused", entries[index].name);
    };
}

/// Dumps the aggregate of the recorded forward, once: the per-family device
/// time, the sampled total with its stride extrapolation, and one line per
/// distinct launch shape.
///
/// `forward_ns` is that same forward's wall time on the host. It is the only
/// honest control for the dump: the device time inside a wall cannot exceed the
/// wall, and a sampled extrapolation that does is a broken sample (the test
/// that invalidated the stride-200 sampler).
pub fn endStep(tokens: u32, forward_ns: u64) void {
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
    // `dumped` and `in_target`, not `active()`: a recorder that stopped itself
    // mid-forward still holds the launches it did record, and a short table is
    // evidence where a missing one is why this instrument went blind (I-082).
    if (dumped or !in_target or tokens != dump_tokens) return;
    dumped = true;
    recording = false;
    in_target = false;
    defer destroyAll();
    readElapsed();
    printTotal(forward_ns);
    printFamilies();
    printShapes();
}

/// Waits out the recorded event pairs and stores each one's device time. The
/// streams are each in order, so waiting on every end event costs one wait and
/// then returns.
fn readElapsed() void {
    assert(count <= entry_max);

    for (entries[0..count]) |entry| {
        if (entry.end) |event| event.synchronize() catch {
            abandon("cuEventSynchronize refused", entry.name);
        };
    }
    for (entries[0..count]) |*entry| {
        if (entry.start == null or entry.end == null) continue;
        entry.ns = context.Event.elapsed_nanoseconds(
            &entry.start.?,
            &entry.end.?,
        ) catch 0;
    }
}

/// The step's recorded total and what it extrapolates to. A stride is a sample
/// of the whole forward, so the product is an estimate and the sampled sum is
/// the number a reader can check against the run's own wall time.
fn printTotal(forward_ns: u64) void {
    assert(count <= entry_max);

    var sampled_ns: u64 = 0;
    for (entries[0..count]) |entry| sampled_ns += entry.ns;
    const stride: u64 = @intCast(sample_stride);
    std.debug.print(
        "kernel audit total: {d} launches recorded, {d} dropped, sampled {d:.4} ms, stride {d} => {d:.4} ms estimated, in a {d:.4} ms forward ({d:.1} %)\n",
        .{
            count,
            dropped,
            @as(f64, @floatFromInt(sampled_ns)) / 1e6,
            sample_stride,
            @as(f64, @floatFromInt(sampled_ns * stride)) / 1e6,
            @as(f64, @floatFromInt(forward_ns)) / 1e6,
            if (forward_ns == 0) 0 else @as(f64, @floatFromInt(sampled_ns * stride)) /
                @as(f64, @floatFromInt(forward_ns)) * 100.0,
        },
    );
}

/// One family per kernel entry point: the row an attribution table wants,
/// because a family's operands are what its bytes are computed from and a
/// shape split would report the same kernel under two names.
const Family = struct {
    name: [*:0]const u8,
    launches: u32 = 0,
    ns: u64 = 0,
};

/// Distinct kernel entry points one forward may launch. Measured at 39 for a
/// decode step and 41 for a 448-token chunk; anything past the bound is
/// reported as `other` rather than dropped silently.
const families_max: usize = 96;

fn printFamilies() void {
    assert(count <= entry_max);
    assert(families_max > 0);

    var families = [_]Family{.{ .name = undefined }} ** families_max;
    var seen: usize = 0;
    var other = Family{ .name = "other" };
    var sampled_ns: u64 = 0;
    for (entries[0..count]) |entry| {
        sampled_ns += entry.ns;
        if (familySlot(families[0..seen], entry.name)) |index| {
            families[index].launches += 1;
            families[index].ns += entry.ns;
        } else if (seen == families_max) {
            other.launches += 1;
            other.ns += entry.ns;
        } else {
            families[seen] = .{
                .name = entry.name,
                .launches = 1,
                .ns = entry.ns,
            };
            seen += 1;
        }
    }
    if (other.launches > 0) {
        families[seen] = other;
        seen += 1;
    }
    std.sort.insertion(Family, families[0..seen], {}, greaterFamily);
    const stride: u64 = @intCast(sample_stride);
    for (families[0..seen]) |family| {
        assert(family.launches > 0);
        const total = @as(f64, @floatFromInt(family.ns * stride)) / 1e6;
        std.debug.print(
            "kernel audit family: {s:<30} {d:>6} launches {d:>9.4} ms {d:>8.4} ms each {d:>6.2} %\n",
            .{
                std.mem.span(family.name),
                family.launches,
                total,
                @as(f64, @floatFromInt(family.ns)) /
                    (@as(f64, @floatFromInt(family.launches)) * 1e6),
                if (sampled_ns == 0) 0 else @as(f64, @floatFromInt(family.ns)) /
                    @as(f64, @floatFromInt(sampled_ns)) * 100.0,
            },
        );
    }
}

/// The index holding `name` in `families`, or null when it is not there yet.
fn familySlot(families: []const Family, name: [*:0]const u8) ?usize {
    assert(families.len <= families_max);
    assert(name[0] != 0);

    for (families, 0..) |family, index| {
        if (std.mem.eql(u8, std.mem.span(family.name), std.mem.span(name))) {
            return index;
        }
    }
    return null;
}

/// Descending device-time order for the family table's insertion sort.
fn greaterFamily(_: void, a: Family, b: Family) bool {
    return a.ns > b.ns;
}

/// One line per distinct launch shape: the same family can appear twice when a
/// tensor size changes the grid, and that is what the per-launch time is
/// computed over.
fn printShapes() void {
    assert(count <= entry_max);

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
