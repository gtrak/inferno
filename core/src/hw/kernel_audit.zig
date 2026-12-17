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
//!   the full forward. It reports on the first forward past
//!   `INFERNO_KERNEL_AUDIT_SKIP` **whatever its token count**: gating it on the
//!   event dump's `_TOKENS` is what made it print nothing on a 448-token
//!   prefill and left the step's host term inferred for four stages (I-099).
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

/// Launches one forward may record before the rest are dropped.
///
/// A 48-layer decode step is ~4,100 launches (measured, I-070), and a
/// 4,096-token prefill chunk is far more because the attention path launches
/// per m-tile. The bound was 8,192, which is why every prefill attribution so
/// far was a stride **sample** of the first launches rather than the chunk
/// (I-130); the dump now prints the launches it issued against the launches it
/// recorded, so a truncated table is a stated fraction and not a silent one.
/// The entries are 72 bytes each, so this bound costs 18 MiB of BSS and no
/// device memory until an event is created.
pub const entry_max: usize = 1 << 18;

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
/// Launches the recorded forward issued, including the ones the recorder could
/// not take an event pair for. `count` against this is the audit's coverage,
/// and it is what makes "sampled 10 %" impossible to mistake for "attributed
/// 10 %": the sample is a fraction of the launches, not of the time.
var issued: u64 = 0;
/// Launches issued on the driver's **legacy (null) stream**, which this
/// instrument cannot time: `cuda_context.Event.record` refuses a zero stream
/// handle. They are counted so the dump names the omission instead of
/// panicking inside the audited forward.
var null_stream_launches: u64 = 0;
/// Whether the one-line "this is not the forward you named" note has been
/// printed. The instrument used to answer a mismatched `_TOKENS` with silence,
/// which is indistinguishable from an audit that found nothing to say.
var mismatch_reported = false;
/// Whether the note about a switch without `INFERNO_KERNEL_AUDIT=1` has been
/// printed.
var switch_reported = false;
/// Whether the note about the recorder stopping itself has been printed.
var abandon_reported = false;
/// Whether the one-line "the host tally is on" note has been printed.
var host_announced = false;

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
    reportHostOn();
    reportSwitchesWithoutMaster();
}

/// Says, once, that the host tally is on and which forward will report it. An
/// instrument asked for and silent is indistinguishable from one whose switch
/// never crossed the C ABI into this library, which is how the host tally went
/// four stages without a number (I-099); one line makes the switch's arrival
/// visible before any forward runs.
fn reportHostOn() void {
    assert(status != 0);
    assert(!host_announced);

    if (host_status != 2) return;
    host_announced = true;
    std.debug.print(
        "kernel audit host: on; forward {d} (past INFERNO_KERNEL_AUDIT_SKIP) " ++
            "reports its launch tally, and those numbers are attribution only\n",
        .{skip_forwards + 1},
    );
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
/// Forwards seen while the host tally was on, whatever their token count: it is
/// what `INFERNO_KERNEL_AUDIT_SKIP` counts for the host side.
var host_matched: u32 = 0;
/// Whether the forward in flight is the one that prints the tally.
var host_due = false;
/// The token count of the forward in flight, printed with the tally so a
/// prefill and a decode step cannot be read as each other.
var host_tokens: u32 = 0;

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
///
/// The host tally is reset and aimed here on **every** forward, whatever its
/// token count. Gating it on the dump's token count was the I-099 defect: a
/// 448-token prefill, or any run whose `_TOKENS` did not match, issued ~4,100
/// launches and printed nothing, so the term a graph could ever buy stayed
/// inferred for four stages. The event dump keeps that gate because recording
/// costs GPU time; the tally does not, and `INFERNO_KERNEL_AUDIT_SKIP` is what
/// passes the cold forwards on the host side.
pub fn beginStep(tokens: u32) void {
    assert(tokens > 0);

    const host_on = hostActive();
    host_due = false;
    if (host_on) {
        host_launches = 0;
        host_ns = 0;
        host_name_count = 0;
        host_other_launches = 0;
        host_other_ns = 0;
        host_tokens = tokens;
        host_due = hostReportDue(true, host_reported, host_matched, skip_forwards);
        host_matched += 1;
    } else {
        assert(!host_on);
    }
    if (!active() and !host_on) return;
    in_target = false;
    if (tokens != dump_tokens) {
        reportMismatch(tokens, host_on);
        return;
    }
    if (!active()) return;
    matched_forwards += 1;
    if (matched_forwards <= skip_forwards) return;
    in_target = true;
    count = 0;
    dropped = 0;
    issued = 0;
    null_stream_launches = 0;
    since_record = 0;
    open_record = false;
}

/// Whether the forward that just began is the one that prints the host tally.
///
/// Deliberately not a function of the dump's token count, and kept separate
/// from `hostActive()` so the rule is testable without an environment: this is
/// the exact condition that was wrong (it used to be `tokens == dump_tokens`).
fn hostReportDue(host_on: bool, reported: bool, matched: u32, skip: u32) bool {
    if (!host_on) return false;
    if (reported) return false;
    return matched >= skip;
}

/// Names the forward the audit waited for against the one that arrived, once.
/// The dump is gated on an exact token count, so a wrong `_TOKENS` produces a
/// run with no audit in it and no error; this is the line that says which. The
/// host tally is not gated that way and says so, because "no event dump" is not
/// the same claim as "no numbers at all".
fn reportMismatch(tokens: u32, host_on: bool) void {
    assert(tokens > 0);
    assert(dump_tokens > 0);

    if (mismatch_reported) return;
    mismatch_reported = true;
    std.debug.print(
        "kernel audit: this forward is {d} tokens, not the {d} " ++
            "INFERNO_KERNEL_AUDIT_TOKENS names; no event dump yet{s}\n",
        .{
            tokens,
            dump_tokens,
            if (host_on) "; the host tally reports this forward" else "",
        },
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
    // The issued count runs whatever state the recorder is in, so a recorder
    // that abandoned mid-forward still reports the launches it never took an
    // event pair for and its coverage cannot read 100 %.
    if (in_target) {
        readSettings();
        issued += 1;
    }
    if (!active()) return;
    if (!in_target) return;
    // **A launch on the driver's legacy (null) stream cannot be timed here.**
    // `Event.record` asserts a non-zero stream handle, and the long-context
    // attention path's row gather is launched exactly that way
    // (`model.glue.launchGatherBf16` from `exec.gatherRow`), so attempting it
    // was a panic inside the audited forward rather than a missing row. The
    // launch is counted as issued and as un-timed, so the dump's coverage
    // states the omission instead of hiding it.
    if (@intFromPtr(stream.handle) == 0) {
        null_stream_launches += 1;
        return;
    }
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
    // The host tally comes first and is not gated on the dump's token count:
    // it is one timer pair per launch on a forward that ran anyway, and the
    // gate is what made it silent (I-099).
    if (host_due) {
        host_due = false;
        host_reported = true;
        assert(host_tokens == tokens);
        std.debug.print(
            "kernel audit host: {d}-token forward, {d} launches issued, " ++
                "host launch time {d} us ({d} ns each), forward {d:.4} ms\n",
            .{
                tokens,
                host_launches,
                host_ns / 1000,
                if (host_launches == 0) 0 else host_ns / host_launches,
                @as(f64, @floatFromInt(forward_ns)) / 1e6,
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
/// the number a reader can check against the run's own wall time. The launches
/// issued beside it are the coverage: at stride 1 with `count == issued` every
/// launch in the forward is in the family table below.
fn printTotal(forward_ns: u64) void {
    assert(count <= entry_max);

    var sampled_ns: u64 = 0;
    for (entries[0..count]) |entry| sampled_ns += entry.ns;
    const stride: u64 = @intCast(sample_stride);
    const share = deviceShare(sampled_ns, sample_stride, forward_ns);
    std.debug.print(
        "kernel audit total: {d} launches recorded of {d} issued ({d:.1} % coverage), {d} dropped, {d} on the null stream (un-timeable), sampled {d:.4} ms, stride {d} => {d:.4} ms estimated, in a {d:.4} ms forward ({d:.1} %)\n",
        .{
            count,
            issued,
            if (issued == 0) 0 else @as(f64, @floatFromInt(count)) /
                @as(f64, @floatFromInt(issued)) * 100.0,
            dropped,
            null_stream_launches,
            @as(f64, @floatFromInt(sampled_ns)) / 1e6,
            sample_stride,
            @as(f64, @floatFromInt(sampled_ns * stride)) / 1e6,
            @as(f64, @floatFromInt(forward_ns)) / 1e6,
            share * 100.0,
        },
    );
    // The share is the one control this table has against a forward the host
    // paced: an event pair brackets a launch, so where the device is idle
    // inside the bracket the reading is kernel **plus idle** and not a kernel
    // time. Two attributions were made from a forward like that (2026-12-17:
    // a shared `moe_silu_mul` of 640 elements read 20-27 us in the burst's cold
    // forwards and 2.8 us in the steady one), so the instrument says which
    // forward it is holding.
    if (share > 0 and share < device_share_floor) {
        std.debug.print(
            "kernel audit: this forward spent only {d:.1} % of its wall in these launches; " ++
                "the rest is exposed fetch and host blocking (a cold step: the tier's `prepare` " ++
                "holds the host 0.2-1.6 ms a layer while its slabs are in flight), so a " ++
                "launch-floor row below reads its bracket and not its kernel time - a steady " ++
                "step reads ~85-90 %\n",
            .{share * 100.0},
        );
    }
}

/// Share of a forward's own wall the recorded launches cover, `0` when the
/// forward's wall was not measured.
///
/// A steady single-token decode step covers ~85-90 %; a cold one - a burst's
/// first forwards, where the expert tier is filling - covers ~33 %, and every
/// launch-floor family in it reads its bracket rather than its kernel time.
/// That gap is why this is a guard and not a footnote: the check is one number
/// the table already prints.
const device_share_floor: f64 = 0.60;

fn deviceShare(sampled_ns: u64, stride: u32, forward_ns: u64) f64 {
    if (forward_ns == 0) return 0;
    const sampled: f64 = @floatFromInt(sampled_ns);
    return sampled * @as(f64, @floatFromInt(stride)) /
        @as(f64, @floatFromInt(forward_ns));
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
    for (families[0..seen]) |family| {
        assert(family.launches > 0);
        // NOT extrapolated. `* stride` was applied per family on the assumption
        // that each family's launches are interleaved through the sample, and a
        // family that launches **once per forward** has nothing to extrapolate
        // from: `gdn_prefill` (one launch, 94.22 ms) printed as 12,060 ms and
        // 25.61 % of the device (stage 101d). A percentage taken from the sampled
        // sums is still proportional; an absolute total is not, so this column
        // reports what was recorded and the header states the coverage. For
        // absolute per-family totals, run a small chunk with the stride at 1.
        const total = @as(f64, @floatFromInt(family.ns)) / 1e6;
        std.debug.print(
            "kernel audit family: {s:<30} {d:>6} launches {d:>9.4} ms recorded {d:>8.4} ms each {d:>6.2} %\n",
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

/// One row of the shape table: one distinct (entry point, grid, block).
const ShapeRow = struct {
    name: [*:0]const u8,
    grid: [3]u32,
    block: [3]u32,
    launches: u32 = 0,
    ns: u64 = 0,
};

/// Distinct launch shapes one forward may print, **including** the closing
/// `other` row. A 4,096-token chunk has hundreds of distinct grids (every
/// per-tile launch over a chunk-sized grid is its own shape), so the table is
/// capped and the remainder is summed into `other` with its launch count: a
/// capped table that says how much it left out beats a flood that hides the
/// family table above it.
const shape_rows_max: usize = 64;

/// One line per distinct launch shape: the same family can appear twice when a
/// tensor size changes the grid, and that is what the per-launch time is
/// computed over.
///
/// The recorded entries are **sorted in place** by shape instead of being
/// indexed by three side tables of `entry_max` elements (I-130). Those tables
/// are why the recorder could not hold a whole prefill chunk: they were sized
/// by the entry bound and lived on the stack, so raising the bound for full
/// coverage would have overflowed it. Sorting costs nothing but time at dump
/// time and adds no memory at all.
fn printShapes() void {
    assert(count <= entry_max);
    assert(shape_rows_max > 0);

    // Printed before the sort, because the order *is* the previous section's
    // subject: it is the sequence the launches ran in.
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
        "kernel audit: {d} launches recorded of {d} issued, {d} dropped\n",
        .{ count, issued, dropped },
    );
    std.sort.pdq(Entry, entries[0..count], {}, lessShape);
    var rows = [_]ShapeRow{.{ .name = undefined, .grid = .{ 0, 0, 0 }, .block = .{ 0, 0, 0 } }} ** shape_rows_max;
    var row_count: usize = 0;
    var other = ShapeRow{ .name = "other", .grid = .{ 0, 0, 0 }, .block = .{ 0, 0, 0 } };
    var start: usize = 0;
    while (start < count) {
        var stop = start + 1;
        while (stop < count and sameShape(entries[start], entries[stop])) stop += 1;
        if (row_count == shape_rows_max - 1) {
            other.launches += @intCast(stop - start);
            for (entries[start..stop]) |entry| other.ns += entry.ns;
        } else {
            rows[row_count] = .{
                .name = entries[start].name,
                .grid = entries[start].grid,
                .block = entries[start].block,
                .launches = @intCast(stop - start),
                .ns = 0,
            };
            for (entries[start..stop]) |entry| rows[row_count].ns += entry.ns;
            row_count += 1;
        }
        start = stop;
    }
    if (other.launches > 0) {
        assert(row_count < shape_rows_max);
        rows[row_count] = other;
        row_count += 1;
    }
    std.sort.insertion(ShapeRow, rows[0..row_count], {}, greaterShapeRow);
    for (rows[0..row_count]) |row| {
        assert(row.launches > 0);
        std.debug.print(
            "{s:<30} grid {d:>5}x{d}x{d} block {d:>3}x{d}x{d} n={d:>6} total={d:>9.3}ms each={d:>8.4}ms\n",
            .{
                std.mem.span(row.name),
                row.grid[0],
                row.grid[1],
                row.grid[2],
                row.block[0],
                row.block[1],
                row.block[2],
                row.launches,
                @as(f64, @floatFromInt(row.ns)) / 1e6,
                @as(f64, @floatFromInt(row.ns)) /
                    (@as(f64, @floatFromInt(row.launches)) * 1e6),
            },
        );
    }
}

/// Whether two recorded launches have the same printed row: entry point, grid
/// and block.
fn sameShape(a: Entry, b: Entry) bool {
    assert(a.name[0] != 0);
    assert(b.name[0] != 0);

    if (!std.mem.eql(u8, std.mem.span(a.name), std.mem.span(b.name))) return false;
    if (!std.meta.eql(a.grid, b.grid)) return false;
    return std.meta.eql(a.block, b.block);
}

/// Ascending shape order for the dump's in-place sort, so equal shapes are
/// adjacent and one walk groups them.
fn lessShape(_: void, a: Entry, b: Entry) bool {
    const order = std.mem.order(u8, std.mem.span(a.name), std.mem.span(b.name));
    if (order != .eq) return order == .lt;
    if (!std.meta.eql(a.grid, b.grid)) {
        if (a.grid[0] != b.grid[0]) return a.grid[0] < b.grid[0];
        if (a.grid[1] != b.grid[1]) return a.grid[1] < b.grid[1];
        return a.grid[2] < b.grid[2];
    }
    if (a.block[0] != b.block[0]) return a.block[0] < b.block[0];
    if (a.block[1] != b.block[1]) return a.block[1] < b.block[1];
    return a.block[2] < b.block[2];
}

/// Descending device-time order for the shape table's insertion sort.
fn greaterShapeRow(_: void, a: ShapeRow, b: ShapeRow) bool {
    return a.ns > b.ns;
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

/// Every global `beginStep`/`endStep` touch on the host side, so a test can put
/// them where it wants and restore them: the switch's own status cannot be set
/// from an environment a test controls once the process has read it.
const HostState = struct {
    status: u8,
    dump_tokens: u32,
    skip_forwards: u32,
    matched: u32,
    reported: bool,
    due: bool,
    tokens: u32,

    fn capture() HostState {
        return .{
            .status = host_status,
            .dump_tokens = dump_tokens,
            .skip_forwards = skip_forwards,
            .matched = host_matched,
            .reported = host_reported,
            .due = host_due,
            .tokens = host_tokens,
        };
    }

    fn restore(self: HostState) void {
        host_status = self.status;
        dump_tokens = self.dump_tokens;
        skip_forwards = self.skip_forwards;
        host_matched = self.matched;
        host_reported = self.reported;
        host_due = self.due;
        host_tokens = self.tokens;
    }
};

// The I-099 regression: the host tally used to be gated on `tokens ==
// dump_tokens`, so a forward the event dump was not aimed at printed nothing.
// This test drives the real entry points with the tally on and a dump aimed at
// a one-token decode step; on the old gate `host_due` stays false and it fails.
test "the host tally reports a forward the event dump is not aimed at" {
    const saved = HostState.capture();
    defer saved.restore();

    host_status = 2;
    dump_tokens = 1;
    skip_forwards = 0;
    host_matched = 0;
    host_reported = false;
    assert(!host_due);

    beginStep(448);
    try std.testing.expect(host_due);
    try std.testing.expect(host_tokens == 448);
    endStep(448, 1_000_000);
    try std.testing.expect(host_reported);
    try std.testing.expect(!host_due);

    // Once, not once per forward: the tally is a diagnostic whose cost is a
    // timer pair per launch, and a line per forward would be a flood.
    beginStep(1);
    try std.testing.expect(!host_due);
    endStep(1, 1_000_000);
    try std.testing.expect(!host_due);
}

test "the host tally honours the skip count on forwards of any length" {
    const saved = HostState.capture();
    defer saved.restore();

    host_status = 2;
    dump_tokens = 1;
    skip_forwards = 2;
    host_matched = 0;
    host_reported = false;

    beginStep(8);
    try std.testing.expect(!host_due);
    endStep(8, 1_000_000);
    beginStep(8);
    try std.testing.expect(!host_due);
    endStep(8, 1_000_000);
    beginStep(1);
    try std.testing.expect(host_due);
    endStep(1, 1_000_000);
    try std.testing.expect(host_reported);
}

test "the device share flags a cold forward and passes a steady one" {
    // The two forwards measured on 2026-12-17 (rank 0, 14 layers, a settled
    // 64-step burst): the cold one 7.13 ms of 21.6 ms, the steady one 6.41 of
    // 7.21. The cold table read `moe_silu_mul` 20.1 us, the steady one 2.8 us,
    // for the same kernel at the same shape - which is the whole reason the
    // share is printed beside the table.
    const cold = deviceShare(7_129_100, 1, 21_635_300);
    const steady = deviceShare(6_407_100, 1, 7_211_600);
    try std.testing.expect(cold < device_share_floor);
    try std.testing.expect(steady >= device_share_floor);
    // A stride sample extrapolates the same way the printed estimate does, and
    // a forward whose wall was never taken cannot be judged: 0, not a failure.
    try std.testing.expectEqual(steady, deviceShare(640_710, 10, 7_211_600));
    try std.testing.expectEqual(@as(f64, 0), deviceShare(6_407_100, 1, 0));
}

test "hostReportDue is off when the tally is off or has already reported" {
    try std.testing.expect(!hostReportDue(false, false, 0, 0));
    try std.testing.expect(!hostReportDue(true, true, 0, 0));
    try std.testing.expect(hostReportDue(true, false, 0, 0));
    try std.testing.expect(!hostReportDue(true, false, 1, 2));
}
