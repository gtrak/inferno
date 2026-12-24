//! The forward pass: embed → decoder layers → final mixer → `lm_head`.
//!
//! Every step is a kernel launch; the only host work a forward does is the
//! embedding gather (the table stays host-side, as the production placement
//! plan keeps it), the n-gram id derivation the PLE block reads, and the
//! position upload. The graph is walked from `plan.zig`, so no layer kind or
//! PLE index is read from the config during a forward.
//!
//! Two streams are in play. Everything the executor launches goes on the PLE
//! module's queue, which is also the queue `ple_project` — the f32 matmul the
//! whole dense path uses — runs on. The indexed-attention module owns its own
//! queue, so the executor fences around it: the encodings are short, and one
//! fence per layer is cheaper than threading events through every launch.

const std = @import("std");

const attention = @import("../kernels/attention.zig");
const cuda_context = @import("../hw/api.zig").cuda_context;
const cuda_driver = @import("../hw/api.zig").cuda_driver;
const collective = @import("collective.zig");
const dense_int8 = @import("../weights/dense_int8.zig");
const hyper_hc8 = @import("../weights/hyper_hc8.zig");
const epochs = @import("../hw/epochs.zig");
const guards = @import("../hw/buffer.zig");
const elementwise = @import("../kernels/elementwise.zig");
const load_session = @import("../hw/api.zig").load_session;
const fixtures = @import("../ref/fixtures.zig");
const forward_arena = @import("../mem/forward_arena.zig");
const gdn = @import("../kernels/gdn.zig");
const gemv = @import("../kernels/gemv.zig");
const int8_mma = @import("../kernels/int8_mma.zig");
const glue = @import("glue.zig");
const kernel = @import("../hw/kernel.zig");
const kernel_audit = @import("../hw/kernel_audit.zig");
const kernel_family = @import("../hw/kernel_family.zig");
const load = @import("load.zig");
const manifest = @import("../weights/manifest.zig");
const moe = @import("../kernels/moe.zig");
const placement = @import("../mem/placement.zig");
const plan_module = @import("plan.zig");
const ple = @import("../kernels/ple.zig");
const selection_union = @import("selection_union.zig");
const state_module = @import("state.zig");
const snapshot_module = @import("snapshot.zig");
// Buffers whose element dtype is part of their type (I-079).
const typed = @import("../hw/api.zig").typed_buffer;

const assert = std.debug.assert;

/// Wall time per graph phase, in nanoseconds. Information only: the check
/// prints it, no gate compares it.
pub const Timings = struct {
    embed_ns: u64 = 0,
    attention_ns: u64 = 0,
    moe_ns: u64 = 0,
    head_ns: u64 = 0,
    total_ns: u64 = 0,
    /// Host wall time blocked in the per-layer router readback
    /// (`moeBlockRouted`'s `downloadRaw` of the top-k ids). It is a synchronous
    /// copy that waits the router kernel, so it is both a host block and a
    /// device drain, and at decode it is the one term that is neither a kernel
    /// nor a copy.
    route_ns: u64 = 0,
    /// Host wall time the layer split's residual handoff spent **moving** this
    /// rank's slices: the peer copy of one boundary and the stream drains around
    /// it. It is inside `total_ns` and inside no other term, because the copy is
    /// neither a kernel nor the tier's fetch.
    handoff_ns: u64 = 0,
    /// Host wall time the handoff spent **blocked**: the producer's wait for a
    /// free ring slot and the consumer's wait for the peer's publish. Disjoint
    /// from `handoff_ns`, so `handoff_ns + hop_wait_ns` is the hop and
    /// `total_ns` minus that is the stage's own compute — the three terms the
    /// depth table is read from. A deeper ring should move time from here into
    /// the stage's compute and leave the copy where it was.
    hop_wait_ns: u64 = 0,

    /// Adds `other` into `self`.
    pub fn accumulate(self: *Timings, other: Timings) void {
        self.embed_ns += other.embed_ns;
        self.attention_ns += other.attention_ns;
        self.moe_ns += other.moe_ns;
        self.head_ns += other.head_ns;
        self.total_ns += other.total_ns;
        self.route_ns += other.route_ns;
        self.handoff_ns += other.handoff_ns;
        self.hop_wait_ns += other.hop_wait_ns;
    }
};

/// One forward's cost **per layer**: the breakdown a stage-split decision is
/// read from, because a split's stage cost is the sum over the layers it owns
/// and every table we have ever run (`even`, `balanced`, the operator's
/// `9,21,35`) was chosen by guessing at that sum.
///
/// The three terms are the same laps `Timings` takes (`moe_ns` around the MoE
/// block, `attention_ns` around the attention block) attributed to the layer
/// that took them, plus a lap around the whole layer so `total - moe -
/// attention` is the hyper-connections, injection and norms. All three are host
/// wall time, which is the meaning `Timings` already has: the router readback
/// drains the stream once per layer, so a host lap around a block is that
/// block's cost and not its launch time.
///
/// Per **forward**, not per slice: a chunk wider than the walk walks every layer
/// once per slice, so a layer's row is the sum over the chunk's slices and
/// `slices` says how many. Off unless `INFERNO_LAYER_COST` is set, and then the
/// laps cost one timer per block (nothing when unset: the flag is tested before
/// any timer starts).
pub const LayerCost = struct {
    /// Whether the operator asked for the per-layer table. Read once per
    /// forward from the environment; false makes every lap below a no-op.
    enabled: bool = false,
    /// Slices this forward ran: the rows are sums over exactly this many walks.
    slices: u32 = 0,
    /// Per **global** layer index, so a rank in a layer split fills the rows of
    /// its own range and leaves the rest zero - which is what makes four ranks'
    /// tables one table.
    moe_ns: [layer_cost_rows]u64 = [_]u64{0} ** layer_cost_rows,
    attention_ns: [layer_cost_rows]u64 = [_]u64{0} ** layer_cost_rows,
    total_ns: [layer_cost_rows]u64 = [_]u64{0} ** layer_cost_rows,
    /// **Of `moe_ns`: the router's synchronous route readback.** The MoE lap
    /// starts before the router because the fetch is planned from the ids, and
    /// the ids cannot be read until the router kernel and everything queued
    /// behind it on the compute stream has completed - so the lap's first term
    /// is a `cuStreamSynchronize` that waits for **this layer's own dense
    /// projections**, which belong to `attention_ns` or to `rest_ms`.
    ///
    /// It is therefore not MoE work and it is not dispatch overhead: it is the
    /// layer's GDN / hyper-connection / QSA device time, waited on inside the
    /// MoE lap. Measured on rank 0 at an 8,192-token walk with a warm tier
    /// (`INFERNO_LAYER_COST=1`): `moe_ms` 2,550 over 17 layers, of which this
    /// column is **1,392 ms** - 55 % of the lap, and 40 % of that rank's whole
    /// forward wall. `moe_ms - route_ms` is the term a dispatch change can
    /// move; `moe_ms` on its own is not, which is why the campaign read the
    /// MoE family as 65 % of `S` when its kernels were 24 % of its device time.
    route_ns: [layer_cost_rows]u64 = [_]u64{0} ** layer_cost_rows,

    /// Zeroes the rows for a new forward. `enabled` is the caller's, so a
    /// disabled table stays disabled rather than being re-read here.
    fn begin(self: *LayerCost, enabled: bool) void {
        assert(self.moe_ns.len == layer_cost_rows);
        assert(self.attention_ns.len == layer_cost_rows);
        assert(self.route_ns.len == layer_cost_rows);
        self.enabled = enabled;
        self.slices = 0;
        self.moe_ns = [_]u64{0} ** layer_cost_rows;
        self.attention_ns = [_]u64{0} ** layer_cost_rows;
        self.total_ns = [_]u64{0} ** layer_cost_rows;
        self.route_ns = [_]u64{0} ** layer_cost_rows;
    }
};

/// Rows a per-layer cost table has: one per model layer.
pub const layer_cost_rows: usize = placement.layer_count;

/// `INFERNO_HOST_GAP`: the host's **post-readback** work on a single-token
/// step, phase by phase, in nanoseconds of host wall time.
///
/// The per-layer route readback drains the compute stream, so the device is
/// idle when it returns and stays idle until the host has issued the layer's
/// next launch. That interval - `first_ns` - is device time nobody can
/// overlap: it is the one host term a decode step can be paced by, and the
/// per-launch instrument (`INFERNO_KERNEL_AUDIT_HOST`) cannot see it, because
/// the driver's own launch call is 2 us of it. The phases are the intervals
/// that make it up: the hop pump, `planRoutedPairs`, the tier's `prepare`, the
/// shared expert, the routed group tables and launches, then the gather and
/// the combine. `sel_ns` is the second window a step drains the stream in - the
/// selection-list readback of an indexed layer that reads its union lists on
/// the host (a prefill tail; a decode-form step reads none) - and is the host
/// work from that sync's return to the end of the attention block.
///
/// Attribution only: nothing is gated on it, and a run without the variable
/// pays one `enabled` test per lap site and one `getenv` per forward.
pub const HostGap = struct {
    enabled: bool = false,
    /// Monotonic clock, started when the forward armed the instrument: every
    /// stamp is this timer's own reading, so a wall-clock adjustment cannot
    /// make a lap negative.
    timer: ?std.time.Timer = null,
    /// Single-token layers measured.
    layers: u64 = 0,
    /// Readback return -> the first launch the host issues returning: the
    /// window the device has nothing queued in.
    first_ns: u64 = 0,
    /// Of which: the incoming-hop pump.
    pump_ns: u64 = 0,
    /// Of which: `planRoutedPairs` (counting sort of the route).
    plan_ns: u64 = 0,
    /// Of which: the tier's `prepare` for the layer's one batch.
    prepare_ns: u64 = 0,
    /// Of which: the shared expert (three launches at one token).
    shared_ns: u64 = 0,
    /// The rest of the MoE block after the shared expert: the routed group
    /// tables, their three copies and four launches, then the read markers, the
    /// gather and the combine.
    table_ns: u64 = 0,
    copies_ns: u64 = 0,
    routed_ns: u64 = 0,
    note_ns: u64 = 0,
    gather_ns: u64 = 0,
    combine_ns: u64 = 0,
    /// Readback return -> the MoE block returning.
    moe_ns: u64 = 0,
    /// The whole layer's host wall with its readback wait subtracted.
    layer_ns: u64 = 0,
    /// The readback wait itself, for the comparison that says whether the host
    /// is ahead of the device or behind it.
    route_ns: u64 = 0,
    /// Indexed layers whose selection list was read back, and the host work
    /// **after** that sync: the second window a decode step drains the stream in
    /// (one per indexed layer), measured to the end of its attention block.
    sel_layers: u64 = 0,
    sel_ns: u64 = 0,
    /// The window in flight's opening stamp, and the lap's last one.
    mark_ns: u64 = 0,
    last_ns: u64 = 0,
    /// Whether `first_ns` has yet to be taken for the layer in flight.
    armed: bool = false,

    fn now(self: *HostGap) u64 {
        assert(self.enabled == (self.timer != null));
        if (self.timer) |*timer| return timer.read();
        return 0;
    }

    /// Arms the instrument for one forward. A forward that could not start the
    /// clock stays disarmed rather than reporting zeros: a table that silently
    /// did not run reads exactly like a table of zeros.
    fn begin(self: *HostGap, enabled: bool) void {
        assert(self.first_ns <= self.moe_ns);
        self.timer = if (enabled) std.time.Timer.start() catch null else null;
        self.enabled = self.timer != null;
        self.layers = 0;
        self.first_ns = 0;
        self.pump_ns = 0;
        self.plan_ns = 0;
        self.prepare_ns = 0;
        self.shared_ns = 0;
        self.table_ns = 0;
        self.copies_ns = 0;
        self.routed_ns = 0;
        self.note_ns = 0;
        self.gather_ns = 0;
        self.combine_ns = 0;
        self.moe_ns = 0;
        self.layer_ns = 0;
        self.route_ns = 0;
        self.sel_layers = 0;
        self.sel_ns = 0;
        self.mark_ns = 0;
        self.last_ns = 0;
        self.armed = false;
        assert(self.layers == 0);
        assert(!self.armed);
    }

    /// Records the readback's return: the instant the phase table starts from.
    fn mark(self: *HostGap) void {
        assert(self.enabled);
        assert(self.timer != null);
        self.mark_ns = self.now();
        self.last_ns = self.mark_ns;
        self.armed = true;
    }

    /// Charges the host time since the last mark to `target` and moves the
    /// mark forward. `target` is a field pointer so the caller names the phase
    /// once, at the seam, and no phase needs its own function.
    fn lap(self: *HostGap, target: *u64) void {
        assert(self.enabled);
        assert(self.timer != null);
        const at = self.now();
        assert(at >= self.last_ns);
        target.* += at - self.last_ns;
        self.last_ns = at;
    }

    /// The instant a selection-list readback returned: the second window the
    /// stream is drained in, counted here so its post-sync host work is the
    /// same number the route readback's is.
    fn markSelection(self: *HostGap) void {
        assert(self.enabled);
        assert(self.timer != null);
        self.mark_ns = self.now();
        self.sel_layers += 1;
    }

    /// Closes the selection window at the end of its attention block.
    fn lapSelection(self: *HostGap) void {
        assert(self.enabled);
        assert(self.sel_layers > 0);
        const at = self.now();
        assert(at >= self.mark_ns);
        self.sel_ns += at - self.mark_ns;
        self.last_ns = at;
    }

    /// The first launch the host issues after a readback: the instant the
    /// device stops being idle, which is what `first_ns` measures. The first
    /// launch of the pair form is the one that takes it; every later pair is a
    /// no-op because `armed` is already false. Measured from the readback's own
    /// mark, not from the previous lap: the phases between them are what the
    /// window is made of.
    fn firstLaunch(self: *HostGap) void {
        assert(self.enabled);
        assert(self.timer != null);
        if (!self.armed) return;
        self.armed = false;
        const at = self.now();
        assert(at >= self.mark_ns);
        self.first_ns += at - self.mark_ns;
        self.last_ns = at;
        self.layers += 1;
    }
};

/// `INFERNO_HOST_GAP`: whether the operator asked for the post-readback phase
/// table. Unset is off; a malformed value is a refusal, never a silent
/// default, because a table that quietly did not run reads like a table of
/// zeros.
pub fn hostGapRequested() error{HostGapInvalid}!bool {
    const text = std.posix.getenv("INFERNO_HOST_GAP") orelse return false;
    if (text.len == 0) return error.HostGapInvalid;
    if (std.mem.eql(u8, text, "0") or std.mem.eql(u8, text, "off")) return false;
    return true;
}

/// `INFERNO_MOE_SPAN`: the device span of each layer's MoE block (the shared
/// expert's first launch through the combine), measured with **one event pair
/// at the block boundary and no per-launch bracket inside it**.
///
/// Why a separate instrument: the family table (`kernel_family.Table`) brackets
/// every launch with an event pair to attribute device time to families and to
/// read the inter-launch gaps (`INFERNO_LAYER_GAPS`). Those event records are
/// themselves stream commands, and when the host is close to the device they
/// can open the very seams they measure: W13-GAP's 0.85 ms of "MoE-internal"
/// seams was bounded as mostly the bracket's own cost. This instrument answers
/// that without the per-launch events: it records a start event right before
/// `loadedSharedExpert`'s first launch and an end event after `combineLoaded`'s
/// launch, reads them once at the end of one recorded forward, and prints the
/// sum over the layers the rank walked. The block span is compared against the
/// same block's kernel time from a family run (less that bracket's span share,
/// which `tools/bench/event_bracket.cu` prices); the difference is the true
/// MoE-internal stream time.
///
/// Off by default: the environment variable is read once per forward and with
/// it unset no event is created or recorded and nothing is printed. Only one
/// forward per process is recorded (`INFERNO_LAYER_COST_SKIP` single-token
/// forwards are passed first), so the arm's other forwards keep their
/// uninstrumented wall.
pub const MoeSpan = struct {
    enabled: bool = false,
    recording: bool = false,
    ready: bool = false,
    printed: bool = false,
    skip_forwards: u32 = 0,
    forwards_seen: u32 = 0,
    rank: u32 = 0,
    /// Layers whose block completed and was read back.
    layers: u32 = 0,
    span_ns: u64 = 0,
    min_ns: u64 = std.math.maxInt(u64),
    max_ns: u64 = 0,
    /// The layer whose block is open: its shared-expert launch has been
    /// bracketed and its combine has not. One at a time, because a rank walks
    /// its layers sequentially.
    open_row: u16 = fixtures.layers_max,
    pairs: [fixtures.layers_max]Pair = [_]Pair{.{}} ** fixtures.layers_max,

    const Pair = struct {
        start: ?cuda_context.Event = null,
        end: ?cuda_context.Event = null,
        live: bool = false,
    };

    /// Starts a forward: reads the switch once, counts single-token forwards,
    /// and decides whether this is the one recorded. Off or prefill forwards
    /// create and record no event.
    pub fn beginForward(self: *MoeSpan, requested: bool, rank: u32, tokens: u32) void {
        assert(!self.recording);
        assert(self.open_row == fixtures.layers_max);
        self.enabled = requested and tokens == 1;
        self.rank = rank;
        if (!self.enabled or self.ready) return;
        self.forwards_seen +%= 1;
        if (self.skip_forwards == 0) self.skip_forwards = moeSpanSkipRequest();
        if (self.skip_forwards > 0 and self.forwards_seen <= self.skip_forwards) return;
        self.recording = true;
        self.layers = 0;
        self.span_ns = 0;
        self.min_ns = std.math.maxInt(u64);
        self.max_ns = 0;
        self.open_row = fixtures.layers_max;
        for (&self.pairs) |*pair| {
            assert(!pair.live);
            assert(pair.start == null and pair.end == null);
        }
    }

    /// Records the start event before a layer's first MoE-block launch. Called
    /// from `loadedSharedExpert`, so it covers the device-route and eager paths
    /// at the same seam.
    pub fn beginBlock(self: *MoeSpan, stream: cuda_context.Stream, layer: u32, tokens: u32) void {
        if (!self.recording or tokens != 1) return;
        assert(layer < fixtures.layers_max);
        if (self.open_row != fixtures.layers_max) {
            // A block that was opened and not closed before another begins
            // (a path that runs a shared expert without the loaded combine):
            // drop this forward's table rather than keep a span that cannot be
            // read. This is a named stop, not a silent re-open.
            self.abandon();
            return;
        }

        const pair = &self.pairs[layer];
        if (!pair.live) {
            pair.start = cuda_context.Event.create() catch {
                self.abandon();
                return;
            };
            pair.end = cuda_context.Event.create() catch {
                self.abandon();
                return;
            };
            pair.live = true;
        }
        pair.start.?.record(&stream) catch {
            self.abandon();
            return;
        };
        self.open_row = @intCast(layer);
    }

    /// Records the end event after the block's combine launch.
    pub fn endBlock(self: *MoeSpan, stream: cuda_context.Stream, layer: u32, tokens: u32) void {
        if (!self.recording or tokens != 1) return;
        if (self.open_row == fixtures.layers_max) return;
        if (self.open_row != layer) {
            self.abandon();
            return;
        }
        const pair = &self.pairs[layer];
        assert(pair.live and pair.start != null and pair.end != null);
        pair.end.?.record(&stream) catch {
            self.abandon();
            return;
        };
        self.open_row = fixtures.layers_max;
    }

    /// Reads the recorded forward's spans. Each end event is waited out so its
    /// start/end elapsed is available; every pair is on the one compute stream,
    /// so a layer's end cannot precede its start.
    pub fn endForward(self: *MoeSpan) void {
        if (!self.recording) return;
        self.recording = false;
        if (self.open_row != fixtures.layers_max) {
            // A block that was opened and never closed: the table is dropped
            // rather than read short, because a missing block is not a zero.
            self.abandon();
            return;
        }
        for (&self.pairs) |*pair| {
            if (!pair.live) continue;
            const start = pair.start orelse continue;
            const end = pair.end orelse continue;
            end.synchronize() catch continue;
            const ns = cuda_context.Event.elapsed_nanoseconds(&start, &end) catch continue;
            self.layers += 1;
            self.span_ns += ns;
            self.min_ns = @min(self.min_ns, ns);
            self.max_ns = @max(self.max_ns, ns);
        }
        self.destroyPairs();
        self.ready = true;
        if (self.layers == 0) {
            // Nothing was bracketed (e.g. a fixture forward): there is no line
            // to print, and the process stops trying to record.
            self.printed = true;
        }
    }

    /// Drops a forward before it was read, on the error path.
    pub fn abandonForward(self: *MoeSpan) void {
        if (!self.recording) return;
        self.abandon();
    }

    fn abandon(self: *MoeSpan) void {
        assert(self.recording);
        self.recording = false;
        self.open_row = fixtures.layers_max;
        self.destroyPairs();
        self.ready = true;
        self.printed = true;
        std.debug.print(
            "moe span rank={d} abandoned: event record failed\n",
            .{self.rank},
        );
    }

    fn destroyPairs(self: *MoeSpan) void {
        for (&self.pairs) |*pair| {
            if (pair.start) |start| start.destroy();
            if (pair.end) |end| end.destroy();
            pair.start = null;
            pair.end = null;
            pair.live = false;
        }
    }

    /// Prints the rank's sum once. Read beside a family run: block span minus
    /// clean kernel time is the true MoE-internal gap.
    pub fn print(self: *MoeSpan) void {
        if (!self.enabled or !self.ready or self.printed) return;
        self.printed = true;
        if (self.layers == 0) return;
        state_module.printLineOnce(
            "moe span rank={d} layers={d} total_ms={d:.4} mean_us={d:.2} " ++
                "min_us={d:.2} max_us={d:.2} recorded_forward={d}\n",
            .{
                self.rank,
                self.layers,
                @as(f64, @floatFromInt(self.span_ns)) / 1e6,
                @as(f64, @floatFromInt(self.span_ns)) /
                    @as(f64, @floatFromInt(self.layers)) / 1000.0,
                if (self.min_ns == std.math.maxInt(u64))
                    0.0
                else
                    @as(f64, @floatFromInt(self.min_ns)) / 1000.0,
                @as(f64, @floatFromInt(self.max_ns)) / 1000.0,
                self.forwards_seen,
            },
        );
    }
};

/// `INFERNO_MOE_SPAN`: whether the MoE block's boundary-only span is recorded.
/// Unset, empty, `0` and `off` are off.
pub fn moeSpanRequested() bool {
    const text = std.posix.getenv("INFERNO_MOE_SPAN") orelse return false;
    if (text.len == 0) return false;
    if (std.mem.eql(u8, text, "0") or std.mem.eql(u8, text, "off")) return false;
    return true;
}

/// `INFERNO_LAYER_COST_SKIP` as a forward count, the same variable the family
/// table uses so one skip moves both instruments to the same steady forward.
fn moeSpanSkipRequest() u32 {
    const text = std.posix.getenv("INFERNO_LAYER_COST_SKIP") orelse return 0;
    return std.fmt.parseInt(u32, text, 10) catch 0;
}

test "the moe span instrument is off unless asked, and never records a prefill" {
    var span = MoeSpan{};
    span.beginForward(false, 2, 1);
    try std.testing.expect(!span.enabled);
    try std.testing.expect(!span.recording);
    span.endForward();
    try std.testing.expect(!span.ready);
    // Even with the switch on, a multi-token forward is not a decode step and
    // is left alone (the same lambda shape in `moeSpanRequested` gates it at
    // the caller; `beginForward` repeats the tokens test).
    span.beginForward(true, 2, 2);
    try std.testing.expect(!span.enabled);
    try std.testing.expect(!span.recording);
    span.endForward();
    try std.testing.expect(!span.ready);
    // A boundary event pair without a recorded forward is a no-op, not an
    // event created and leaked.
    const idle_stream = cuda_context.Stream{ .handle = undefined };
    span.beginBlock(idle_stream, 0, 1);
    span.endBlock(idle_stream, 0, 1);
    try std.testing.expect(!span.pairs[0].live);
}

/// The most drafted ids one speculative round may carry, `k` (`INFERNO_MTP_K`),
/// and with it the most rows a forward may have and still run the **decode
/// form**: `k + 1` rows. **8 is the verified-window bound** (W9-ROWBOUND,
/// 2026-12-17): the suffix/n-gram drafter of W9-SUFFIX runs a `k = 8` window
/// (`--suffix-draft 8`), so a round must be able to verify 9 rows. The two
/// kernels whose per-row state is a fixed array (`gemv_q8_rows_shared*`,
/// `moe_dense_f32_gemm_row_rows`) keep the rule-37 occupancy budget at that
/// row count - see `gemv_shared_tokens_max` and `staged_rows_max`;
/// 0 (the shipped default) is speculation off, and reads as one row, which is
/// the gate every decode-form path had before this switch existed.
pub const mtp_k_max: u32 = 8;

/// `INFERNO_MTP_K`: the number of drafts a round carries. Unset or `0` is off.
/// One spelling of the switch, in `mem/placement.zig`, because the plan places
/// the draft module and its state on the same reading of it (`placement.mtpEnabled`).
pub const mtpKRequested = placement.mtpKRequested;

/// The row bound of the decode form for `k` drafts: `k + 1`, or 1 when
/// speculation is off.
pub fn mtpRowsMax(k: u32) u32 {
    assert(k <= mtp_k_max);
    assert(mtp_k_max > 0);
    return if (k == 0) 1 else k + 1;
}

/// Layers that keep the two-term hyper read by default (2026-12-16): 0..5 of 48.
/// T=66 KLD 0.05495 against the bar 0.05568 (all-one-term 0.05613, 0.00045 out;
/// 0..11 was 0.05461, so the six layers 6..11 cost 0.00034 of that margin).
const hyper_two_term_default_layers: u32 = 6;

/// `INFERNO_LAYER_COST`: whether the operator asked for the per-layer cost
/// table. Unset is off, which is the shipped path and the only one the wall
/// arms before this instrument were measured on. A malformed value is a
/// refusal, never a silent default, because a table that quietly did not run
/// reads exactly like a table of zeros.
pub fn layerCostRequested() error{LayerCostInvalid}!bool {
    const text = std.posix.getenv("INFERNO_LAYER_COST") orelse return false;
    if (text.len == 0) return error.LayerCostInvalid;
    if (std.mem.eql(u8, text, "0") or std.mem.eql(u8, text, "off")) return false;
    return true;
}

/// `INFERNO_LAYER_FAMILY`: whether the same forward is split into the peer
/// engine's families (`kernel_family.Table`) and printed on `layer cost`'s own
/// rows and footer. **Off unless exported, and deliberately not implied by
/// `INFERNO_LAYER_COST`.** The table brackets every launch with an event pair,
/// which is device work a wall can see, so `INFERNO_LAYER_COST=1` alone must
/// stay the control the per-layer table was measured on (19,675.969 ms at
/// chunk 16,384, walk 4,096, 262 k) and the family arm is the arm that pays the
/// instrument. A malformed value is a refusal, never a silent default.
pub fn layerFamilyRequested() error{LayerFamilyInvalid}!bool {
    const text = std.posix.getenv("INFERNO_LAYER_FAMILY") orelse return false;
    if (text.len == 0) return error.LayerFamilyInvalid;
    if (std.mem.eql(u8, text, "0") or std.mem.eql(u8, text, "off")) return false;
    return true;
}

/// Whether a layer's route can be predicted from its own recent routes, measured
/// on the routes the forward already reads back (`INFERNO_ROUTE_STATS`).
///
/// **The predictor is same-layer recency, not the layer before.** Layer `n`'s
/// expert id names a parameter of layer `n`; layer `n-1`'s id names a different
/// one, so a cross-layer row is a statement about router independence, not about
/// what a prefetch could fetch. That row was measured anyway - 1.8 % on a
/// 448-token chunk and 3.8 % on a decode step, against a 1.95 % uniform chance
/// (10 of 512) - and is recorded here rather than shipped as a metric: the
/// routers are independent across layers.
///
/// **The pool question and the prediction question are one measurement.** For a
/// single-token step the stats keep each layer's last `route_lag_max` routes and
/// report, per lag, how much of the current route the route `lag` steps back
/// covers; and per window `k`, how many distinct slabs those `k` previous routes
/// reference (the pool a perfect cache of that window needs) and how much of the
/// current route they cover. A high lag overlap whose window fits the pool is a
/// residency (pool-composition) problem; a low overlap at every lag is a
/// locality limit and prediction is dead.
///
/// Counts are over route **entries** (one per selected expert per token).
/// Statistics are off unless the environment asks for them.
pub const route_lags = [_]u32{ 1, 2, 4, 8, 16 };
pub const route_windows = route_lags;
pub const route_lag_max: u32 = 16;
/// Union windows the **verify** question asks: `n` adjacent rows of one stream
/// (`t .. t + n - 1`) and how many distinct experts their routes reference — the
/// slabs a `k + 1 = n` row speculative verify reads. The rows are adjacent
/// steps, which is what `history` holds, and the union includes the current
/// route (unlike `route_windows`, which is the previous routes only).
pub const route_union_windows = [_]u32{ 2, 3, 5 };
/// The route comparison's bitset bound: one bit per expert id.
const route_experts_max: u32 = 512;

/// Expert ids one dumped route line can hold: the router's top-k, which the
/// config bounds at sixteen, so the line's buffer is sized by a constant rather
/// than by the config the model was opened with.
const route_dump_ids_max: u32 = 16;

/// Per-step route dump (`INFERNO_ROUTE_DUMP`): the ten expert ids one layer
/// selected on one decode step, written to stderr as it is read back.
///
/// A union across sessions is a property of the selections themselves, and no
/// accumulated counter answers it — `route_stats`' windows are adjacent steps
/// of *one* stream, and the residency profile is a marginal per (layer, expert).
/// The ids are already on the host at this point (the fetch plan reads them), so
/// the instrument adds a check and one write a layer. Off by default: that write
/// is host work on the decode path, so this is a study instrument and never a
/// wall arm.
pub const RouteDump = struct {
    enabled: bool = false,
};

pub const RouteStats = struct {
    enabled: bool = false,
    /// Per layer, the last `route_lag_max` completed single-token routes: age 0
    /// is the most recent previous step, age `k` is `k + 1` steps back.
    history: []u32 = &.{},
    /// Completed single-token steps since the last multi-token walk, capped at
    /// `route_lag_max`.
    steps_recorded: u32 = 0,
    /// Ages of `history` that are valid at the start of this walk.
    history_available: u32 = 0,
    /// Set between `beginRouteStats` and the end of a layer walk: the route of
    /// a probe outside a walk is not a prediction and is not counted.
    walk_active: bool = false,
    /// Per lag and layer: matching entries over predicted entries. Indexed
    /// `lag_index * fixtures.layers_max + layer`.
    lag_hits: [route_lags.len * fixtures.layers_max]u32 = @splat(0),
    lag_entries: [route_lags.len * fixtures.layers_max]u32 = @splat(0),
    /// Per window: current entries covered by the previous `k` routes, and the
    /// distinct slabs those routes reference (summed over layers; each layer's
    /// expert ids are a disjoint address space).
    window_hits: [route_windows.len]u32 = @splat(0),
    window_entries: [route_windows.len]u32 = @splat(0),
    union_slabs: [route_windows.len]u32 = @splat(0),
    /// Per union window and layer: distinct expert ids over the current route
    /// and the previous `n - 1`, summed over every decode step of the process.
    /// Not reset per walk — the row it answers is a property of the stream, and
    /// one decode step is one sample of it. Indexed
    /// `union_index * fixtures.layers_max + layer`.
    union_rows: [route_union_windows.len * fixtures.layers_max]u32 = @splat(0),
    /// Decode steps a layer contributed to `union_rows`.
    union_counts: [route_union_windows.len * fixtures.layers_max]u32 = @splat(0),
};

/// One layer's row of the readback timeline (`INFERNO_ROUTE_AUDIT=1`): what the
/// ids cost on the host and what the device then spent before the next layer's
/// router.
pub const RouteLayerRow = struct {
    /// Host time issuing the D2H copy of the ids, and blocked in the
    /// synchronise that waits it.
    copy_ns: u64 = 0,
    wait_ns: u64 = 0,
    /// Device time from this layer's router mark to the next layer's: the
    /// layer's own span, which counts its kernels **and** any stall waiting a
    /// fetch. It is the row stage 67 left open (`568-3,005 us` across layers,
    /// with nobody able to say which layers carry the tail).
    span_ns: u64 = 0,
};

/// Layers `printRouteLayerSpans` names as the step's tail.
const route_tail_printed: u32 = 4;

/// What the per-layer route readback waits on, per layer (`INFERNO_ROUTE_AUDIT=1`).
///
/// The readback is `downloadRaw` of 10 top-k ids - 40 bytes - and it measures
/// 540-630 us per layer, so it is not a transfer. `State.copy_ns`/`wait_ns`
/// split the host's time into issuing the D2H copy and blocking in
/// `cuStreamSynchronize`, and the event marks split the wall between two
/// readbacks into the **device span** the GPU actually used and the host time
/// beside it. Those three numbers decide the fix: a wait on prior GPU work is
/// not a host cost to remove, and a wait on a copy is.
pub const RouteAudit = struct {
    enabled: bool = false,
    layers: u32 = 0,
    /// Host time issuing the D2H copy of the ids.
    copy_ns: u64 = 0,
    /// Host time blocked in the synchronise that waits the copy.
    wait_ns: u64 = 0,
    /// Device time between the previous layer's router and this one's, from two
    /// event marks on the compute stream: the GPU's own per-layer span, which
    /// counts both the kernels and any stall waiting a fetch.
    span_ns: u64 = 0,
    wait_min_ns: u64 = @as(u64, @intCast(std.math.maxInt(u64))),
    wait_max_ns: u64 = 0,
    span_min_ns: u64 = @as(u64, @intCast(std.math.maxInt(u64))),
    span_max_ns: u64 = 0,
    /// Layers whose synchronise was shorter than the device span between the
    /// marks: the host never caught the GPU, so the GPU was not waiting on it.
    wait_short_layers: u32 = 0,
    /// The same three numbers per layer, indexed by layer; see `RouteLayerRow`.
    rows: [fixtures.layers_max]RouteLayerRow = @splat(.{}),

    /// Forgets the accumulated layers, keeping `enabled`.
    pub fn restart(self: *RouteAudit) void {
        assert(self.enabled or self.layers == 0);
        assert(self.span_min_ns > 0 or self.layers == 0);
        self.* = .{ .enabled = self.enabled };
    }
};

/// Sets one expert's bit in a route bitset.
fn setRouteBit(bits: *[route_experts_max / 32]u32, expert: u32) void {
    assert(expert < route_experts_max);
    assert(bits.len == route_experts_max / 32);
    bits[expert / 32] |= @as(u32, 1) << @intCast(expert % 32);
}

/// Whether one expert's bit is set.
fn hasRouteBit(bits: *const [route_experts_max / 32]u32, expert: u32) bool {
    assert(expert < route_experts_max);
    assert(bits.len == route_experts_max / 32);
    return bits[expert / 32] & (@as(u32, 1) << @intCast(expert % 32)) != 0;
}

/// The number of distinct experts in a route bitset.
fn countRouteBits(bits: *const [route_experts_max / 32]u32) u32 {
    assert(bits.len == route_experts_max / 32);
    assert(@sizeOf(@TypeOf(bits.*)) == route_experts_max / 8);
    var total: u32 = 0;
    for (bits) |word| total += @popCount(word);
    return total;
}

/// Tokens one forward may cover; the executor's own bound, re-exported so a
/// multi-rank driver can size its exchange buffers from one spelling.
pub const tokens_max: u32 = state_module.tokens_max;

/// Bytes per BF16 element, the dtype of the real checkpoint's dense weights.
const bf16_bytes: u64 = 2;

/// The same width as a `usize`, for slicing host scratch.
const bf16_bytes_int: usize = @intCast(bf16_bytes);

/// Bytes per f32 element: the dtype of one converted row's scale.
const f32_bytes: u64 = 4;

/// Slots in the grouped decode GEMV's pinned table ring.
///
/// A slot holds one layer's three group tables (gate, up, down) and is rewritten
/// as the host walks the layer's experts; the copy that read it must have
/// completed first, because a pinned host buffer is the copy's *source* and
/// nothing else orders the two. Eight slots is eight layers of enqueue depth
/// (~13 ms of decode work on this box) against a host that runs at most a
/// token ahead, so the event query is a fact and a synchronise here is a
/// fallback that should never fire.
const gemv_group_ring: usize = 8;

/// One BF16 weight matrix as a view into the loaded arena: `[rows, cols]`,
/// row-major, `rows * cols * 2` bytes and not one byte more.
pub const Bf16Matrix = struct {
    data: cuda_context.DeviceBuffer,
    rows: u32,
    cols: u32,

    /// Whether the view is exactly its matrix.
    pub fn check(self: Bf16Matrix) void {
        assert(self.rows > 0);
        assert(self.cols > 0);
        assert(self.data.bytes == @as(u64, self.rows) * self.cols *
            bf16_bytes);
    }
};

/// One E4M3 weight matrix as the loader left it at its slot: `rows * cols`
/// codes, then one FP32 scale per output row.
///
/// The two ranges are the tensor's whole resident cost (`dense_fp8.Resident`),
/// in the order `hw/load_session.zig`'s `copyConverted` writes them, and the
/// kernel applies each row's scale at accumulation. A view whose two ranges are
/// not those byte counts is not this layout: `check` is where a BF16 view (twice
/// the codes' bytes) is refused rather than read.
pub const Fp8Matrix = struct {
    /// E4M3 codes, one per element, row-major: `rows * cols` bytes.
    codes: cuda_context.DeviceBuffer,
    /// f32 scale of each output row: `rows` values, after the codes.
    scales: cuda_context.DeviceBuffer,
    rows: u32,
    cols: u32,

    /// Whether the view is exactly its matrix, in the layout the copy writes.
    pub fn check(self: Fp8Matrix) void {
        assert(self.rows > 0);
        assert(self.cols > 0);
        assert(self.codes.bytes == @as(u64, self.rows) * self.cols);
        assert(self.scales.bytes == @as(u64, self.rows) * f32_bytes);
    }
};

/// One **int8 block-scaled** weight matrix as the loader left it at its slot:
/// `rows * cols` signed bytes, then its FP32 scales - one per 32 contracted
/// elements in the shipped layout, one per output row when
/// `dense_int8.foldfreeEnabled`.
///
/// This is `weights/dense_int8.zig`'s Q8_0 layout (`INFERNO_DENSE_INT8`), and
/// the two ranges are `dense_int8.Resident`'s: codes first, then the scales,
/// `dense_int8.blocksPerRow(cols)` per output row, in the order
/// `hw/load_session.zig`'s `copyConvertedQ8` writes them. The kernel folds each
/// scale after its accumulator - once per 32 contracted elements, or once for
/// the whole contraction - so a view whose scale count is not
/// `rows * blocksPerRow(cols)` is not this layout and `check` refuses it.
pub const Q8Matrix = struct {
    /// int8 codes, one per element, row-major: `rows * cols` bytes.
    codes: cuda_context.DeviceBuffer,
    /// Block scale of each 32-element block of each output row, `cols / 32` a
    /// row: an f32 each, or an f16 each under `INFERNO_Q8_SCALES_F16`
    /// (`dense_int8.scaleBytes`). Which width the bytes are is the layout the
    /// process is running, not a field, so a view and the kernel it is bound to
    /// cannot disagree about it - `loaded.zig`'s binder and `gemv.zig`'s launch
    /// both read the one switch.
    scales: cuda_context.DeviceBuffer,
    rows: u32,
    cols: u32,

    /// Whether the view is exactly its matrix, in the layout the copy writes.
    pub fn check(self: Q8Matrix) void {
        assert(self.rows > 0);
        assert(self.cols > 0);
        assert(self.cols % dense_int8.block_elements == 0);

        const per_row: u64 = self.blocks();
        assert(self.codes.bytes == @as(u64, self.rows) * self.cols);
        assert(self.scales.bytes ==
            @as(u64, self.rows) * per_row * dense_int8.scaleBytes());
    }

    /// FP32 scales one output row carries: `dense_int8.blocksPerRow`'s answer for
    /// this matrix's contraction, which is the layout's own and not a constant.
    pub fn blocks(self: Q8Matrix) u32 {
        assert(self.cols > 0);

        return dense_int8.blocksPerRow(self.cols);
    }
};

/// One **hc8** weight matrix as the loader left it at its slot: `rows * cols`
/// signed bytes, then its **fp16** scales - one per
/// `hyper_hc8.block_elements` contracted elements, in the order
/// `hw/load_session.zig`'s `copyConvertedHc8` writes them.
///
/// This is `weights/hyper_hc8.zig`'s layout (`INFERNO_HYPER_HC8`), the format
/// basalt's served pack ships for the hyper-connection mix matrices. It is the
/// dense `Q8Matrix`'s shape with a two-byte scale, which is why the two are
/// separate types: a view whose scale region is `rows * blocks * 2` bytes cannot
/// be read as `rows * blocks * 4`, and `check` refuses the mismatch by count.
pub const Hc8Matrix = struct {
    /// int8 codes, one per element, row-major: `rows * cols` bytes.
    codes: cuda_context.DeviceBuffer,
    /// fp16 scale of each 32-element block of each output row, as raw bits.
    scales: cuda_context.DeviceBuffer,
    rows: u32,
    cols: u32,

    /// Whether the view is exactly its matrix, in the layout the copy writes.
    pub fn check(self: Hc8Matrix) void {
        assert(self.rows > 0);
        assert(self.cols > 0);
        assert(self.cols % hyper_hc8.block_elements == 0);

        const per_row: u64 = self.blocks();
        assert(self.codes.bytes == @as(u64, self.rows) * self.cols);
        assert(self.scales.bytes ==
            @as(u64, self.rows) * per_row * hyper_hc8.scale_bytes);
    }

    /// fp16 scales one output row carries: `hyper_hc8.blocksPerRow`'s answer.
    pub fn blocks(self: Hc8Matrix) u32 {
        assert(self.cols > 0);

        return hyper_hc8.blocksPerRow(self.cols);
    }
};

/// One bound weight matrix, in the dtype the loader left at its slot.
///
/// The tag is the **only** thing that decides which kernel family reads a bound
/// weight: there is no second table saying what a slot holds, and `switch`ing on
/// it is exhaustive, so an unhandled dtype cannot fall through to a BF16 read.
/// That is the property the binder's `BindError.WrongDtype` was standing in for -
/// a slot holding E4M3 codes plus scales is a different reading of the bytes, not
/// a differently-typed pointer, and the type is where that is recorded.
pub const Weight = union(enum) {
    bf16: Bf16Matrix,
    fp8: Fp8Matrix,
    q8: Q8Matrix,
    hc8: Hc8Matrix,

    /// Output rows of the product.
    pub fn rows(self: Weight) u32 {
        return switch (self) {
            .bf16 => |matrix| matrix.rows,
            .fp8 => |matrix| matrix.rows,
            .q8 => |matrix| matrix.rows,
            .hc8 => |matrix| matrix.rows,
        };
    }

    /// Contraction width.
    pub fn cols(self: Weight) u32 {
        return switch (self) {
            .bf16 => |matrix| matrix.cols,
            .fp8 => |matrix| matrix.cols,
            .q8 => |matrix| matrix.cols,
            .hc8 => |matrix| matrix.cols,
        };
    }

    /// The bytes the whole view occupies at its slot: `rows * cols` BF16 words,
    /// or the E4M3 codes followed by the per-row scales.
    pub fn slotBytes(self: Weight) u64 {
        const out_rows: u64 = self.rows();
        const width: u64 = self.cols();
        return switch (self) {
            .bf16 => out_rows * width * bf16_bytes,
            .fp8 => out_rows * width + out_rows * f32_bytes,
            .q8 => out_rows * width +
                out_rows * dense_int8.blocksPerRow(@intCast(width)) *
                    dense_int8.scaleBytes(),
            .hc8 => out_rows * width +
                out_rows * hyper_hc8.blocksPerRow(@intCast(width)) *
                    hyper_hc8.scale_bytes,
        };
    }

    /// The view of `rows` rows of this weight starting at `first_row`, as the
    /// raw pointers one launch takes. A row block is what the interleaved
    /// `q_proj` is read as: a slice of a wider matrix, so its bytes are not a
    /// matrix's and a `Weight` view of its own would be a lie.
    pub fn block(self: Weight, first_row: u32, count: u32) WeightBlock {
        assert(count > 0);
        assert(first_row + count <= self.rows());

        const width: u64 = self.cols();
        const at: u64 = first_row;
        return switch (self) {
            .bf16 => |matrix| .{
                .rows = count,
                .cols = matrix.cols,
                .first = matrix.data.pointer + at * width * bf16_bytes,
                .scales = 0,
                .kind = .bf16,
            },
            .fp8 => |matrix| .{
                .rows = count,
                .cols = matrix.cols,
                .first = matrix.codes.pointer + at * width,
                .scales = matrix.scales.pointer + at * f32_bytes,
                .kind = .e4m3,
            },
            .q8 => |matrix| .{
                .rows = count,
                .cols = matrix.cols,
                .first = matrix.codes.pointer + at * width,
                // One scale per **32** contracted elements, so a row block's
                // scale offset is its row index times the blocks per row, at
                // the width the running layout stores them.
                .scales = matrix.scales.pointer + at * matrix.blocks() *
                    dense_int8.scaleBytes(),
                .kind = .q8,
            },
            .hc8 => |matrix| .{
                .rows = count,
                .cols = matrix.cols,
                .first = matrix.codes.pointer + at * width,
                // The same per-32 row stride as `.q8`, on a two-byte scale.
                .scales = matrix.scales.pointer + at * matrix.blocks() *
                    hyper_hc8.scale_bytes,
                .kind = .hc8,
            },
        };
    }

    /// Refuses a view that is not its own matrix, printing the tag and the two
    /// byte counts: the dtype and the shape are one claim, so a mismatch names
    /// both rather than falling into an assertion with no numbers.
    pub fn check(self: Weight) void {
        const out_rows: u64 = self.rows();
        const width: u64 = self.cols();
        switch (self) {
            .bf16 => |matrix| {
                if (matrix.data.bytes != out_rows * width * bf16_bytes) {
                    std.debug.print(
                        "loaded: bf16 view {d} x {d} in {d} B\n",
                        .{ matrix.rows, matrix.cols, matrix.data.bytes },
                    );
                }
                matrix.check();
            },
            .fp8 => |matrix| {
                if (matrix.codes.bytes != out_rows * width or
                    matrix.scales.bytes != out_rows * f32_bytes)
                {
                    std.debug.print(
                        "loaded: fp8 view {d} x {d} in {d} B codes + {d} B " ++
                            "scales\n",
                        .{
                            matrix.rows,
                            matrix.cols,
                            matrix.codes.bytes,
                            matrix.scales.bytes,
                        },
                    );
                }
                matrix.check();
            },
            .q8 => |matrix| {
                if (matrix.codes.bytes != out_rows * width or
                    matrix.scales.bytes != out_rows * matrix.blocks() *
                        dense_int8.scaleBytes())
                {
                    std.debug.print(
                        "loaded: q8 view {d} x {d} in {d} B codes + {d} B " ++
                            "block scales\n",
                        .{
                            matrix.rows,
                            matrix.cols,
                            matrix.codes.bytes,
                            matrix.scales.bytes,
                        },
                    );
                }
                matrix.check();
            },
            .hc8 => |matrix| {
                if (matrix.codes.bytes != out_rows * width or
                    matrix.scales.bytes != out_rows * matrix.blocks() *
                        hyper_hc8.scale_bytes)
                {
                    std.debug.print(
                        "loaded: hc8 view {d} x {d} in {d} B codes + {d} B " ++
                            "fp16 block scales\n",
                        .{
                            matrix.rows,
                            matrix.cols,
                            matrix.codes.bytes,
                            matrix.scales.bytes,
                        },
                    );
                }
                matrix.check();
            },
        }
    }
};

/// One row block of a bound weight: what a single launch reads, in the terms the
/// launch names it. `scales` is 0 for a BF16 block, which has none, and the tag
/// is the same one `Weight` carries — a block cannot be built without it, so a
/// BF16 block cannot be handed to an E4M3 entry point.
const WeightBlock = struct {
    rows: u32,
    cols: u32,
    first: cuda_driver.DevicePtr,
    scales: cuda_driver.DevicePtr,
    /// Which family reads this block. One tag rather than a flag per dtype, so a
    /// block cannot claim to be two things: a BF16 block has no scales, and an
    /// E4M3 block's scales are one per row while an int8 block's are one per 32
    /// contracted elements.
    kind: BlockKind,

    /// The codes (or BF16 words) of the block as the kernel's weight argument.
    pub fn weightBuffer(self: WeightBlock) cuda_context.DeviceBuffer {
        assert(self.rows > 0);
        assert(self.cols > 0);
        assert(self.first != 0);

        const words: u64 = @as(u64, self.rows) * self.cols;
        return .{
            .pointer = self.first,
            .bytes = switch (self.kind) {
                .bf16 => words * bf16_bytes,
                .e4m3, .q8, .hc8 => words,
            },
        };
    }

    /// The block's scales, in the count its own layout implies.
    pub fn scaleBuffer(self: WeightBlock) cuda_context.DeviceBuffer {
        assert(self.kind != .bf16);
        assert(self.scales != 0);
        assert(self.cols > 0);

        const per_row: u64 = switch (self.kind) {
            .bf16 => 0,
            .e4m3 => 1,
            .q8 => dense_int8.blocksPerRow(self.cols),
            .hc8 => hyper_hc8.blocksPerRow(self.cols),
        };
        const per_scale: u64 = switch (self.kind) {
            .bf16, .e4m3 => f32_bytes,
            .q8 => dense_int8.scaleBytes(),
            .hc8 => hyper_hc8.scale_bytes,
        };
        return .{
            .pointer = self.scales,
            .bytes = @as(u64, self.rows) * per_row * per_scale,
        };
    }
};

/// Which kernel family a weight block belongs to. `.hc8` is the hyper mix
/// matrices' format: no dense launch reads it (`launchBlockWeight` refuses it),
/// which is what the tag says - the block cannot be handed to a q8 or a bf16
/// entry point and be read as the wrong format.
pub const BlockKind = enum {
    bf16,
    e4m3,
    q8,
    hc8,
};

/// One hyper-connection **mix matrix**, in the dtype the load left it at its
/// slot: the checkpoint's BF16 words, or the `hc8` int8 codes and fp16 block
/// scales the load converted them into (`weights/hyper_hc8.zig`).
///
/// The tag is the whole decision: the decode split's launchers read either
/// format where it lies, and the prefill forms — which keep their bf16 kernels
/// — read an hc8 matrix through a widened mirror instead
/// (`launchHyperMixLoaded`). The norm and injection weights are 20 KB and stay
/// BF16, so they are `Bf16Matrix` in `HcWeights` and not this union.
pub const HcMix = union(enum) {
    bf16: Bf16Matrix,
    hc8: Hc8Matrix,

    /// Output rows of the product.
    pub fn rows(self: HcMix) u32 {
        return switch (self) {
            .bf16 => |matrix| matrix.rows,
            .hc8 => |matrix| matrix.rows,
        };
    }

    /// Contraction width.
    pub fn cols(self: HcMix) u32 {
        return switch (self) {
            .bf16 => |matrix| matrix.cols,
            .hc8 => |matrix| matrix.cols,
        };
    }

    /// The weight pointer one launch reads: BF16 words or int8 codes.
    pub fn data(self: HcMix) cuda_driver.DevicePtr {
        return switch (self) {
            .bf16 => |matrix| matrix.data.pointer,
            .hc8 => |matrix| matrix.codes.pointer,
        };
    }

    /// The fp16 block scales, or zero for BF16, which has none.
    pub fn scales(self: HcMix) cuda_driver.DevicePtr {
        return switch (self) {
            .bf16 => 0,
            .hc8 => |matrix| matrix.scales.pointer,
        };
    }

    /// `elementwise.WeightDtype`'s tag for this matrix.
    pub fn dtype(self: HcMix) elementwise.WeightDtype {
        return switch (self) {
            .bf16 => .bf16,
            .hc8 => .hc8,
        };
    }

    pub fn check(self: HcMix) void {
        assert(self.rows() > 0);
        assert(self.cols() > 0);

        switch (self) {
            .bf16 => |matrix| matrix.check(),
            .hc8 => |matrix| matrix.check(),
        }
    }
};

/// One hyper-connection block's three mix tensors: the per-stream norm weight
/// and the low-rank down and up projections. A decoder layer's block adds a
/// fourth (its injection weights); the final mixer has none
/// (`use_combine = false`).
const HcWeights = struct {
    norm: Bf16Matrix,
    mix_down: HcMix,
    mix_up: HcMix,

    /// Checks the three views against the config's hyper-connection shape. A
    /// wrong view is a refusal, not a product.
    fn check(self: HcWeights, config: fixtures.RefConfig) void {
        assert(config.hc_lowrank > 0);
        assert(config.hc_count > 0);

        self.norm.check();
        self.mix_down.check();
        self.mix_up.check();
        const hyper: u64 = config.hyper_size();
        assert(self.norm.rows * self.norm.cols == hyper);
        assert(self.mix_down.rows() == config.hc_lowrank);
        assert(self.mix_down.cols() == hyper);
        assert(self.mix_up.rows() == hyper);
        assert(self.mix_up.cols() == config.hc_lowrank);
        // The two matrices are independent formats: `INFERNO_HYPER_HC8`
        // converts the `down` matrices and leaves the `up` matrices bf16, and
        // the decode split's two weight-carrying phases dispatch separately. A
        // `down` in hc8 beside an `up` in bf16 is the arm, not an error;
        // `HcMix` is a union of the two formats, so there is no third state to
        // refuse here, and each matrix's own `check` asserts its scales.
        self.mix_down.check();
        self.mix_up.check();
    }
};

/// One weight matrix of *either* kind the forward reads: the tiny fixture's f32
/// upload or the real checkpoint's BF16 view into the loaded arena. The head
/// already had both spellings; naming the union is what lets one `Model` carry
/// either source without a second forward.
pub const Matrix = union(enum) {
    f32: load.Matrix,
    bf16: Bf16Matrix,

    /// Output rows of the product.
    pub fn rows(self: Matrix) u32 {
        return switch (self) {
            .f32 => |matrix| matrix.rows,
            .bf16 => |matrix| matrix.rows,
        };
    }

    /// Contraction width.
    pub fn cols(self: Matrix) u32 {
        return switch (self) {
            .f32 => |matrix| matrix.cols,
            .bf16 => |matrix| matrix.cols,
        };
    }

    pub fn check(self: Matrix) void {
        assert(self.rows() > 0);
        assert(self.cols() > 0);

        switch (self) {
            .f32 => |matrix| assert(matrix.data.bytes >=
                @as(u64, matrix.rows) * matrix.cols * 4),
            .bf16 => |matrix| matrix.check(),
        }
    }
};

/// One bound weight of a decoder layer, by the manifest's role tag.
///
/// A parameter vector is a matrix here too: `conv1d` is `rows` taps of `cols`
/// kernel positions, because a safetensors slice is always a row range and one
/// type keeps the binding honest. `role` is `manifest.Role`'s tag value, so the
/// roles are named once, in the manifest.
pub const LoadedTensor = struct {
    role: u32,
    /// Which typed slot of the manifest this visit is, when the binder names
    /// it; `.other` for tensors no block reads yet.
    kind: LoadedKind = .other,
    /// First row of the tensor this view starts at. A row-split matrix keeps
    /// its slice's place in the stream it projects onto (the out projection),
    /// so this is not decoration: it is where the product belongs.
    first_row: u32 = 0,
    /// The weight, tagged with the dtype the loader left at its slot.
    matrix: Weight,

    pub fn check(self: LoadedTensor) void {
        assert(self.role <= manifest_role_max);
        self.kind.check();
        self.matrix.check();
    }
};

/// The highest role tag the manifest defines; a bound tensor past it is a bug in
/// the binder, not a new role.
const manifest_role_max: u32 = 63;

/// Which weight of a decoder block a bound view is, as the manifest's own
/// slots name it. The walk tags every GDN tensor with one role
/// (`linear_attn`), so the role cannot tell the conv taps from the gated-norm
/// weight: the binder resolves each visit against the manifest's typed slots
/// and records the answer here, once.
pub const LoadedKind = enum(u8) {
    /// A tensor of another block (attention, routed experts), or a tensor the
    /// forward does not read yet.
    other = 0,
    in_proj_qkv,
    in_proj_z,
    in_proj_a,
    in_proj_b,
    out_proj,
    conv,
    a_log,
    dt_bias,
    norm,
    /// The attention block's hyper-connection: `hc_norm.weight`,
    /// `input_mix_weight_down`, `input_mix_weight_up` and `block_inject_weight`.
    attn_hc_norm,
    attn_hc_mix_down,
    attn_hc_mix_up,
    attn_hc_inject,
    /// The MLP block's hyper-connection, the same four tensors.
    mlp_hc_norm,
    mlp_hc_mix_down,
    mlp_hc_mix_up,
    mlp_hc_inject,
    /// The attention block's projections. `o_proj` is `.out_proj`, the same
    /// slot a GDN block's output projection takes; `q_proj` is the checkpoint's
    /// interleaved `[(query, gate) per head]` matrix, split per head by the
    /// block, never copied.
    attn_q_proj,
    attn_k_proj,
    attn_v_proj,
    /// The two per-head norms, bf16 `[head_dim]` in the checkpoint.
    attn_q_norm,
    attn_k_norm,
    /// The indexer's projection and the two vectors its group norms read.
    index_qk_proj,
    index_q_norm,
    index_k_norm,
    /// The MoE block's router `[num_experts, hidden]`, bf16.
    router,
    /// The shared expert's three bf16 projections and its sigmoid gate
    /// `[1, hidden]`.
    shared_gate,
    shared_up,
    shared_down,
    shared_gate_logit,

    /// Whether this kind is one the attention block reads. Used by the binder
    /// to resolve the nine tensors of an indexed-attention layer.
    pub fn isAttention(self: LoadedKind) bool {
        assert(@intFromEnum(self) <= @intFromEnum(LoadedKind.shared_gate_logit));

        return switch (self) {
            .attn_q_proj,
            .attn_k_proj,
            .attn_v_proj,
            .out_proj,
            .attn_q_norm,
            .attn_k_norm,
            .index_qk_proj,
            .index_q_norm,
            .index_k_norm,
            => true,
            else => false,
        };
    }

    pub fn check(self: LoadedKind) void {
        assert(@intFromEnum(self) <= @intFromEnum(LoadedKind.shared_gate_logit));
        assert(@sizeOf(LoadedKind) == 1);
    }
};

/// Which hyper-connection block of a decoder layer: the attention's, before
/// the block, or the MLP's, before the MoE block.
pub const HcBlock = enum(u8) {
    attn = 0,
    mlp = 1,

    pub fn check(self: HcBlock) void {
        assert(@intFromEnum(self) <= @intFromEnum(HcBlock.mlp));
        assert(@sizeOf(HcBlock) == 1);
    }

    /// The four weight kinds of `block`, in the order `hc.Weights` names them.
    fn kinds(self: HcBlock) [4]LoadedKind {
        self.check();
        return switch (self) {
            .attn => .{
                .attn_hc_norm,
                .attn_hc_mix_down,
                .attn_hc_mix_up,
                .attn_hc_inject,
            },
            .mlp => .{
                .mlp_hc_norm,
                .mlp_hc_mix_down,
                .mlp_hc_mix_up,
                .mlp_hc_inject,
            },
        };
    }
};

/// The intermediates a decoder layer overwrites before its residual is final.
///
/// A probe is a measurement, not a second forward: the copies happen after the
/// phase that wrote each buffer, and nothing reads the copies back. It exists
/// because the layer total is one number while the phase that causes it is
/// not - `ref/layer.zig` has the same struct for the same reason.
pub const LayerProbe = struct {
    /// `[tokens][hidden]`: the attention block's `stream_out`, before the
    /// injection.
    block_out: ?[]f32 = null,
    /// `[tokens][hc_count]`: the attention block's injection weights, before
    /// the MLP block's mix overwrites them.
    attn_injection: ?[]f32 = null,
    /// `[tokens][hyper]`: the residual after the block's injection.
    hyper_after_attn: ?[]f32 = null,
    /// `[tokens][hidden]`: `stream_in` entering the MoE block, after the MLP
    /// block's mix.
    moe_input: ?[]f32 = null,
};

/// The parameter vectors the loaded forward reads in f32, widened out of the
/// checkpoint's bf16 once at open. The GDN conv, gated-norm and decay kernels
/// read f32 parameters, and the MoE combine kernel reads the shared expert's
/// gate logit as f32; the checkpoint stores all of them bf16. Widening a
/// 10,240 x 4 conv (160 KiB) per forward — or the 13 GB of dense matrices the
/// same argument would justify — is the trap. These are weights, not state:
/// they are the loaded source's and are freed with it, not carved from the
/// sequence reservation.
pub const LoadedParams = struct {
    /// f32 `[conv_dim, kernel]`, channel-major, the conv taps.
    conv: ?cuda_context.DeviceBuffer = null,
    /// f32 `[value_head_dim]`: the gated RMSNorm weight.
    norm: ?cuda_context.DeviceBuffer = null,
    /// f32 `[value_heads]`: the decay's log scale.
    a_log: ?cuda_context.DeviceBuffer = null,
    /// f32 `[value_heads]`: the decay's bias.
    dt_bias: ?cuda_context.DeviceBuffer = null,
    /// f32 `[hidden]`: `shared_expert_gate`, the sigmoid gate's weights. Five
    /// KiB, widened once because `model_moe_combine` reads f32.
    shared_gate: ?cuda_context.DeviceBuffer = null,
    /// f32 `[heads * head_dim]`: `q_norm` repeated once per head, because
    /// `ew_rmsnorm_grouped` indexes its weight by the group.
    q_norm: ?cuda_context.DeviceBuffer = null,
    /// f32 `[kv_heads * head_dim]`: `k_norm` tiled the same way.
    k_norm: ?cuda_context.DeviceBuffer = null,
    /// f32 `[index_dim]` each: the indexer's query and key group norms.
    index_q_norm: ?cuda_context.DeviceBuffer = null,
    index_k_norm: ?cuda_context.DeviceBuffer = null,

    /// Whether every parameter a GatedDeltaNet block reads is present.
    pub fn isComplete(self: LoadedParams) bool {
        return self.conv != null and self.norm != null and
            self.a_log != null and self.dt_bias != null;
    }

    /// Whether every parameter an indexed-attention block reads is present.
    pub fn isAttentionComplete(self: LoadedParams) bool {
        return self.q_norm != null and self.k_norm != null and
            self.index_q_norm != null and self.index_k_norm != null;
    }

    /// Releases whatever was widened; a half-built set frees only its own.
    pub fn deinit(self: *LoadedParams) void {
        if (self.index_k_norm) |buffer| buffer.free();
        if (self.index_q_norm) |buffer| buffer.free();
        if (self.k_norm) |buffer| buffer.free();
        if (self.q_norm) |buffer| buffer.free();
        if (self.shared_gate) |buffer| buffer.free();
        if (self.conv) |buffer| buffer.free();
        if (self.norm) |buffer| buffer.free();
        if (self.a_log) |buffer| buffer.free();
        if (self.dt_bias) |buffer| buffer.free();
        self.* = .{};
    }
};

/// One decoder layer whose weights are bound views of the loaded arena.
pub const LoadedLayer = struct {
    /// The layer's index in the plan.
    index: u32,
    /// Every tensor this layer's forward reads, in the walk's order.
    tensors: []const LoadedTensor,
    /// The GDN parameter vectors in f32, widened once at open. Empty for a
    /// layer whose block does not read f32 parameters (indexed attention).
    params: LoadedParams = .{},

    /// The bound view of `role`, or null when this layer does not carry it.
    pub fn find(self: LoadedLayer, role: u32) ?Weight {
        assert(self.tensors.len > 0);

        for (self.tensors) |tensor| {
            if (tensor.role == role) {
                return tensor.matrix;
            } else {
                assert(tensor.role != role);
            }
        }
        return null;
    }

    /// The bound view of `kind`; null when this layer does not carry it. A
    /// missing GDN weight is a refusal in the block, never a zero view.
    pub fn findKind(self: LoadedLayer, kind: LoadedKind) ?Weight {
        const tensor = self.findTensor(kind) orelse return null;
        assert(tensor.kind == kind);
        return tensor.matrix;
    }

    /// The bound tensor of `kind`, with the row it starts at; null when this
    /// layer does not carry it.
    pub fn findTensor(self: LoadedLayer, kind: LoadedKind) ?LoadedTensor {
        assert(self.tensors.len > 0);
        assert(kind != .other);

        for (self.tensors) |tensor| {
            if (tensor.kind == kind) {
                return tensor;
            } else {
                assert(tensor.kind != kind);
            }
        }
        return null;
    }

    pub fn check(self: LoadedLayer) void {
        assert(self.tensors.len > 0);

        for (self.tensors) |tensor| {
            tensor.check();
        }
    }
};

/// The final hyper-connection mixer's tensors: the mix before `lm_head`.
///
/// It is the model's, not a layer's — `manifest.final_mixer` — and it carries
/// three views where a decoder layer's block carries four, because
/// `use_combine` is false and there are no injection weights.
/// The four hyper-connection views one `HcBlock` reads: the three the block
/// mixes with and the `[hc_count, hyper]` injection weight. Both the decoder
/// layers' blocks and the draft module's two are `LoadedLayer`s, so this is the
/// one lookup for either.
pub fn layerHyperViews(layer: LoadedLayer, which: HcBlock) !struct {
    weights: HcWeights,
    inject: Bf16Matrix,
} {
    which.check();
    const kinds = which.kinds();
    const norm = layer.findKind(kinds[0]) orelse return error.LayerNotBound;
    const mix_down = layer.findKind(kinds[1]) orelse return error.LayerNotBound;
    const mix_up = layer.findKind(kinds[2]) orelse return error.LayerNotBound;
    const inject_weight = layer.findKind(kinds[3]) orelse
        return error.LayerNotBound;
    // The norm and injection weights are 20 KB a block and are in no conversion
    // whitelist, so their views are BF16 bytes; a converted slot there would
    // mean the whitelist and the walk disagree, and is refused rather than read
    // as words. The two mix matrices are the hc8 arm's (`IHcMix`).
    return .{
        .weights = .{
            .norm = try bf16MatrixOf(norm),
            .mix_down = try hcMixOf(mix_down),
            .mix_up = try hcMixOf(mix_up),
        },
        .inject = try bf16MatrixOf(inject_weight),
    };
}

pub const LoadedMixer = struct {
    /// bf16 `[1, hyper]`: the per-stream norm weight, read as `1 + weight`.
    norm: Bf16Matrix,
    /// `[hc_lowrank, hyper]`: BF16, or hc8 for the model's own final mixer.
    mix_down: HcMix,
    /// `[hyper, hc_lowrank]`: the same format as `mix_down`.
    mix_up: HcMix,

    /// The `HcWeights` view the launch takes.
    pub fn block(self: LoadedMixer) HcWeights {
        assert(self.norm.rows > 0);
        assert(self.mix_down.rows() > 0);

        return .{
            .norm = self.norm,
            .mix_down = self.mix_down,
            .mix_up = self.mix_up,
        };
    }

    /// Checks the three views are the checkpoint's own bytes, in the shapes the
    /// mix reads them in.
    pub fn check(self: LoadedMixer) void {
        assert(self.norm.rows > 0);
        assert(self.mix_down.rows() > 0);

        self.norm.check();
        self.mix_down.check();
        self.mix_up.check();
        assert(self.mix_up.rows() == self.mix_down.cols());
        assert(self.mix_up.cols() == self.mix_down.rows());
    }
};

/// Side of the draft (MTP) routed experts' block-quantisation square, in
/// weights: `manifest.mtp_fp8_block`'s 128. The main path's experts are NVFP4
/// with a 16-wide block; this module is E4M3 with one BF16 inverse scale per
/// `128 x 128` block.
pub const draft_fp8_block: u32 = 128;

/// The draft layer's **sentinel index**. It is not a decoder layer of the
/// plan: `placement.layer_count` stays 48, `LoadedDraft.layer.index` is this
/// value, and the blocks the draft pass reuses (`attentionBlockLoaded` and
/// friends) accept it where they would otherwise assert an index below
/// `layer_count`. Nothing sizes an array by it.
pub const draft_layer_index: u32 = placement.layer_count;

/// One E4M3-blockwise matrix of the draft module: `rows * cols` codes and one
/// BF16 inverse scale per `128 x 128` block, row-major over the blocks
/// (`manifest.Fp8BlockProjection`, the layout `gemv.launchGemvFp8Blockwise`
/// reads).
pub const DraftFp8Matrix = struct {
    codes: cuda_context.DeviceBuffer,
    scale_inv: cuda_context.DeviceBuffer,
    rows: u32,
    cols: u32,

    pub fn check(self: DraftFp8Matrix) void {
        assert(self.rows > 0 and self.cols > 0);
        assert(self.rows % draft_fp8_block == 0);
        assert(self.cols % draft_fp8_block == 0);
        assert(self.codes.bytes == @as(u64, self.rows) * self.cols);
        assert(self.scale_inv.bytes ==
            @as(u64, self.rows / draft_fp8_block) *
                (self.cols / draft_fp8_block) * bf16_bytes);
    }
};

/// Which projection of one draft expert a visit names.
pub const DraftProjection = enum(u8) { gate_proj, up_proj, down_proj };

/// One routed expert of the draft module: three E4M3-blockwise projections.
pub const DraftExpert = struct {
    gate_proj: DraftFp8Matrix,
    up_proj: DraftFp8Matrix,
    down_proj: DraftFp8Matrix,

    pub fn check(self: DraftExpert) void {
        self.gate_proj.check();
        self.up_proj.check();
        self.down_proj.check();
    }
};

/// One MTP draft step's scratch: the module's own buffers, all of them the
/// tail rank's (only the rank that holds the module allocates them). None is
/// shared with the target's per-token scratch on purpose — the draft pass runs
/// between target forwards and its `h` has to survive them — except that the
/// draft's `hyper`/`mixed`/`injection`/`stream_out`/`stream_bf16` working rows
/// are the target's own buffers at row 0, which is what lets the blocks the
/// two share (`attentionBlockLoaded`, the hyper mix, the inject, the head band)
/// run the draft unchanged.
pub const DraftScratch = struct {
    /// f32 `[hc_count * hidden]`: the module's multi-stream hidden between
    /// chained steps. `seedDraft` puts the target's own row here; every step
    /// leaves its pre-mixer streams here for the next one.
    h: cuda_context.DeviceBuffer,
    /// f32 `[hidden]`: `gemma_rms(embed[a_t], pre_fc_norm_embedding)`.
    embed_norm: cuda_context.DeviceBuffer,
    /// f32 `[hidden]`: `fc_embedding @ embed_norm`.
    x_embed: cuda_context.DeviceBuffer,
    /// f32 `[hc_count * hidden]`: `gemma_rms(h_t, pre_fc_norm_hidden)`.
    hidden_norm: cuda_context.DeviceBuffer,
    /// f32 `[hc_count, hidden]`: `fc_hidden` over each stream.
    multi: cuda_context.DeviceBuffer,
    /// f32 `[hc_count]`: `1.0` on every stream, the injection weights of the
    /// unit-weight combine `hyper = multi + tile(x_embed)` (`model_inject`'s
    /// own expression with exact unit products).
    ones: cuda_context.DeviceBuffer,
    /// bf16 `[hidden]`: the MoE activation row the E4M3-blockwise experts read.
    x_bf16: cuda_context.DeviceBuffer,
    /// bf16 `[top_k, intermediate]`: the grouped gate/up launch's
    /// `silu(gate) * up` activation rows, one per router slot, which the
    /// grouped down launch reads back.
    act_bf16_rows: cuda_context.DeviceBuffer,
    /// `[num_experts]` of `gemv.DraftExpertPointers`: the module's six weight
    /// pointers per expert, read by the route resolver. Built once at bind,
    /// because the module's weights never move.
    expert_ptrs: cuda_context.DeviceBuffer,
    /// u32 `[top_k]` each: the route resolver's gate/up activation row list
    /// (all row 0) and the down launch's destination row list (the router
    /// slot in `.slot`, the expert id in `.expert`).
    x_rows: cuda_context.DeviceBuffer,
    dest_rows: cuda_context.DeviceBuffer,
    /// `[top_k]` of `gemv.Fp8BlockGroupPairRows` and `gemv.Fp8BlockGroupRows`:
    /// the grouped launches' record tables, written on device every draft pass.
    fp8_pairs: cuda_context.DeviceBuffer,
    fp8_groups: cuda_context.DeviceBuffer,

    pub fn deinit(self: *DraftScratch) void {
        self.h.free();
        self.embed_norm.free();
        self.x_embed.free();
        self.hidden_norm.free();
        self.multi.free();
        self.ones.free();
        self.x_bf16.free();
        self.act_bf16_rows.free();
        self.expert_ptrs.free();
        self.x_rows.free();
        self.dest_rows.free();
        self.fp8_pairs.free();
        self.fp8_groups.free();
    }
};

/// The speculative-decoding (MTP) module's bound views: two `fc` projections
/// and two pre-norms, its own final mixer, one indexed-attention layer's views
/// (both hyper-connection blocks, the nine attention/indexer tensors, the
/// router and the shared expert, `LoadedLayer`'s own record) and the 512
/// FP8-blockwise routed experts.
///
/// **A module, not a layer 49.** `placement.layer_count`,
/// `full_attention_layers` and `gdn_layers` stay 48/12/36; nothing in the
/// plan's identity counts this record, and no decoder walk reads it.
pub const LoadedDraft = struct {
    /// bf16 `[hidden, hidden]`: `mtp.fc_embedding`.
    fc_embedding: Bf16Matrix,
    /// bf16 `[hidden, hidden]`: `mtp.fc_hidden`, applied to each of the
    /// `hc_count` streams.
    fc_hidden: Bf16Matrix,
    /// bf16 `[1, hidden]`: `mtp.pre_fc_norm_embedding`.
    pre_norm_embedding: Bf16Matrix,
    /// bf16 `[1, hyper]`: `mtp.pre_fc_norm_hidden`, one group.
    pre_norm_hidden: Bf16Matrix,
    /// The same two weights widened to f32: `ew_rmsnorm_grouped` reads its
    /// weight as f32 words, and these two are the module's only norm weights
    /// that are not part of a `LoadedParams`.
    pre_norm_embedding_f32: cuda_context.DeviceBuffer,
    pre_norm_hidden_f32: cuda_context.DeviceBuffer,
    /// `mtp.hyper_connection_mixer`: the module's own final mixer, no
    /// `block_inject_weight` (`fillFinalMixer`'s second instance).
    mixer: LoadedMixer,
    /// The draft layer's views, `index == draft_layer_index`.
    layer: LoadedLayer,
    /// All `num_experts` routed experts, in the checkpoint's order.
    experts: []const DraftExpert,
    /// The config shapes the views must hold, for `check`.
    hidden: u32,
    hyper: u32,
    experts_count: u32,

    pub fn check(self: LoadedDraft, config: fixtures.RefConfig) void {
        assert(self.hidden == config.hidden_size);
        assert(self.hyper == config.hc_count * config.hidden_size);
        assert(self.experts.len == self.experts_count);
        assert(self.experts.len == config.num_experts);
        self.fc_embedding.check();
        self.fc_hidden.check();
        assert(self.fc_embedding.rows == self.hidden);
        assert(self.fc_embedding.cols == self.hidden);
        assert(self.fc_hidden.rows == self.hidden);
        assert(self.fc_hidden.cols == self.hidden);
        assert(self.pre_norm_embedding.data.bytes ==
            @as(u64, self.hidden) * bf16_bytes);
        assert(self.pre_norm_hidden.data.bytes ==
            @as(u64, self.hyper) * bf16_bytes);
        assert(self.pre_norm_embedding_f32.bytes >=
            @as(u64, self.hidden) * @sizeOf(f32));
        assert(self.pre_norm_hidden_f32.bytes >=
            @as(u64, self.hyper) * @sizeOf(f32));
        self.mixer.check();
        assert(self.layer.index == draft_layer_index);
        self.layer.check();
        for (self.experts) |expert| expert.check();
    }
};

/// The real checkpoint's weights as the forward reads them: views into the
/// loaded arena, bound by `model/loaded.zig` from the same walk the loader
/// copied to. No byte offset is computed here.
pub const Loaded = struct {
    /// bf16 `[vocab, hidden]` out of the read-only mapping: gather only.
    embed: []const u8,
    /// This rank's `lm_head` row slice, in the dtype the loader left it in.
    ///
    /// A **vocabulary band** on every rank of a layer split and of a
    /// tensor-parallel arena, the whole table on the replica shapes: decode
    /// reads the head once per token, so a layer split bands it the way TP4
    /// does (`weights/shard.zig`'s `effectiveSharding`). A stage with no head at
    /// all refuses to run one rather than reading a view nobody bound.
    head: ?Weight,
    /// First vocabulary row of `head`.
    head_first: u32,
    /// The decoder layers this source has bound.
    layers: []const LoadedLayer,
    /// The final mixer before `lm_head`; the last stage's alone, so null on a
    /// layer split's interior stages, which hold a head band and no mixer.
    mixer: ?LoadedMixer,
    /// The draft (MTP) module, on the rank that holds it at `INFERNO_MTP_K > 0`
    /// (`placement.rankHoldsDraft`): the last stage of a layer split. Null with
    /// the switch off and on every rank that has no module.
    draft: ?LoadedDraft = null,
    hidden: u32,
    vocab: u32,

    pub fn check(self: Loaded) void {
        assert(self.embed.len > 0);
        assert(self.layers.len > 0);
        // The mixer's output is the head's input, so a mixer without a head is a
        // bind that disagrees with itself. A head without a mixer is a layer
        // split's interior stage: it holds a vocabulary band of the head and
        // runs no mixer, because the residual it would mix is the tail's.
        assert(self.mixer == null or self.head != null);
        assert(self.hidden > 0);
        // The numbers the gather and the head read as bounds and strides rather
        // than as views. A zero here is not a shape a kernel can reject: it makes
        // the gather's id bound `id < 0` and the row stride zero, which is why
        // they are asserted at construction instead of read as facts.
        assert(self.vocab > 0);
        if (self.head) |head| {
            assert(self.head_first < self.vocab);
            assert(head.cols() == self.hidden);
        } else {
            assert(self.mixer == null);
        }
        // The table the gather reads must hold the vocabulary it bounds ids by:
        // a short mapping would make a legal id read past the end, and
        // `embeddingRow`'s refusal would name the wrong cause.
        assert(self.embed.len >= @as(u64, self.vocab) * self.hidden *
            bf16_bytes);
        if (self.head) |head| {
            assert(self.head_first + head.rows() <= self.vocab);
            head.check();
            if (self.mixer) |mixer| mixer.check();
        } else {
            assert(self.mixer == null);
        }
        for (self.layers) |bound| {
            for (bound.tensors) |tensor| {
                if (tensor.role > manifest_role_max) {
                    std.debug.print(
                        "loaded: layer {d} carries role {d}\n",
                        .{ bound.index, tensor.role },
                    );
                    @panic("a bound tensor names no role");
                } else {
                    assert(tensor.role <= manifest_role_max);
                }
                // The tag is what says which reading the slot's bytes support,
                // so this is the one place a view is checked against its own
                // dtype: a bf16 view is `rows * cols * 2` bytes, an E4M3 one is
                // its codes plus one scale per row.
                tensor.matrix.check();
            }
        }
    }

    pub fn layer(self: Loaded, index: u32) ?LoadedLayer {
        assert(index < 64);

        for (self.layers) |bound| {
            if (bound.index == index) {
                return bound;
            } else {
                assert(bound.index != index);
            }
        }
        return null;
    }

    /// Whether this rank's head slice is the whole vocabulary, which is the only
    /// case where its argmax is the model's next token.
    pub fn headIsWhole(self: Loaded) bool {
        const head = self.head orelse return false;
        assert(head.rows() > 0);

        return self.head_first == 0 and head.rows() == self.vocab;
    }
};

/// Where a `Model`'s weights come from. Exactly one variant is live: the tiny
/// fixture's f32 upload, or the real checkpoint's bound BF16 views.
pub const Weights = union(enum) {
    fixture: load.Weights,
    loaded: Loaded,
};

/// What one head-only pass did, in the terms the caller reports.
pub const HeadStats = struct {
    /// Bytes gathered out of the embedding table.
    embed_bytes: u64 = 0,
    /// Bytes of the head matrix the kernels read.
    head_bytes: u64 = 0,
    /// Bytes of that matrix **per row, as stored**. This is the packed layout the
    /// checkpoint ships (an NVFP4 row is `hidden/2` code bytes plus `hidden/16`
    /// `ue4m3` scale bytes, not `hidden * 2`), so it is the number a caller must
    /// use to check coverage - deriving it from `hidden` is what made the
    /// `real_logits` assertion wrong once the head started being read packed.
    head_row_bytes: u64 = 0,
    elapsed_ns: u64 = 0,
};

/// Everything this half of the head refuses, as a closed set, so the caller
/// maps it once instead of catching arbitrary errors.
pub const HeadError = error{
    /// An id was past the end of the embedding table.
    IdOutOfRange,
    /// The weight view is larger than the buffers this head allocated.
    Shape,
    /// A device call or a kernel refused.
    Device,
};

/// The real checkpoint's head, as *the forward* owns it: the embedding rows
/// gathered on the host and `lm_head`'s BF16 rows applied to each of them,
/// widened to f32 for the caller.
///
/// **Why this lives here.** The head is part of the one forward (target state
/// invariant 1), and this type is its single-row kernel harness: one activation
/// row in, `weight.rows` products out, for a caller that holds a *row* rather
/// than a stream. `Model.forwardHeadBf16` is the forward's spelling of the same
/// product over a token chunk, and `model/loaded.zig`'s layer probe is this
/// harness's only caller — it runs one row of a layer matrix against an f32 dot
/// over the same bytes. Nothing here runs inside a forward.
pub const Head = struct {
    gemv_kernels: gemv.Kernels,
    stream: *const cuda_context.Stream,
    /// BF16 `[cols_max]`: one activation row.
    x: cuda_context.DeviceBuffer,
    /// BF16 `[rows_max]`: one product row.
    y: cuda_context.DeviceBuffer,
    x_host: cuda_context.PinnedHostBuffer,
    y_host: cuda_context.PinnedHostBuffer,
    cols_max: u32,
    rows_max: u32,

    /// Allocates one row of activation and one row of product, and loads the
    /// GEMV module. `cols_max` and `rows_max` bound every view `runRow` takes.
    pub fn init(
        stream: *const cuda_context.Stream,
        cols_max: u32,
        rows_max: u32,
    ) HeadError!Head {
        assert(cols_max > 0);
        assert(rows_max > 0);

        const kernels = gemv.Kernels.load() catch return HeadError.Device;
        errdefer gemv.Kernels.unload(&kernels);
        const x_bytes = alignTo4096(@as(u64, cols_max) * bf16_bytes);
        const y_bytes = alignTo4096(@as(u64, rows_max) * bf16_bytes);
        const x = cuda_context.DeviceBuffer.allocate(x_bytes) catch
            return HeadError.Device;
        errdefer x.free();
        const y = cuda_context.DeviceBuffer.allocate(y_bytes) catch
            return HeadError.Device;
        errdefer y.free();
        const x_host = cuda_context.PinnedHostBuffer.allocate(x_bytes) catch
            return HeadError.Device;
        errdefer x_host.free();
        const y_host = cuda_context.PinnedHostBuffer.allocate(y_bytes) catch
            return HeadError.Device;
        errdefer y_host.free();
        const head = Head{
            .gemv_kernels = kernels,
            .stream = stream,
            .x = x,
            .y = y,
            .x_host = x_host,
            .y_host = y_host,
            .cols_max = cols_max,
            .rows_max = rows_max,
        };
        assert(head.cols_max == cols_max);
        assert(head.rows_max == rows_max);
        return head;
    }

    /// Frees the buffers and the module. The arena the weights live in belongs
    /// to the load session and is never touched here.
    pub fn deinit(self: *Head) void {
        assert(self.cols_max > 0);
        assert(self.rows_max > 0);

        gemv.Kernels.unload(&self.gemv_kernels);
        self.y_host.free();
        self.x_host.free();
        self.y.free();
        self.x.free();
    }

    /// `rows` products of one activation row against `weight`: the caller gets
    /// `weight.rows` f32 values, widened — BF16 is the high half of an f32, so
    /// the widen is exact and the only rounding is the product's own BF16.
    pub fn runRow(
        self: *Head,
        weight: Bf16Matrix,
        row: []const u8,
        out: []f32,
    ) HeadError!void {
        assert(weight.rows > 0);
        assert(weight.cols > 0);
        assert(row.len == @as(u64, weight.cols) * bf16_bytes);
        assert(out.len == weight.rows);

        if (weight.cols > self.cols_max or weight.rows > self.rows_max) {
            return HeadError.Shape;
        } else {
            assert(weight.cols <= self.cols_max);
        }
        const width: u64 = @intCast(row.len);
        const window = self.x_host.slice();
        @memcpy(window[0..row.len], row);
        self.stream.copy_h_to_d(&self.x, &self.x_host, width) catch
            return HeadError.Device;
        gemv.launchGemvBf16(
            &self.gemv_kernels,
            self.stream,
            &weight.data,
            &self.x,
            &self.y,
            weight.rows,
            weight.cols,
        ) catch return HeadError.Device;
        const bytes = @as(u64, weight.rows) * bf16_bytes;
        self.stream.copy_d_to_h(&self.y_host, &self.y, bytes) catch
            return HeadError.Device;
        self.stream.synchronize() catch return HeadError.Device;
        toF32(out, self.y_host.slice()[0..@intCast(bytes)]);
        assert(out.len == weight.rows);
    }

    /// The head over `ids`: gather each id's embedding row out of `table` and
    /// project it through `weight`, writing `[ids.len][weight.rows]` f32.
    pub fn runHead(
        self: *Head,
        table: []const u8,
        ids: []const u32,
        weight: Bf16Matrix,
        out: []f32,
    ) HeadError!HeadStats {
        assert(ids.len > 0);
        assert(weight.rows > 0);
        assert(out.len >= ids.len * weight.rows);

        var timer = std.time.Timer.start() catch return HeadError.Device;
        const rows: usize = @intCast(weight.rows);
        var gathered: u64 = 0;
        for (ids, 0..) |id, token| {
            const row = embeddingRow(table, id, weight.cols) orelse
                return HeadError.IdOutOfRange;
            gathered += row.len;
            try self.runRow(weight, row, out[token * rows ..][0..rows]);
        }
        const stats = HeadStats{
            .embed_bytes = gathered,
            .head_bytes = weight.data.bytes * ids.len,
            .head_row_bytes = weight.data.bytes / @max(weight.rows, 1),
            .elapsed_ns = timer.read(),
        };
        assert(stats.embed_bytes > 0);
        assert(stats.head_bytes > 0);
        return stats;
    }
};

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
pub fn embeddingRow(table: []const u8, id: u32, width: u32) ?[]const u8 {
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

/// The dense projections' bf16 product over `rows` activation rows: the
/// token-tiled kernel when the rows fill a tile, the row-batched one otherwise.
///
/// Both kernels write the same bytes (the tiling changes only when a token's
/// term is added inside its own ascending sum), so the choice is purely about
/// the weight fetch: `gemv_bf16_rows` streams the weight once per activation
/// row, and a 448-token chunk read 1,574.9 GB of dense weights for 3.515 GB of
/// distinct ones (stage 52). One row - a decode step - keeps the row-batched
/// kernel, where a tile would be all padding.
fn launchBf16Rows(
    kernels: *const gemv.Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    row_width: u32,
    n: u32,
    k: u32,
    rows: u32,
) !void {
    assert(rows > 0);
    assert(n > 0);
    assert(k > 0);

    if (rows >= gemv.tile_tokens) {
        try gemv.launchGemvBf16RowsTiled(
            kernels,
            stream,
            weight,
            x,
            null,
            y,
            null,
            row_width,
            n,
            k,
            rows,
        );
    } else {
        assert(rows < gemv.tile_tokens);
        // The full-width grid covers 32 rows a block: the GDN `in_proj_a` +
        // `in_proj_b` pair is one 96-row launch, i.e. three blocks on a 36-SM
        // card. The split grid carries eight rows a block (twelve), the same
        // arithmetic per row - a pure grid change (`gemv.zig`).
        if (n <= gemv.bf16_rows_split_max_rows) {
            try gemv.launchGemvBf16RowsSplit(
                kernels,
                stream,
                weight,
                x,
                null,
                y,
                null,
                row_width,
                n,
                k,
                rows,
            );
        } else {
            try gemv.launchGemvBf16Rows(
                kernels,
                stream,
                weight,
                x,
                null,
                y,
                null,
                row_width,
                n,
                k,
                rows,
            );
        }
    }
}

/// The BF16 view of a bound weight, or a refusal: the blocks whose tensors the
/// conversion's whitelist does not name (`hyperMixLoaded`'s four, the indexer's
/// projection) read BF16 words, so a converted slot is a whitelist/walk
/// disagreement rather than a differently-typed pointer.
fn bf16MatrixOf(weight: Weight) !Bf16Matrix {
    return switch (weight) {
        .bf16 => |matrix| matrix,
        .fp8, .q8, .hc8 => error.WeightConverted,
    };
}

/// The hyper-connection mix view of a bound weight: BF16 words as the checkpoint
/// stores them, or the `hc8` codes and fp16 scales the load converted them into
/// (`weights/hyper_hc8.zig`, `INFERNO_HYPER_HC8`). The dense conversions (E4M3,
/// Q8_0) name no hyper tensor, so a slot holding one is a whitelist/walk
/// disagreement and is refused rather than read as codes.
fn hcMixOf(weight: Weight) !HcMix {
    return switch (weight) {
        .bf16 => |matrix| .{ .bf16 = matrix },
        .hc8 => |matrix| .{ .hc8 = matrix },
        .fp8, .q8 => error.WeightConverted,
    };
}

/// `first` and `second` as **one** BF16 matrix when the load left their slots
/// adjacent, else null.
///
/// The Gated DeltaNet gates `in_proj_a` and `in_proj_b` are the same shape,
/// `[heads, hidden]` BF16, and `weights/shard.zig`'s `walkAttention` emits one
/// after the other into the fixed region with nothing between them, so `second`'s
/// slot starts where `first`'s ends (`alignment_bytes` 16, and each matrix
/// 245,760 B). One 96-row launch is three blocks of 32 rows a token pass where
/// two 48-row launches are four, so the pair costs a quarter fewer blocks and one
/// launch instead of two - `gemv_bf16_rows_tiled` is 288 launches at 192 us for
/// 2.0 GFLOP a layer-slice (`.agents/tasks/compute-gap.md` §3).
///
/// The adjacency is **checked**, not assumed: a load layout that stops placing
/// the two next to each other answers null, and the caller runs the two launches
/// it shipped. The rows of the result are `first`'s then `second`'s.
fn combineBf16Rows(first: Weight, second: Weight) ?Weight {
    const left = switch (first) {
        .bf16 => |matrix| matrix,
        .fp8, .q8, .hc8 => return null,
    };
    const right = switch (second) {
        .bf16 => |matrix| matrix,
        .fp8, .q8, .hc8 => return null,
    };
    if (left.cols != right.cols) return null;
    if (right.data.pointer != left.data.pointer + left.data.bytes) return null;
    return .{ .bf16 = .{
        .data = .{
            .pointer = left.data.pointer,
            .bytes = left.data.bytes + right.data.bytes,
        },
        .rows = left.rows + right.rows,
        .cols = left.cols,
    } };
}

/// BF16 bytes to f32 values. Exact: BF16 is the high half of an f32, so this
/// widens and never rounds — the only rounding in the path is the kernel's own
/// BF16 output, which is what the checkpoint's dtype asks for.
pub fn toF32(out: []f32, bytes: []const u8) void {
    assert(out.len * bf16_bytes == bytes.len);
    assert(bytes.len % bf16_bytes == 0);

    for (out, 0..) |*value, index| {
        const at = index * bf16_bytes;
        const word = std.mem.readInt(u16, bytes[at..][0..2], .little);
        value.* = bf16ToF32(word);
    }
    assert(out.len * bf16_bytes == bytes.len);
}

/// One BF16 bit pattern as f32.
pub fn bf16ToF32(word: u16) f32 {
    assert(@sizeOf(u16) == 2);
    assert(@sizeOf(u32) == 4);

    const bits: u32 = @as(u32, word) << 16;
    const value: f32 = @bitCast(bits);
    assert(@sizeOf(f32) == 4);
    return value;
}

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
    const row = embeddingRow(table[0..], 1, 4) orelse return error.NoRow;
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

// The hazard this test exists for is not arithmetic: it is a pinned staging
// window reused by the next iteration of an upload loop while the copy engine
// is still reading it, which lands a mixture of two adjacent windows and does so
// differently on every run.
//
// **What it cost on the real checkpoint.** The embedding upload is
// `tokens x 2,560 x 2 B`: 41.9 MiB at an 8,192-token chunk (one bulk copy) and
// 80 MiB at the shipped 16,384-token chunk, which is over the 62.5 MiB bulk
// window and therefore takes the staging loop. Two forwards of the same 16,384
// ids differed in **247,194 of 248,320** logits values, and the residual already
// differed by 7,437,272 of 167,772,160 values at the embedding stage, before any
// layer ran. `copy_h_to_d` is `cuMemcpyHtoDAsync`, so the host's next `memcpy`
// into that window raced the DMA that had not read it yet.
//
// **Why the sizes are derived and why a slow copy is queued first.** Only a
// request larger than `max(staging, bulk_staging)` reaches the loop at all, so a
// fixed size would take the single-copy path on one config and prove nothing.
// And the race is a race: with nothing ahead of it the copy engine can finish
// reading a window before the host rewrites it, so the test would pass on a
// broken tree. A 16 MiB copy is queued on the same stream first, which makes the
// hazard deterministic - the window is certainly rewritten before the queued
// transfer reaches it - instead of a timing accident.
test "an upload that reuses the staging window waits for the copy that reads it" {
    const allocator = std.testing.allocator;
    var model: Model = undefined;
    try model.init(allocator);
    defer model.deinit();

    const staging = model.state.staging.bytes();
    assert(staging > 0);
    const window = @max(staging, model.state.bulk_staging.bytes());
    const bytes_len: usize = @intCast(window + 3 * staging);
    // The loop is the branch under test: a request this wide cannot be one copy.
    assert(bytes_len > model.state.bulk_staging.bytes());
    assert(bytes_len > model.state.staging.bytes());

    // A copy long enough (several milliseconds) that the window is rewritten
    // long before the queue reaches the upload under test.
    const slow_bytes: u64 = 16 << 20;
    const slow_host = try cuda_context.PinnedHostBuffer.allocate(slow_bytes);
    defer slow_host.free();
    const slow_device = try cuda_context.DeviceBuffer.allocate(slow_bytes);
    defer slow_device.free();
    @memset(slow_host.slice(), 0);

    // Fills `out` with a pattern that cannot agree with itself one window early
    // or late: the period is 251 x 4,096 bytes, which divides neither the 1 MiB
    // staging window nor any multiple of it, so a window that lands shifted is a
    // mismatch rather than the same bytes twice.
    const fill = struct {
        fn run(out: []u8) void {
            for (out, 0..) |*byte, index| {
                byte.* = @truncate(index / 4096 *% 7 +% index % 251);
            }
        }
    }.run;

    const host = try allocator.alloc(u8, bytes_len);
    defer allocator.free(host);
    fill(host);
    const back = try allocator.alloc(u8, bytes_len);
    defer allocator.free(back);
    const raw = try cuda_context.DeviceBuffer.allocate(bytes_len);
    defer raw.free();

    try model.ple.stream.copy_h_to_d(&slow_device, &slow_host, slow_bytes);
    try model.state.uploadRawAt(&raw, host, .other);
    try model.state.downloadRaw(&raw, back);
    try std.testing.expectEqualSlices(u8, host, back);

    // The ordering itself, not only its symptom: every copy that read the window
    // was waited for before the window was rewritten.
    const copies = model.state.copy_sites[@intFromEnum(state_module.CopySite.other)].copies;
    try std.testing.expect(copies >= 2);
    try std.testing.expectEqual(copies, model.state.host_copy_barriers);

    // `uploadF32` had the same shape and the same missing wait.
    const values_len: usize = @intCast(window / 4 + 3 * staging / 4);
    const values = try allocator.alloc(f32, values_len);
    defer allocator.free(values);
    for (values, 0..) |*value, index| {
        value.* = @as(f32, @floatFromInt(index % 251)) * 0.25 - 3.0;
    }
    const widened = try cuda_context.DeviceBuffer.allocate(values_len * 4);
    defer widened.free();
    const widened_back = try allocator.alloc(f32, values_len);
    defer allocator.free(widened_back);
    try model.ple.stream.copy_h_to_d(&slow_device, &slow_host, slow_bytes);
    try model.state.uploadF32(&widened, values);
    try model.state.downloadF32(&widened, widened_back);
    try std.testing.expectEqualSlices(f32, values, widened_back);
}

/// The device bytes of one expert the tier has placed: `gate_up` then `down`,
/// in the layout the loading path already uses, so a shard is a byte range and
/// not a re-interpretation.
pub const ExpertSlice = struct {
    gate_up: load.Matrix,
    down: load.Matrix,
};

/// The tensor-parallel slices and peer hooks of a graph split across ranks.
///
/// A `null` cluster on `Model` is the single-device graph I-013 gates, and every
/// branch that reads this field is skipped. A non-null cluster means this rank
/// owns an output-row slice of the projections that are tensor parallel, a
/// range of the experts and a vocabulary slice, and it must exchange them with
/// its peers through `model/multi.zig`.
///
/// **Why column parallel and gathered, not row parallel and reduced: it is a
/// bandwidth decision.** At the measured 7.2 GB/s PCIe (M-001, cold tier) one
/// gathered boundary costs 3/4 of an activation per rank - 3,840 B for a
/// 2,560-wide bf16 stream - against 7,680 B for a ring all-reduce of the same
/// boundary. Over 48 layers that is ~32 us/token gathered against ~51-102
/// us/token reduced for the same activations. The price is redundant compute:
/// the shared expert's down projection would be row parallel and is instead
/// run whole on every rank - 3 extra copies, ~53 ms per 48-layer 16K chunk at
/// tensor-core rates (indicative; two lanes hold the GPUs) against ~629 ms of
/// PCIe saved per chunk. At the measured FFMA shared-expert rate the
/// redundancy would cost ~1.3 s per chunk and flip the decision, which is why
/// moving that block off FFMA is a registered lever (plan.md 7c, L6). I-030
/// registers the reduction kernel and the all-reduce path this tree lacks.
///
/// A property worth recording for a bisect, but not the reason: every slice is
/// a complete dot product over the full contraction, so a gathered slice equals
/// the same rows of the single-device product. That is a consequence of the
/// split, not its justification.
pub const Cluster = struct {
    /// The rank's hook state, opaque to the graph.
    user: *anyopaque,
    /// This rank's first output row and row count of the GDN `out_proj`.
    dense_first: u32,
    dense_rows: u32,
    /// This rank's first intermediate column and column count of the shared
    /// expert's gate and up projections.
    shared_first: u32,
    shared_rows: u32,
    /// One weight shard per layer, `[2 * shared_rows, hidden]`: this rank's
    /// gate rows followed by this rank's up rows, in the gate-up layout
    /// `moe_silu_mul` reads.
    shared_gate_up: []const load.Matrix,
    /// This rank's first logit row and row count of `lm_head`.
    head_first: u32,
    head_rows: u32,
    /// The half-open expert range this rank owns.
    expert_first: u32,
    expert_count: u32,
    /// Scratch the graph writes and the hooks gather out of.
    dense_slice: cuda_context.DeviceBuffer,
    shared_gate_up_slice: cuda_context.DeviceBuffer,
    shared_act_slice: cuda_context.DeviceBuffer,
    head_slice: cuda_context.DeviceBuffer,
    /// Complete `target`'s column bands from the peers, then return with the
    /// copy done. Called with this rank's compute stream current.
    ///
    /// Two deployments satisfy this one contract differently, and the
    /// difference is where this rank's own band comes from: the loaded path
    /// writes it straight into `target` at `out.first_row` and its hook copies
    /// only the peers' bands, while the fixture path leaves its product in
    /// `dense_slice` and its hook places all four. A caller that has not put
    /// its own band in `target` must therefore use a hook that places it.
    gather_dense: *const fn (
        user: *anyopaque,
        target: *const cuda_context.DeviceBuffer,
        tokens: u32,
        columns: u32,
    ) anyerror!void,
    gather_shared: *const fn (
        user: *anyopaque,
        target: *const cuda_context.DeviceBuffer,
        tokens: u32,
        columns: u32,
    ) anyerror!void,
    gather_head: *const fn (
        user: *anyopaque,
        target: *const cuda_context.DeviceBuffer,
        tokens: u32,
        columns: u32,
    ) anyerror!void,
    /// Fetches the experts `selected` names that this rank owns into their
    /// device slots. Called before the layer's expert products run.
    prepare_experts: *const fn (
        user: *anyopaque,
        layer: u32,
        selected: []const u32,
    ) anyerror!void,
    /// The weights of an expert this rank owns, from the tier's device slot.
    expert_weights: *const fn (
        user: *anyopaque,
        layer: u32,
        expert: u32,
    ) anyerror!ExpertSlice,
    /// Copies every rank's expert range of `moe_expert_out` into `target`.
    gather_experts: *const fn (
        user: *anyopaque,
        target: *const cuda_context.DeviceBuffer,
        tokens: u32,
        hidden: u32,
    ) anyerror!void,

    /// Whether `expert` belongs to this rank's shard.
    pub fn ownsExpert(self: *const Cluster, expert: u32) bool {
        assert(expert < std.math.maxInt(u32));
        assert(self.expert_count > 0);

        return expert >= self.expert_first and
            expert < self.expert_first + self.expert_count;
    }
};

/// One rank's residual stream as the layer split's handoff sees it: the buffer
/// the previous stage's last layer wrote and the context it lives in, so a peer
/// can read it over P2P.
pub const StageLeg = struct {
    context: *const cuda_context.Context,
    /// `state.hyper_ring` of the model that owns this leg: one residual buffer per
    /// ring slot, `residuals[k]` carrying the slices whose index is `k % depth`.
    residuals: [placement.hop_depth_max]cuda_context.DeviceBuffer,

    /// Slot `index`'s residual, checked to be a bound buffer.
    pub fn residual(self: StageLeg, index: u32) cuda_context.DeviceBuffer {
        assert(index < placement.hop_depth_max);

        const buffer = self.residuals[@intCast(index)];
        assert(buffer.pointer != 0);
        assert(buffer.bytes > 0);
        return buffer;
    }
};

/// The vocabulary band one stage's head holds, as the layer split's head phase
/// reads it.
///
/// **Why the head is banded.** `lm_head` is the read after the last layer, so
/// under a layer split it is the one tensor decode pays that is not a layer's:
/// 636.7 MB of E4M3 rows for one token, 1.37 ms at 465 GB/s (98 % of the read
/// ceiling) with the table whole on one rank. A quarter of the rows on each of
/// the four ranks is 159 MB each and 0.34 ms, and the exchange is the tail's
/// 2,560-value activation to the other three (5 KB) and four `(value, index)`
/// pairs back — `forwardHeadBandSplit`.
///
/// The band's **arithmetic is the whole-head path's**: `forwardHeadBand` reads
/// the same BF16 activations through the same kernel over the same rows, and
/// the band's argmax is `ew_argmax`'s order over that band, so the four pairs
/// are four subset maxima under one strict total order and their max is the
/// whole-row argmax.
pub const HeadBand = struct {
    /// This rank's first vocabulary row and its row count.
    first: u32,
    rows: u32,
    /// The loaded model's `gatherHead`: completes this rank's window rows from
    /// the peers' bands. A hook here rather than on `Cluster` because a layer
    /// split has no dense gather to wire and `exec.cluster` stays null.
    gather: *const fn (
        user: *anyopaque,
        target: *const cuda_context.DeviceBuffer,
        tokens: u32,
        columns: u32,
    ) anyerror!void,
    user: *anyopaque,
    /// Each rank's `stream_bf16`: the activations the band head reads. The tail
    /// stage writes them (its mixer's cast); the other three pull the window's
    /// rows over P2P into their own, so every band multiplies the same bytes.
    activations: [placement.rank_count]cuda_context.DeviceBuffer,
    /// The rendezvous the head phase's exchanges meet at. A `Barrier` and not a
    /// `Gate`: the head is one exchange per forward that every stage takes part
    /// in, so all four ranks are at it together.
    barrier: *collective.Barrier,
};

/// One band's argmax, as the head phase publishes it on the host: the value and
/// the **global** vocabulary index the band's winner stands at.
pub const HeadBandPair = struct {
    value: f32,
    index: u32,
};

/// Whether `candidate` outranks `best`: the larger value wins and an exact tie
/// goes to the lower index.
///
/// The strict order `kernels/elementwise.cu`'s `ew_outranks` applies, spelled
/// once here for the band reduce. The four bands are a partition of the
/// vocabulary and each band's argmax is that band's maximum under this order,
/// so the reduce's winner is the whole-row argmax **only if the index compared
/// is the global one** — a tie across a band boundary must go to the lower
/// vocabulary id and never to the lower local one.
fn bandPairOutranks(candidate: HeadBandPair, best: HeadBandPair) bool {
    assert(candidate.index < std.math.maxInt(u32));
    assert(best.index < std.math.maxInt(u32));

    if (candidate.value > best.value) {
        return true;
    } else if (candidate.value < best.value) {
        return false;
    } else {
        return candidate.index < best.index;
    }
}

/// The maximum of one vocabulary's bands under `bandPairOutranks`, i.e. the
/// whole-row argmax of the four bands' pairs.
///
/// `pairs` is indexed by band in ascending vocabulary order and every pair
/// carries its global index (`HeadBandPair.index`).
fn reduceHeadBandPairs(pairs: []const HeadBandPair) HeadBandPair {
    assert(pairs.len == placement.rank_count);

    var best = pairs[0];
    for (pairs[1..]) |candidate| {
        if (bandPairOutranks(candidate, best)) best = candidate;
    }
    assert(best.index < std.math.maxInt(u32));
    return best;
}

/// The bands' pairs, process-wide: the four rank threads live in one process,
/// so `Stage.head`'s rendezvous publishes them the way it does the cluster
/// itself. Indexed by rank and row, and written once per forward by that rank
/// alone: row 0 is the window's last row on a generation forward, and a
/// verify (`head_row_argmax`) writes every window row.
var head_band_row_pairs: [placement.rank_count][mtp_k_max + 1]HeadBandPair =
    [_][mtp_k_max + 1]HeadBandPair{[_]HeadBandPair{
        .{ .value = 0.0, .index = 0 },
    } ** (mtp_k_max + 1)} ** placement.rank_count;

/// The bands' exponential masses for the row whose probability was asked for
/// (`Model.head_mass_request`): each rank's `sum exp(x - max)` over its own
/// band about that band's own maximum, published before the same head barrier
/// `head_band_row_pairs` uses (the four rank threads live in one process), so
/// the reduce that already has the four band maxima can normalise the whole
/// row with no second sum of exponentials across ranks.
var head_band_row_mass: [placement.rank_count]f32 =
    [_]f32{0.0} ** placement.rank_count;

/// The route-speculative step's per-rank miss flags, process-wide: each stage
/// writes its own before the head's first barrier and every stage reads all
/// four after it, so a miss on any stage reruns the token on all of them (the
/// residual chain makes a miss on stage r wrong from r onward, and the hop's
/// ring advances with the rerun as the next slice). Ordered by the same
/// `Barrier` that orders `head_band_row_pairs` - the four rank threads live in
/// one process.
var route_spec_rank_miss: [placement.rank_count]u8 =
    [_]u8{0} ** placement.rank_count;

/// The eager route misses observed while A2 is disarmed. Written beside the
/// speculative flags before the head barrier, so a layer split updates its
/// arming policy from the same four-rank answer on every rank.
var route_eager_rank_miss: [placement.rank_count]u8 =
    [_]u8{0} ** placement.rank_count;

/// The A2 no-sync device route switch (W13-A2, `INFERNO_ROUTE_SPECULATIVE`).
///
/// Shipped default **ON** since W19-A2WARM (warm-only, the operator's
/// decision): absent is ON, and `0`, `off` or `false` selects the A1/eager
/// per-layer status readback path — the convention `INFERNO_Q8_SCALES_F16`
/// uses. The switch is read in two places, `allocateHostScratch` below and
/// `loaded.openSequence`'s snapshot reservation, and both read it through this
/// function so the snapshot and the armed step cannot disagree.
pub const route_speculative_variable = "INFERNO_ROUTE_SPECULATIVE";

/// Long-context eager observation has streaks of at most four all-hit steps;
/// five therefore keeps A2 off while the working set keeps missing. A short
/// warm stream re-arms after five hits and keeps the no-sync gain.
pub const route_spec_eager_hits_max: u32 = 5;

pub fn routeSpeculativeEnabled() bool {
    assert(route_speculative_variable.len > 0);

    const value = std.posix.getenv(route_speculative_variable) orelse
        return true;
    return !(std.mem.eql(u8, value, "0") or
        std.mem.eql(u8, value, "off") or
        std.mem.eql(u8, value, "false"));
}

/// A layer split's stage boundary: the one place a rank talks to its
/// neighbours.
///
/// **What crosses is the residual and nothing else** (`DESIGN-layer-split.md`
/// §3.2): four hidden-wide f32 streams, `tokens * hyper_size * 4` bytes per
/// boundary, which is 160 MiB at a 4,096-token micro-batch and 640 MiB for a
/// whole 16,384-token chunk. Every other buffer a layer reads - its weights, KV,
/// indexer, GDN state, router and expert tier - belongs to the rank that owns
/// the layer, so there is no reduction and no combine here: a peer copy of the
/// producer's `hyper` into the consumer's is the whole exchange, and it is why
/// the layer split's crossed bytes are the same f32 values the single-device
/// walk would have had in that buffer.
///
/// **How deep it runs.** `depth` residual buffers per rank (`hyper_ring`), so the
/// producer may publish `depth` slices before it has to wait for the consumer —
/// a ring, not one buffer, because a slice's residual is what the next stage reads
/// while this one writes the next slice. At `depth = 1` the producer waits for its
/// own slice's copy before starting the next, which is why the first cut overlapped
/// 1.6 of four stages; `depth = 4` is a full four-stage pipeline over a four-slice
/// chunk. The buffers are the price (`placement.hopRingBytes`) and they are taken
/// from the state reservation, so the report prices the depth at load.
///
/// A `null` stage on `Model` is every deployment but a layer split: the walk runs
/// the whole scope, the embedding is gathered here, the mixer and the head run
/// here, and no branch below reaches a peer.
pub const Stage = struct {
    /// Indexed by rank; `legs[rank]` is this model's own.
    legs: [placement.rank_count]StageLeg,
    /// This rank's position: the boundary it consumes is `rank - 1`, the one it
    /// produces is `rank`.
    rank: u32,
    /// The three edges, indexed by boundary: `gates[b]` is the hop from rank `b`
    /// to rank `b+1`. **Per edge, not one cluster-wide barrier**, because the
    /// point of a pipeline is that the stages do not meet: rank 1 computes slice
    /// `k` while rank 0 computes slice `k+1`. `gates[rank]` is the edge this rank
    /// produces on, `gates[rank - 1]` the one it consumes.
    gates: *[placement.rank_count]collective.Gate,
    /// The stream the residual crosses on: this rank's compute stream, the one
    /// every layer writes `state.hyper` on.
    stream: *const cuda_context.Stream,
    /// Slots in the hop ring: how many slices this stage may have in flight, i.e.
    /// how far the producer may run ahead of the consumer. `1` is the
    /// single-buffer hop of the first cut; `N` is `N` residual buffers per rank
    /// (`state.hyper_ring`) and `gates[rank].depth == N`.
    depth: u32,
    /// Slices this stage has walked since it joined the pipeline. **Not** reset
    /// by `state.reset`: the gates' counters are monotone for the life of the
    /// process and the ring slot is this counter's remainder, so a counter that
    /// restarted would address slots its neighbours have not published.
    slice: u32 = 0,
    /// The overlapped hop's copy queue: a second stream of this rank's context
    /// the incoming peer copy is issued on, so the copy runs beside the compute
    /// stream instead of on it. Null at depth 1 and on rank 0, where the landed
    /// single-buffer hop keeps the copy on `stream` exactly as it was.
    copy_stream: ?*const cuda_context.Stream = null,
    /// One event per ring slot, recorded on `copy_stream` after that slot's
    /// copy is enqueued; the compute stream waits on it before the slice's
    /// first kernel reads the slot. Non-null exactly with `copy_stream`.
    copy_done: ?*const [placement.hop_depth_max]cuda_context.Event = null,
    /// One event per ring slot, recorded on the compute stream when a slice
    /// has enqueued its last kernel; a prefetch into that slot waits on it so
    /// the copy cannot overwrite a residual the device is still reading.
    slice_done: ?*const [placement.hop_depth_max]cuda_context.Event = null,
    /// Incoming slices whose copy has been enqueued, monotone like the gate's
    /// counters: `gates[rank - 1].copied <= issued <= published`. A slice's
    /// copy is issued during the previous slice (the prefetch) or at the top
    /// of its own slice; the event wait is what makes the kernel order exact.
    issued: u32 = 0,
    /// The width of the next slice in this forward, or 0 on the last slice:
    /// the prefetch pump's bound, set per slice by `forwardSlice`.
    next_tokens: u32 = 0,
    /// **This stage's vocabulary band of the head.** Non-null only under a
    /// layer split: every stage holds a quarter of `lm_head`'s rows and the
    /// four bands' argmax pairs are reduced on the tail (`HeadBand`). Null on
    /// every other deployment, where one rank holds the whole table and the
    /// argmax needs no exchange.
    head: ?HeadBand = null,

    /// The ring slot slice `index` of this stage occupies.
    pub fn slotOf(self: *const Stage, index: u32) u32 {
        assert(self.depth >= 1);
        assert(self.depth <= placement.hop_depth_max);
        assert(index < std.math.maxInt(u32));

        return index % self.depth;
    }

    /// Bytes one boundary carries for a walk of `tokens` rows.
    pub fn bytes(self: *const Stage, tokens: u32, hyper: u32) u64 {
        assert(tokens > 0);
        assert(hyper > 0);
        assert(self.rank < placement.rank_count);

        return @as(u64, tokens) * hyper * @sizeOf(f32);
    }
};

/// Whether a walk is the deployment's **first** stage, which is the one that
/// gathers the embedding and has nothing to receive.
///
/// Derived from the state's scope rather than stored, through the placement's
/// own spelling (`placement.rangeIsFirstStage`): a whole-model scope is both the
/// first and the last stage, which is what makes the single-rank path the same
/// code as the default one.
pub fn stageIsFirst(scope: state_module.Scope) bool {
    assert(scope.count() > 0);

    return placement.rangeIsFirstStage(scope.set.runs[0]);
}

/// Whether a walk is the deployment's **last** stage, which is the one that runs
/// the final mixer and the head.
pub fn stageIsLast(scope: state_module.Scope, layers: u32) bool {
    assert(scope.count() > 0);
    assert(layers > 0);
    assert(scope.set.end() <= layers);

    // The highest layer the scope owns, which is the **last run's** end and not
    // run 0's: a stage that owns two runs hands the residual on from its last
    // one, and `range.last()` would name the first run's end instead.
    return scope.set.end() == layers;
}

/// The device route path's per-layer status record: the end-of-step read is
/// one copy of the finiteness mask's page. The mask is the first 8 bytes; the
/// layer records start at `route_status_offset_bytes` and each holds
/// `1 + top_k` u32 words (`miss_flag`, then the resolved slot per router
/// slot). The stride is 20 words so any `route_resolve_max_topk` (16) record
/// fits and every record stays 16-byte aligned; 48 layers x 80 B + 64 B is
/// 3,904 B against the page's 4,096 B.
pub const route_status_offset_bytes: u64 = 64;
pub const route_status_stride_bytes: u64 = 80;
pub const route_status_stride_words: u32 = route_status_stride_bytes / 4;

/// The **rows** route form's per-layer status record: `miss_flag`, the distinct
/// expert count, then the resolved slot of each distinct expert ascending. A
/// verify's union is up to `dense_row_rows_max * top_k` = 90 experts (144 at
/// the kernel's top-k bound), which does not fit the 80-byte one-row record in
/// the finiteness mask's page, so the rows form gets its own region past that
/// page: one `route_rows_status_stride_bytes` record per layer, 48 layers =
/// 30,720 B. Both regions share the model's `finite_mask` page, so a
/// speculative step reads the mask and each form's records in one copy.
pub const route_rows_status_stride_bytes: u64 = 640;
pub const route_rows_status_stride_words: u32 =
    @intCast(route_rows_status_stride_bytes / @sizeOf(u32));

/// Where the rows status records start inside the model's `finite_mask` page:
/// past the one-row region's first 4 KiB.
pub const route_rows_status_offset_bytes: u64 = 4096;

/// Bytes of the model's guard/status page: the 8-byte finiteness mask, the
/// one-row status records in the first 4 KiB, and the rows status records
/// from `route_rows_status_offset_bytes` on, rounded to whole device pages.
pub const finite_mask_page_bytes: u64 = std.mem.alignForward(
    u64,
    route_rows_status_offset_bytes +
        @as(u64, placement.layer_count) * route_rows_status_stride_bytes,
    placement.page_bytes,
);

/// The most distinct experts one rows route can resolve: the kernel's own
/// thread bound (`route_rows_threads` 160 is at least this many).
pub const route_rows_slots_max: usize =
    @intCast(moe.dense_row_rows_max * moe.route_resolve_max_topk);

comptime {
    assert(route_status_offset_bytes +
        @as(u64, placement.layer_count) * route_status_stride_bytes <=
        route_rows_status_offset_bytes);
    assert((2 + route_rows_slots_max) * @sizeOf(u32) <=
        route_rows_status_stride_bytes);
    assert(moe.dense_row_rows_max * moe.route_resolve_max_topk <=
        moe.route_rows_threads);
    assert(finite_mask_page_bytes >= placement.page_bytes);
    assert(finite_mask_page_bytes % placement.page_bytes == 0);
}

/// The contiguous expert range one rank owns, as the routed pair plan needs it.
///
/// A plan built with one of these leaves every peer's pair out: the expert is
/// not in this rank's tier, so neither a fetch nor a product can name it. The
/// owner computes it and `Cluster.gather_experts` carries the product over by
/// expert id. `null` is the single-rank deployment, where every expert is here.
const ClusterShard = struct {
    first: u32,
    count: u32,
};

/// The whole text model on one device.
/// The prefill block forms the hyper-connection launch can choose between.
const HyperForm = enum { tiled, gemm, mma };

pub const Model = struct {
    allocator: std.mem.Allocator,
    config: fixtures.RefConfig,
    plan: plan_module.Plan,
    context: cuda_context.Context,
    /// Whether `release` may drop the context. The tiny path retains its own;
    /// the loaded path borrows the load session's, which outlives the model.
    owns_context: bool,
    weights: Weights,
    state: state_module.State,
    /// Tokens one `forward` call accepts: the **chunk**.
    ///
    /// The state's forward buffers are the **walk** (`state.tokens_max`), so a
    /// chunk wider than the walk is sliced by `forward` and every slice runs the
    /// whole graph from embed to the layer walk. The chunk is still what the KV
    /// append, the mRoPE row and the GDN recurrence are indexed by, because
    /// `State.length` carries the absolute position across the slices. Equal to
    /// `state.tokens_max` when no micro-batch is pinned (every plan before the
    /// micro-batched arena).
    chunk_tokens: u32,
    /// The BF16 GEMV module: the real checkpoint's projections. The tiny path's
    /// projections go through `ple.project`'s f32 matmul instead.
    gemv_kernels: gemv.Kernels,
    glue_kernels: glue.Kernels,
    elementwise_kernels: elementwise.Kernels,
    gdn_kernels: gdn.Kernels,
    moe_kernels: moe.Kernels,
    /// The int8 prefill expert GEMM: the routed family's arithmetic on a
    /// chunk, `kernels/expert_int8_mma.cu`.
    int8_kernels: int8_mma.Kernels,
    attention: attention.Attention,
    /// The two cross-stream hand-off events of the indexed-attention block:
    /// `attention_feed` is recorded on the executor's queue and awaited by the
    /// attention module's own stream, `attention_return` the other way round.
    ///
    /// The attention module owns a second CUDA stream, so every hand-over
    /// between the layer's projections (executor stream) and its rope / indexer
    /// / attention kernels (attention stream) is a cross-stream dependency.
    /// It used to be a `cuStreamSynchronize`, which blocked the host **six
    /// times per indexed layer** and paid each hand-over's device latency in
    /// host wall rather than overlapping it. Two events express the same edges
    /// with no host round trip; both are null on the fixture path, where the
    /// helpers fall back to the synchronise this replaced.
    attention_feed: ?cuda_context.Event = null,
    attention_return: ?cuda_context.Event = null,
    ple: ple.Ple,
    table: ple.Table,
    pool: *ple.GatherPool,
    ple_block: ple.Block,
    /// Whether a PLE block is open. Both weight sources open one through
    /// `openPle`/`openPleLoaded`; the fixture uploads f32 weights, the real
    /// checkpoint binds bf16 views into the load arena and reads a mapped
    /// e4m3 table. One flag, because "is there a block to run" is one
    /// question and `ple_block` is undefined until one is opened.
    ple_open: bool,
    head_table: ple.HeadTable,
    id_stream: ple.IdStream,
    spec: ple.HashSpec,
    /// i32 `[3]`: the mRoPE section, as the table builder reads it.
    rope_section: cuda_context.DeviceBuffer,
    /// int32 `[arena]`: the text-only position grid, shared by all three axes.
    rope_grid: cuda_context.DeviceBuffer,
    /// Host scratch: the embedding gather and the multi-stream residual.
    embed_host: []f32,
    /// Host scratch: the real path's gathered BF16 embedding rows, uploaded as
    /// one block.
    embed_bf16: []u8,
    hyper_host: []f32,
    /// Host scratch: the n-gram ids of one forward.
    ngram_ids: []i64,
    /// Host scratch: the absolute positions of one forward.
    positions_host: []i32,
    /// Host scratch: the selection lists the union gather reads, downloaded
    /// from `state.index_selected` so the union can be built past 2,051 visible
    /// tokens (I-083). `tokens_max * slots` i32 words: **one row of lists per
    /// row of the chunk**, because the download is one copy per layer rather
    /// than one per m-tile (I-129).
    union_selected: []i32,
    /// The first row `union_selected` holds a list for: the row its first
    /// batch starts at. `attendUnion` indexes the host array from here.
    union_lists_first: u32 = 0,
    /// Host scratch: the union those lists produce - `slots + (rows - 1) * ratio`
    /// ascending token positions, then the `rows` bitmaps over them.
    union_index: []i32,
    union_mask: []u32,
    /// Host scratch: the union's `seen` bitmap and its position-to-slot map,
    /// both one entry per token of the arena.
    union_seen: []u32,
    union_slot_of: []i32,
    /// Union-width probe: how wide the union gather makes a batch, which is the
    /// quantity `qsa_attn`'s cost is linear in. `INFERNO_UNION_PROBE=1` prints
    /// mean, p50, p90 and the headroom against `rows * slots` (the width a
    /// batch of fully disjoint selections would produce) once per indexed
    /// layer. Diagnostic only: no branch on it changes a launch.
    union_probe: UnionProbe = .{},
    /// Host scratch: the sequence a recompute-form step forwards.
    sequence: []i64,
    /// Host scratch: one forward's ids as the loaded gather takes them.
    embed_ids: []u32,
    /// Host scratch: the router's selected expert ids of one forward, read
    /// back so the expert tier can prefetch them.
    moe_selected: []u32,
    /// Host scratch: one layer's routed pairs in expert-major order, as the
    /// slab form batches them. `route_pairs` is two halves - the activation row
    /// (the token) and the `moe_expert_out` row - and the other three are the
    /// counting sort's buckets; see `planRoutedPairs`.
    route_pairs: []u32,
    route_counts: []u32,
    route_cursor: []u32,
    route_experts: []u32,
    /// Host scratch: one layer's grouped-MMA schedule, laid out exactly as
    /// `moe_grouped_schedule` holds it - every batch's gather, its combine
    /// destinations and its three tile arrays - so the layer costs one upload.
    grouped_schedule_host: []u32,
    /// Host scratch: the batches the plan cuts the layer's route into.
    grouped_batches: []GroupedBatch,
    /// Pinned host scratch: one layer's per-batch weight and scale tables, one
    /// batch's slice at a time, copied without a stream wait. See
    /// `groupedBatchProducts`.
    grouped_tables_pinned: cuda_context.PinnedHostBuffer = undefined,
    grouped_tables_open: bool = false,
    /// Pinned host scratch: `gemv_group_ring` slots of the grouped decode
    /// GEMV's three group tables, one slot per layer as the host walks them.
    /// A slot may only be rewritten once the copy that read it has completed,
    /// which `gemv_group_events` answers instead of assuming; see
    /// `routedExpertSlabGrouped`.
    gemv_groups_pinned: cuda_context.PinnedHostBuffer = undefined,
    gemv_groups_open: bool = false,
    gemv_group_events: [gemv_group_ring]?cuda_context.Event =
        .{null} ** gemv_group_ring,
    gemv_group_slot: usize = 0,
    /// Non-null when the graph runs split across ranks; see `Cluster`.
    cluster: ?Cluster = null,
    /// Non-null when this rank is one stage of a layer split; see `Stage`. A
    /// null stage is every other deployment, and then the walk's own scope
    /// decides what runs: the whole scope is both the first and the last stage,
    /// so the embedding, the mixer and the head run here exactly as they always
    /// did.
    stage: ?Stage = null,
    /// The banded head's winner for the last forward, on the host: the four
    /// bands' pairs are reduced there (`reduceHeadBandPairs`), so the module's
    /// next token is this pair rather than a readback of the whole-row argmax's
    /// cell. Null on every deployment whose head is whole on one rank, and
    /// cleared at the top of every loaded forward so a stale pair cannot be read
    /// as this forward's.
    head_pair: ?HeadBandPair = null,
    /// The window of `stream_bf16` rows the last forward published to every
    /// stage's band head: `head_window_first` is its first row and
    /// `head_window_rows` its count (zero before the first forward). A
    /// `rerunHeadBand` outside it would read rows the peers never received, so it
    /// is refused rather than answered from stale bytes.
    head_window_first: u32 = 0,
    head_window_rows: u32 = 0,
    /// Whether this forward was asked to leave the **whole** logits row in
    /// `state.logits`, which a banded head can only do by gathering the peers'
    /// bands (`forwardHeadBandSplit`). Set per forward by `loaded.zig`'s
    /// `runForwardIds` from its caller, the way `check_layers` is - a layer
    /// split's stages are called symmetrically, so every rank sets it to the
    /// same value and the gather's rendezvous is met by all four.
    head_gather_request: bool = false,
    /// Whether this forward asks for the banded head's argmax of **every** row
    /// of the window (`head_rows`), not only the last: a speculative verify's
    /// `k + 1` rows each have an id the accept rule needs. Set per forward by
    /// `loaded.zig`'s verify, the way `head_gather_request` is, and every stage
    /// sets it to the same value because the stages are called symmetrically.
    head_row_argmax: bool = false,
    /// Whether this forward asks for the **probability of the argmax token**:
    /// one `ew_band_mass` per band, the band masses combined across the four
    /// bands into `head_mass`. Set per draft step by `loaded.draftStep` (the
    /// drafter's per-position chance) and cleared after it; every other forward
    /// leaves it false and pays nothing.
    head_mass_request: bool = false,
    /// The argmax token's probability under the head's own distribution, from
    /// the last forward that asked for it (`head_mass_request`):
    /// `1 / sum_b mass_b * exp(max_b - max)` over the bands. Zero when the
    /// last forward did not ask.
    head_mass: f32 = 0.0,
    /// The banded head's `head_row_count` reduced argmax pairs of the last
    /// forward, row 0 the window's first: a verify reads all of them, a
    /// generation forward reads the last through `head_pair`.
    head_rows: [mtp_k_max + 1]HeadBandPair =
        [_]HeadBandPair{.{ .value = 0.0, .index = 0 }} ** (mtp_k_max + 1),
    /// How many entries of `head_rows` this forward wrote; zero before the
    /// first banded forward.
    head_row_count: u32 = 0,
    /// The most rows one forward runs in the **decode form** (`INFERNO_MTP_K`
    /// read once at open, through `mtpRowsMax`): `k + 1`, or 1 when
    /// speculation is off. `decodeForm` is the only reader, so the default 1
    /// is the gate that shipped.
    mtp_rows_max: u32 = 1,
    /// The verify's per-row restore points, when a `k + 1`-row forward is
    /// capturing them (`loaded.verifySequence` sets it for one forward and
    /// clears it after). Null on every other forward: a decode step, a prefill
    /// and the fixture path write no row points.
    row_capture: ?*snapshot_module.RowPoints = null,
    /// **The route-speculative step's pre-token state capture** (W13-DS A2).
    /// `loaded.openSequence` reserves one row of `snapshot.RowPoints` before
    /// the prompt opens the expert tier and points this at it for the
    /// sequence's life; null with the switch off and on every non-loaded path.
    /// The copy covers exactly the state a token mutates and position cannot
    /// rebuild: every owned GDN layer's conv ring and recurrent state, the PLE
    /// conv ring and the host n-gram stream (`route_saved_id_stream`). The KV
    /// and indexer rows are position-addressed and `state.length` is rolled
    /// back, so the retry overwrites them.
    route_points: ?*snapshot_module.RowPoints = null,
    /// `INFERNO_ROUTE_SPECULATIVE`, read once at scratch allocation like the
    /// route instruments. Default ON since W19-A2WARM (warm-only): the A2
    /// no-sync step is the shipped path and A1 (one sync per layer) is behind
    /// `INFERNO_ROUTE_SPECULATIVE=0`.
    route_speculative_enabled: bool = false,
    /// Whether the snapshot capture's device span is timed and printed
    /// (`INFERNO_ROUTE_SNAPSHOT_AUDIT=1`, W19-A2WARM): two event marks around
    /// `captureRouteState`'s copies, read after the step's walk drain.
    route_snapshot_audit: bool = false,
    /// The audit's two event marks on the compute stream; created with the
    /// host scratch only when the audit is asked for.
    route_snapshot_marks: [2]?cuda_context.Event = .{ null, null },
    /// True while the marks hold a capture this forward has not reported yet.
    route_snapshot_pending: bool = false,
    /// This walk runs the no-sync device route path: set at the top of
    /// `forward` when the step is armed, read by `moeRoutedDevice`, and false
    /// for the retry so it runs the eager path.
    route_spec_active: bool = false,
    /// This forward ran a speculative attempt whose end-of-step status the
    /// head phase must reconcile across ranks (layer split) or retry locally
    /// (single rank).
    route_spec_attempted: bool = false,
    /// The last spec attempt selected an expert the tier does not hold; the
    /// token is void and `retryRouteSpec` runs it again eagerly.
    route_spec_miss: bool = false,
    /// Whether this forward took the speculative retry. The miss flag is
    /// cleared by the retry, so the outcome audit needs its own record.
    route_spec_retried: bool = false,
    /// Whether the eager device-route status read this forward saw a miss.
    /// This is the observation input for the adaptive arming policy.
    route_eager_miss: bool = false,
    /// Print the per-forward outcome under the existing kernel audit switch.
    route_outcome_audit: bool = false,
    /// Whether this decode or verify-row forward participates in the adaptive policy.
    route_policy_step: bool = false,
    /// A2 is optimistic initially. After a speculative miss it runs eager
    /// observation steps; five consecutive all-hit eager steps re-arm it.
    route_spec_armed: bool = true,
    route_eager_hits: u32 = 0,
    /// Bit per **local** layer that ran the no-sync device path this attempt,
    /// so the end-of-step booking calls `resolved` only for them.
    route_spec_mask: u64 = 0,
    /// The ids, row count and position a spec attempt ran with; the retry
    /// needs all of them (position goes back into `state.length`). One row for
    /// a decode step, 2..=`dense_row_rows_max` for a verify.
    route_spec_ids: [moe.dense_row_rows_max]i64 = undefined,
    route_spec_tokens: u32 = 0,
    route_spec_past: u32 = 0,
    /// The PLE n-gram stream as it stood when the attempt captured (host
    /// state, restored with the conv ring).
    route_saved_id_stream: ple.IdStream = undefined,
    /// Per local layer, the resolved slot numbers the end-of-step status parse
    /// read; `bookRouteSpec` uses them once the step is known to have no miss
    /// on any rank. A one-row step stores `top_k`; a rows step stores the
    /// `distinct` union slots (up to `route_rows_slots_max`). Host scratch,
    /// sized for the widest route.
    route_spec_slots: [placement.layer_count * route_rows_slots_max]u32 =
        undefined,
    /// Per local layer, how many entries of that layer's `route_spec_slots`
    /// slice `route.resolved` books (`top_k` one-row, `distinct` rows form).
    route_spec_slot_counts: [placement.layer_count]u32 = undefined,
    /// The provider face the attempt resolved against, for the end-of-step
    /// status parse and booking.
    route_spec_route: ?RouteProvider = null,
    route_spec_user: ?*anyopaque = null,
    /// The draft module's own scratch, on the rank that holds the module
    /// (`loaded.draft != null`); null everywhere else and with the switch off.
    draft_scratch: ?DraftScratch = null,
    /// The draft KV cache's next row: `state.draft`'s position cursor, set from
    /// the sequence's position by `seedDraft` and advanced by `draftStep`.
    draft_cursor: u32 = 0,
    /// Rows the **last** forward walk wrote into `state.hyper`: the last
    /// slice's token count, which is what `seedDraft` bounds a hidden row by.
    last_rows: u32 = 0,
    /// Non-null when the loaded forward has a tier to read the routed experts
    /// through; `forwardLayers` refuses a loaded layer without one rather than
    /// computing a MoE block whose routed half is silently absent.
    expert_provider: ?ExpertProvider = null,
    /// Non-null only for a measurement run: the forward copies the two
    /// intermediates a layer overwrites to the caller's host slices, so the
    /// phases of the *same* run can each be compared against their oracle.
    probe: ?*LayerProbe = null,
    /// Whether the walk reads the residual back after every layer and records
    /// whether it stayed finite. Off by default (it is one launch per layer and
    /// one readback per forward); `runForwardLoaded` turns it on for the
    /// one-forward report, because "finite at every layer" is a claim about the
    /// walk, not about the final logits.
    check_layers: bool = false,
    /// Bit `i` set when layer `i`'s residual was entirely finite. Read only
    /// when `check_layers` is on.
    layer_finite: u64 = 0,
    /// u64 `[1]`: the device-resident mask `layer_finite` is read out of. Each
    /// layer's reduction clears its own bit here and nothing crosses PCIe
    /// until the walk ends — 48 device-to-host copies plus synchronises became
    /// one readback, and the host can run ahead of the layers again.
    finite_mask: cuda_context.DeviceBuffer,
    /// f32 scratch of the split decode hyper-connection launch: `[hyper]`
    /// normalised stream, `[lowrank]` mix vector, `[hyper]` sigmoid weights.
    /// Beside the arena like the finiteness mask, so a page-scale side buffer
    /// cannot move the prefill chunk the carve derives.
    hc_scratch: cuda_context.DeviceBuffer = .{ .pointer = 0, .bytes = 0 },
    /// BF16 mirror of one block's two hc8 hyper mix matrices: the prefill
    /// forms read bf16 weights where they lie, so `widenHyperMixHc8` widens a
    /// converted pair here once per launch. Two `hyper * lowrank` bf16 matrices
    /// = 13.1 MB at the production shape, allocated only when
    /// `INFERNO_HYPER_HC8` is on and beside the arena like `hc_scratch`.
    hc8_mirror: cuda_context.DeviceBuffer = .{ .pointer = 0, .bytes = 0 },
    /// u32 `[1]`: the decode router's fused-launch arrival counter
    /// (`moe_router_row_topk`). The grid's last block clears it before it
    /// returns, so a launch cannot see the one before it; it sits beside the
    /// arena for `hc_scratch`'s reason.
    router_arrived: cuda_context.DeviceBuffer = .{ .pointer = 0, .bytes = 0 },
    timings: Timings,
    /// This forward's cost per layer (`INFERNO_LAYER_COST`); see `LayerCost`.
    cost: LayerCost = .{},
    /// The host's post-readback work on a single-token step
    /// (`INFERNO_HOST_GAP`); see `HostGap`.
    host_gap: HostGap = .{},
    /// The same forward's device time split into the peer engine's families
    /// (`INFERNO_LAYER_COST`); see `kernel_family.Table`. One per model, because
    /// a layer split's four ranks are four models in one process, and the
    /// launches of each thread are bound to its own.
    cost_family: kernel_family.Table = .{},
    /// The MoE block's boundary-only device span (`INFERNO_MOE_SPAN`); see
    /// `MoeSpan`. Off by default: no event is created or recorded.
    moe_span: MoeSpan = .{},
    /// The rank this model walks, for the tables that print it. A replica
    /// deployment is rank 0 and leaves it at its default; `loaded.Model` sets
    /// it to its own rank, and a layer split's four models then print four.
    rank: u32 = 0,
    /// Route-prediction history and counts; see `RouteStats`.
    route_stats: RouteStats = .{},
    /// Per-step route lines; see `RouteDump`. Off unless `INFERNO_ROUTE_DUMP`.
    route_dump: RouteDump = .{},
    /// What the per-layer route readback actually waits on
    /// (`INFERNO_ROUTE_AUDIT=1`); see `RouteAudit`.
    route_audit: RouteAudit = .{},
    /// The two event marks `RouteAudit` brackets the router with, created with
    /// the host scratch and null on the fixture path.
    route_marks: [2]?cuda_context.Event = .{ null, null },
    route_mark_slot: usize = 0,
    /// Whether the slot's event has been recorded in this walk. Both events
    /// exist from init, and `cuEventElapsedTime` on one that was never
    /// recorded is an invalid handle — so the first readback of a walk has no
    /// predecessor rather than a null one.
    route_mark_recorded: bool = false,
    /// The layer whose router the last recorded mark belongs to. The span
    /// between two marks is the work *after* that layer's router, so it is
    /// that layer's row of `RouteAudit.rows` it lands in. `layers_max` means
    /// "no predecessor yet".
    route_prev_layer: u32 = fixtures.layers_max,

    /// The tiny fixture's f32 weights. A loaded model has none: reaching f32
    /// weight code from it is a bug in the forward, and it says so instead of
    /// reading a tag that was never set.
    /// Whether a forward of `tokens` rows runs the **decode form**: the
    /// one-row kernels, the recurrent Gated DeltaNet rule and the per-row
    /// attention. Every decode-form gate in the forward is this one predicate,
    /// so `INFERNO_MTP_K=0` (`mtp_rows_max` 1) is exactly the gate that
    /// shipped, and a `k + 1`-row verify is the same arithmetic as the `k`
    /// single-token steps it stands in for (I-058 scope item 4).
    fn decodeForm(self: *const Model, tokens: u32) bool {
        assert(tokens > 0);
        assert(self.mtp_rows_max >= 1 and self.mtp_rows_max <= mtp_k_max + 1);
        return tokens <= self.mtp_rows_max;
    }

    fn fixture(self: *Model) *const load.Weights {
        assert(self.config.num_hidden_layers > 0);

        return switch (self.weights) {
            .fixture => |*weights| weights,
            .loaded => @panic("f32 fixture weights on a loaded model"),
        };
    }

    /// The loaded weight source, or null on the tiny fixture: the report path
    /// asks it whether this rank's head is the whole vocabulary.
    pub fn loadedSource(self: *const Model) ?Loaded {
        assert(self.config.num_hidden_layers > 0);

        return switch (self.weights) {
            .fixture => null,
            .loaded => |source| source,
        };
    }

    /// The live loaded source, writable: the loaded cluster narrows `head` to
    /// this rank's vocabulary band once the peers are connected, so the head
    /// computes one slice and the gather completes the row.
    pub fn loadedSourceMut(self: *Model) ?*Loaded {
        assert(self.config.num_hidden_layers > 0);

        return switch (self.weights) {
            .fixture => null,
            .loaded => |*source| source,
        };
    }

    /// The live weight source as the union the head reads: the fixture's f32
    /// `lm_head`, or this rank's slice in its own dtype. Null for a loaded head
    /// in E4M3: `Matrix` is the f32/BF16 spelling the fixture's path reads, and
    /// an E4M3 slice has no view in it — the head's own launches take the tag
    /// (`forwardHeadRow`, `forwardHeadBf16`), never this union.
    pub fn headMatrix(self: *const Model) ?Matrix {
        return switch (self.weights) {
            .fixture => |weights| .{ .f32 = weights.lm_head },
            .loaded => |loaded| switch (loaded.head) {
                .bf16 => |matrix| .{ .bf16 = matrix },
                .fp8 => null,
            },
        };
    }

    /// Opens a `Model` on the **real** checkpoint: the weights are views into
    /// the load session's arena, bound by `model/loaded.zig`, and the state is
    /// carved out of the same arena's reserved region rather than allocated.
    ///
    /// `state_region` is the placement's reservation
    /// (`weights/shard.zig`'s `state_offset .. arena_bytes`): KV plus recurrent
    /// state for `context_tokens`, sized by `mem/placement.zig`. There is no
    /// second sizing formula and no second allocator — if the buffers do not
    /// fit, `State.initScoped` refuses (`error.StateArenaFull`) and says by how
    /// much.
    ///
    /// `scope` is the layers whose caches this model holds. One rank holding
    /// every GDN layer's recurrent state is 113 MB, far past the reserve, so the
    /// loaded path names the layers it runs; `forwardLayer` outside the scope is
    /// a refusal, not a read of unallocated bytes.
    ///
    /// `token_bound` is how many tokens one forward may cover, and it is the
    /// caller's number because the reservation is: every forward buffer below is
    /// `token_bound` rows. `combine_layout` is which rows the routed MoE's
    /// combine buffer carries — see `mem/placement.zig`'s `CombineLayout`, which
    /// is also the plan term the reservation spends, so the bound, the layout
    /// and the bytes are one decision and not three.
    ///
    /// `reserve_bytes` is what the plan kept off this card for the driver and
    /// the CUDA runtime (`RankPlacement.reserve_bytes`, from
    /// `INFERNO_VRAM_RESERVE_MIB`). It is reported beside the carve, because a
    /// reservation spent to the last byte is correct and says nothing about
    /// whether the *card* is full — which is the condition that lost GPU1.
    pub fn initLoaded(
        self: *Model,
        allocator: std.mem.Allocator,
        config: fixtures.RefConfig,
        session: *const load_session.Session,
        loaded: Loaded,
        context_tokens: u32,
        token_bound: u32,
        chunk_tokens: u32,
        combine_layout: state_module.CombineLayout,
        state_region: cuda_context.DeviceBuffer,
        scope: state_module.Scope,
        hop_depth: u32,
        reserve_bytes: u64,
    ) !void {
        assert(config.num_hidden_layers > 0);
        assert(context_tokens > 0);
        assert(token_bound > 0);
        assert(chunk_tokens >= token_bound);
        assert(allocator.vtable != undefined);
        assert(combine_layout.rows(
            config.num_experts,
            config.num_experts_per_tok,
        ) > 0);
        loaded.check();

        const plan = try plan_module.Plan.init(config);
        scope.check(config.num_hidden_layers);
        try session.context.set_current();
        epochs.nameScope(session.device_index);

        self.* = Model{
            .allocator = allocator,
            .config = config,
            .plan = plan,
            // Borrowed: the session owns the context and outlives the model.
            .context = session.context,
            .owns_context = false,
            .weights = .{ .loaded = loaded },
            .state = undefined,
            .chunk_tokens = chunk_tokens,
            .gemv_kernels = undefined,
            .glue_kernels = undefined,
            .elementwise_kernels = undefined,
            .gdn_kernels = undefined,
            .moe_kernels = undefined,
            .int8_kernels = undefined,
            .attention = undefined,
            .ple = undefined,
            .table = undefined,
            .pool = undefined,
            .ple_block = undefined,
            .ple_open = false,
            .head_table = undefined,
            .id_stream = undefined,
            .spec = undefined,
            .rope_section = undefined,
            .rope_grid = undefined,
            .embed_host = &[_]f32{},
            .embed_bf16 = &[_]u8{},
            .hyper_host = &[_]f32{},
            .ngram_ids = &[_]i64{},
            .positions_host = &[_]i32{},
            .union_selected = &[_]i32{},
            .union_index = &[_]i32{},
            .union_mask = &[_]u32{},
            .union_seen = &[_]u32{},
            .union_slot_of = &[_]i32{},
            .sequence = &[_]i64{},
            .embed_ids = &[_]u32{},
            .moe_selected = &[_]u32{},
            .route_pairs = &[_]u32{},
            .route_counts = &[_]u32{},
            .route_cursor = &[_]u32{},
            .route_experts = &[_]u32{},
            .grouped_schedule_host = &[_]u32{},
            .grouped_batches = &[_]GroupedBatch{},
            .cluster = null,
            .finite_mask = .{ .pointer = 0, .bytes = 0 },
            .mtp_rows_max = mtpRowsMax(try mtpKRequested()),
            .timings = .{},
        };
        // No blanket `release` here: on a partial model it would free fields
        // that were never built (the fixture path's `initOnDevice` has the same
        // pattern and the same latent double free). Each step below registers
        // its own undo, so a failure frees exactly what exists.
        errdefer std.debug.print("exec: initLoaded failed\n", .{});

        self.ple = try ple.Ple.init();
        errdefer self.ple.deinit();
        self.owns_context = false;
        self.state = try state_module.State.initScoped(
            allocator,
            &self.ple.stream,
            config,
            plan,
            context_tokens,
            token_bound,
            chunk_tokens,
            combine_layout,
            scope,
            hop_depth,
            .{ .buffer = state_region },
            // The draft module's state is the last stage's, and only when a
            // depth was asked for: the plan reserved it under the same rule
            // (`placement.rankHoldsDraft` at `INFERNO_MTP_K`'s reading).
            (try placement.mtpEnabled()) and
                stageIsLast(scope, config.num_hidden_layers),
        );
        errdefer self.state.deinit();
        // The module is bound whole on exactly the rank the plan gave it to,
        // and on no other: a draft pass over a partial module is the failure
        // this bind exists to catch.
        if (loaded.draft) |draft| {
            assert((try placement.mtpEnabled()) and
                stageIsLast(scope, config.num_hidden_layers));
            draft.check(config);
        } else {
            assert(!((try placement.mtpEnabled()) and
                stageIsLast(scope, config.num_hidden_layers)));
        }
        self.glue_kernels = try glue.Kernels.load();
        errdefer self.glue_kernels.deinit();
        self.elementwise_kernels = try elementwise.Kernels.load();
        errdefer self.elementwise_kernels.deinit();
        self.gdn_kernels = try gdn.Kernels.load();
        errdefer self.gdn_kernels.deinit();
        self.moe_kernels = try moe.Kernels.init(try moe.cubinBytes());
        errdefer self.moe_kernels.deinit();
        self.int8_kernels = try int8_mma.Kernels.load();
        errdefer int8_mma.Kernels.unload(&self.int8_kernels);
        self.gemv_kernels = try gemv.Kernels.load();
        errdefer gemv.Kernels.unload(&self.gemv_kernels);
        self.attention = try attention.Attention.init();
        errdefer self.attention.deinit();
        try self.allocateRopeTables();
        try self.allocateFinitenessMask();
        try self.allocateHyperScratch();
        try self.allocateHyperMirror();
        try self.allocateRouterCounter();
        if (self.loadedSource()) |source| {
            if (source.draft != null) try self.allocateDraftScratch();
        } else {
            assert(self.loadedSource() == null);
        }
        // No PLE block yet: `model/loaded.zig` opens the real layer's through
        // `openPleLoaded` once it has bound the views, and `runPle` refuses
        // until then. A loaded model frees and resets only what it opened
        // (`release`, `reset`), which `ple_open` is the one statement of.
        try self.allocateHostScratch();
        assert(self.state.length == 0);
        assert(self.state.scope.count() == scope.count());
        // The carve is the one number that says whether the reservation is being
        // spent as intended: `cursor` of the region's bytes, for
        // `token_bound` tokens and `scope.count()` layer caches.
        //
        // **And the card's own free bytes beside it, which is the number this
        // line was missing.** `cursor == buffer.bytes` means the reservation is
        // spent exactly as planned, which is correct; it does not mean the card
        // has room. On 2026-11-24 a 16,384-token walk printed
        // `11,978,887,168 of 11,978,887,168 B carved` and the first full-chunk
        // forward came back `driver_unknown_failure`, with the card unreadable
        // afterwards. A reserve is kept off every rank
        // (`INFERNO_VRAM_RESERVE_MIB`) so this cannot recur, and a free figure
        // under it is printed as a finding rather than as a success.
        const carved = self.state.carve orelse @panic("a loaded state allocates");
        // `try`, not a swallowed error: the card's free bytes are the other
        // half of this line, and an unreadable figure is a driver finding at
        // init rather than a zero the report would print as truth.
        const free_after = try session.context.free_bytes();
        std.debug.print(
            "loaded: forward open: {d} of {d} B carved, {d} B free on the card " ++
                "against a {d} B VRAM reserve{s}, {d} token bound, " ++
                "{d} layer cache(s)\n",
            .{
                carved.cursor,
                carved.buffer.bytes,
                free_after,
                reserve_bytes,
                if (free_after >= reserve_bytes)
                    ""
                else
                    " - BELOW THE RESERVE: this card is over-planned",
                token_bound,
                scope.count(),
            },
        );
        assert(carved.cursor > 0);
        assert(carved.cursor <= carved.buffer.bytes);
    }

    /// Opens device 0, loads the checkpoint and builds the caches in `self`.
    ///
    /// Storage is the caller's so every interior pointer (`state.stream_handle`,
    /// `ple_block.ple`, `ple_block.table`, `pool.table`) is established at the
    /// address the model will live at. Returning a `Model` by value left those
    /// pointers naming a dead callee frame: one long-lived model hid it, a
    /// second live model did not (I-032). A `Model` must not be copied after
    /// `init`; the interior pointers assume the address they were built at.
    pub fn init(self: *Model, allocator: std.mem.Allocator) !void {
        assert(@sizeOf(Model) > 0);
        assert(allocator.vtable != undefined);

        try self.initOnDevice(allocator, 0);
    }

    /// Opens one device by index: one rank's copy of the graph, in `self`.
    /// Every buffer, module and stream this model owns belongs to that
    /// device's context.
    pub fn initOnDevice(
        self: *Model,
        allocator: std.mem.Allocator,
        device_index: u32,
    ) !void {
        assert(device_index < cuda_driver.device_count_max);
        assert(allocator.vtable != undefined);

        const config = try fixtures.load_config(allocator);
        const plan = try plan_module.Plan.init(config);

        var devices: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
        const count = try cuda_driver.query_devices(devices[0..]);
        if (count == 0) {
            return error.NoDevice;
        }
        if (device_index >= count) {
            return error.NoDevice;
        }
        const context = try cuda_context.Context.retain(&devices[device_index]);
        errdefer context.release();
        try context.set_current();
        // The epoch/guard registries are context-scoped (I-033); name this
        // device now, while its context is current, so a cross-context lookup
        // can say which GPU it crossed from.
        epochs.nameScope(device_index);

        self.* = Model{
            .allocator = allocator,
            .config = config,
            .plan = plan,
            .context = context,
            .owns_context = true,
            .weights = undefined,
            .state = undefined,
            // The tiny fixture runs one walk per forward, so the chunk and the
            // walk are the same number (`state`'s own bound is `tokens_max`).
            .chunk_tokens = state_module.tokens_max,
            .gemv_kernels = undefined,
            .glue_kernels = undefined,
            .elementwise_kernels = undefined,
            .gdn_kernels = undefined,
            .moe_kernels = undefined,
            .int8_kernels = undefined,
            .attention = undefined,
            .ple = undefined,
            .table = undefined,
            .pool = undefined,
            .ple_block = undefined,
            .ple_open = false,
            .head_table = undefined,
            .id_stream = undefined,
            .spec = undefined,
            .rope_section = undefined,
            .rope_grid = undefined,
            .embed_host = &[_]f32{},
            .embed_bf16 = &[_]u8{},
            .hyper_host = &[_]f32{},
            .ngram_ids = &[_]i64{},
            .positions_host = &[_]i32{},
            .union_selected = &[_]i32{},
            .union_index = &[_]i32{},
            .union_mask = &[_]u32{},
            .union_seen = &[_]u32{},
            .union_slot_of = &[_]i32{},
            .sequence = &[_]i64{},
            .embed_ids = &[_]u32{},
            .moe_selected = &[_]u32{},
            .route_pairs = &[_]u32{},
            .route_counts = &[_]u32{},
            .route_cursor = &[_]u32{},
            .route_experts = &[_]u32{},
            .grouped_schedule_host = &[_]u32{},
            .grouped_batches = &[_]GroupedBatch{},
            .cluster = null,
            .finite_mask = .{ .pointer = 0, .bytes = 0 },
            .mtp_rows_max = mtpRowsMax(try mtpKRequested()),
            .timings = .{},
        };
        errdefer self.release();

        self.ple = try ple.Ple.init();
        errdefer self.ple.deinit();
        self.weights = .{ .fixture = try load.Weights.load(
            allocator,
            &self.ple.stream,
            &self.config,
        ) };
        errdefer self.weights.fixture.deinit();
        self.state = try state_module.State.init(
            allocator,
            &self.ple.stream,
            self.config,
            plan,
        );
        errdefer self.state.deinit();
        self.glue_kernels = try glue.Kernels.load();
        errdefer self.glue_kernels.deinit();
        self.elementwise_kernels = try elementwise.Kernels.load();
        errdefer self.elementwise_kernels.deinit();
        self.gdn_kernels = try gdn.Kernels.load();
        errdefer self.gdn_kernels.deinit();
        self.moe_kernels = try moe.Kernels.init(try moe.cubinBytes());
        errdefer self.moe_kernels.deinit();
        self.int8_kernels = try int8_mma.Kernels.load();
        errdefer int8_mma.Kernels.unload(&self.int8_kernels);
        self.gemv_kernels = try gemv.Kernels.load();
        errdefer gemv.Kernels.unload(&self.gemv_kernels);
        self.attention = try attention.Attention.init();
        errdefer self.attention.deinit();
        try self.allocateRopeTables();
        try self.allocateFinitenessMask();
        try self.allocateRouterCounter();
        try self.openPle();
        try self.allocateHostScratch();
        assert(self.state.length == 0);
        self.assertSelfContained();
    }

    /// Every pointer this model stores to one of its own fields must point
    /// inside the `Model` the caller passed to `init` — checked after the
    /// fields exist. This catches a construction aimed outside the owner; the
    /// two-model test in `runtime_check.zig` catches the other half, a model
    /// built in one frame and returned from another (I-032).
    fn assertSelfContained(self: *const Model) void {
        assert(self.plan.layer_count > 0);
        assert(@sizeOf(Model) > 0);

        assert(inRange(self, &self.ple.stream));
        assert(inRange(self, &self.ple));
        assert(inRange(self, &self.table));
        assert(inRange(self, self.state.stream_handle));
        assert(inRange(self, self.ple_block.ple));
        assert(inRange(self, self.ple_block.table));
        assert(inRange(self, self.pool.table));
        assert(self.ple_block.pool == self.pool);
    }

    /// Releases every module, cache and host allocation.
    pub fn deinit(self: *Model) void {
        assert(self.config.num_hidden_layers > 0);
        assert(self.embed_host.len > 0);

        self.release();
        if (self.owns_context) {
            self.context.release();
        } else {
            assert(!self.owns_context);
        }
    }

    /// Releases in reverse construction order; safe on a partial model.
    fn release(self: *Model) void {
        assert(self.allocator.vtable != undefined);

        if (self.embed_bf16.len > 0) {
            self.allocator.free(self.embed_bf16);
            self.embed_bf16 = &[_]u8{};
        }
        if (self.moe_selected.len > 0) {
            self.allocator.free(self.moe_selected);
            self.moe_selected = &[_]u32{};
        }
        if (self.route_stats.history.len > 0) {
            self.allocator.free(self.route_stats.history);
            self.route_stats.history = &[_]u32{};
        }
        if (self.route_pairs.len > 0) {
            self.allocator.free(self.route_pairs);
            self.route_pairs = &[_]u32{};
        }
        if (self.route_counts.len > 0) {
            self.allocator.free(self.route_counts);
            self.route_counts = &[_]u32{};
        }
        if (self.route_cursor.len > 0) {
            self.allocator.free(self.route_cursor);
            self.route_cursor = &[_]u32{};
        }
        if (self.route_experts.len > 0) {
            self.allocator.free(self.route_experts);
            self.route_experts = &[_]u32{};
        }
        if (self.grouped_schedule_host.len > 0) {
            self.allocator.free(self.grouped_schedule_host);
            self.grouped_schedule_host = &[_]u32{};
        }
        if (self.grouped_batches.len > 0) {
            self.allocator.free(self.grouped_batches);
            self.grouped_batches = &[_]GroupedBatch{};
        }
        if (self.grouped_tables_open) {
            self.grouped_tables_pinned.free();
            self.grouped_tables_open = false;
        }
        if (self.gemv_groups_open) {
            self.gemv_groups_pinned.free();
            self.gemv_groups_open = false;
        }
        for (&self.gemv_group_events) |*slot| {
            if (slot.*) |event| event.destroy();
            slot.* = null;
        }
        for (&self.route_marks) |*slot| {
            if (slot.*) |event| event.destroy();
            slot.* = null;
        }
        for (&self.route_snapshot_marks) |*slot| {
            if (slot.*) |event| event.destroy();
            slot.* = null;
        }
        if (self.attention_feed) |event| event.destroy();
        self.attention_feed = null;
        if (self.attention_return) |event| event.destroy();
        self.attention_return = null;
        if (self.embed_ids.len > 0) {
            self.allocator.free(self.embed_ids);
            self.embed_ids = &[_]u32{};
        }
        if (self.sequence.len > 0) {
            self.allocator.free(self.sequence);
            self.sequence = &[_]i64{};
        }
        if (self.positions_host.len > 0) {
            self.allocator.free(self.positions_host);
            self.positions_host = &[_]i32{};
        }
        if (self.union_selected.len > 0) {
            self.allocator.free(self.union_selected);
            self.union_selected = &[_]i32{};
        }
        if (self.union_index.len > 0) {
            self.allocator.free(self.union_index);
            self.union_index = &[_]i32{};
        }
        if (self.union_mask.len > 0) {
            self.allocator.free(self.union_mask);
            self.union_mask = &[_]u32{};
        }
        if (self.union_seen.len > 0) {
            self.allocator.free(self.union_seen);
            self.union_seen = &[_]u32{};
        }
        if (self.union_slot_of.len > 0) {
            self.allocator.free(self.union_slot_of);
            self.union_slot_of = &[_]i32{};
        }
        if (self.ngram_ids.len > 0) {
            self.allocator.free(self.ngram_ids);
            self.ngram_ids = &[_]i64{};
        }
        if (self.hyper_host.len > 0) {
            self.allocator.free(self.hyper_host);
            self.hyper_host = &[_]f32{};
        }
        if (self.embed_host.len > 0) {
            self.allocator.free(self.embed_host);
            self.embed_host = &[_]f32{};
        }
        if (self.rope_grid.pointer != 0) {
            self.rope_grid.free();
        }
        if (self.rope_section.pointer != 0) {
            self.rope_section.free();
        }
        if (self.finite_mask.pointer != 0) {
            self.finite_mask.free();
            self.finite_mask = .{ .pointer = 0, .bytes = 0 };
        }
        if (self.hc_scratch.pointer != 0) {
            self.hc_scratch.free();
            self.hc_scratch = .{ .pointer = 0, .bytes = 0 };
        }
        if (self.hc8_mirror.pointer != 0) {
            self.hc8_mirror.free();
            self.hc8_mirror = .{ .pointer = 0, .bytes = 0 };
        }
        if (self.draft_scratch) |*scratch| {
            scratch.deinit();
            self.draft_scratch = null;
        }
        if (self.router_arrived.pointer != 0) {
            self.router_arrived.free();
            self.router_arrived = .{ .pointer = 0, .bytes = 0 };
        }
        // A PLE block is freed only when one was opened: `ple_block`, `pool`
        // and `table` are undefined until then, whichever weight source this
        // model was built from.
        if (self.ple_open) {
            self.ple_open = false;
            self.ple_block.deinit();
            self.pool.destroy(self.allocator);
            self.table.close();
        } else {
            assert(!self.ple_open);
        }
        self.attention.deinit();
        self.moe_kernels.deinit();
        int8_mma.Kernels.unload(&self.int8_kernels);
        gemv.Kernels.unload(&self.gemv_kernels);
        self.gdn_kernels.deinit();
        self.elementwise_kernels.deinit();
        self.glue_kernels.deinit();
        self.state.deinit();
        switch (self.weights) {
            .fixture => |*weights| weights.deinit(),
            // The loaded source's storage is the load session's arena and the
            // plan session's mappings; neither is this model's to free.
            .loaded => |loaded| loaded.check(),
        }
        self.ple.deinit();
    }

    /// Allocates the guard/status page the walk's per-layer finiteness
    /// reductions clear and the speculative route status records share.
    ///
    /// It sits beside the arena rather than inside the carve: the carve's bytes
    /// are the plan's reservation term for term, and adding the page to that
    /// arithmetic would move the prefill chunk the expert-parallel deployment
    /// derives from it. The one-row records fit the first 4 KiB; the rows
    /// records extend it to `finite_mask_page_bytes`.
    fn allocateFinitenessMask(self: *Model) !void {
        assert(self.finite_mask.pointer == 0);
        assert(self.finite_mask.bytes == 0);

        self.finite_mask = try cuda_context.DeviceBuffer.allocate(
            finite_mask_page_bytes,
        );
        assert(self.finite_mask.bytes >= finite_mask_page_bytes);
    }

    /// Allocates the scratch of the split hyper-connection launch: one row per
    /// forward the decode form can run (`mtp_rows_max`: 1 with speculation off,
    /// `k + 1` with it on).
    ///
    /// The loaded decode path calls the split over the decode form's rows;
    /// prefill keeps the fused one-block-per-token kernel, whose blocks already
    /// spread across the SMs. The buffer is the production `hc_*` shape times
    /// the decode form's row bound and is rounded to the driver's allocation
    /// granularity: a `k = 8` verify's rows are 9 x 46 KB of scratch, paid
    /// only when `INFERNO_MTP_K` is set.
    fn allocateHyperScratch(self: *Model) !void {
        assert(self.hc_scratch.pointer == 0);
        assert(self.hc_scratch.bytes == 0);

        const bytes = elementwise.hyperScratchRowsBytes(
            self.config.hidden_size,
            self.config.hc_count,
            self.config.hc_lowrank,
            self.mtp_rows_max,
        );
        self.hc_scratch = try cuda_context.DeviceBuffer.allocate(
            glue.allocationBytes(bytes),
        );
        assert(self.hc_scratch.bytes >= bytes);
    }

    /// Allocates the bf16 mirror of one block's hc8 hyper mix matrices,
    /// **only when the arm is on**: with `INFERNO_HYPER_HC8` off the matrices
    /// are bf16 as they lie and the prefill forms read them where they are, so
    /// the 6.55 MB is not spent. Beside the arena like `hc_scratch`, for the
    /// same reason: it must not enter the carve's arithmetic.
    ///
    /// **As many matrices as the mode can convert** (`hyper_hc8.mirrorMatrices`):
    /// one for the `down` and the `up` arms, two for `both`. A block converts at
    /// most that many, so `widenHyperMixHc8` reuses the same words every block.
    fn allocateHyperMirror(self: *Model) !void {
        assert(self.hc8_mirror.pointer == 0);
        assert(self.hc8_mirror.bytes == 0);

        const matrices = hyper_hc8.mirrorMatrices(try hyper_hc8.mode());
        if (matrices == 0) return;
        const words: u64 = @as(u64, self.config.hyper_size()) *
            self.config.hc_lowrank;
        const bytes: u64 = @as(u64, matrices) * words * bf16_bytes;
        assert(bytes > 0);
        self.hc8_mirror = try cuda_context.DeviceBuffer.allocate(
            glue.allocationBytes(bytes),
        );
        assert(self.hc8_mirror.bytes >= bytes);
    }

    /// Widens a block's hc8 mix matrices into `hc8_mirror` and points `tensors`
    /// at the bf16 words, which is what the prefill forms read.
    ///
    /// One `ew_hyper_hc8_dequant_bf16` launch an hc8 matrix, on the same stream
    /// before the prefill launch, so the mirror is live for the launch that
    /// reads it and dead the moment the next block's widen overwrites it. A
    /// matrix that is still bf16 is pointed at its own words and not widened:
    /// `INFERNO_HYPER_HC8` converts the `down` matrices only, so on this arm
    /// the mirror holds one matrix and the `up` matrix is read where it lies.
    fn widenHyperMixHc8(
        self: *Model,
        weights: HcWeights,
        tensors: *elementwise.HyperTensors,
    ) !void {
        assert(weights.mix_down == .hc8 or weights.mix_up == .hc8);
        assert(tensors.mix_down_weights == .hc8 or
            tensors.mix_up_weights == .hc8);

        if (self.hc8_mirror.pointer == 0) {
            // The mirror is sized at init from the same switch the load's
            // whitelist read; a converted matrix with no mirror means the two
            // disagreed, which is a refusal rather than an allocation here.
            return error.Hc8MirrorMissing;
        }
        const words_down: u64 = @as(u64, weights.mix_down.rows()) *
            weights.mix_down.cols();
        const words_up: u64 = @as(u64, weights.mix_up.rows()) *
            weights.mix_up.cols();
        assert(words_down > 0 and words_up > 0);
        assert(words_down <= std.math.maxInt(u32));
        assert(words_up <= std.math.maxInt(u32));
        const stream = self.ple.stream.handle;
        // The mirror is sized from the mode (`hyper_hc8.mirrorMatrices`), so the
        // converted matrices are placed end to end and the total must fit: a
        // mode whose whitelist claims more than the mirror holds is a refusal
        // here, not a write past the end of it.
        const down_at = self.hc8_mirror.pointer;
        const up_at = down_at +
            (if (weights.mix_down == .hc8) words_down * bf16_bytes else 0);
        const used: u64 = (if (weights.mix_down == .hc8) words_down * bf16_bytes else 0) +
            (if (weights.mix_up == .hc8) words_up * bf16_bytes else 0);
        if (used > self.hc8_mirror.bytes) {
            return error.Hc8MirrorTooSmall;
        } else {
            assert(used <= self.hc8_mirror.bytes);
        }
        if (weights.mix_down == .hc8) {
            const down = weights.mix_down.hc8;
            try elementwise.launchHyperHc8Dequant(
                &self.elementwise_kernels,
                stream,
                down.codes.pointer,
                down.scales.pointer,
                down_at,
                @intCast(words_down),
            );
            tensors.mix_down = down_at;
            tensors.mix_down_scales = 0;
            tensors.mix_down_weights = .bf16;
        } else {
            assert(tensors.mix_down_scales == 0);
        }
        if (weights.mix_up == .hc8) {
            const up = weights.mix_up.hc8;
            try elementwise.launchHyperHc8Dequant(
                &self.elementwise_kernels,
                stream,
                up.codes.pointer,
                up.scales.pointer,
                up_at,
                @intCast(words_up),
            );
            tensors.mix_up = up_at;
            tensors.mix_up_scales = 0;
            tensors.mix_up_weights = .bf16;
        } else {
            assert(tensors.mix_up_scales == 0);
        }
        assert(tensors.bothBf16());
    }

    /// The draft (MTP) module's scratch, on the rank that holds the module.
    /// One page-aligned allocation a buffer, the same
    /// `DeviceBuffer.allocate` every model-owned scratch uses; nothing here is
    /// part of the state carve (the module's KV/indexer is, `state.draft`).
    fn allocateDraftScratch(self: *Model) !void {
        assert(self.draft_scratch == null);
        const hidden: u64 = self.config.hidden_size;
        const hyper: u64 = @as(u64, self.config.hc_count) * hidden;
        const intermediate: u64 = self.config.moe_intermediate_size;
        const streams: u64 = self.config.hc_count;
        const top_k: u64 = self.config.num_experts_per_tok;
        const experts: u64 = self.config.num_experts;
        assert(top_k > 0 and top_k <= experts);
        const loaded = self.loadedSource() orelse return error.NotLoaded;
        const draft = loaded.draft orelse return error.DraftNotBound;
        assert(draft.experts.len == experts);
        var scratch: DraftScratch = .{
            .h = try cuda_context.DeviceBuffer.allocate(
                glue.allocationBytes(hyper * @sizeOf(f32)),
            ),
            .embed_norm = try cuda_context.DeviceBuffer.allocate(
                glue.allocationBytes(hidden * @sizeOf(f32)),
            ),
            .x_embed = try cuda_context.DeviceBuffer.allocate(
                glue.allocationBytes(hidden * @sizeOf(f32)),
            ),
            .hidden_norm = try cuda_context.DeviceBuffer.allocate(
                glue.allocationBytes(hyper * @sizeOf(f32)),
            ),
            .multi = try cuda_context.DeviceBuffer.allocate(
                glue.allocationBytes(hyper * @sizeOf(f32)),
            ),
            .ones = try cuda_context.DeviceBuffer.allocate(
                glue.allocationBytes(streams * @sizeOf(f32)),
            ),
            .x_bf16 = try cuda_context.DeviceBuffer.allocate(
                glue.allocationBytes(hidden * bf16_bytes),
            ),
            .act_bf16_rows = try cuda_context.DeviceBuffer.allocate(
                glue.allocationBytes(top_k * intermediate * bf16_bytes),
            ),
            .expert_ptrs = try cuda_context.DeviceBuffer.allocate(
                glue.allocationBytes(experts * gemv.draft_expert_pointers_bytes),
            ),
            .x_rows = try cuda_context.DeviceBuffer.allocate(
                glue.allocationBytes(top_k * 4),
            ),
            .dest_rows = try cuda_context.DeviceBuffer.allocate(
                glue.allocationBytes(top_k * 4),
            ),
            .fp8_pairs = try cuda_context.DeviceBuffer.allocate(
                glue.allocationBytes(top_k * gemv.fp8_block_group_pair_rows_bytes),
            ),
            .fp8_groups = try cuda_context.DeviceBuffer.allocate(
                glue.allocationBytes(top_k * gemv.fp8_block_group_rows_bytes),
            ),
        };
        errdefer scratch.deinit();
        const ones = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
        assert(streams <= ones.len);
        try self.state.uploadRawAt(
            &scratch.ones,
            std.mem.sliceAsBytes(ones[0..@intCast(streams)]),
            .other,
        );
        // The module's expert pointers do not move, so the device resolver's
        // lookup table is built once here rather than rebuilt from a host
        // route on every draft pass.
        const table = try self.allocator.alloc(gemv.DraftExpertPointers, draft.experts.len);
        defer self.allocator.free(table);
        for (draft.experts, 0..) |expert, index| {
            table[index] = .{
                .gate_codes = expert.gate_proj.codes.pointer,
                .gate_scales = expert.gate_proj.scale_inv.pointer,
                .up_codes = expert.up_proj.codes.pointer,
                .up_scales = expert.up_proj.scale_inv.pointer,
                .down_codes = expert.down_proj.codes.pointer,
                .down_scales = expert.down_proj.scale_inv.pointer,
            };
        }
        try self.state.uploadRawAt(
            &scratch.expert_ptrs,
            std.mem.sliceAsBytes(table),
            .other,
        );
        self.draft_scratch = scratch;
        assert(self.draft_scratch != null);
    }

    /// Whether `index` names a decoder layer of the plan or the draft module's
    /// sentinel (`draft_layer_index`). The blocks the draft pass reuses assert
    /// with this and nothing else; the two places that index an array by layer
    /// index guard the sentinel themselves.
    fn layerIndexOk(self: *const Model, index: u32) bool {
        assert(self.plan.layer_count > 0);
        return index < self.plan.layer_count or index == draft_layer_index;
    }

    /// Allocates and clears the decode router's fused-launch arrival counter.
    ///
    /// One page beside the arena, like `hc_scratch`: the carve's bytes are the
    /// plan's reservation term for term. Every launch clears the counter
    /// itself, so this fill is only the first launch's precondition.
    fn allocateRouterCounter(self: *Model) !void {
        assert(self.router_arrived.pointer == 0);
        assert(self.router_arrived.bytes == 0);

        self.router_arrived = try cuda_context.DeviceBuffer.allocate(4096);
        errdefer self.router_arrived.free();
        try cuda_context.Stream.fill_byte(
            &self.ple.stream,
            &self.router_arrived,
            0,
        );
    }

    /// Allocates the mRoPE buffers and fills the cos/sin tables.
    fn allocateRopeTables(self: *Model) !void {
        assert(self.config.rotary_dim() > 0);
        assert(self.state.arena_length > 0);

        const arena = self.state.arena_length;
        self.rope_section = try cuda_context.DeviceBuffer.allocate(4096);
        errdefer self.rope_section.free();
        self.rope_grid = try cuda_context.DeviceBuffer.allocate(
            state_module.allocationBytes(@as(u64, arena) * 4),
        );
        errdefer self.rope_grid.free();
        try self.fillRopeTables();
        assert(self.rope_grid.bytes >= @as(u64, arena) * 4);
    }

    /// (Re)builds the mRoPE cos/sin tables for every position the arena holds.
    ///
    /// The tables are a function of the config and the position grid, not of
    /// the tokens a sequence has seen, so this is re-run whenever the buffers
    /// holding them are cleared — `State.reset` zeroes every per-sequence
    /// allocation, these two included, and a zeroed table would rotate every
    /// query and key of every later attention layer to zero.
    fn fillRopeTables(self: *Model) !void {
        assert(self.config.rotary_dim() > 0);
        assert(self.state.arena_length > 0);

        const arena = self.state.arena_length;
        var section = [_]i32{
            @intCast(self.config.mrope_section[0]),
            @intCast(self.config.mrope_section[1]),
            @intCast(self.config.mrope_section[2]),
        };
        try self.state.uploadI32(&self.rope_section, section[0..]);
        const positions = try self.allocator.alloc(i32, arena);
        defer self.allocator.free(positions);
        for (positions, 0..) |*slot, index| {
            slot.* = @intCast(index);
        }
        try self.state.uploadI32(&self.rope_grid, positions);
        try self.attention.buildRopeTables(.{
            .cos = self.state.rope_cos,
            .sin = self.state.rope_sin,
            .grids = .{
                self.rope_grid.pointer,
                self.rope_grid.pointer,
                self.rope_grid.pointer,
            },
            .section = self.rope_section.pointer,
            .rows = arena,
            .rotary_dim = self.config.rotary_dim(),
            .theta = self.config.rope_theta,
        });
        try self.attention.stream.synchronize();
        assert(self.state.rope_cos.bytes >= @as(u64, arena) * self.config.rotary_dim() * 4);
    }

    /// Opens the n-gram table and builds the PLE block of the PLE layer.
    fn openPle(self: *Model) !void {
        assert(self.config.ngram_size >= 2);
        assert(self.plan.layer_count > 0);

        self.spec = .{
            .ngram_size = self.config.ngram_size,
            .heads_per_ngram = self.config.heads_per_ngram,
            .eos_token_id = self.config.eos_token_id,
            .seed = self.config.seed,
            .vocab_size = self.config.vocab_size,
            .ngram_vocab_size_base = self.config.ngram_vocab_size_base,
            .make_ngram_vocab_size_divisible_by = self.config.make_ngram_vocab_size_divisible_by,
            .split_ngram_parts = self.config.split_ngram_parts,
            .ple_layer_index = 0,
        };
        try self.spec.validate();
        self.head_table = try ple.deriveHeadTable(&self.spec);
        self.id_stream = ple.IdStream.init(&self.spec);
        const path = try load.checkpointPath(self.allocator);
        defer self.allocator.free(path);
        self.table = try ple.Table.open(
            path,
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_",
            self.config.split_ngram_parts,
            self.config.ngram_head_dim(),
            .f32,
        );
        self.pool = try ple.GatherPool.create(self.allocator, &self.table, 4);
        const weights = self.fixture().layers[self.plan.ple_layer].ple.?;
        self.ple_block = try ple.Block.init(
            &self.ple,
            &self.table,
            self.pool,
            .{
                .key_proj = weights.key_proj.data.pointer,
                .value_proj = weights.value_proj.data.pointer,
                .norm_key = weights.norm_key.pointer,
                .norm_query = weights.norm_query.pointer,
                .norm_conv = weights.norm_conv.pointer,
                .taps = weights.conv.pointer,
                .table_format = .f32,
                .table_scale = 1.0,
            },
            .{
                .ple_embed_dim = self.config.ple_embed_dim,
                .hidden_size = self.config.hidden_size,
                .hc_count = self.config.hc_count,
                .ngram_heads = self.config.ngram_heads(),
                .head_dim = self.config.ngram_head_dim(),
                .conv_kernel = self.config.ple_conv_kernel_size,
                .conv_dilation = self.config.ngram_size,
                .eps = self.config.rms_norm_eps,
            },
            ple.capacityFor(state_module.tokens_max),
        );
        self.ple_open = true;
        assert(self.head_table.head_count == self.config.ngram_heads());
    }

    /// Everything `openPleLoaded` needs: the mapped table's file and shard
    /// prefix, the checkpoint's own head vocabulary, and the bound views.
    ///
    /// `head_table` is the *checkpoint's* numbers (its `ngram_heads_offsets`,
    /// `ngram_heads_vocab_sizes` and `layer_multipliers`), which
    /// `model/loaded.zig` proves equal to `ple.deriveHeadTable` before it
    /// builds this: the ids address rows, so the stored numbers are the ones
    /// the table holds and the derivation is the check on them, not a second
    /// source.
    pub const PleSetup = struct {
        /// The safetensors file the n-gram table lives in, and the prefix of
        /// its `shard_{i}.weight` tensors. Used only while the table opens.
        table_path: []const u8,
        table_prefix: []const u8,
        split_parts: u32,
        head_table: ple.HeadTable,
        spec: ple.HashSpec,
        weights: ple.Weights,
        shapes: ple.Shapes,
        capacity_tokens: u32,
    };

    /// Opens the real checkpoint's PLE block: the 47.7 GiB n-gram table
    /// mapped (never read into RAM — rows are fetched per token through the
    /// gather pool), the gather pool, and the block's device buffers.
    ///
    /// The kernel is `openPle`'s: one PLE, two weight sources.
    pub fn openPleLoaded(self: *Model, setup: PleSetup) !void {
        assert(!self.ple_open);
        assert(setup.capacity_tokens > 0);
        assert(setup.head_table.head_count == self.config.ngram_heads());

        const weights = setup.weights;
        self.table = try ple.Table.open(
            setup.table_path,
            setup.table_prefix,
            setup.split_parts,
            setup.shapes.head_dim,
            weights.table_format,
        );
        self.pool = try ple.GatherPool.create(
            self.allocator,
            &self.table,
            ple.gather_workers_max,
        );
        self.ple_block = try ple.Block.init(
            &self.ple,
            &self.table,
            self.pool,
            weights,
            setup.shapes,
            ple.capacityFor(setup.capacity_tokens),
        );
        try self.ple_block.reset();
        self.head_table = setup.head_table;
        self.id_stream = ple.IdStream.init(&setup.spec);
        self.spec = setup.spec;
        self.ple_open = true;
        assert(self.head_table.head_count == self.config.ngram_heads());
    }

    /// Allocates the host scratch a forward writes into.
    fn allocateHostScratch(self: *Model) !void {
        assert(self.state.tokens_max > 0);
        assert(self.config.hidden_size > 0);

        const tokens: usize = self.state.tokens_max;
        self.embed_host = try self.allocator.alloc(
            f32,
            tokens * self.config.hidden_size,
        );
        errdefer self.allocator.free(self.embed_host);
        self.hyper_host = try self.allocator.alloc(
            f32,
            tokens * self.config.hyper_size(),
        );
        errdefer self.allocator.free(self.hyper_host);
        self.ngram_ids = try self.allocator.alloc(
            i64,
            tokens * self.config.ngram_heads(),
        );
        errdefer self.allocator.free(self.ngram_ids);
        self.positions_host = try self.allocator.alloc(i32, tokens);
        errdefer self.allocator.free(self.positions_host);
        // The union gather's host side: one batch's selection lists, the union
        // they produce, and the map the mask is built from. Allocated once here
        // (`attendUnion` allocates nothing), sized by the same
        // `attention.unionSlotsOf` the device buffers are sized by.
        const slots: usize = self.config.indexer_selected_slots();
        const union_slots: usize = attention.unionSlotsOf(
            self.attentionShapes(),
        );
        self.union_selected = try self.allocator.alloc(
            i32,
            @as(usize, tokens) * slots,
        );
        errdefer self.allocator.free(self.union_selected);
        self.union_index = try self.allocator.alloc(i32, union_slots);
        errdefer self.allocator.free(self.union_index);
        self.union_mask = try self.allocator.alloc(
            u32,
            @as(usize, attention.prefill_mma_rows) *
                selection_union.maskWords(@intCast(union_slots)),
        );
        errdefer self.allocator.free(self.union_mask);
        const arena: usize = self.state.arena_length;
        self.union_seen = try self.allocator.alloc(u32, (arena + 31) / 32);
        errdefer self.allocator.free(self.union_seen);
        self.union_slot_of = try self.allocator.alloc(i32, arena);
        errdefer self.allocator.free(self.union_slot_of);
        self.sequence = try self.allocator.alloc(
            i64,
            self.config.max_position_embeddings,
        );
        self.embed_ids = try self.allocator.alloc(u32, tokens);
        errdefer self.allocator.free(self.embed_ids);
        self.moe_selected = try self.allocator.alloc(
            u32,
            tokens * self.config.num_experts_per_tok,
        );
        errdefer self.allocator.free(self.moe_selected);
        self.route_stats.history = try self.allocator.alloc(
            u32,
            self.config.num_hidden_layers * route_lag_max *
                self.config.num_experts_per_tok,
        );
        errdefer self.allocator.free(self.route_stats.history);
        @memset(self.route_stats.history, 0);
        // Off by default: the comparison is host work on a path whose host is
        // the bottleneck, so it is a measurement instrument and not a step the
        // forward takes on its own.
        const route_stats = std.posix.getenv("INFERNO_ROUTE_STATS");
        self.route_stats.enabled = route_stats != null and
            !std.mem.eql(u8, route_stats.?, "0");
        // The readback attribution is the same kind of switch: two event
        // records and one elapsed query per layer, on a decode step only.
        const route_audit = std.posix.getenv("INFERNO_ROUTE_AUDIT");
        self.route_audit.enabled = route_audit != null and
            !std.mem.eql(u8, route_audit.?, "0");
        const route_dump = std.posix.getenv("INFERNO_ROUTE_DUMP");
        self.route_dump.enabled = route_dump != null and
            !std.mem.eql(u8, route_dump.?, "0");
        // The snapshot capture's own device span (`INFERNO_ROUTE_SNAPSHOT_AUDIT`,
        // off by default): the two event marks around `captureRouteState`'s
        // copies, printed once per armed forward. It exists to price the
        // capture W19-A2WARM measured, not to run on a shipped path.
        const snapshot_audit = std.posix.getenv("INFERNO_ROUTE_SNAPSHOT_AUDIT");
        self.route_snapshot_audit = snapshot_audit != null and
            !std.mem.eql(u8, snapshot_audit.?, "0");
        // The no-sync device route step (W13-DS A2, `INFERNO_ROUTE_SPECULATIVE`):
        // default ON since W19-A2WARM (warm-only), and its snapshot is reserved
        // by the loaded sequence open (`loaded.openSequence`) before the tier
        // sizes its pool.
        self.route_speculative_enabled = routeSpeculativeEnabled();
        self.route_outcome_audit = std.posix.getenv("INFERNO_KERNEL_AUDIT") != null;
        self.route_pairs = try self.allocator.alloc(
            u32,
            2 * tokens * self.config.num_experts_per_tok,
        );
        errdefer self.allocator.free(self.route_pairs);
        self.route_counts = try self.allocator.alloc(u32, self.config.num_experts);
        errdefer self.allocator.free(self.route_counts);
        self.route_cursor = try self.allocator.alloc(u32, self.config.num_experts);
        errdefer self.allocator.free(self.route_cursor);
        self.route_experts = try self.allocator.alloc(u32, self.config.num_experts);
        errdefer self.allocator.free(self.route_experts);
        // The grouped MMA's schedule is one word per gathered row and three per
        // row tile; the device buffer is the plan's term for it, so its size is
        // the one host scratch is divided out of.
        assert(self.state.moe_grouped_schedule.bytes % 4 == 0);
        self.grouped_schedule_host = try self.allocator.alloc(
            u32,
            @intCast(self.state.moe_grouped_schedule.bytes / 4),
        );
        errdefer self.allocator.free(self.grouped_schedule_host);
        // One entry per (expert batch, gather tile), and an entry is never
        // narrower than one MMA row tile, so the entry count is bounded by the
        // block count at the widest chunk the forward admits - the schedule's
        // own row space at `chunk_tokens_max()`. Sized once here because the
        // chunk is a per-forward input and this scratch is not.
        const entry_bound: usize = @max(
            self.config.num_experts,
            @as(usize, moe.rowsUpper(
                placement.chunk_tokens_max(),
                self.config.num_experts_per_tok,
                self.config.num_experts,
            )) / moe.mma_rows,
        );
        self.grouped_batches = try self.allocator.alloc(GroupedBatch, entry_bound);
        errdefer self.allocator.free(self.grouped_batches);
        self.grouped_tables_pinned = try cuda_context.PinnedHostBuffer.allocate(
            std.mem.alignForward(
                u64,
                self.state.moe_grouped_tables.bytes,
                4096,
            ),
        );
        self.grouped_tables_open = true;
        // The grouped decode GEMV's table ring: `gemv_group_ring` slots of the
        // three per-projection tables, page-rounded once for the whole ring.
        self.gemv_groups_pinned = try cuda_context.PinnedHostBuffer.allocate(
            std.mem.alignForward(
                u64,
                @as(u64, gemv_group_ring) * 3 *
                    self.state.moe_gemv_groups.bytes,
                4096,
            ),
        );
        self.gemv_groups_open = true;
        for (&self.gemv_group_events) |*slot| {
            assert(slot.* == null);
            slot.* = try cuda_context.Event.create();
        }
        for (&self.route_marks) |*slot| {
            assert(slot.* == null);
            slot.* = try cuda_context.Event.create();
        }
        if (self.route_snapshot_audit) {
            assert(self.route_snapshot_marks[0] == null and
                self.route_snapshot_marks[1] == null);
            self.route_snapshot_marks[0] = try cuda_context.Event.create();
            errdefer {
                for (&self.route_snapshot_marks) |*slot| {
                    if (slot.*) |event| event.destroy();
                    slot.* = null;
                }
            }
            self.route_snapshot_marks[1] = try cuda_context.Event.create();
        }
        assert(self.attention_feed == null and self.attention_return == null);
        self.attention_feed = try cuda_context.Event.create();
        errdefer {
            if (self.attention_feed) |event| event.destroy();
            self.attention_feed = null;
            if (self.attention_return) |event| event.destroy();
            self.attention_return = null;
        }
        self.attention_return = try cuda_context.Event.create();
        self.embed_bf16 = try self.allocator.alloc(
            u8,
            tokens * self.config.hidden_size * bf16_bytes_int,
        );
        errdefer self.allocator.free(self.embed_bf16);
        assert(self.sequence.len >= tokens);
    }

    /// Forgets every cached token: caches, the PLE conv state and the n-gram
    /// history all return to their start-of-sequence state, and the mRoPE
    /// tables — which `State.reset` clears with everything else — are rebuilt.
    pub fn reset(self: *Model) !void {
        assert(self.state.length >= 0);

        self.route_spec_armed = true;
        self.route_eager_hits = 0;
        self.route_policy_step = false;
        try self.state.reset();
        try self.fillRopeTables();
        if (self.ple_open) {
            assert(self.ple_block.capacity_tokens > 0);
            try self.ple_block.reset();
            // The n-gram history belongs to the block: a stage that opened none
            // (a layer split's middle ranks, which do not own the PLE layer) has
            // no `id_stream` to reset.
            self.id_stream.reset();
        } else {
            switch (self.weights) {
                .fixture => assert(self.state.scope.count() >= 0),
                .loaded => assert(self.state.scope.count() > 0),
            }
        }
    }

    /// One forward over `ids`, writing the logits of the chunk's last rows.
    ///
    /// The one forward for either weight source: the embedding gather, the
    /// decoder-layer walk, the final mixer and `lm_head`. A loaded source walks
    /// the layers `Loaded` bound, so a layer that was never bound refuses by
    /// name (`error.LayerNotBound`) instead of being skipped.
    ///
    /// **A chunk wider than the walk is walked in micro-batches.** The forward
    /// arena is sized by `state.tokens_max` — the walk — and this loop is the
    /// only place a chunk wider than it exists: each slice runs the whole graph
    /// (`forwardSlice`) over the next `walk` tokens and `State.length` advances,
    /// so the KV append, the mRoPE row and the GDN recurrence see the absolute
    /// positions the same forward would have given them. The head runs once,
    /// over the final slice, which is the only slice holding the chunk's last
    /// rows; `placement.microBatchFor` refuses a walk narrower than the head's
    /// window, so that slice always carries the whole window. With one walk per
    /// forward (no micro-batch pinned) this is the body it always was.
    pub fn forward(self: *Model, ids: []const i64) !void {
        const tokens: u32 = @intCast(ids.len);
        const walk: u32 = self.state.tokens_max;
        assert(tokens > 0);
        assert(tokens <= self.chunk_tokens);
        assert(walk > 0 and walk <= self.chunk_tokens);
        // The audit needs the forward's token count to tell a decode step from
        // a prompt prefill; `INFERNO_KERNEL_AUDIT_SKIP` uses it to skip the
        // cold forwards at the start of a burst. It is called before the timer
        // starts so `timings.total_ns` keeps its exact bracket.
        kernel_audit.beginStep(tokens);
        var timer = try std.time.Timer.start();
        self.cost.begin(try layerCostRequested());
        self.host_gap.begin(try hostGapRequested());
        // The family table's own switch (`INFERNO_LAYER_FAMILY`, off by
        // default): bracketing every launch with an event pair is device work
        // the wall can see, so the per-layer table's arm stays the control and
        // only the family arm pays it. One forward of that arm carries the
        // attribution; the rest keep an uninstrumented wall.
        self.cost_family.beginForward(try layerFamilyRequested(), self.rank);
        errdefer self.cost_family.abandonForward();
        // The MoE block's boundary-only span (`INFERNO_MOE_SPAN`, off by
        // default): one event pair a layer and no per-launch bracket inside
        // the block, so the seams it reads are not the instrument's own.
        self.moe_span.beginForward(moeSpanRequested(), self.rank, tokens);
        errdefer self.moe_span.abandonForward();
        const past = self.state.length;
        assert(past + tokens <= self.config.max_position_embeddings);
        // **A2: arm the no-sync route step.** A single-token step or a
        // verify's `k + 1` rows (2..=`dense_row_rows_max`) over a provider with
        // the device route's shape captures its pre-token recurrent state first
        // (stream-ordered ahead of the walk) so a miss found at the end of the
        // walk can restore and rerun the same rows. The flags are per-forward;
        // the retry clears `route_spec_active` so the rerun takes the A1/eager
        // path.
        self.route_policy_step = tokens <= moe.dense_row_rows_max and
            self.route_points != null and self.route_speculative_enabled;
        self.route_spec_active = false;
        self.route_spec_attempted = false;
        self.route_spec_miss = false;
        self.route_spec_retried = false;
        self.route_eager_miss = false;
        self.route_spec_mask = 0;
        self.route_spec_tokens = 0;
        self.route_spec_route = null;
        self.route_spec_user = null;
        defer {
            self.route_spec_active = false;
            self.route_spec_attempted = false;
            self.route_spec_miss = false;
            self.route_policy_step = false;
        }
        if (self.routeSpecArmed(tokens)) {
            const provider = self.expert_provider.?;
            assert(provider.route != null);
            assert(tokens <= moe.dense_row_rows_max);
            @memcpy(self.route_spec_ids[0..tokens], ids[0..tokens]);
            self.route_spec_tokens = tokens;
            self.route_spec_past = past;
            self.route_spec_route = provider.route.?;
            self.route_spec_user = provider.user;
            try self.captureRouteState();
            self.route_spec_active = true;
            self.route_spec_attempted = true;
        }

        // The **final** slice's width, which is the width the head runs at: the
        // last slice is the only one holding the chunk's last rows, and the head
        // window is `min(width, logits_rows)` of them. It is the walk's width
        // unless the chunk's last slice is short.
        var last_width: u32 = 0;
        var done: u32 = 0;
        while (done < tokens) {
            const width: u32 = @min(walk, tokens - done);
            assert(width >= 1 and width <= walk);
            // The next slice's width, or zero on the last slice: the hop
            // prefetch may copy the next residual but never past the forward.
            const next_width: u32 = if (done + width < tokens)
                @min(walk, tokens - done - width)
            else
                0;
            try self.forwardSlice(ids[done..][0..width], width, next_width);
            last_width = width;
            done += width;
            self.cost.slices += 1;
            assert(self.state.length == past + done);
        }
        assert(done == tokens);
        assert(last_width >= 1 and last_width == tokens - (done - last_width));
        if (self.route_snapshot_audit) try self.reportRouteSnapshotAudit(tokens);
        // A single-rank deployment reaches its head directly: a speculative
        // miss voids the token here, before any head work, and the rerun's
        // output is what the head reads. A layer split reconciles the four
        // ranks' flags at the head's own first rendezvous
        // (`forwardHeadBandSplit`), because the rerun must run in lockstep on
        // every stage and the hop ring moves with it.
        if (self.route_spec_attempted and self.stage == null) {
            if (self.route_spec_miss) {
                try self.retryRouteSpec();
            } else {
                try self.bookRouteSpec();
            }
        }
        // The head reads the last stage's mixer output, so only that stage runs
        // it. A middle stage's `state.logits` is left as it was: the logits of
        // a layer split belong to the rank that owns `lm_head`, and a caller
        // asking any other rank for them is refused where the head would be.
        if (stageIsLast(self.state.scope, self.config.num_hidden_layers)) {
            try self.forwardHead(last_width);
        } else {
            assert(!stageIsLast(self.state.scope, self.config.num_hidden_layers));
            // **A middle stage's head phase.** It runs no mixer, but it holds a
            // quarter of the vocabulary and the tail's bands are reduced across
            // all four ranks, so its band head is the same exchange the tail
            // joins (`forwardHeadBandSplit`).
            try self.forwardHeadBandStage(last_width);
        }
        if (self.route_policy_step) {
            var miss = self.route_spec_retried;
            if (!self.route_spec_attempted) {
                if (self.stage == null) {
                    miss = self.route_eager_miss;
                } else {
                    miss = false;
                    for (route_eager_rank_miss[0..placement.rank_count]) |rank_miss| {
                        miss = miss or rank_miss != 0;
                    }
                }
            }
            self.updateRouteSpecPolicy(self.route_spec_attempted, miss);
        }
        // A miss anywhere was reconciled (and cleared by the rerun) before the
        // head read a byte of the step's output.
        assert(!self.route_spec_miss);

        if (guards.enabled()) {
            try self.state.verifyGuards();
        } else {
            assert(!guards.enabled());
        }
        const forward_ns = timer.read();
        self.timings.total_ns += forward_ns;
        kernel_audit.endStep(tokens, forward_ns);
        self.cost_family.endForward();
        self.moe_span.endForward();
        if (self.route_audit.enabled and tokens == 1) {
            self.printRouteAudit();
        } else {
            assert(!self.route_audit.enabled or tokens > 1);
        }
        assert(self.state.length == past + tokens);
        if (self.route_outcome_audit and tokens <= moe.dense_row_rows_max) {
            std.debug.print(
                "route outcome rank={d} past={d} tokens={d} armed={d} retried={d} spec_miss={d} eager_miss={d}\n",
                .{
                    self.rank,
                    past,
                    tokens,
                    @intFromBool(self.route_spec_attempted),
                    @intFromBool(self.route_spec_retried),
                    @intFromBool(self.route_spec_miss),
                    @intFromBool(self.route_eager_miss),
                },
            );
        }
    }

    /// One **walk** of the graph over at most `state.tokens_max` tokens: the
    /// embedding gather, every decoder layer, the final mixer, and the advance of
    /// `State.length`. `forward` calls it once per micro-batch of a chunk.
    fn forwardSlice(self: *Model, ids: []const i64, tokens: u32, next_tokens: u32) !void {
        const past = self.state.length;
        assert(tokens > 0);
        assert(tokens <= self.state.tokens_max);
        assert(ids.len == tokens);
        assert(next_tokens <= self.state.tokens_max);

        var timer = try std.time.Timer.start();
        // The hop prefetch's bound for this slice: the next slice's width, or
        // zero when this slice is the forward's last.
        if (self.stage) |*joined| joined.next_tokens = next_tokens;
        // A rank that hands its residual downstream may not write a ring slot
        // again until the hop out of it has landed, and this slice walks the slot
        // its index names.
        try self.awaitHandoffRoom();
        self.selectResidual();
        if (stageIsFirst(self.state.scope)) {
            switch (self.weights) {
                .fixture => try self.loadEmbedding(ids, tokens),
                .loaded => |loaded| try self.loadEmbeddingLoaded(
                    loaded,
                    try self.embedIds(ids),
                    tokens,
                ),
            }
        } else {
            // A stage past the first has no embedding to gather: the residual it
            // starts from is the previous stage's, and it arrives here.
            try self.receiveResidual(tokens);
        }
        self.timings.embed_ns += timer.lap();
        try self.forwardLayers(ids, tokens, past);
        if (self.stage) |*joined| {
            if (joined.rank > 0 and joined.depth >= 2) {
                // This slice's last kernel is enqueued: the incoming copy that
                // landed into its slot is spent, so retire it and record the
                // slice-done edge a later prefetch into the slot waits on. The
                // retire waits on the copy's event only, never the compute
                // stream's tail.
                try retireIncoming(joined, joined.slice + 1, true);
                const done = joined.slice_done orelse
                    return error.StageCopyEventsMissing;
                try done[joined.slotOf(joined.slice)].record(joined.stream);
            } else {
                assert(joined.rank == 0 or joined.depth < 2);
            }
        }
        self.state.length = past + tokens;
        assert(self.state.length == past + tokens);
        // The rows the slice left in `state.hyper`: what a draft seed may name.
        self.last_rows = tokens;
        // One slice of the pipeline consumed. Every stage counts the same slices
        // in the same order, so this counter is what makes `slice % depth` name
        // one residual buffer on both sides of every edge.
        if (self.stage) |*joined| joined.slice +%= 1;
    }

    /// Gathers the embedding rows and repeats them into every residual stream.
    fn loadEmbedding(self: *Model, ids: []const i64, tokens: u32) !void {
        assert(ids.len == tokens);
        self.cost_family.setPhase(.inputs);
        assert(self.embed_host.len >= tokens * self.config.hidden_size);

        const hidden: usize = self.config.hidden_size;
        const hyper: usize = self.config.hyper_size();
        const streams: usize = self.config.hc_count;
        for (ids, 0..) |id, token| {
            assert(id >= 0);
            assert(id < self.config.vocab_size);
            const row = self.fixture().embed_tokens[@as(usize, @intCast(id)) * hidden ..][0..hidden];
            @memcpy(self.embed_host[token * hidden ..][0..hidden], row);
        }
        for (0..tokens) |token| {
            for (0..streams) |stream| {
                const target = token * hyper + stream * hidden;
                @memcpy(
                    self.hyper_host[target..][0..hidden],
                    self.embed_host[token * hidden ..][0..hidden],
                );
            }
        }
        try self.state.uploadF32(
            &self.state.hyper,
            self.hyper_host[0 .. tokens * hyper],
        );
        assert(self.hyper_host.len >= tokens * hyper);
    }

    /// Walks the plan: the layers in scope, the boundary this stage produces,
    /// then the final mixer - the last two only on the stages that own them.
    ///
    /// The scope is the layer split's range and, for every other deployment, the
    /// whole model: `stageIsLast` is then true and this is the body it always
    /// was.
    fn forwardLayers(self: *Model, ids: []const i64, tokens: u32, past: u32) !void {
        assert(ids.len == tokens);
        assert(tokens > 0);

        try self.forwardLayerWalk(ids, tokens, past);
        // A stage that is not the last hands its residual on **before** the
        // mixer, because the mixer is the last stage's consumer of it.
        if (!stageIsLast(self.state.scope, self.config.num_hidden_layers)) {
            try self.sendResidual(tokens);
        } else {
            try self.forwardMixer(tokens);
        }
        assert(self.state.hyper.bytes > 0);
    }

    /// The decoder-layer walk every forward shares: each layer in plan order,
    /// then the guard check.
    ///
    /// The walk's bound is the state's scope, which is every layer on the tiny
    /// path (`Scope.all`) and the layers a loaded model reserved caches for.
    /// A loaded layer outside the scope is `error.LayerNotCached` from
    /// `forwardLayer`, not a read of unallocated state.
    fn forwardLayerWalk(
        self: *Model,
        ids: []const i64,
        tokens: u32,
        past: u32,
    ) !void {
        assert(ids.len == tokens);
        assert(tokens > 0);
        assert(self.state.scope.count() > 0);

        try self.uploadPositions(tokens, past);
        self.beginRouteStats(tokens);
        errdefer {
            self.route_stats.walk_active = false;
            self.route_stats.steps_recorded = 0;
            self.route_stats.history_available = 0;
        }
        if (self.check_layers) {
            try self.beginFiniteness();
        } else {
            assert(!self.check_layers);
        }
        // A `k + 1`-row verify runs the recurrent rule a token at a time: the
        // gate is the decode form's row bound, not `tokens == 1`, so a
        // speculative verify and the single-token steps it stands in for take
        // the same arithmetic (I-058 scope item 4).
        const recurrent_form = past > 0 and self.decodeForm(tokens);
        var owned: [placement.layer_count]u32 = undefined;
        for (self.state.scope.layers(&owned)) |index| {
            // The hop's next slice may have been published while the previous
            // layer ran; issuing its copy here, between layers, is what lets
            // it move on the copy stream beside this slice's compute.
            try self.pumpIncomingHop();
            // The family table's row for this layer (`INFERNO_LAYER_COST`'s
            // per-family half): the launches below are filed under this layer
            // and the phase each block names, and everything outside the walk is
            // the table's `outside` row.
            self.cost_family.beginLayer(@intCast(index));
            // The layer's whole cost, lap-timed here so `total - moe -
            // attention` is the hyper-connections, injection and norms rather
            // than an unattributed remainder of the forward. The timestamp is
            // only taken when the table is asked for (`INFERNO_LAYER_COST`).
            const layer_start = if (self.cost.enabled)
                std.time.nanoTimestamp()
            else
                0;
            const recorded = try self.forwardLayer(
                @intCast(index),
                ids,
                tokens,
                past,
                recurrent_form,
                self.check_layers,
            );
            // The layer's finiteness reduction ran inside its second injection:
            // the injection's grid covers the whole residual, so the scan the
            // walk used to launch after every layer is that kernel's tail.
            assert(!self.check_layers or recorded);
            if (self.cost.enabled) {
                const elapsed = std.time.nanoTimestamp() - layer_start;
                assert(elapsed >= 0);
                self.cost.total_ns[index] += @intCast(elapsed);
            } else {
                assert(!self.cost.enabled);
            }
            // Debug only (`INFERNO_GUARD_BANDS`): a kernel that wrote past an
            // allocation tears that allocation's canary, and the first layer
            // to do it names the buffer instead of corrupting a later one.
            if (guards.enabled()) {
                try self.state.verifyGuards();
            } else {
                assert(!guards.enabled());
            }
        }
        self.cost_family.endLayerWalk();
        self.route_stats.walk_active = false;
        // A completed single-token walk is one more age of history; a prefill
        // is per-token and cannot serve that role.
        if (self.route_stats.enabled and tokens == 1) {
            self.route_stats.steps_recorded = @min(
                self.route_stats.steps_recorded + 1,
                route_lag_max,
            );
        }
        if (self.check_layers) {
            try self.finishFiniteness();
        } else {
            assert(!self.check_layers);
        }
    }

    /// Joins this model to the other stages of a layer split, or leaves them.
    ///
    /// A layer split's rank runs its own layers and hands the residual on; the
    /// stage is what says which rank this is and where the four ranks' residual
    /// rings live. Attaching one to a model whose scope is the whole model would
    /// make `stageIsLast` true everywhere and the handoff dead code, so the two
    /// are checked against each other here instead of trusted.
    ///
    /// **The depth is checked three ways, because a disagreement is silent.** The
    /// ring's slot index is `slice % depth` on both sides of every edge, so a
    /// stage whose depth differs from its neighbours' would read another slice's
    /// residual and produce a plausible wrong answer; and a stage whose depth
    /// differs from its own state's ring would read past the buffers the
    /// reservation paid for. Both are refused here.
    pub fn attachStage(self: *Model, stage: Stage) !void {
        assert(stage.rank < placement.rank_count);
        assert(self.state.scope.count() > 0);
        assert(self.stage == null);

        const layers = self.config.num_hidden_layers;
        const range = placement.layersOf(stage.rank);
        // The stage's scope is the placement's own spelling of this rank's
        // layers, with no second run: `layersOf` names the first run, and the
        // split's tables still place one contiguous run a rank.
        if (!self.state.scope.set.isSingleRun(range)) {
            return error.StageScopeMismatch;
        } else {
            assert(self.state.scope.set.isSingleRun(range));
        }
        if (stage.depth != self.state.hop_depth) {
            return error.StageDepthMismatch;
        } else {
            assert(stage.depth == self.state.hop_depth);
        }
        // Every edge this rank touches must carry the same depth, because the
        // slot a slice occupies is one number on both sides of the edge.
        for (0..stage.gates.len) |edge| {
            if (stage.gates[edge].depth != stage.depth) {
                return error.StageDepthMismatch;
            } else {
                assert(stage.gates[edge].depth == stage.depth);
            }
        }
        // The overlapped hop needs its copy queue and its per-slot events; the
        // single-buffer hop and rank 0 (which only publishes) must not carry
        // them, because a copy stream with no receiver is a queue nothing
        // drains and a depth-1 slice has nowhere to prefetch to.
        const overlapped = stage.depth >= 2 and stage.rank > 0;
        if (overlapped) {
            if (stage.copy_stream == null or stage.copy_done == null or
                stage.slice_done == null)
            {
                return error.StageCopyEventsMissing;
            } else {
                assert(stage.copy_stream != null);
            }
        } else {
            if (stage.copy_stream != null or stage.copy_done != null or
                stage.slice_done != null or stage.issued != 0)
            {
                return error.StageCopyEventsMissing;
            } else {
                assert(stage.copy_stream == null and stage.issued == 0);
            }
        }
        // The ranges tile [0, layers), so "the last range" is the last stage; a
        // deployment whose last stage is not the one that owns `lm_head` would
        // hand the residual to nobody.
        assert(stageIsLast(self.state.scope, layers) ==
            (stage.rank + 1 == placement.rank_count));
        // Every slot of every leg must hold a whole walk's residual, and this
        // rank's own legs must be this rank's ring: a peer's slot is read over
        // P2P at the same index, so a short one is a read past the end.
        const moved = @as(u64, self.state.tokens_max) *
            self.config.hyper_size() * @sizeOf(f32);
        var slot: u32 = 0;
        while (slot < stage.depth) : (slot += 1) {
            for (stage.legs, 0..) |leg, index| {
                const residual = leg.residual(slot);
                if (residual.bytes < moved) return error.handoff_buffer_too_small;
                if (index == @as(usize, stage.rank)) {
                    // This rank's leg must be this rank's own ring slot: the peer
                    // copies out of exactly the buffer this stage walks.
                    if (residual.pointer != self.state.hyper_ring[slot].pointer) {
                        return error.StageScopeMismatch;
                    } else {
                        assert(residual.pointer == self.state.hyper_ring[slot].pointer);
                    }
                }
            }
        }
        self.stage = stage;
    }

    /// Waits until the ring has a slot free to be written: fewer than `depth`
    /// slices published and not yet copied.
    ///
    /// It is the first thing a slice does on a rank with a downstream edge, and
    /// it is the pipeline's **depth**: at `depth = 1` it waits for the previous
    /// slice's copy, which is what held the first cut to one slice of lookahead;
    /// at `depth = N` it returns at once while the consumer is within `N` slices,
    /// so the stages overlap `N` deep. The wait is timed into `hop_wait_ns`, which
    /// is the number that says whether the depth is being used.
    fn awaitHandoffRoom(self: *Model) !void {
        const stage = if (self.stage) |*joined| joined else return;
        assert(stage.rank < placement.rank_count);

        if (stage.rank + 1 == placement.rank_count) {
            assert(stage.gates[stage.rank].quiescent());
            return;
        }
        // Always through the mutex, and always timed: at `depth = 1` this is the
        // landed `awaitCopied` (every published slice copied), and at `depth = N`
        // it returns at once while the consumer is within `N` slices. Reading the
        // counters outside the lock to skip a cheap call would be a data race
        // between stages for a microsecond of a four-second slice.
        const gate = &stage.gates[stage.rank];
        var timer = try std.time.Timer.start();
        try gate.awaitRoom();
        self.timings.hop_wait_ns += timer.read();
    }

    /// Sets `state.hyper` to this slice's ring slot.
    ///
    /// The forward reads and writes **one** residual buffer, as it always did;
    /// which one is the only thing a ring changes. Slice `k` uses slot
    /// `k % depth`, so the slot names the same residual for the producer that
    /// published it and the consumer that copies it - and with `depth = 1` this
    /// is `hyper_ring[0]`, the buffer the state has always walked, so every
    /// deployment that is not a pipelined layer split takes this as a no-op.
    fn selectResidual(self: *Model) void {
        const stage = if (self.stage) |*joined| joined else return;
        assert(stage.depth == self.state.hop_depth);

        const slot = self.state.residualForSlice(stage.slice);
        assert(slot.pointer != 0);
        assert(slot.bytes >= self.state.hyper.bytes);
        self.state.hyper = slot;
    }

    /// Takes the previous stage's residual into this rank's `state.hyper`.
    ///
    /// The receiver **pulls**: the producer's buffer is peer memory, so the copy
    /// is one `cuMemcpyPeerAsync` issued in this rank's context once the
    /// producer has published the slice. Pushing would need a second device
    /// buffer and would save nothing - one boundary moves the same bytes either
    /// way and at most one edge is in flight at a time.
    ///
    /// **At depth 1 the copy is on the compute stream and the host waits for
    /// it**, which is the single-buffer hop. **At depth ≥ 2 it is overlapped**:
    /// the pump issued it during the previous slice on `copy_stream`, and here
    /// the compute stream is only *ordered* behind it with an event wait - the
    /// host never waits for the DMA. If the pump did not get there first (the
    /// producer published late, or this is a forward's first slice) the copy is
    /// issued here, still asynchronously, and the same event wait orders it.
    fn receiveResidual(self: *Model, tokens: u32) !void {
        const stage = if (self.stage) |*joined| joined else return error.LayerSplitStageMissing;
        assert(stage.rank > 0);
        const gate = &stage.gates[stage.rank - 1];
        const slot = stage.slotOf(stage.slice);
        const source = stage.legs[stage.rank - 1].residual(slot);
        const own = stage.legs[stage.rank].residual(slot);
        const moved = stage.bytes(tokens, self.config.hyper_size());
        if (own.bytes < moved) return error.handoff_buffer_too_small;
        // The ring has already rotated this stage's `hyper` to `slot`.
        assert(own.pointer == self.state.hyper.pointer);
        if (stage.depth >= 2) {
            // A pump may have prefetched this slice during the previous one and
            // retired it once it landed, so `copied` is `slice` or one ahead -
            // never behind, because the previous slice's end retired through
            // `slice`. `issued` is `slice` (not prefetched) or `slice + 1`.
            assert(gate.copied >= stage.slice and gate.copied <= stage.slice + 1);
            assert(stage.issued <= stage.slice or stage.issued == stage.slice + 1);
            if (stage.issued == stage.slice) {
                assert(gate.copied == stage.slice);
                var wait = try std.time.Timer.start();
                try gate.awaitPublished();
                self.timings.hop_wait_ns += wait.read();
                try self.issueIncomingCopy(stage, stage.slice, tokens);
            } else {
                assert(stage.issued == stage.slice + 1);
            }
            // The first kernel of this slice reads the copied residual; the
            // event wait puts it after the copy without a host round trip.
            const done = stage.copy_done orelse return error.StageCopyEventsMissing;
            try stage.stream.wait_event(&done[slot]);
            assert(self.state.hyper.bytes > 0);
            return;
        }
        // Depth 1 retires each copy before the next slice starts, so the edge's
        // counters are exactly this stage's slice count: this stage is about to
        // copy slice `slice`, and a mismatch means the two stages disagree
        // about which slice is in flight.
        assert(gate.copied == stage.slice);
        var wait = try std.time.Timer.start();
        try gate.awaitPublished();
        self.timings.hop_wait_ns += wait.read();
        // The copy and its drain are the hop's **moving** cost; the wait above
        // and the producer's will be `hop_wait_ns`. The two are disjoint, so
        // `handoff_ns + hop_wait_ns` is the hop and `elapsed` minus that is the
        // stage's own compute.
        var timer = try std.time.Timer.start();
        try cuda_context.Stream.copy_peer(
            stage.stream,
            &own,
            stage.legs[stage.rank].context,
            &source,
            stage.legs[stage.rank - 1].context,
            moved,
        );
        try stage.stream.synchronize();
        try gate.markCopied();
        self.timings.handoff_ns += timer.read();
        assert(self.state.hyper.bytes > 0);
    }

    /// Retires incoming copies through `target`: `gates[rank - 1].copied`
    /// reaches `target` as each slice's copy-done event completes.
    ///
    /// `markCopied` asserts the copy out of the producer's slot has landed, so
    /// the event is the only fact this waits for. `block` names whether a copy
    /// that has not landed yet is waited for (`true`) or left for a later pump
    /// (`false`).
    fn retireIncoming(stage: *Stage, target: u32, block: bool) !void {
        assert(stage.rank > 0);
        assert(stage.rank < placement.rank_count);
        assert(stage.depth >= 2);
        const done = stage.copy_done orelse return error.StageCopyEventsMissing;
        const gate = &stage.gates[stage.rank - 1];
        assert(gate.copied <= stage.issued);
        assert(stage.issued <= gate.published);
        while (gate.copied < target) {
            assert(gate.copied < stage.issued);
            const event = &done[stage.slotOf(gate.copied)];
            if (block) {
                try event.synchronize();
            } else if (!try event.completed()) {
                break;
            }
            try gate.markCopied();
        }
        assert(gate.copied <= stage.issued);
        if (block) {
            // A prefetch of the following slice may already have landed and
            // been retired, so the counter is at or past the target.
            assert(gate.copied >= target);
        } else {
            assert(gate.copied <= target);
        }
    }

    /// Enqueues slice `index`'s incoming peer copy on `copy_stream` and records
    /// the slot's copy-done event; `index` is the slice `issued` counts next.
    ///
    /// The source is the producer's slot `index % depth`, which its publish has
    /// synchronized. The destination is this rank's own slot `index % depth`;
    /// when that slot was used by slice `index - depth`, the copy waits on the
    /// slot's `slice_done` event so it cannot overwrite a residual the device
    /// is still reading.
    fn issueIncomingCopy(self: *Model, stage: *Stage, index: u32, tokens: u32) !void {
        assert(stage.rank > 0);
        assert(stage.rank < placement.rank_count);
        assert(stage.depth >= 2);
        assert(tokens > 0);
        assert(index == stage.issued);
        const copy_stream = stage.copy_stream orelse return error.StageCopyEventsMissing;
        const done = stage.copy_done orelse return error.StageCopyEventsMissing;
        const compute_done = stage.slice_done orelse return error.StageCopyEventsMissing;
        const slot = stage.slotOf(index);
        const source = stage.legs[stage.rank - 1].residual(slot);
        const own = stage.legs[stage.rank].residual(slot);
        const moved = stage.bytes(tokens, self.config.hyper_size());
        if (own.bytes < moved) return error.handoff_buffer_too_small;
        // This rank's own leg is its ring: the slot copied into is the slot the
        // slice will walk, not a second buffer under the same name.
        assert(own.pointer == self.state.hyper_ring[slot].pointer);
        var timer = try std.time.Timer.start();
        if (index >= stage.depth) {
            // The slot's previous slice has to have finished reading it.
            try copy_stream.wait_event(&compute_done[slot]);
        } else {
            assert(index < stage.depth);
        }
        try cuda_context.Stream.copy_peer(
            copy_stream,
            &own,
            stage.legs[stage.rank].context,
            &source,
            stage.legs[stage.rank - 1].context,
            moved,
        );
        try done[slot].record(copy_stream);
        stage.issued = index + 1;
        // The host time this rank spent issuing the hop; the bytes move on the
        // copy stream, and the compute stream's event wait is what pays any
        // part of the copy that did not hide.
        self.timings.handoff_ns += timer.read();
        assert(stage.issued == index + 1);
    }

    /// Issues the next slice's incoming copy as soon as the producer has
    /// published it, and retires copies that have landed. Called between the
    /// layers of a walk: the copy then runs on `copy_stream` beside this
    /// slice's compute instead of between two slices, and every ordering edge
    /// is an event on the streams, never a host wait on the DMA.
    ///
    /// **An interior rank's ring slot is also its outgoing copy's source**, so
    /// the prefetch must leave the slot alone until the downstream stage has
    /// finished copying the slice that used it before (`next - depth`). The
    /// blocking `awaitHandoffRoom` at the top of a slice gives exactly that
    /// bound for the fallback path (`copied >= slice - depth + 1`); a prefetch
    /// runs one slice earlier, where the room test only bounds the outgoing
    /// edge to a deeper slice, so the check is made here and a slot still
    /// being read is retried at the next layer instead of blocking the walk.
    fn pumpIncomingHop(self: *Model) !void {
        const stage = if (self.stage) |*joined| joined else return;
        if (stage.rank == 0 or stage.depth < 2) return;
        assert(stage.rank < placement.rank_count);
        assert(stage.depth <= placement.hop_depth_max);
        if (stage.next_tokens == 0) return;
        const gate = &stage.gates[stage.rank - 1];
        try retireIncoming(stage, stage.issued, false);
        if (stage.issued != stage.slice + 1) return;
        const next = stage.slice + 1;
        if (!gate.isPublished(next)) return;
        if (stage.rank + 1 < placement.rank_count and next >= stage.depth) {
            // The slot `next % depth` last carried slice `next - depth` on this
            // rank's outgoing edge; the last stage has no outgoing edge.
            const need = next - stage.depth + 1;
            if (!stage.gates[stage.rank].copiedAtLeast(need)) return;
        } else {
            assert(stage.rank + 1 == placement.rank_count or next < stage.depth);
        }
        try self.issueIncomingCopy(stage, next, stage.next_tokens);
        assert(stage.issued == next + 1);
    }

    /// Hands this slice's residual to the next stage, and returns without
    /// waiting for it: the copy is the **consumer's**, so this rank is free to
    /// start the next slice's layers. That is the overlap - it is the difference
    /// between a serial chain of four stages and a four-deep pipeline - and the
    /// only thing that bounds it is `awaitHandoffRoom`, which stops the producer
    /// `depth` slices ahead of the consumer.
    fn sendResidual(self: *Model, tokens: u32) !void {
        const stage = if (self.stage) |*joined| joined else return error.LayerSplitStageMissing;
        assert(stage.rank + 1 < placement.rank_count);
        const moved = stage.bytes(tokens, self.config.hyper_size());
        const slot = stage.slotOf(stage.slice);
        const own = stage.legs[stage.rank].residual(slot);
        if (own.bytes < moved) {
            return error.handoff_buffer_too_small;
        }
        // The ring has already rotated this stage's `hyper` to `slot`, and the
        // consumer copies out of exactly that buffer.
        assert(own.pointer == self.state.hyper.pointer);
        assert(stage.gates[stage.rank].published == stage.slice);
        var timer = try std.time.Timer.start();
        // The write must be complete before the consumer reads it.
        try stage.stream.synchronize();
        try stage.gates[stage.rank].publish();
        self.timings.handoff_ns += timer.read();
    }

    /// Whether layer `index`'s residual was entirely finite in the last walk
    /// that ran the guard.
    fn layerFinite(self: *const Model, index: u32) bool {
        assert(index < 64);

        return self.layer_finite & (@as(u64, 1) << @intCast(index)) != 0;
    }

    /// The layers this state walks, as the mask's initial value.
    ///
    /// Run 0 covers the whole scope for every split that ships (run 1 is empty
    /// until per-layer placement populates it), so the mask is one contiguous
    /// bit window; a two-run scope would need a bit per run and fails loudly
    /// here rather than silently dropping a run's bits.
    fn scopeMask(self: *const Model) u64 {
        const scope = self.state.scope;
        assert(scope.count() > 0);
        assert(scope.count() < 64);
        assert(scope.set.runs[1].count == 0);

        return ((@as(u64, 1) << @intCast(scope.count())) - 1) << @intCast(scope.first());
    }

    /// Seeds the device mask with every layer in scope set, so a layer's
    /// reduction only ever clears its own bit and a bit nobody cleared means
    /// "finite". One 8-byte host-to-device copy per forward, issued while the
    /// queue holds nothing but this forward's embedding.
    fn beginFiniteness(self: *Model) !void {
        assert(self.check_layers);
        assert(self.finite_mask.bytes >= @sizeOf(u64));

        const mask: u64 = self.scopeMask();
        try self.state.uploadRawAt(
            &self.finite_mask,
            std.mem.asBytes(&mask)[0..8],
            .finite_mask_seed,
        );
    }

    /// Launches one layer's finiteness reduction over `source`: one kernel, no
    /// host sync, and the mask stays on the device until `finishFiniteness`.
    ///
    /// `source` is the multi-stream residual `inject` writes, so a layer that
    /// produced a NaN or an infinity is named by its own bit rather than 40
    /// layers later in the logits. The residual is 40 KB per token; a
    /// device-to-host copy of it per layer was 48 round-trips per token and the
    /// largest attributable non-compute term in the decode step, which is why
    /// the reduction runs where the values are.
    fn recordLayerFiniteness(
        self: *Model,
        index: u32,
        tokens: u32,
        source: cuda_context.DeviceBuffer,
    ) !void {
        assert(self.check_layers);
        assert(index < 64);
        assert(tokens > 0);
        assert(self.finite_mask.bytes >= @sizeOf(u64));

        const values: u32 = @intCast(@as(usize, tokens) * self.config.hyper_size());
        assert(source.bytes >= @as(u64, tokens) * self.config.hyper_size() * 4);
        try glue.launchRecordFinite(
            &self.glue_kernels,
            self.ple.stream.handle,
            source.pointer,
            values,
            self.finite_mask.pointer,
            index,
        );
    }

    /// Reads the mask back once and records it: the walk's one host round trip
    /// for the guard, where there used to be one per layer.
    ///
    /// A layer whose bit is clear refuses the forward **and names the layer**
    /// (`error.NonFiniteLayer`), because a guard that only sets a bit in a
    /// report does not stop the walk that is already 40 layers past the fault.
    fn finishFiniteness(self: *Model) !void {
        assert(self.check_layers);
        assert(self.finite_mask.bytes >= @sizeOf(u64));

        // **The end-of-step route status read.** A speculative step's resolver
        // leaves one status record per local layer past the finiteness word in
        // the same page (`route_status_offset_bytes` for the one-row records,
        // `route_rows_status_offset_bytes` for the rows records), so this copy
        // returns the mask word and every layer's record together: one copy
        // and the same barrier, no second drain. Every other step reads the
        // 8-byte word it always did.
        const route: ?RouteProvider = if (self.route_spec_active)
            self.route_spec_route
        else
            null;
        var page: [@intCast(finite_mask_page_bytes)]u8 align(8) = undefined;
        const top_k: u32 = self.config.num_experts_per_tok;
        const bytes: usize = if (route) |r| blk: {
            assert(r.layers <= placement.layer_count);
            if (self.route_spec_tokens == 1) {
                assert(route_status_offset_bytes +
                    @as(u64, r.layers) * route_status_stride_bytes <=
                    self.finite_mask.bytes);
                assert(1 + top_k <= route_status_stride_words);
                break :blk @intCast(route_status_offset_bytes +
                    @as(u64, r.layers) * route_status_stride_bytes);
            }
            assert(self.route_spec_tokens > 1 and
                self.route_spec_tokens <= moe.dense_row_rows_max);
            assert((@as(u64, 2) +
                @as(u64, self.route_spec_tokens) * top_k) *
                @sizeOf(u32) <= route_rows_status_stride_bytes);
            assert(route_rows_status_offset_bytes +
                @as(u64, r.layers) * route_rows_status_stride_bytes <=
                self.finite_mask.bytes);
            break :blk @intCast(route_rows_status_offset_bytes +
                @as(u64, r.layers) * route_rows_status_stride_bytes);
        } else @sizeOf(u64);
        try self.state.downloadRawAt(
            &self.finite_mask,
            page[0..bytes],
            .finite_mask_read,
        );
        var mask: u64 = 0;
        @memcpy(std.mem.asBytes(&mask), page[0..@sizeOf(u64)]);
        self.layer_finite = mask & self.scopeMask();
        if (self.firstNonFiniteLayer()) |layer| {
            std.debug.print(
                "forward: layer {d} is not finite; the walk stops here\n",
                .{layer},
            );
            return error.NonFiniteLayer;
        } else {
            assert(self.layer_finite == self.scopeMask());
        }
        if (route) |r| {
            // A speculative walk puts every layer of its scope through the
            // device path (the terms are step-global): the mask must be the
            // whole directory range, because a mixed step would let an eager
            // layer's `prepare` evict a slot a speculative layer read before
            // `bookRouteSpec` recorded its read markers.
            assert(r.layers <= 64);
            assert(self.route_spec_mask ==
                (@as(u64, 1) << @intCast(r.layers)) - 1);
            try self.readRouteSpecStatus(r, page[0..bytes]);
        }
    }

    /// Reads every speculative layer's status record from the mask page and
    /// stores the slots `bookRouteSpec` will book; sets `route_spec_miss` when
    /// any layer recorded a miss. The one-row form parses the 80-byte records
    /// at `route_status_offset_bytes`; the rows form parses the 640-byte
    /// records at `route_rows_status_offset_bytes` (`miss_flag`, `distinct`,
    /// then the distinct experts' slots ascending).
    ///
    /// **Nothing is booked here.** A miss on any rank voids the token on every
    /// rank (the residual chain makes a miss on stage r wrong from r onward),
    /// so a rank that did not itself miss must not book the void attempt - its
    /// eager rerun books the same layer again. Booking therefore waits for
    /// `bookRouteSpec` at the agreement point.
    fn readRouteSpecStatus(
        self: *Model,
        route: RouteProvider,
        page: []const u8,
    ) !void {
        assert(route.layers > 0 and route.layers <= placement.layer_count);
        const top_k: u32 = self.config.num_experts_per_tok;
        assert(top_k > 0 and top_k <= moe.route_resolve_max_topk);
        const words: [*]const u32 = @ptrCast(@alignCast(page.ptr));
        var any_miss = false;
        if (self.route_spec_tokens == 1) {
            assert(1 + top_k <= route_status_stride_words);
            assert(page.len >= @as(usize, @intCast(route_status_offset_bytes)) +
                @as(usize, route.layers) * route_status_stride_bytes);
            const base: usize = @intCast(route_status_offset_bytes / @sizeOf(u32));
            const stride: usize = route_status_stride_words;
            for (0..route.layers) |local| {
                if (self.route_spec_mask & (@as(u64, 1) << @intCast(local)) == 0) continue;
                const at = base + local * stride;
                if (words[at] != 0) {
                    any_miss = true;
                    continue;
                }
                const slot_base: usize = @as(usize, local) * route_rows_slots_max;
                const stored = self.route_spec_slots[slot_base..][0..top_k];
                @memcpy(stored, words[at + 1 ..][0..top_k]);
                self.route_spec_slot_counts[local] = top_k;
            }
        } else {
            assert(self.route_spec_tokens > 1 and
                self.route_spec_tokens <= moe.dense_row_rows_max);
            const pairs: usize = @intCast(self.route_spec_tokens * top_k);
            assert(2 + pairs <= route_rows_status_stride_words);
            assert(page.len >=
                @as(usize, @intCast(route_rows_status_offset_bytes)) +
                    @as(usize, route.layers) * route_rows_status_stride_bytes);
            const base: usize = @intCast(route_rows_status_offset_bytes / @sizeOf(u32));
            const stride: usize = route_rows_status_stride_words;
            for (0..route.layers) |local| {
                if (self.route_spec_mask & (@as(u64, 1) << @intCast(local)) == 0) continue;
                const at = base + local * stride;
                if (words[at] != 0) {
                    any_miss = true;
                    continue;
                }
                const distinct: usize = @intCast(words[at + 1]);
                assert(distinct > 0 and distinct <= pairs);
                const slot_base: usize = @as(usize, local) * route_rows_slots_max;
                const stored = self.route_spec_slots[slot_base..][0..distinct];
                @memcpy(stored, words[at + 2 ..][0..distinct]);
                self.route_spec_slot_counts[local] = @intCast(distinct);
            }
        }
        self.route_spec_miss = any_miss;
    }

    /// Books the speculative walk's layers from the slots `readRouteSpecStatus`
    /// stored - after the step's streams have drained and, in a layer split,
    /// after every rank agreed there was no miss. Calls `resolved` once per
    /// layer in walk order, exactly as A1 did per layer.
    fn bookRouteSpec(self: *Model) !void {
        if (!self.route_spec_attempted) return;
        if (self.route_spec_miss) return;
        if (self.route_spec_mask == 0) return;
        const route = self.route_spec_route orelse
            return error.RouteSpecProviderMissing;
        const user = self.route_spec_user orelse
            return error.RouteSpecProviderMissing;
        const top_k: u32 = self.config.num_experts_per_tok;
        assert(top_k > 0 and top_k <= moe.route_resolve_max_topk);
        for (0..route.layers) |local| {
            if (self.route_spec_mask & (@as(u64, 1) << @intCast(local)) == 0) continue;
            const count: usize = @intCast(self.route_spec_slot_counts[local]);
            assert(count > 0 and count <= route_rows_slots_max);
            if (self.route_spec_tokens == 1) assert(count == top_k);
            const slot_base: usize = @as(usize, local) * route_rows_slots_max;
            const slots = self.route_spec_slots[slot_base..][0..count];
            try route.resolved(
                user,
                route.first_layer + @as(u32, @intCast(local)),
                slots,
            );
        }
    }

    /// Whether this forward runs the A2 route-speculative step: the env
    /// switch, a reserved pre-token snapshot, a single-token step or a
    /// verify's rows whose provider is the device route's exact shape, and the
    /// guard walk that reads the mask page the status records share
    /// (`check_layers`).
    fn routeSpecArmed(self: *Model, tokens: u32) bool {
        if (!self.route_speculative_enabled) return false;
        if (!self.route_spec_armed) return false;
        if (self.route_points == null) return false;
        if (!self.check_layers) return false;
        if (tokens == 0 or tokens > moe.dense_row_rows_max) return false;
        const provider = self.expert_provider orelse return false;
        const top_k: u32 = self.config.num_experts_per_tok;
        return self.routeTermsHold(tokens, provider, top_k);
    }

    /// Updates the A2 policy after the head's cross-rank agreement.
    /// `attempted` distinguishes a speculative outcome from an eager
    /// observation; `miss` is the any-rank answer for layer split and the
    /// local answer for a single-rank model. Decode and verify rows share the
    /// same arming state and observation window.
    fn updateRouteSpecPolicy(self: *Model, attempted: bool, miss: bool) void {
        assert(self.route_policy_step);
        assert(self.route_points != null);
        assert(self.route_speculative_enabled);
        if (attempted) {
            self.route_spec_armed = !miss;
            self.route_eager_hits = 0;
            return;
        }
        if (miss) {
            self.route_spec_armed = false;
            self.route_eager_hits = 0;
            return;
        }
        if (self.route_spec_armed) {
            self.route_eager_hits = 0;
            return;
        }
        self.route_eager_hits += 1;
        assert(self.route_eager_hits <= route_spec_eager_hits_max);
        if (self.route_eager_hits == route_spec_eager_hits_max) {
            self.route_spec_armed = true;
            self.route_eager_hits = 0;
        }
    }

    /// Copies the pre-token recurrent state into `route_points` row 0, on the
    /// compute stream ahead of the token's own kernels (no sync: stream order
    /// is the ordering). Every owned GDN layer's conv ring and recurrent state,
    /// the PLE conv ring and the host n-gram stream; the KV and indexer rows
    /// are position-addressed and `State.length` is the whole of their rollback.
    fn captureRouteState(self: *Model) !void {
        const points = self.route_points orelse
            return error.RouteSnapshotMissing;
        assert(points.rows >= 1 and points.slot_count > 0);
        const stream = &self.ple.stream;
        if (self.route_snapshot_audit) {
            const start = self.route_snapshot_marks[0] orelse
                return error.SnapshotAuditEventMissing;
            try start.record(stream);
        }
        for (points.slots[0..points.slot_count]) |slot| {
            const cache = self.state.layers[slot.index].gdn orelse {
                assert(false);
                return error.SnapshotLayoutMismatch;
            };
            const conv = points.view(0, slot.conv, slot.conv_bytes);
            try stream.copy_d_to_d(&conv, &cache.conv, cache.conv.bytes);
            const rec = points.view(0, slot.recurrent, slot.recurrent_bytes);
            try stream.copy_d_to_d(&rec, &cache.recurrent, cache.recurrent.bytes);
        }
        if (self.ple_open) {
            const ring = points.pleConvOf(0) orelse
                return error.SnapshotLayoutMismatch;
            try stream.copy_d_to_d(
                &ring,
                &self.ple_block.buffers.conv_state,
                self.ple_block.buffers.conv_state.bytes,
            );
            self.route_saved_id_stream = self.id_stream;
        } else {
            assert(!self.ple_open);
        }
        if (self.route_snapshot_audit) {
            const end = self.route_snapshot_marks[1] orelse
                return error.SnapshotAuditEventMissing;
            try end.record(stream);
            self.route_snapshot_pending = true;
        }
    }

    /// Reads and prints the device span between the audit's two marks around
    /// this forward's capture copies (`INFERNO_ROUTE_SNAPSHOT_AUDIT=1`). The
    /// step's `finishFiniteness` drain already waited the stream out, so the
    /// events are complete by the time `forward` reaches here.
    fn reportRouteSnapshotAudit(self: *Model, tokens: u32) !void {
        assert(self.route_snapshot_audit);
        if (!self.route_snapshot_pending) return;
        const start = self.route_snapshot_marks[0] orelse
            return error.SnapshotAuditEventMissing;
        const end = self.route_snapshot_marks[1] orelse
            return error.SnapshotAuditEventMissing;
        const ns = try cuda_context.Event.elapsed_nanoseconds(&start, &end);
        self.route_snapshot_pending = false;
        std.debug.print(
            "route snapshot audit rank={d} tokens={d} capture_ns={d}\n",
            .{ self.rank, tokens, ns },
        );
    }

    /// Restores the pre-token state the speculative attempt advanced and
    /// re-runs its token (or its verify rows) with the speculative path off, so
    /// the rerun is the eager/A1 path every deployment already trusts.
    ///
    /// The restore copies queue on the compute stream before the rerun's
    /// kernels, so stream order is the ordering and no extra barrier is paid.
    /// `State.length` goes back to the attempt's position: the KV and indexer
    /// rows at that position are overwritten by the rerun, which is the whole
    /// of their rollback (position-addressed rows; the snapshot's own contract).
    fn retryRouteSpec(self: *Model) !void {
        // Every rank that armed the step reruns when the agreement says some
        // rank missed, so `route_spec_miss` may be false here: this rank's own
        // layers may all have hit while a peer's did not.
        assert(self.route_spec_attempted);
        self.route_spec_retried = true;
        const points = self.route_points orelse
            return error.RouteSnapshotMissing;
        assert(points.rows >= 1 and points.slot_count > 0);
        const stream = &self.ple.stream;
        for (points.slots[0..points.slot_count]) |slot| {
            const cache = self.state.layers[slot.index].gdn orelse {
                assert(false);
                return error.SnapshotLayoutMismatch;
            };
            const conv = points.view(0, slot.conv, slot.conv_bytes);
            try stream.copy_d_to_d(&cache.conv, &conv, cache.conv.bytes);
            const rec = points.view(0, slot.recurrent, slot.recurrent_bytes);
            try stream.copy_d_to_d(&cache.recurrent, &rec, cache.recurrent.bytes);
        }
        if (self.ple_open) {
            const ring = points.pleConvOf(0) orelse
                return error.SnapshotLayoutMismatch;
            try stream.copy_d_to_d(
                &self.ple_block.buffers.conv_state,
                &ring,
                self.ple_block.buffers.conv_state.bytes,
            );
            self.id_stream = self.route_saved_id_stream;
        } else {
            assert(!self.ple_open);
        }
        const tokens = self.route_spec_tokens;
        assert(tokens >= 1 and tokens <= moe.dense_row_rows_max);
        self.state.length = self.route_spec_past;
        // The rerun is the non-speculative path: it books its own layers and
        // takes the eager fallback for any layer that still misses.
        self.route_spec_active = false;
        self.route_spec_miss = false;
        try self.forwardSlice(self.route_spec_ids[0..tokens], tokens, 0);
        assert(self.state.length == self.route_spec_past + tokens);
    }

    /// The lowest layer the last guarded walk found non-finite, or null when
    /// every layer in scope was finite. The one spelling of "which layer", so
    /// the refusal and the test cannot disagree.
    fn firstNonFiniteLayer(self: *const Model) ?u32 {
        const scope = self.state.scope;
        assert(scope.count() > 0);

        var owned: [placement.layer_count]u32 = undefined;
        for (scope.layers(&owned)) |index| {
            if (!self.layerFinite(index)) {
                return index;
            }
        }
        return null;
    }

    /// Runs every layer in the scope over a loaded model's bound layers, then
    /// the final mixer, leaving each phase's buffers where `forward` leaves
    /// them. A layer this source did not bind refuses by name
    /// (`error.LayerNotBound`), so a partial bind cannot be mistaken for a
    /// whole stack.
    ///
    /// It is `forward`'s own walk, not a second forward: the embedding is the
    /// loaded gather `forward` would use, the layer walk is
    /// `forwardLayerWalk`, the last mix is `forwardMixer`, and the only phases
    /// it does not reach are the two whole-model ones — PLE (`runPle`) and the
    /// head — which each refuse a loaded source by name.
    pub fn runLoadedLayers(self: *Model, ids: []const i64) !void {
        const loaded = switch (self.weights) {
            .loaded => |source| source,
            .fixture => return error.NotLoaded,
        };
        assert(ids.len > 0);
        assert(ids.len <= self.state.tokens_max);
        self.checkConfigAgrees(loaded);

        const tokens: u32 = @intCast(ids.len);
        try self.loadEmbeddingLoaded(loaded, try self.embedIds(ids), tokens);
        try self.forwardLayers(ids, tokens, 0);
        assert(self.state.scope.count() > 0);
    }

    /// The final mixer alone, over the hyper streams of `ids`'s embedding row:
    /// the gather the walk starts from, then `forwardMixer`, leaving
    /// `state.mixed` for the caller. It is the forward's own last mix, and it is
    /// the entry point `model/loaded.zig` measures against `ref/hc.zig`.
    pub fn runMixerBlock(self: *Model, ids: []const i64) !void {
        const loaded = switch (self.weights) {
            .loaded => |source| source,
            .fixture => return error.NotLoaded,
        };
        assert(ids.len > 0);
        assert(ids.len <= self.state.tokens_max);
        self.checkConfigAgrees(loaded);

        const tokens: u32 = @intCast(ids.len);
        try self.loadEmbeddingLoaded(loaded, try self.embedIds(ids), tokens);
        try self.forwardMixer(tokens);
        assert(self.state.mixed.bytes > 0);
    }

    /// The loaded PLE block alone, over `ids`: the embedding gather the walk
    /// starts from, then `runPle`. The block's own buffers and
    /// `state.hyper` are left where the call leaves them, which is what
    /// `model/loaded.zig` reads to report each phase against `ref/ple.zig`.
    ///
    /// This is the forward's PLE, not a second one: `runPle` is the same call
    /// `forwardLayer` makes.
    pub fn runPleBlock(self: *Model, ids: []const i64) !void {
        assert(ids.len > 0);
        try self.runPleBlockCaptured(ids, null);
    }

    /// `runPleBlock`, with the block's phases copied out as they are produced
    /// (`kernels/ple.zig`'s `Capture`). The block's scratch is lifetime-packed,
    /// so a phase-by-phase comparison cannot download after the run: this is the
    /// hook `model/loaded.zig`'s `measurePle` uses instead.
    pub fn runPleBlockCaptured(
        self: *Model,
        ids: []const i64,
        snapshots: ?*const ple.Capture,
    ) !void {
        assert(ids.len > 0);
        assert(ids.len <= self.state.tokens_max);

        const loaded = switch (self.weights) {
            .loaded => |source| source,
            .fixture => return error.NotLoaded,
        };
        self.checkConfigAgrees(loaded);
        const tokens: u32 = @intCast(ids.len);
        try self.loadEmbeddingLoaded(loaded, try self.embedIds(ids), tokens);
        try self.runPle(ids, tokens, snapshots);
        assert(self.id_stream.count >= tokens);
    }

    /// One forward's ids as the loaded gather takes them.
    fn embedIds(self: *Model, ids: []const i64) ![]const u32 {
        assert(ids.len > 0);
        assert(self.embed_ids.len >= ids.len);

        for (ids, 0..) |id, index| {
            if (id < 0 or id >= self.config.vocab_size) {
                return error.IdOutOfRange;
            } else {
                self.embed_ids[index] = @intCast(id);
            }
        }
        return self.embed_ids[0..ids.len];
    }

    /// Uploads the absolute positions of this forward.
    fn uploadPositions(self: *Model, tokens: u32, past: u32) !void {
        assert(tokens > 0);
        assert(past + tokens <= self.config.max_position_embeddings);

        assert(self.positions_host.len >= tokens);
        for (self.positions_host[0..tokens], 0..) |*slot, index| {
            slot.* = @intCast(past + @as(u32, @intCast(index)));
        }
        try self.state.uploadRawAt(
            &self.state.positions,
            std.mem.sliceAsBytes(self.positions_host[0..tokens]),
            .positions,
        );
        assert(self.state.positions.bytes >= @as(u64, tokens) * 4);
    }

    /// One decoder layer: PLE, hyper-connection + block + injection, twice.
    ///
    /// Returns whether this layer's finiteness reduction ran inside the second
    /// injection (`record_finite` asks for it): the injection's grid covers the
    /// whole residual, so the walk's separate scan is a launch that does not
    /// have to exist.
    fn forwardLayer(
        self: *Model,
        index: u32,
        ids: []const i64,
        tokens: u32,
        past: u32,
        recurrent_form: bool,
        record_finite: bool,
    ) !bool {
        assert(index < self.plan.layer_count);
        assert(ids.len == tokens);

        if (!self.state.hasLayer(index)) {
            return error.LayerNotCached;
        } else {
            assert(self.state.hasLayer(index));
        }
        const gap = self.host_gap.enabled and tokens == 1;
        const layer_start = if (gap) self.host_gap.now() else 0;
        const route_before = if (gap) self.host_gap.route_ns else 0;
        const layer_plan = self.plan.layer(index);
        if (layer_plan.has_ple) {
            try self.runPle(ids, tokens, null);
        } else {
            switch (self.weights) {
                .fixture => assert(self.fixture().layers[index].ple == null),
                .loaded => assert(self.plan.layer(index).has_ple == false),
            }
        }
        try self.hyperMix(index, .attn, tokens, &self.state.stream_in.raw);
        if (self.probe) |probe| {
            try self.capture(
                &self.state.injection,
                probe.attn_injection,
                tokens,
                self.config.hc_count,
            );
        } else {
            assert(self.probe == null);
        }
        // `attnInjectionRidesInOutProj` is the one predicate on both sides: the
        // block's `out_proj` GEMV writes the residual injection when it holds,
        // and the injection launch below is skipped.
        const attn_injection = self.attnInjectionRidesInOutProj(
            index,
            tokens,
            recurrent_form,
        );
        switch (layer_plan.kind) {
            .linear_attention => try self.gdnBlock(
                index,
                tokens,
                recurrent_form,
                self.mixedBf16Ready(tokens),
                attn_injection,
            ),
            .indexed_attention => try self.attentionBlock(
                index,
                tokens,
                past,
                self.mixedBf16Ready(tokens),
                attn_injection,
            ),
        }
        // The `.attn` injection, which also leaves the block's output in f32
        // `stream_out` when the block wrote bf16 (`model_inject_bf16`), so the
        // capture below reads it here rather than before the launch.
        if (attn_injection == null) {
            try self.inject(index, .attn, tokens, null);
        } else {
            assert(attn_injection.?.hidden == self.config.hidden_size);
            assert(self.weights == .loaded);
        }
        if (self.probe) |probe| {
            try self.capture(
                &self.state.stream_out,
                probe.block_out,
                tokens,
                self.config.hidden_size,
            );
        } else {
            assert(self.probe == null);
        }
        if (self.probe) |probe| {
            try self.capture(
                &self.state.hyper,
                probe.hyper_after_attn,
                tokens,
                self.config.hyper_size(),
            );
        } else {
            assert(self.probe == null);
        }
        try self.hyperMix(index, .mlp, tokens, &self.state.stream_in.raw);
        if (self.probe) |probe| {
            try self.capture(
                &self.state.stream_in.raw,
                probe.moe_input,
                tokens,
                self.config.hidden_size,
            );
        } else {
            assert(self.probe == null);
        }
        // The layer's last write is its MoE residual injection, which is also
        // where the walk's finiteness reduction rides when `record_finite` asks.
        const finite: ?glue.FinitenessRecord = if (record_finite) blk: {
            assert(self.check_layers);
            assert(self.finite_mask.bytes >= @sizeOf(u64));
            break :blk .{
                .mask = self.finite_mask.pointer,
                .layer = index,
            };
        } else null;
        // `moeInjectionRidesInCombine` is the one predicate on both sides: the
        // combine this walk launches writes the residual injection when it
        // holds, and the injection launch below is skipped.
        const moe_injection = self.moeInjection(finite);
        assert((moe_injection == null) == !self.moeInjectionRidesInCombine());
        try self.moeBlock(index, tokens, moe_injection);
        // The MoE block's output is whole on every rank (router, shared expert
        // and routed experts are all computed in full), so this injection is
        // not column-sliced. The block before it follows its bound `out_proj`
        // view: a quarter of the hidden rows under TP, whose other columns
        // arrive with the peer gather the loaded path does not wire, or the
        // whole stream in replica mode.
        if (moe_injection == null) {
            assert(finite == null or self.check_layers);
            try self.inject(index, .mlp, tokens, finite);
        } else {
            const record = moe_injection.?;
            assert((record.finite != null) == (finite != null));
            assert(record.finite == null or
                record.finite.?.layer == finite.?.layer);
        }
        if (gap) {
            const waited = self.host_gap.route_ns - route_before;
            const elapsed = self.host_gap.now() - layer_start;
            assert(elapsed >= waited);
            self.host_gap.layer_ns += elapsed - waited;
        } else {
            assert(!gap);
        }
        assert(layer_plan.kind == self.plan.layer(index).kind);
        return record_finite;
    }

    /// Copies one phase buffer of `tokens` rows out of the device, when the
    /// measurement probe asked for it. `width` is the row width the phase
    /// wrote, read from the model's own geometry by the caller.
    fn capture(
        self: *Model,
        buffer: *const cuda_context.DeviceBuffer,
        target: ?[]f32,
        tokens: u32,
        width: u32,
    ) !void {
        assert(tokens > 0);
        assert(width > 0);
        assert(width == self.config.hidden_size or
            width == self.config.hyper_size() or width == self.config.hc_count);
        assert(buffer.bytes >= @as(u64, tokens) * width * 4);

        if (target) |out| {
            const values: usize = @as(usize, tokens) * width;
            if (out.len < values) {
                return error.ProbeTooSmall;
            } else {
                assert(out.len >= values);
            }
            try self.state.downloadF32(buffer, out[0..values]);
        } else {
            // Not requested.
        }
    }

    /// Runs the PLE block: it adds its output into the residual itself.
    ///
    /// **A chunk wider than `ple.run_tile_tokens` is walked in tiles.** The block
    /// is opened for `capacityFor(tokens)` tokens and its scratch is sized for
    /// that capacity, so the forward hands it one tile at a time, at the residual
    /// row that tile starts at (`hyper` is a raw device pointer, so a tile is a
    /// pointer offset and nothing else). The block's conv ring and the id stream
    /// carry across calls - that carry is what the chunked-prefill boundary
    /// already relies on - so a tiled chunk computes what an untiled one would,
    /// and the arena pays 377 MB fixed instead of 184,320 B/token.
    ///
    /// A caller that wants the phases copied out (`snapshots`) gets them for a
    /// **single** tile, so it is refused above one: a capture that silently
    /// covered only the last tile would read as a whole-chunk comparison.
    fn runPle(
        self: *Model,
        ids: []const i64,
        tokens: u32,
        snapshots: ?*const ple.Capture,
    ) !void {
        assert(tokens > 0);
        self.cost_family.setPhase(.ple);
        if (!self.ple_open) {
            return error.PleNotOpen;
        } else {
            assert(self.ple_open);
        }
        assert(self.head_table.head_count == self.config.ngram_heads());
        assert(self.ple_block.capacity_tokens >= @min(tokens, ple.run_tile_tokens));

        const heads: usize = self.config.ngram_heads();
        assert(self.ngram_ids.len >= tokens * heads);
        // **The verify's per-row restore points.** The n-gram stream is host
        // state and the conv ring is the block's, and both advance one token at
        // a time: a `k + 1`-row forward that is capturing them runs the block a
        // row at a time and keeps the stream and the ring after each row, so a
        // rejected round restores row `m` without a re-append. One PLE layer a
        // rank, so this is `k` extra block calls on the verify and nothing on a
        // decode step. **Every row but the last** is captured: a round never
        // rewinds to the last row, whose ring is the one the block leaves in
        // place (`gdn.cu`'s `gdn_decode_reg_state_rows` holds the same rule for
        // the recurrence).
        if (self.row_capture) |points| {
            if (tokens > 1) {
                assert(snapshots == null);
                const conv_bytes = self.ple_block.buffers.conv_state.bytes;
                assert(conv_bytes > 0);
                // **The block runs once over the verify's rows and the shadows
                // come out of that one run.** Walking the rows one at a time
                // called the block `tokens` times, and each call re-read the
                // layer's 65.5 MB of bf16 projection weights from DRAM; the
                // n-gram stream is host state and is still snapshotted row by
                // row, while the conv ring after each row but the last is
                // written by one extra launch inside the block (`ple.cu`'s
                // `ple_conv_shadows`) from the ring the batch started from.
                var row: u32 = 0;
                while (row < tokens) : (row += 1) {
                    const at: usize = @intCast(row);
                    self.id_stream.appendAll(
                        &self.head_table,
                        ids[at .. at + 1],
                        self.ngram_ids[at * heads ..][0..heads],
                    );
                    points.streams[at] = self.id_stream;
                }
                assert(row == tokens);
                const first_shadow = points.pleConvOf(0) orelse
                    return error.SnapshotLayoutMismatch;
                assert(first_shadow.bytes >= conv_bytes);
                const shadows = ple.RowShadow{
                    .base = first_shadow.pointer,
                    .stride_bytes = points.bytesPerRow(),
                };
                try self.ple_block.runCaptured(
                    self.ngram_ids[0 .. @as(usize, tokens) * heads],
                    tokens,
                    self.state.hyper.pointer,
                    self.state.hyper.pointer,
                    null,
                    shadows,
                );
                assert(self.id_stream.count >= tokens);
                return;
            } else {
                assert(tokens == 1);
            }
        }
        self.id_stream.appendAll(
            &self.head_table,
            ids,
            self.ngram_ids[0 .. tokens * heads],
        );
        // One token of the residual is `hyper` f32 columns, and the block adds
        // into it row for row.
        const row_bytes: cuda_driver.DevicePtr = @as(u64, self.config.hyper_size()) *
            @sizeOf(f32);
        const tile: u32 = if (snapshots != null) tokens else ple.run_tile_tokens;
        var start: u32 = 0;
        while (start < tokens) {
            const length: u32 = @min(tile, tokens - start);
            assert(length > 0);
            // A tiled run is inside the block it was opened for by construction
            // (`capacityFor`). A **capture** asks for the whole chunk in one
            // call, so the block's own `BadTokenCount` is what refuses a chunk
            // wider than its capacity - a refusal, not an assertion failure in a
            // path whose only callers are the phase oracles.
            if (snapshots == null) {
                assert(length <= self.ple_block.capacity_tokens);
            }
            const offset: cuda_driver.DevicePtr = @as(u64, start) * row_bytes;
            try self.ple_block.runCaptured(
                self.ngram_ids[@as(usize, start) * heads ..][0 .. @as(usize, length) * heads],
                length,
                self.state.hyper.pointer + offset,
                self.state.hyper.pointer + offset,
                snapshots,
                .{},
            );
            assert(start + length <= tokens);
            start += length;
        }
        assert(start == tokens);
        assert(self.id_stream.count >= tokens);
    }

    /// The hyper-connection mix of the residual into `mixed`, on whichever
    /// weight source the model was opened with.
    ///
    /// One call site, two weight dtypes: the fixture uploads f32, the real
    /// checkpoint stores bf16, and `ew_hyper_mix` is one kernel body for both
    /// (`elementwise.launchHyperMix` / `launchHyperMixBf16`). The final mixer
    /// is the same block with no injection weight and is launched by
    /// `hyperMixFixture` directly, because it is the model's, not a layer's.
    fn hyperMix(
        self: *Model,
        index: u32,
        which: HcBlock,
        tokens: u32,
        mixed: *const cuda_context.DeviceBuffer,
    ) !void {
        which.check();
        self.cost_family.setPhase(.hyper_read);
        assert(index < self.plan.layer_count);
        assert(tokens > 0);

        switch (self.weights) {
            .fixture => {
                const layer = &self.fixture().layers[index];
                const weights = switch (which) {
                    .attn => &layer.attn_hyper,
                    .mlp => &layer.mlp_hyper,
                };
                try self.hyperMixFixture(weights, tokens, mixed);
            },
            .loaded => |loaded| {
                const layer = loaded.layer(index) orelse
                    return error.LayerNotBound;
                // The mixer block's activation cast is folded into the decode
                // split's `up` phase when this launch takes that form
                // (`mixedBf16Ready`), so the `.attn` mix asks for it and the
                // MoE block's f32 input does not.
                try self.hyperMixLoaded(
                    layer,
                    which,
                    tokens,
                    mixed,
                    which == .attn and self.mixedBf16Ready(tokens),
                );
            },
        }
    }

    /// Whether the mixer block's activation cast - `stream_in` f32 into
    /// `stream_bf16` bf16 - has already run inside the hyper-connection mix.
    ///
    /// The decode split of the mix (`ew_hyper_up_bf16`) produces the mixed mean
    /// in one warp's lane 0, so it can write the bf16 word beside the f32 one
    /// for nothing; a prefill's forms write `mixed` only and keep the cast.
    /// "Decode split" is the decode **form**: `decodeForm(tokens)` rows, each a
    /// launch of the one-token split, so a verify's rows carry their bf16 word
    /// too and the cast below stays skipped.
    /// One predicate for the two places that must agree: `hyperMix`, which asks
    /// for the bf16 copy, and the block that would otherwise launch the cast.
    fn mixedBf16Ready(self: *const Model, tokens: u32) bool {
        assert(tokens > 0);
        // The fixture's mix is the f32 form and writes `mixed` alone.
        if (self.weights == .fixture) return false;
        return self.decodeForm(tokens) and self.hc_scratch.pointer != 0;
    }

    /// The fixture's f32 weights through the f32 kernel.
    fn hyperMixFixture(
        self: *Model,
        weights: *const load.HcWeights,
        tokens: u32,
        mixed: *const cuda_context.DeviceBuffer,
    ) !void {
        assert(tokens > 0);
        assert(weights.mix_down.rows == self.config.hc_lowrank);

        const inject_weight = if (weights.inject) |matrix| matrix.data.pointer else 0;
        const injection = if (weights.inject != null)
            self.state.injection.pointer
        else
            0;
        try elementwise.launchHyperMix(
            &self.elementwise_kernels,
            self.ple.stream.handle,
            .{
                .input = self.state.hyper.pointer,
                .norm_weight = weights.norm.pointer,
                .mix_down = weights.mix_down.data.pointer,
                .mix_up = weights.mix_up.data.pointer,
                .inject_weight = inject_weight,
                .mixed = mixed.pointer,
                .injection = injection,
                .mix_down_weights = .f32,
                .mix_up_weights = .f32,
            },
            self.hyperShape(tokens),
            self.config.rms_norm_eps,
        );
    }

    /// The shape one hyper-connection launch covers, from the config alone.
    fn hyperShape(self: *const Model, tokens: u32) elementwise.HyperShape {
        assert(tokens > 0);
        assert(self.config.hc_lowrank > 0);

        return .{
            .tokens = tokens,
            .hidden = self.config.hidden_size,
            .streams = self.config.hc_count,
            .lowrank = self.config.hc_lowrank,
        };
    }

    /// The same block over the checkpoint's bf16 weights, read where they lie.
    /// No f32 copy of the 1.27 GB of hyper-connection weights exists: the only
    /// widening is the kernel's own read.
    fn hyperMixLoaded(
        self: *Model,
        layer: LoadedLayer,
        which: HcBlock,
        tokens: u32,
        mixed: *const cuda_context.DeviceBuffer,
        want_bf16: bool,
    ) !void {
        assert(tokens > 0);
        assert(self.layerIndexOk(layer.index));

        const views = try layerHyperViews(layer, which);
        try self.launchHyperMixLoaded(
            views.weights,
            views.inject,
            tokens,
            mixed,
            want_bf16,
            try self.hyperSingleForLayer(layer.index),
        );
    }

    /// Whether a layer's hyper-connection read runs the one-term block.
    ///
    /// `INFERNO_HYPER_SINGLE` is the global arm (`0`/`off`/`false` = the two-term
    /// kernel everywhere; unset or `1`/`on`/`true` = the shipped one-term
    /// block). Its KLD price is paid per layer read (0.00066 across the 96 reads
    /// measured in `PLAN-quality-perf-2026-12-16` §2) and its wall saving per
    /// launch, so `INFERNO_HYPER_SINGLE_TWO_TERM` is a comma-separated list of
    /// layer indices (0..47) that keep the two-term kernel on both reads of the
    /// layer — the per-layer allocation the quality margin is bought with.
    /// `index == null` is the final mixer, which is not a layer.
    fn hyperSingleForLayer(self: *Model, index: ?u32) !bool {
        _ = self;
        const value = std.posix.getenv("INFERNO_HYPER_SINGLE") orelse "";
        if (std.mem.eql(u8, value, "0") or std.mem.eql(u8, value, "off") or
            std.mem.eql(u8, value, "false")) return false;
        const layer_index = index orelse return true;
        // Shipped default since 2026-12-16: the two-term kernel on layers 0..5.
        // T=66, 100 chunks: KLD 0.05495 (bar 0.05568, 0.00073 inside) against
        // the all-one-term default's 0.05613 (0.00045 outside); 0..11 was
        // 0.05461 (0.00107 inside), so layers 6..11 cost 0.00034 of the margin.
        // The quarter map at T=512 said the rest of the stack is not a gain
        // (12..23 +0.00001, 24..35 +0.00052, 36..47 +0.00030); the env var
        // replaces the default list (an empty value = all one-term).
        const list = std.posix.getenv("INFERNO_HYPER_SINGLE_TWO_TERM") orelse
            return layer_index >= hyper_two_term_default_layers;
        var it = std.mem.tokenizeAny(u8, list, ", ");
        while (it.next()) |token| {
            const listed = std.fmt.parseInt(u32, token, 10) catch continue;
            if (listed == layer_index) return false;
        }
        return true;
    }

    /// One hyper-connection launch over `x` into `mixed`, on whichever mix
    /// format the load left the block's two matrices in.
    ///
    /// `inject` is the block's injection weights, or null for the final mixer,
    /// whose `use_combine` is false: the kernel reads a null pointer as "no
    /// injection" and writes no `state.injection`, so the model's last mix is
    /// this kernel and not a second one.
    fn launchHyperMixLoaded(
        self: *Model,
        weights: HcWeights,
        inject_weights: ?Bf16Matrix,
        tokens: u32,
        mixed: *const cuda_context.DeviceBuffer,
        want_bf16: bool,
        single: bool,
    ) !void {
        assert(tokens > 0);
        assert(tokens <= self.state.tokens_max);
        weights.check(self.config);

        const inject_pointer = if (inject_weights) |matrix| blk: {
            matrix.check();
            if (matrix.rows != self.config.hc_count) {
                return error.LayerNotBound;
            } else {
                assert(matrix.rows == self.config.hc_count);
            }
            break :blk matrix.data.pointer;
        } else 0;
        const injection_pointer = if (inject_weights != null)
            self.state.injection.pointer
        else
            0;
        var tensors = elementwise.HyperTensors{
            .input = self.state.hyper.pointer,
            .norm_weight = weights.norm.data.pointer,
            .mix_down = weights.mix_down.data(),
            .mix_up = weights.mix_up.data(),
            .inject_weight = inject_pointer,
            .mixed = mixed.pointer,
            .injection = injection_pointer,
            // Each matrix is read in its own format: the decode split runs the
            // two weight-carrying phases separately, and `INFERNO_HYPER_HC8`
            // converts the `down` matrices while the `up` matrices stay bf16.
            .mix_down_weights = weights.mix_down.dtype(),
            .mix_up_weights = weights.mix_up.dtype(),
            .mix_down_scales = weights.mix_down.scales(),
            .mix_up_scales = weights.mix_up.scales(),
            // Only the decode split writes the bf16 copy; the forms below
            // refuse a non-zero pointer, so the ask is dropped where the form
            // cannot honour it and `mixedBf16Ready` is what the caller then
            // reads to decide whether its cast is still owed.
            .mixed_bf16 = if (want_bf16 and self.mixedBf16Ready(tokens)) blk: {
                // The bf16 row the blocks' activation cast wrote is the bf16 of
                // `stream_in`, so the copy is only ever asked for on that buffer.
                assert(mixed.pointer == self.state.stream_in.raw.pointer);
                break :blk self.state.stream_bf16.raw.pointer;
            } else 0,
        };
        const shape = self.hyperShape(tokens);
        if (self.mixedBf16Ready(tokens)) {
            // One token is one block in the fused kernel, and that block
            // streams 13 MB of mix weights through a single SM. The split
            // runs the same per-output arithmetic across the output rows; it
            // is bit-identical and this is the decode form's own - a verify's
            // 2..9 rows run it a row at a time, which is why the fused form's
            // 2.30 ms a launch (81 % of a two-row verify, measured) is gone.
            const hyper = @as(u64, self.config.hc_count) * self.config.hidden_size;
            const lowrank: u64 = self.config.hc_lowrank;
            const rows: u64 = tokens;
            assert(self.hc_scratch.bytes >=
                rows * (hyper + lowrank) * @sizeOf(f32));
            try elementwise.launchHyperMixDecodeRows(
                &self.elementwise_kernels,
                self.ple.stream.handle,
                tensors,
                shape,
                self.config.rms_norm_eps,
                .{
                    .normed = self.hc_scratch.pointer,
                    // One `[lowrank]` mix vector per row, past the rows of
                    // `[hyper]` normalised streams.
                    .lowrank = self.hc_scratch.pointer +
                        rows * hyper * @sizeOf(f32),
                },
            );
        } else {
            if (weights.mix_down == .hc8 or weights.mix_up == .hc8) {
                // The prefill forms keep their bf16 kernels and read the two
                // matrices where they lie, so a converted mix is widened into
                // the model's mirror once per launch: the operands are then the
                // hc8 values (rounded once more to bf16, the format's only
                // double rounding) and the prefill arithmetic is the shipped
                // kernel's own.
                try self.widenHyperMixHc8(weights, &tensors);
            }
            // Four block forms, one set of products. The tensor-core form runs
            // `m16n8k16` with f32 accumulate on sixteen tokens per block and is
            // the only one whose arithmetic is not the fused block's own — its
            // operand split reorders each sum, which is why it is measured
            // against the fp32 oracle rather than compared byte for byte. The
            // GEMM form is the same block on FFMA with a 32-row register tile;
            // the tiled form owns eight tokens per block; the fused form is one
            // block per token and is the arm the others are measured against
            // (`INFERNO_HYPER_TILE=0`), exactly as `INFERNO_DEQUANT_PREFILL`
            // keeps the expert path's A/B arm.
            //
            // `INFERNO_HYPER_GEMM` chooses between the two f32 winning forms:
            // unset or `1` is the FFMA GEMM form, `mma` the tensor-core form,
            // and `0` the tiled form it replaced. A chunk the chosen form has no
            // geometry for falls back — `hyperMmaFits` / `hyperGemmFits` refuse
            // any token count that is not a whole number of blocks, so a chunk
            // tail keeps the tiled form.
            if (!hyperTiledEnabled()) {
                try elementwise.launchHyperMixFusedBf16(
                    &self.elementwise_kernels,
                    self.ple.stream.handle,
                    tensors,
                    shape,
                    self.config.rms_norm_eps,
                );
            } else if (hyperFormSetting() == .mma and
                elementwise.hyperMmaPreferred(shape) and
                elementwise.hyperMmaFits(shape))
            {
                try elementwise.launchHyperMixMmaForm(
                    &self.elementwise_kernels,
                    self.ple.stream.handle,
                    tensors,
                    shape,
                    self.config.rms_norm_eps,
                    single,
                );
            } else if (hyperFormSetting() != .tiled and
                elementwise.hyperGemmFits(shape))
            {
                try elementwise.launchHyperMixGemm(
                    &self.elementwise_kernels,
                    self.ple.stream.handle,
                    tensors,
                    shape,
                    self.config.rms_norm_eps,
                );
            } else {
                try elementwise.launchHyperMixBf16(
                    &self.elementwise_kernels,
                    self.ple.stream.handle,
                    tensors,
                    shape,
                    self.config.rms_norm_eps,
                );
            }
        }
    }

    /// Whether the tiled prefill form of the hyper-connection block is used.
    /// On unless `INFERNO_HYPER_TILE=0`, which is the fused form's A/B arm.
    fn hyperTiledEnabled() bool {
        const value = std.posix.getenv("INFERNO_HYPER_TILE") orelse return true;
        return !std.mem.eql(u8, value, "0") and value.len > 0;
    }

    /// Which prefill form of the hyper-connection block `INFERNO_HYPER_GEMM`
    /// names: unset or `mma` the tensor-core form, `1` the FFMA GEMM form it
    /// replaced, and `0` the tiled form before that.
    fn hyperFormSetting() HyperForm {
        const value = std.posix.getenv("INFERNO_HYPER_GEMM") orelse return .mma;
        if (value.len == 0 or std.mem.eql(u8, value, "0")) {
            return .tiled;
        } else {
            assert(value.len > 0);
        }
        if (std.mem.eql(u8, value, "gemm") or std.mem.eql(u8, value, "1")) {
            return .gemm;
        } else {
            assert(!std.mem.eql(u8, value, "gemm"));
        }
        return .mma;
    }

    /// Adds the block output back into every residual stream.
    ///
    /// A block whose output is split over ranks writes only its own columns of
    /// `stream_out`, so the injection is told where they start and how many
    /// there are. The fixture's block writes the whole width.
    fn inject(
        self: *Model,
        index: u32,
        which: HcBlock,
        tokens: u32,
        finite: ?glue.FinitenessRecord,
    ) !void {
        assert(index < self.plan.layer_count);
        assert(tokens > 0);
        self.cost_family.setPhase(.hyper_write);
        which.check();
        assert(self.state.injection.bytes >=
            @as(u64, tokens) * self.config.hc_count * 4);

        // **The block's output is complete in every mode, so the injection
        // covers the whole hidden stream.** The MoE block is whole by
        // construction (router, shared expert and routed experts all run in
        // full on every rank); the block before it is row parallel under
        // `DenseMode.tensor_parallel`, and its `out_proj` split is completed in
        // place by `gather_dense` before this runs. This used to inject only
        // this rank's own `out_proj` rows, which is why a tensor-parallel arena
        // could not inject at all: three quarters of the hidden stream would
        // have been left out of the hyper-connection update.
        assert(which == .attn or which == .mlp);
        const block = BlockColumns{
            .first_row = 0,
            .rows = self.config.hidden_size,
        };
        assert(block.rows > 0);
        // The Gated DeltaNet leaves its output in bf16 (`mixerBlockOutputIsBf16`),
        // so the residual update reads it there rather than from the f32 row a
        // widen launch used to write for this kernel alone.
        if (which == .attn and self.mixerBlockOutputIsBf16(index)) {
            try glue.launchInjectBf16(
                &self.glue_kernels,
                self.ple.stream.handle,
                self.state.gdn_stage_bf16.pointer,
                self.state.injection.pointer,
                self.state.hyper.pointer,
                self.state.stream_out.pointer,
                tokens,
                self.config.hidden_size,
                self.config.hc_count,
                finite,
            );
            return;
        }
        try glue.launchInject(
            &self.glue_kernels,
            self.ple.stream.handle,
            self.state.stream_out.pointer,
            self.state.injection.pointer,
            self.state.hyper.pointer,
            tokens,
            self.config.hidden_size,
            block.first_row,
            block.rows,
            self.config.hc_count,
            finite,
        );
    }

    /// Whether the mixer block of `index` leaves its output in bf16 in
    /// `gdn_stage_bf16` instead of f32 in `stream_out`.
    ///
    /// One predicate for the two places that must agree: `gdnBlockLoaded`, which
    /// then launches no `moe_convert_f32_rows` widen, and `inject`, which reads
    /// the bf16 row itself. It holds when this rank owns the whole hidden
    /// stream (`out_proj` rows == hidden, column 0) - a split `out_proj` is
    /// completed by `gather_dense` in f32 and keeps the widen and the f32
    /// injection. The fixture's blocks are f32 matmuls and never take it.
    fn mixerBlockOutputIsBf16(self: *const Model, index: u32) bool {
        assert(index < self.plan.layer_count);

        const loaded = switch (self.weights) {
            .loaded => |source| source,
            .fixture => return false,
        };
        if (self.plan.layer(index).kind != .linear_attention) return false;
        const layer = loaded.layer(index) orelse return false;
        const out = layer.findTensor(.out_proj) orelse return false;
        if (out.matrix.rows() != self.config.hidden_size) return false;
        if (out.first_row != 0) return false;
        if (self.cluster) |cluster| {
            if (cluster.dense_rows < self.config.hidden_size) return false;
        } else {
            assert(self.cluster == null);
        }
        return true;
    }

    /// The block output's place in the hidden stream.
    const BlockColumns = struct {
        first_row: u32,
        rows: u32,
    };

    /// Whether the MoE block's combine writes the layer's residual injection
    /// itself (`model_moe_combine`'s tail) instead of the walk launching
    /// `model_inject` after it.
    ///
    /// One predicate for the two places that must agree: `moeBlock`, which
    /// hands `moeInjection` to the combine, and `forwardLayer`, which then
    /// launches no `.mlp` injection. It holds for the loaded model's walk: the
    /// combine writes the whole hidden row into `stream_out` and the residual is
    /// the whole stream on every rank (the MoE block is whole by construction -
    /// router, shared expert and routed experts all run in full). The fixture's
    /// combine is the same kernel with no injection asked for, and a phase
    /// harness runs `runLoadedMoe` and `runLoadedInject` as two separate steps,
    /// which is why `runLoadedMoe` passes no record.
    fn moeInjectionRidesInCombine(self: *const Model) bool {
        return switch (self.weights) {
            .loaded => true,
            .fixture => false,
        };
    }

    /// The `.attn` residual injection the block's `out_proj` GEMV writes, or
    /// null when the walk owes `model_inject` after the block.
    ///
    /// One predicate for the two places that must agree: the block's out
    /// projection, which hands this record to the row-batched int8 GEMV's
    /// tail, and `forwardLayer`, which then launches no `.attn` injection. The
    /// tail lives in the thread that already holds the row's product word, so
    /// it costs no launch and no second read of the block's output.
    ///
    /// It holds for the loaded model's **decode step** only, where the shape is
    /// the one the tail addresses: one token through a whole-`hidden` row at
    /// offset 0, an int8 weight, and the row-batched kernel (tokens below a
    /// tile, no tensor-core or fold-free tile selected). Anything else - a
    /// prefill, a split `out_proj`, a BF16 or E4M3 weight, a phase harness that
    /// runs the block and `runLoadedInject` as two steps - keeps the launch.
    fn attnInjectionRidesInOutProj(
        self: *Model,
        index: u32,
        tokens: u32,
        recurrent_form: bool,
    ) ?gemv.RowInjection {
        assert(index < self.plan.layer_count);
        const loaded = switch (self.weights) {
            .loaded => |source| source,
            .fixture => return null,
        };
        if (!recurrent_form) return null;
        if (tokens != 1) return null;
        // One token is below both selection thresholds the int8 family has, so
        // the row-batched kernel is the one the projection picks: a token tile
        // (`tile_tokens`) and either tensor-core tile (`q8_mma_tokens`) are
        // multi-token forms and their own switches cannot reach this shape.
        assert(tokens < gemv.tile_tokens);
        assert(tokens < gemv.q8_mma_tokens);
        assert(!dense_int8.foldfreeEnabled());
        const hidden = self.config.hidden_size;
        const layer = loaded.layer(index) orelse return null;
        const out = layer.findTensor(.out_proj) orelse return null;
        if (out.first_row != 0 or out.matrix.rows() != hidden) return null;
        switch (out.matrix) {
            .q8 => {},
            .bf16, .fp8, .hc8 => return null,
        }
        if (self.cluster) |cluster| {
            if (cluster.dense_rows < hidden) return null;
        } else {
            assert(self.cluster == null);
        }
        const kind = self.plan.layer(index).kind;
        if (kind != .linear_attention and kind != .indexed_attention) {
            return null;
        }
        assert(self.state.injection.bytes >= @as(u64, self.config.hc_count) * 4);
        return .{
            .weights = self.state.injection.pointer,
            .residual = self.state.hyper.pointer,
            // A Gated DeltaNet writes its `out_proj` into the bf16 staging row
            // and needs the f32 widen the injection used to write beside it;
            // the indexed attention's `o_proj` destination is the f32 row.
            .block_f32 = if (kind == .linear_attention)
                self.state.stream_out.pointer
            else
                0,
            .streams = self.config.hc_count,
            .hidden = hidden,
        };
    }

    /// The residual injection record the MoE block's combine writes, or null
    /// when the walk owes `model_inject`.
    fn moeInjection(
        self: *Model,
        finite: ?glue.FinitenessRecord,
    ) ?glue.InjectionRecord {
        if (!self.moeInjectionRidesInCombine()) {
            return null;
        } else {
            assert(self.moeInjectionRidesInCombine());
        }
        assert(self.state.injection.bytes >= @as(u64, self.config.hc_count) * 4);
        return .{
            .weights = self.state.injection.pointer,
            .hyper = self.state.hyper.pointer,
            .streams = self.config.hc_count,
            .finite = finite,
        };
    }

    /// The final mixer before `lm_head`: no injection weights. It is the
    /// model's, not a layer's, so it has its own three bound views rather than
    /// a `LoadedLayer` entry — and it is the same kernel a decoder block's mix
    /// runs, with a null injection pointer.
    fn forwardMixer(self: *Model, tokens: u32) !void {
        assert(tokens > 0);
        assert(tokens <= self.state.tokens_max);
        self.cost_family.setPhase(.hyper_read);

        switch (self.weights) {
            .loaded => |loaded| try self.launchHyperMixLoaded(
                (loaded.mixer orelse return error.NoModelTailOnStage).block(),
                null,
                tokens,
                &self.state.mixed,
                false,
                try self.hyperSingleForLayer(null),
            ),
            .fixture => {
                assert(self.fixture().mixer.inject == null);
                try self.hyperMixFixture(
                    &self.fixture().mixer,
                    tokens,
                    &self.state.mixed,
                );
            },
        }
        assert(self.state.mixed.bytes >= @as(u64, tokens) *
            self.config.hidden_size * 4);
        // The head reads BF16 `stream_bf16`, and the mixer writes f32 `mixed`:
        // this cast is the head's input, once per forward. Without it the head
        // runs on whatever scratch the last decoder layer left in
        // `stream_bf16` — a pre-mixer intermediate. That path is finite,
        // deterministic and has the wrong logit scale by up to ~25x, which is
        // how I-031 found it.
        try glue.launchCastF32Bf16(
            &self.glue_kernels,
            self.ple.stream.handle,
            self.state.mixed.pointer,
            self.state.stream_bf16.raw.pointer,
            tokens * self.config.hidden_size,
        );
    }

    /// `lm_head` and the device-side argmax of the last row.
    ///
    /// The head, dispatching on the weight source's dtype: the tiny fixture's
    /// f32 `lm_head` through the f32 matmul, or the real checkpoint's BF16 row
    /// slice through `gemv_bf16`. One head, one dispatch — the real path's
    /// arithmetic is not beside the forward any more.
    fn forwardHead(self: *Model, tokens: u32) !void {
        assert(tokens > 0);
        // The head is nobody's family in the peer engine's table (it is the
        // mixer's reader, not a decoder block), so it is reported as `other`
        // rather than folded into a family whose cost it is not.
        self.cost_family.setPhase(.other);

        var timer = try std.time.Timer.start();
        switch (self.weights) {
            .loaded => |loaded| {
                try self.forwardHeadBf16(loaded, tokens, self.cluster != null);
                self.timings.head_ns += timer.lap();
                return;
            },
            .fixture => |weights| {
                // The fixture forward writes **a row per token** — no band —
                // so it is bounded by the logits window rather than by the
                // chunk. Its own token bound (64) is inside it; the loaded path
                // is the one that bands (`forwardHeadBf16`) and runs at the
                // card's chunk.
                assert(tokens <= forward_arena.logits_rows);
                assert(weights.lm_head.rows == self.config.vocab_size);
            },
        }
        if (self.cluster) |cluster| {
            // Row split by vocabulary. The fixture's 256-wide head is gathered
            // whole because it is 1 KiB; at the production vocabulary that
            // gather would be ~745 KB/token/rank and is NOT the production
            // path - the row-split head needs the on-device top-k reduction
            // registered in I-030.
            assert(cluster.head_rows > 0);
            assert(self.config.vocab_size % cluster.head_rows == 0);
            assert(cluster.head_first + cluster.head_rows <= self.config.vocab_size);
            const hidden: u64 = self.config.hidden_size;
            const sliced = load.Matrix{
                .data = state_module.view(
                    &self.fixture().lm_head.data,
                    @as(u64, cluster.head_first) * hidden * 4,
                    @as(u64, cluster.head_rows) * hidden * 4,
                ),
                .rows = cluster.head_rows,
                .cols = self.config.hidden_size,
            };
            try self.project(
                &self.state.mixed,
                sliced,
                &cluster.head_slice,
                tokens,
            );
            try cluster.gather_head(
                cluster.user,
                &self.state.logits,
                tokens,
                self.config.vocab_size,
            );
        } else {
            try self.project(
                &self.state.mixed,
                self.fixture().lm_head,
                &self.state.logits,
                tokens,
            );
        }
        const vocab: u64 = self.config.vocab_size;
        const last = state_module.view(
            &self.state.logits,
            @as(u64, tokens - 1) * vocab * 4,
            vocab * 4,
        );
        try elementwise.launchArgmax(
            &self.elementwise_kernels,
            self.ple.stream.handle,
            last.pointer,
            self.state.argmax_index.pointer,
            self.state.argmax_value.pointer,
            self.config.vocab_size,
            self.state.argmax_partials.pointer,
        );
        self.timings.head_ns += timer.lap();
        assert(last.bytes == vocab * 4);
    }

    /// The head over one **band** of `stream_bf16`: `band` rows from `first`
    /// through this rank's `lm_head` slice, each row's f32 product written at
    /// `row * y_stride + y_first` elements into `logits`.
    ///
    /// **One launch for the band, not one per row** (I-125). The head reads the
    /// same `lm_head` slice for every row, so a per-row launch paid that 1.27 GB
    /// stream once per row, and `runHeadOnly` (the head-only ABI) paid a full
    /// stream barrier per row on top of it. `gemv_bf16_rows_f32` writes each
    /// row's logits where the per-token `gemv_bf16` + `moe_convert_f32` pair put
    /// them (same bf16 rounding, then the exact widen - `checkBf16RowsAgree`
    /// holds the two byte-identical), and the tiled form re-reads the slice once
    /// per `gemv.tile_tokens` rows. An E4M3 slice takes the w8a16 f32-logits
    /// form of the same two shapes.
    ///
    /// `band` is at most `forward_arena.logits_rows`, so `band * y_stride`
    /// elements stay inside the logits window whatever `y_stride` the caller
    /// names: the forward's own head writes at the vocabulary stride and the
    /// head-only path writes a compact band at the slice's row count.
    fn forwardHeadBand(
        self: *Model,
        loaded: Loaded,
        first: u32,
        band: u32,
        y_stride: u32,
        y_first: u32,
    ) !void {
        assert(band > 0);
        assert(band <= forward_arena.logits_rows);
        assert(first + band <= self.state.tokens_max);
        const whole = loaded.head orelse return error.NoModelTailOnStage;
        assert(whole.cols() == self.config.hidden_size);
        assert(loaded.head_first + whole.rows() <= self.config.vocab_size);
        assert(y_stride >= y_first + whole.rows());

        const hidden: u64 = self.config.hidden_size;
        const rows: u32 = whole.rows();
        const cols: u32 = whole.cols();
        const activations = state_module.view(
            &self.state.stream_bf16.raw,
            @as(u64, first) * hidden * bf16_bytes,
            @as(u64, band) * hidden * bf16_bytes,
        );
        const target = state_module.view(
            &self.state.logits,
            0,
            @as(u64, band) * y_stride * @sizeOf(f32),
        );
        assert(target.bytes <= self.state.logits.bytes);
        whole.check();
        switch (whole) {
            .bf16 => |matrix| if (band >= gemv.tile_tokens) {
                try gemv.launchGemvBf16RowsF32Tiled(
                    &self.gemv_kernels,
                    &self.ple.stream,
                    &matrix.data,
                    &activations,
                    null,
                    &target,
                    null,
                    y_stride,
                    y_first,
                    rows,
                    cols,
                    band,
                );
            } else {
                assert(band < gemv.tile_tokens);
                try gemv.launchGemvBf16RowsF32(
                    &self.gemv_kernels,
                    &self.ple.stream,
                    &matrix.data,
                    &activations,
                    null,
                    &target,
                    null,
                    y_stride,
                    y_first,
                    rows,
                    cols,
                    band,
                );
            },
            .fp8 => |matrix| if (band >= gemv.tile_tokens) {
                try gemv.launchGemvFp8RowsTiledF32(
                    &self.gemv_kernels,
                    &self.ple.stream,
                    &matrix.codes,
                    &matrix.scales,
                    &activations,
                    null,
                    &target,
                    null,
                    y_stride,
                    y_first,
                    .{ .n = rows, .k = cols },
                    band,
                );
            } else {
                assert(band < gemv.tile_tokens);
                try gemv.launchGemvFp8RowsF32(
                    &self.gemv_kernels,
                    &self.ple.stream,
                    &matrix.codes,
                    &matrix.scales,
                    &activations,
                    null,
                    &target,
                    null,
                    y_stride,
                    y_first,
                    .{ .n = rows, .k = cols },
                    band,
                );
            },
            .q8 => |matrix| if (dense_int8.foldfreeEnabled()) {
                // The head is the one q8 launch that does not reach
                // `launchQ8F32x`: it reads its activation rows as BF16 straight
                // out of `stream_bf16`. Under the fold-free layout its weights
                // carry one scale a row, which no FFMA form reads, so the band
                // takes the same two launches every other q8 matrix takes - the
                // per-row plane quantiser and the fold-free tile - with `target`
                // as the strided f32 destination the head writes.
                //
                // The arithmetic is therefore the fold-free arm's everywhere:
                // per-token int8 activations and per-row int8 weights, one int32
                // accumulator, one fold. It changes the head's product too, which
                // is the KLD arm's to price (`dense_int8.foldfree_variable`).
                const shape = gemv.Shape{ .n = rows, .k = cols };
                if (rows % gemv.q8_mma_rows != 0 or
                    cols % gemv.q8_mma_stage_k != 0 or
                    !self.q8PlaneFits(shape, band))
                {
                    std.debug.print(
                        "exec: q8 fold-free needs the staged mma tile (n {d}, " ++
                            "k {d}, tokens {d})\n",
                        .{ shape.n, shape.k, band },
                    );
                    return error.Q8FoldfreeNeedsTile;
                }
                matrix.check();
                const plane = try self.quantizeQ8PlaneBf16(&activations, shape, band);
                try gemv.launchGemvQ8RowsMmaStagedF32x(
                    &self.gemv_kernels,
                    &self.ple.stream,
                    &matrix.codes,
                    &matrix.scales,
                    &plane.codes,
                    &plane.scales,
                    &target,
                    null,
                    y_stride,
                    y_first,
                    shape,
                    band,
                );
            } else if (band > 1 and self.decodeForm(band)) {
                // **A `k + 1`-row verify's band, shared across its rows.** The
                // row-batched form reads this rank's 159 MB head band once per
                // row (0.43 / 0.82 / 1.62 ms at one, two and four rows) and the
                // token-tiled form reads it once but pays a fixed 16 slots of
                // arithmetic whatever the row count (1.06 / 1.10 ms at two and
                // four) - so at the decode form's 2..9 rows both pay for rows
                // nobody asked for. `gemv_q8_rows_shared_f32` is the tiled form
                // with an accumulator a row: the band is read once and the
                // arithmetic is the rows the caller has. One row - the decode
                // step, and `INFERNO_MTP_K=0`'s `decodeForm(1) == true` - keeps
                // the launch it shipped below.
                assert(band <= gemv.shared_tokens_max);
                try gemv.launchGemvQ8RowsSharedF32(
                    &self.gemv_kernels,
                    &self.ple.stream,
                    &matrix.codes,
                    &matrix.scales,
                    &activations,
                    &target,
                    y_stride,
                    y_first,
                    .{ .n = rows, .k = cols },
                    band,
                );
            } else if (band >= gemv.tile_tokens) {
                // A prefill window takes the token-tiled form from one whole
                // tile: the weight fetch is amortised over `gemv.tile_tokens`
                // rows and a written row is the row-batched kernel's word (the
                // unused slots read the last row and write nothing,
                // `fill_token_offsets`).
                try gemv.launchGemvQ8RowsTiledF32(
                    &self.gemv_kernels,
                    &self.ple.stream,
                    &matrix.codes,
                    &matrix.scales,
                    &activations,
                    null,
                    &target,
                    null,
                    y_stride,
                    y_first,
                    .{ .n = rows, .k = cols },
                    band,
                );
            } else {
                assert(band < gemv.tile_tokens);
                try gemv.launchGemvQ8RowsF32(
                    &self.gemv_kernels,
                    &self.ple.stream,
                    &matrix.codes,
                    &matrix.scales,
                    &activations,
                    null,
                    &target,
                    null,
                    y_stride,
                    y_first,
                    .{ .n = rows, .k = cols },
                    band,
                );
            },
            // The head is `lm_head`, which the hc8 whitelist does not name: a
            // head in that format is a whitelist defect, not a missing arm.
            .hc8 => return error.WeightConverted,
        }
    }

    /// One window of head rows: `[first, first+band)` of the forward's final
    /// `stream_bf16` activations, widened into `state.logits` rows `0..band` at
    /// the whole vocabulary stride and this rank's vocabulary offset.
    ///
    /// **This is the whole head seam.** `forwardHeadBf16` calls it once for the
    /// chunk's last window, which is all generation ever read; a teacher-forced
    /// caller that needs *every* row of a wider chunk calls it once per window
    /// (`inferno_model_forward_logits_loaded`). Both are the same launch on the
    /// same activations, so a row's bytes cannot depend on which window carried
    /// it — `host/tests/real_head_bands.rs` holds that by byte, including across
    /// the banded/one-launch kernel threshold.
    ///
    /// `band` is at most `forward_arena.logits_rows` because `state.logits` has
    /// that many rows and this writes them all: the window is the arena's, so
    /// banding a wide chunk costs no VRAM.
    pub fn rerunHeadBand(self: *Model, first: u32, band: u32) !void {
        const loaded = switch (self.weights) {
            .loaded => |source| source,
            .fixture => return error.NotLoaded,
        };
        assert(band > 0);
        assert(band <= forward_arena.logits_rows);
        assert(first + band <= self.state.tokens_max);
        const vocab: u32 = @intCast(self.config.vocab_size);
        const rows: u32 = (loaded.head orelse
            return error.NoModelTailOnStage).rows();
        try self.forwardHeadBand(
            loaded,
            first,
            band,
            vocab,
            @intCast(loaded.head_first),
        );
        const target = state_module.view(
            &self.state.logits,
            0,
            @as(u64, band) * vocab * 4,
        );
        assert(target.bytes <= self.state.logits.bytes);
        if (self.cluster) |cluster| {
            // Every rank wrote its own vocabulary band above; the gather
            // copies the peers' bands into this rank's full row. This is the
            // loaded path's one collective: a row split is completed by a
            // concat, not a sum, so the reduction is a gather.
            assert(cluster.head_rows == rows);
            assert(cluster.head_first == loaded.head_first);
            try cluster.gather_head(
                cluster.user,
                &target,
                band,
                self.config.vocab_size,
            );
        } else if (self.stage) |*joined| {
            // A layer split's bands: every stage wrote its own above on the
            // same activations, and the gather completes this rank's rows from
            // the peers'. **Every stage must call this** - the exchange is the
            // head cluster's rendezvous, and a band only the tail ran would
            // leave the other three rows a quarter wide.
            const head = joined.head orelse {
                assert(loaded.headIsWhole());
                return;
            };
            assert(head.rows == rows);
            assert(head.first == loaded.head_first);
            // Only the window the last forward published is on every stage: a
            // band over rows the peers never received would gather their stale
            // bytes into a plausible-looking row.
            if (self.head_window_rows == 0 or first < self.head_window_first or
                first + band > self.head_window_first + self.head_window_rows)
            {
                return error.HeadWindowNotPublished;
            } else {
                assert(self.head_window_rows > 0);
            }
            try head.gather(head.user, &target, band, self.config.vocab_size);
        } else {
            assert(loaded.headIsWhole());
        }
    }

    /// The layer split's **banded head**: this stage's vocabulary band of
    /// `lm_head` over the walk's final activations, that band's argmax of the
    /// window's last row, and the four bands' `(value, index)` pairs reduced on
    /// the host under `bandPairOutranks`.
    ///
    /// **Every stage runs it, once per forward, at the same point**: the tail
    /// after its final mixer has cast the last slice's mixed stream to BF16,
    /// the other three after they handed their residual on. The stages already
    /// walk the same slices in step - an unmatched slice count is what the hop
    /// gates refuse - so this is the one moment all four ranks are together
    /// after the tail's mixer, which is why the rendezvous is a `Barrier`.
    ///
    /// **What crosses.** The tail's `window` rows of `stream_bf16` - the rows
    /// the whole-head path reads: 5,120 bytes for a decode step - and four
    /// 8-byte pairs. No logits band crosses unless the caller asked for the full
    /// row (`gather`), which is what the sequence's prompt row and
    /// `forward_logits` read.
    ///
    /// **The result is the whole-head argmax exactly.** Each band's argmax is
    /// `ew_argmax`'s strict order over that band, so the four pairs are four
    /// subset maxima under one total order and `reduceHeadBandPairs` is their
    /// maximum, which is the maximum over the whole row. The tie rule is what
    /// makes that true: `HeadBandPair.index` is the **global** vocabulary index,
    /// so an exact tie across a band boundary goes to the lower vocabulary id.
    pub fn forwardHeadBandSplit(
        self: *Model,
        loaded: Loaded,
        tokens: u32,
        window: u32,
        gather: bool,
    ) !void {
        assert(tokens > 0);
        assert(window > 0 and window <= forward_arena.logits_rows);
        assert(window <= tokens);
        const stage = if (self.stage) |*joined|
            joined
        else
            return error.LayerSplitStageMissing;
        const head = stage.head orelse return error.HeadBandMissing;
        const tail: u32 = placement.rank_count - 1;
        const hidden: u64 = self.config.hidden_size;
        const vocab: u32 = @intCast(self.config.vocab_size);
        const first_row: u32 = tokens - window;
        const activation_bytes: u64 = @as(u64, window) * hidden * bf16_bytes;
        assert(head.first == @as(u32, stage.rank) * head.rows);
        assert(head.first + head.rows <= vocab);
        assert(self.state.stream_bf16.raw.bytes >=
            (@as(u64, first_row) * hidden + @as(u64, window) * hidden) *
                bf16_bytes);

        // The activations. The tail's mixer wrote them on its compute stream;
        // the other three stages pull the same window rows over P2P into their
        // own `stream_bf16`, on the stream the band head runs on, so the copy
        // needs no second hand-off.
        if (stage.rank == tail) {
            try stage.stream.synchronize();
        } else {
            assert(stage.rank < tail);
        }
        // **A speculative miss agreement rides this barrier.** Each stage
        // writes its own flag before it, so the barrier that already says every
        // stage's walk is done also publishes whether any stage's route missed.
        // An all-hit step pays nothing but the store and four loads; a miss
        // reruns the token on every stage (the retry is the next ring slice, so
        // the hop stays in step) and takes one more rendezvous so the tail's
        // rerun mixer output is on its stream before the peers copy it.
        if (self.route_policy_step and !self.route_spec_attempted) {
            route_eager_rank_miss[stage.rank] = @intFromBool(self.route_eager_miss);
        }
        if (self.route_spec_attempted) {
            route_spec_rank_miss[stage.rank] = @intFromBool(self.route_spec_miss);
        }
        try head.barrier.wait();
        if (self.route_spec_attempted) {
            var any_miss = false;
            for (route_spec_rank_miss[0..placement.rank_count]) |miss| {
                any_miss = any_miss or miss != 0;
            }
            if (any_miss) {
                try self.retryRouteSpec();
                assert(!self.route_spec_miss);
                if (stage.rank == tail) try stage.stream.synchronize();
                try head.barrier.wait();
            } else {
                try self.bookRouteSpec();
            }
        }
        if (stage.rank != tail) {
            const offset = @as(u64, first_row) * hidden * bf16_bytes;
            const source = state_module.view(
                &head.activations[tail],
                offset,
                activation_bytes,
            );
            const own = state_module.view(
                &self.state.stream_bf16.raw,
                offset,
                activation_bytes,
            );
            try cuda_context.Stream.copy_peer(
                stage.stream,
                &own,
                stage.legs[stage.rank].context,
                &source,
                stage.legs[tail].context,
                activation_bytes,
            );
        }

        // The band head: the whole-head kernel over this rank's rows. From here
        // the window's rows are in every stage's `stream_bf16`, which is what
        // `rerunHeadBand` is allowed to re-read.
        self.head_window_first = first_row;
        self.head_window_rows = window;
        try self.forwardHeadBand(loaded, first_row, window, vocab, head.first);

        // The full row, when the caller asked for it: the peers' bands
        // complete this rank's rows in place. Every stage takes part, because
        // every stage wrote a band.
        if (gather) {
            try head.gather(head.user, &self.state.logits, window, vocab);
        } else {
            assert(!gather);
        }

        // This band's argmax of a window row, read back as a pair whose index
        // is the global vocabulary row: the reduce's tie rule is the
        // vocabulary's, never the band's.
        //
        // One row — the window's last — is the generation case. A verify
        // (`head_row_argmax`) wants **every** window row: the accept rule
        // compares the `k` drafts against the argmax of the rows they claimed,
        // and the whole reduce is the same one, done `window` times with one
        // barrier between the four bands and the reduce.
        const row_bytes: u64 = @as(u64, vocab) * @sizeOf(f32);
        const argmax_first: u32 = if (self.head_row_argmax) 0 else window - 1;
        const argmax_rows: u32 = if (self.head_row_argmax) window else 1;
        assert(argmax_rows >= 1 and argmax_rows <= mtp_k_max + 1);
        // The drafter's probability readout is the generation row's alone
        // (`loaded.draftStep` asks for its own one-row step); every other
        // forward leaves the request false and pays neither the launch nor the
        // readback, and the stale answer is cleared so no caller can read one.
        self.head_mass = 0.0;
        if (self.head_mass_request) assert(argmax_rows == 1);
        var row: u32 = 0;
        while (row < argmax_rows) : (row += 1) {
            const values = state_module.view(
                &self.state.logits,
                @as(u64, argmax_first + row) * row_bytes +
                    @as(u64, head.first) * @sizeOf(f32),
                @as(u64, head.rows) * @sizeOf(f32),
            );
            try elementwise.launchArgmax(
                &self.elementwise_kernels,
                self.ple.stream.handle,
                values.pointer,
                self.state.argmax_index.pointer,
                self.state.argmax_value.pointer,
                head.rows,
                self.state.argmax_partials.pointer,
            );
            var pair: HeadBandPair = .{ .value = 0.0, .index = 0 };
            var local: u32 = 0;
            try self.state.downloadRawAt(
                &self.state.argmax_index,
                std.mem.asBytes(&local),
                .argmax_index,
            );
            try self.state.downloadRawAt(
                &self.state.argmax_value,
                std.mem.asBytes(&pair.value),
                .argmax_value,
            );
            if (self.head_mass_request) {
                // This band's `sum exp(x - max)` about its own maximum, on the
                // same stream after the argmax that answered it: the reduce
                // below turns four band masses and the four band maxima into
                // the whole row's normaliser. `argmax_partials` is the block
                // reduction's scratch here - the staged argmax that owned it
                // has finished on this stream and its answer is already on the
                // host.
                try elementwise.launchBandMass(
                    &self.elementwise_kernels,
                    self.ple.stream.handle,
                    values.pointer,
                    head.rows,
                    pair.value,
                    self.state.argmax_partials.pointer,
                    self.state.head_mass.pointer,
                );
                var band_mass: f32 = 0.0;
                try self.state.downloadRawAt(
                    &self.state.head_mass,
                    std.mem.asBytes(&band_mass),
                    .head_mass,
                );
                assert(band_mass >= 1.0);
                head_band_row_mass[stage.rank] = band_mass;
            }
            assert(local < head.rows);
            pair.index = head.first + local;
            head_band_row_pairs[stage.rank][row] = pair;
        }
        // Every band's pair is on the host before any rank reads one. The
        // next forward cannot reach its own barrier here before the tail has
        // reduced this one, so one array of pairs is enough: an interior stage
        // that runs ahead into the next chunk's layers is held at this barrier
        // until the tail has finished its reduce and walked on.
        try head.barrier.wait();
        self.head_row_count = argmax_rows;
        var reduced: u32 = 0;
        while (reduced < argmax_rows) : (reduced += 1) {
            var column: [placement.rank_count]HeadBandPair = undefined;
            for (0..placement.rank_count) |rank| {
                column[rank] = head_band_row_pairs[rank][reduced];
            }
            self.head_rows[reduced] = reduceHeadBandPairs(column[0..]);
            assert(self.head_rows[reduced].index < vocab);
        }
        if (self.head_mass_request) {
            // Every band's mass is on the host before this barrier, as its
            // pair is; the four band maxima and the global one the reduce just
            // found give the whole row's `sum exp(x - max)`, whose reciprocal
            // is the argmax token's probability.
            assert(argmax_rows == 1);
            const top: f64 = @floatCast(self.head_rows[0].value);
            var total: f64 = 0.0;
            for (0..placement.rank_count) |rank| {
                const band_mass: f64 = @floatCast(head_band_row_mass[rank]);
                const offset: f64 = @as(f64, @floatCast(
                    head_band_row_pairs[rank][0].value,
                )) - top;
                assert(band_mass >= 1.0 and offset <= 0.0);
                total += band_mass * @exp(offset);
            }
            assert(total >= 1.0);
            self.head_mass = @floatCast(1.0 / total);
        } else {
            assert(self.head_mass == 0.0);
        }
        // The generation case's own field, which `runForwardIds` reads: the
        // window's last row, whichever row count was asked for.
        self.head_pair = self.head_rows[argmax_rows - 1];
        assert(self.head_pair.?.index < vocab);
    }

    /// The head phase of a stage that does **not** own the tail: a layer
    /// split's interior stages run the banded head without a mixer, because the
    /// band they hold needs the four pairs reduced and only the tail's argmax
    /// is the model's next token.
    fn forwardHeadBandStage(self: *Model, tokens: u32) !void {
        assert(tokens > 0);
        const stage = if (self.stage) |*joined|
            joined
        else
            return error.LayerSplitStageMissing;
        if (stage.head == null) return error.HeadBandMissing;
        const loaded = switch (self.weights) {
            .loaded => |source| source,
            .fixture => return error.NotLoaded,
        };
        assert(stage.rank + 1 < placement.rank_count);
        const window: u32 = @min(tokens, forward_arena.logits_rows);
        assert(window > 0);
        try self.forwardHeadBandSplit(
            loaded,
            tokens,
            window,
            self.head_gather_request,
        );
    }

    /// The BF16 head over the chunk's **last** rows of `stream_bf16`: one
    /// `rerunHeadBand` window against this rank's `lm_head` slice, widened into
    /// `logits` at the slice's vocabulary offset, and the device-side argmax of
    /// its last row.
    ///
    /// **The logits window.** `state.logits` holds `forward_arena.logits_rows`
    /// rows for a chunk of any size, so this writes the last `window =
    /// min(tokens, logits_rows)` rows of the chunk at window rows `0..window`,
    /// reading `stream_bf16` from row `tokens - window`. Generation reads the
    /// last window row — the only one it ever read — and a teacher-forced
    /// caller whose chunk fits the window gets every row where it expects it,
    /// because then `window == tokens` and the offset is zero. A chunk that
    /// wants every row of more than `logits_rows` tokens is refused by
    /// `inferno_model_forward_logits_loaded`, never truncated silently.
    ///
    /// A row-sliced head's argmax is *not* the model's next token on its own:
    /// the other ranks' rows are missing. Three shapes hold a row slice and two
    /// of them reduce it here — a layer split's banded head (`forwardHeadBandSplit`,
    /// four bands) and a joined head cluster (`gather`, the whole row after the
    /// gather) — while a rank that holds neither the whole table nor a way to
    /// reduce has no argmax to report.
    fn forwardHeadBf16(
        self: *Model,
        loaded: Loaded,
        tokens: u32,
        gather: bool,
    ) !void {
        assert(tokens > 0);
        const whole = loaded.head orelse return error.NoModelTailOnStage;
        assert(whole.cols() == self.config.hidden_size);
        assert(loaded.head_first + whole.rows() <= self.config.vocab_size);

        const window: u32 = @min(tokens, forward_arena.logits_rows);
        assert(window > 0);
        assert(window <= forward_arena.logits_rows);
        // **A layer split's head is banded**: four ranks hold a quarter of the
        // rows each, so the head phase is the band head and the four bands'
        // pairs reduced (`forwardHeadBandSplit`) rather than one rank's scan of
        // the whole row. A whole table on one rank is the shape that costs
        // 1.37 ms/token in decode.
        if (self.stage) |*joined| {
            if (joined.head != null) {
                try self.forwardHeadBandSplit(
                    loaded,
                    tokens,
                    window,
                    self.head_gather_request,
                );
                return;
            } else {
                assert(joined.head == null);
            }
        } else {
            assert(self.stage == null);
        }
        try self.rerunHeadBand(tokens - window, window);
        if (loaded.headIsWhole() or gather) {
            // One row - the window's last - is the generation case; a verify
            // (`head_row_argmax`) reads every window row's argmax, so a whole
            // head launches the argmax once a row too. The pairs are this
            // rank's own and need no reduce: the whole vocabulary row is here.
            const vocab_bytes: u64 = @as(u64, self.config.vocab_size) * 4;
            const argmax_first: u32 = if (self.head_row_argmax) 0 else window - 1;
            const argmax_rows: u32 = if (self.head_row_argmax) window else 1;
            assert(argmax_rows >= 1 and argmax_rows <= mtp_k_max + 1);
            var row: u32 = 0;
            while (row < argmax_rows) : (row += 1) {
                const values = state_module.view(
                    &self.state.logits,
                    @as(u64, argmax_first + row) * vocab_bytes,
                    vocab_bytes,
                );
                try elementwise.launchArgmax(
                    &self.elementwise_kernels,
                    self.ple.stream.handle,
                    values.pointer,
                    self.state.argmax_index.pointer,
                    self.state.argmax_value.pointer,
                    self.config.vocab_size,
                    self.state.argmax_partials.pointer,
                );
                var pair: HeadBandPair = .{ .value = 0.0, .index = 0 };
                try self.state.downloadRawAt(
                    &self.state.argmax_index,
                    std.mem.asBytes(&pair.index),
                    .argmax_index,
                );
                try self.state.downloadRawAt(
                    &self.state.argmax_value,
                    std.mem.asBytes(&pair.value),
                    .argmax_value,
                );
                assert(pair.index < self.config.vocab_size);
                self.head_rows[row] = pair;
            }
            self.head_row_count = argmax_rows;
            self.head_pair = self.head_rows[argmax_rows - 1];
        } else {
            assert(!loaded.headIsWhole());
        }
    }

    /// Gathers every id's BF16 embedding row out of the host-mapped table into
    /// `stream_bf16`: the real path's half of `loadEmbedding`.
    fn loadEmbeddingBf16(self: *Model, loaded: Loaded, ids: []const u32) !void {
        assert(ids.len > 0);
        assert(ids.len <= self.state.tokens_max);

        const hidden: u32 = self.config.hidden_size;
        const row_bytes: usize = @intCast(@as(u64, hidden) * bf16_bytes);
        assert(self.embed_bf16.len >= ids.len * row_bytes);
        for (ids, 0..) |id, token| {
            assert(id < loaded.vocab);
            const row = embeddingRow(loaded.embed, id, hidden) orelse {
                std.debug.print(
                    "exec: embed id {d} past the {d}-row table ({d} B)\n",
                    .{ id, loaded.vocab, loaded.embed.len },
                );
                return HeadError.IdOutOfRange;
            };
            @memcpy(self.embed_bf16[token * row_bytes ..][0..row_bytes], row);
        }
        try self.state.uploadRawAt(
            &self.state.stream_bf16.raw,
            self.embed_bf16[0 .. ids.len * row_bytes],
            .embedding_rows,
        );
    }

    /// Gathers the embedding rows into the f32 residual streams — the loaded
    /// path's half of `loadEmbedding`.
    ///
    /// The table is bf16 and host-side, so the gather is the fixture's: one row
    /// out of `loaded.embed`. The residual is f32 (`hyper`), and the widening is
    /// a kernel (`moe_convert_f32`) per stream rather than a host loop over
    /// 40 KB per token: the copy that matters is the one the device reads.
    fn loadEmbeddingLoaded(
        self: *Model,
        loaded: Loaded,
        ids: []const u32,
        tokens: u32,
    ) !void {
        assert(ids.len == tokens);
        assert(tokens > 0);
        self.cost_family.setPhase(.inputs);
        assert(self.hyper_host.len >= tokens * self.config.hyper_size());

        try self.loadEmbeddingBf16(loaded, ids);
        const hidden: u32 = self.config.hidden_size;
        const streams: u32 = self.config.hc_count;
        // **One launch per stream, not one per (token, stream).** Every stream's
        // `hyper` slice starts as the same embedding row, so the per-token form
        // issued `tokens x streams` launches - 16,384 of the audit's 16,396
        // `moe_convert_f32` launches at a 4,096-token chunk, at 2.9 us of host
        // issue each - to widen `hidden` bf16 values per token. The strided
        // widen does the same elements: `tokens` rows of `hidden` from the
        // `hidden`-wide `stream_bf16` into the `hyper_size`-wide `hyper` at
        // `stream * hidden`, one `bf16_to_f32` per element either way.
        for (0..streams) |stream| {
            try moe.launchConvertF32Rows(
                &self.moe_kernels,
                &self.ple.stream,
                &self.state.stream_bf16.raw,
                hidden,
                tokens,
                hidden,
                0,
                &self.state.hyper,
                self.config.hyper_size(),
                @as(u32, @intCast(stream)) * hidden,
            );
        }
        assert(self.state.hyper.bytes >=
            @as(u64, tokens) * self.config.hyper_size() * 4);
    }

    /// What one block-only pass did, in the terms the caller reports.
    pub const BlockStats = struct {
        /// Tokens the block covered.
        tokens: u32 = 0,
        /// `out_proj` rows this rank holds: the output width of `stream_out`.
        rows: u32 = 0,
        /// First row of this rank's `out_proj` slice in the hidden stream.
        first_row: u32 = 0,
        /// Wall time of the block, information only.
        elapsed_ns: u64 = 0,
    };

    /// Runs one decoder layer's attention block over `stream_in`, writing this
    /// rank's slice of `stream_out` — the loaded path's first real layer
    /// output, and the unit stage E measures.
    ///
    /// **Not a second forward.** It drives `gdnBlock`, the same kernel sequence
    /// `forwardLayer` calls, over the same carved buffers. What it adds is the
    /// input and the output the surrounding phases usually supply: the
    /// embedding row (the block's input before the hyper-connection mix, which
    /// is still unwired) and a compact copy of this rank's `out_proj` rows.
    /// `forwardLayers` runs the whole layer now (`runLoadedLayers`); this
    /// method is the block measured on its own, not a path around it.
    ///
    /// `out` is `[ids.len][rows]` f32 row-major, `rows` from `stats`.
    pub fn runLoadedBlock(
        self: *Model,
        index: u32,
        ids: []const u32,
        out: []f32,
        stats: *BlockStats,
    ) !void {
        const loaded = switch (self.weights) {
            .loaded => |source| source,
            .fixture => return error.NotLoaded,
        };
        assert(ids.len > 0);
        assert(ids.len <= self.state.tokens_max);
        self.checkConfigAgrees(loaded);
        const layer = loaded.layer(index) orelse return error.LayerNotBound;
        const out_weight = layer.findTensor(.out_proj) orelse
            return error.LayerNotBound;
        const rows: usize = out_weight.matrix.rows();
        assert(out.len >= ids.len * rows);

        try self.loadEmbeddingBf16(loaded, ids);
        // The block's input in the real forward is the f32 residual stream; the
        // embedding row widened out of the same BF16 bytes is what this stage
        // has, and the block's cast back to BF16 is exact. The oracle is fed
        // the same f32 values from the same bytes, so this is not a second
        // input.
        const tokens: u32 = @intCast(ids.len);
        const hidden: u32 = self.config.hidden_size;
        const values: usize = ids.len * hidden;
        assert(self.embed_host.len >= values);
        assert(self.embed_bf16.len >= values * bf16_bytes_int);
        toF32(
            self.embed_host[0..values],
            self.embed_bf16[0 .. values * bf16_bytes_int],
        );
        try self.state.uploadF32(&self.state.stream_in.raw, self.embed_host[0..values]);

        var timer = try std.time.Timer.start();
        // The phase harness runs the block and `runLoadedInject` as two steps,
        // so the block's `out_proj` carries no injection tail here.
        try self.gdnBlock(index, tokens, false, false, null);
        stats.tokens = tokens;
        stats.rows = out_weight.matrix.rows();
        stats.first_row = out_weight.first_row;
        // `stream_out` rows are `hidden` wide and only this rank's slice is
        // this rank's; the caller gets a compact copy. A whole `out_proj` left
        // its bf16 row in `gdn_stage_bf16` instead (`mixerBlockOutputIsBf16`)
        // - the injection that would widen it is not part of this phase - so
        // the block's output is read there and widened on the host, which is
        // the same value the widen kernel writes (bf16 -> f32 is exact).
        if (self.mixerBlockOutputIsBf16(index)) {
            assert(out_weight.first_row == 0 and rows == hidden);
            const bytes = self.embed_bf16[0 .. ids.len * rows * bf16_bytes_int];
            try self.state.downloadRaw(&self.state.gdn_stage_bf16, bytes);
            toF32(out[0 .. ids.len * rows], bytes);
        } else {
            for (0..tokens) |token| {
                const row = state_module.view(
                    &self.state.stream_out,
                    @as(u64, token) * hidden * 4 +
                        @as(u64, out_weight.first_row) * 4,
                    @as(u64, rows) * 4,
                );
                const target = out[token * rows ..][0..rows];
                try self.state.downloadF32(&row, target);
            }
        }
        // Read after the downloads: they synchronize, so the block's wall time
        // includes the device work rather than only the launches.
        stats.elapsed_ns = timer.read();
        assert(stats.elapsed_ns > 0);
        assert(stats.rows == out_weight.matrix.rows());
    }

    /// Runs the staged indexed-attention block — layer 3 today — over `ids`'s
    /// embedding rows, leaving every phase's buffer where the forward leaves
    /// it: `index_projected`, `index_query`, `index_selected`, `attn_query_bf16`,
    /// the KV cache rows `[0, ids.len)`, `attn_out` and `stream_out`.
    ///
    /// It is the forward's own block (`attentionBlock`), not a second one; the
    /// only thing it does is the embedding gather `forward` would do, because a
    /// block on its own has no residual stream to read.
    pub fn runLoadedAttention(self: *Model, index: u32, ids: []const u32) !void {
        const loaded = switch (self.weights) {
            .loaded => |source| source,
            .fixture => return error.NotLoaded,
        };
        assert(ids.len > 0);
        assert(ids.len <= self.state.tokens_max);
        self.checkConfigAgrees(loaded);
        const layer = loaded.layer(index) orelse return error.LayerNotBound;
        assert(self.plan.layer(layer.index).kind == .indexed_attention);

        const tokens: u32 = @intCast(ids.len);
        try self.loadEmbeddingBf16(loaded, ids);
        const hidden: u32 = self.config.hidden_size;
        const values: usize = ids.len * hidden;
        assert(self.embed_host.len >= values);
        assert(self.embed_bf16.len >= values * bf16_bytes_int);
        toF32(
            self.embed_host[0..values],
            self.embed_bf16[0 .. values * bf16_bytes_int],
        );
        try self.state.uploadF32(&self.state.stream_in.raw, self.embed_host[0..values]);
        try self.uploadPositions(tokens, 0);
        // The phase harness runs the block and `runLoadedInject` as two steps,
        // so the block's `out_proj` carries no injection tail here.
        try self.attentionBlock(index, tokens, 0, false, null);
        if (guards.enabled()) {
            try self.state.verifyGuards();
        } else {
            assert(!guards.enabled());
        }
    }

    /// The KV tokens one row's selection can name: the width of the gather
    /// buffers, and so the stride of `index_selected`. Public because a
    /// measurement downloads that buffer with the size it was launched with.
    pub fn indexerSlots(self: *const Model) u32 {
        assert(self.state.index_selected.bytes > 0);

        return self.attentionShapes().slots();
    }

    /// Zeroes one indexed-attention layer's caches (the KV rows and the
    /// indexer's keys and pooled blocks), so the same block run starts from the
    /// same place twice.
    pub fn resetAttentionState(self: *Model, index: u32) !void {
        assert(index < self.plan.layer_count);
        assert(self.plan.layer(index).kind == .indexed_attention);

        try self.state.resetLayer(index);
        assert(self.state.hasLayer(index));
    }

    /// Zeroes one decoder layer's caches (the GDN conv history and recurrent
    /// state) so the same block run starts from the same place twice. The
    /// determinism harness calls this between two runs; the whole-model reset
    /// clears forward buffers and the mRoPE tables a block does not read.
    pub fn resetBlockState(self: *Model, index: u32) !void {
        assert(index < self.plan.layer_count);
        assert(self.plan.layer(index).kind == .linear_attention);

        try self.state.resetLayer(index);
        assert(self.state.hasLayer(index));
    }

    /// Forgets the PLE block's conv ring and the id stream: the state a fresh
    /// sequence starts from. A measurement calls this so two runs of the same
    /// ids are the same computation, not the second half of a longer one.
    pub fn resetPle(self: *Model) !void {
        assert(self.config.ngram_size >= 2);

        if (!self.ple_open) {
            return error.PleNotOpen;
        } else {
            assert(self.ple_open);
        }
        try self.ple_block.reset();
        self.id_stream.reset();
        assert(self.id_stream.count == 0);
    }

    /// The loaded walk addressed to one layer: the embedding gather the walk
    /// starts from, then `forwardLayer` for `index`. `runLoadedLayers` is this
    /// over every layer in the scope; a measurement whose scope holds several
    /// caches calls this for the layer it reports, so the number it prints is
    /// that layer's and not the stack's.
    pub fn runLoadedLayer(self: *Model, index: u32, ids: []const i64) !void {
        const loaded = switch (self.weights) {
            .loaded => |source| source,
            .fixture => return error.NotLoaded,
        };
        assert(ids.len > 0);
        assert(ids.len <= self.state.tokens_max);
        assert(index < self.plan.layer_count);
        self.checkConfigAgrees(loaded);

        const tokens: u32 = @intCast(ids.len);
        try self.loadEmbeddingLoaded(loaded, try self.embedIds(ids), tokens);
        try self.uploadPositions(tokens, 0);
        _ = try self.forwardLayer(index, ids, tokens, 0, false, false);
        assert(self.state.scope.contains(index));
    }

    /// Loads `ids`' embedding rows into the f32 residual streams of a loaded
    /// model: `loadEmbedding`, with the table's dtype.
    pub fn runLoadedEmbed(self: *Model, ids: []const u32) !void {
        const loaded = switch (self.weights) {
            .loaded => |source| source,
            .fixture => return error.NotLoaded,
        };
        assert(ids.len > 0);
        assert(ids.len <= self.state.tokens_max);
        self.checkConfigAgrees(loaded);
        try self.loadEmbeddingLoaded(loaded, ids, @intCast(ids.len));
    }

    /// Runs one hyper-connection block of a loaded layer: the attention's mix
    /// into `state.mixed`, the MLP's into `state.stream_in`, and the injection
    /// weights into `state.injection` — exactly where `forwardLayer` puts them.
    pub fn runLoadedMix(
        self: *Model,
        index: u32,
        which: HcBlock,
        tokens: u32,
    ) !void {
        const loaded = switch (self.weights) {
            .loaded => |source| source,
            .fixture => return error.NotLoaded,
        };
        which.check();
        assert(index < self.plan.layer_count);
        assert(tokens > 0);
        assert(tokens <= self.state.tokens_max);
        const layer = loaded.layer(index) orelse return error.LayerNotBound;
        const target = switch (which) {
            .attn => &self.state.mixed,
            .mlp => &self.state.stream_in.raw,
        };
        // `target` is `state.mixed` for the attention mix and `stream_in` for
        // the MLP's: neither is the forward's `stream_in` activation row, so
        // this call asks for no bf16 copy.
        try self.hyperMixLoaded(layer, which, tokens, target, false);
    }

    /// Adds the loaded layer's block output back into the residual streams, over
    /// the columns this rank's `out_proj` slice covers.
    pub fn runLoadedInject(
        self: *Model,
        index: u32,
        which: HcBlock,
        tokens: u32,
    ) !void {
        assert(tokens > 0);
        assert(tokens <= self.state.tokens_max);
        which.check();
        switch (self.weights) {
            .loaded => {},
            .fixture => return error.NotLoaded,
        }
        try self.inject(index, which, tokens, null);
    }

    /// The MoE block's router and **whole** shared expert on the checkpoint's
    /// bf16 weights: the router's logits into `state.moe_logits`, the shared
    /// expert's gated output into `state.moe_shared_gated` (its ungated down
    /// product is left in `state.moe_shared_out`, which is what the combine
    /// contract names).
    ///
    /// Every projection is `moe_dense_f32_gemm` — the exact FFMA path: f32
    /// activation, bf16 weights widened where they lie, f32 accumulate. The
    /// gate/up pair covers all 640 intermediate columns on this rank because
    /// `weights/shard.zig::walkMoe` now emits the shared expert whole; a sliced
    /// bind is refused by name (`SharedExpertNeedsGather`), not answered from a
    /// quarter activation. The sigmoid gate is applied by the same
    /// `model_moe_combine` that will later add the routed experts: `top_k = 0`
    /// is the routed-absent form, where the expert sum is empty and the shared
    /// half is the whole answer.
    ///
    /// **The routed experts are not here.** They read NVFP4 through the hot/cold
    /// tier in `moeBlockRouted`, which is what `forwardLayer` reaches; this is
    /// the shared-expert half on its own, and `stream_out` is not written.
    ///
    /// **The reversal path is kept, not deleted.** The 160-column kernel path is
    /// exact and tested (stage H's partial-tile oracle), and switching
    /// `walkMoe` back to `emitSliced` plus a peer gather in `model/multi.zig` is
    /// the change if VRAM pressure at 262k demands the 225 MiB/rank back. This
    /// function refuses a sliced bind by name rather than answering from a
    /// quarter activation.
    /// One routed expert's dequantised weights, staged by the caller. Both
    /// matrices are BF16 without the per-tensor scale: an e2m1 value times a
    /// ue4m3 block scale is exact in BF16, and the f32 `weight_scale_2` rides
    /// in the GEMM epilogue, exactly as `moe_dense_f32_gemm`'s exact path
    /// documents. The caller owns the buffers; this file only reads them.
    pub const RoutedExpert = struct {
        gate_up: Bf16Matrix,
        down: Bf16Matrix,
        gate_up_scale: f32,
        down_scale: f32,
    };

    /// One projection of a routed expert in the checkpoint's own NVFP4 layout,
    /// as a view of the device bytes that hold it: `[rows, cols]` packed as
    /// `[rows][cols / 2]` nibbles (low nibble first along the contracted
    /// dimension) plus one F8_E4M3 block scale per 16 weights, and the tensor's
    /// per-tensor f32 second-level scale. `gemv_nvfp4_f32` reads exactly this,
    /// so nothing here is repacked or dequantised before the product.
    pub const PackedMatrix = struct {
        packed_weights: cuda_context.DeviceBuffer,
        scales: cuda_context.DeviceBuffer,
        rows: u32,
        cols: u32,
        /// The checkpoint's `weight_scale_2`, folded into the f32 accumulation.
        scale_2: f32,

        pub fn check(self: PackedMatrix) void {
            assert(self.rows > 0);
            assert(self.cols > 0);
            assert(self.cols % 32 == 0);
            assert(self.scale_2 > 0);
            assert(self.packed_weights.bytes >= self.bytes());
            assert(self.scales.bytes >= self.scaleBytes());
        }

        /// Bytes the packed nibbles occupy: `rows * cols / 2`.
        pub fn bytes(self: PackedMatrix) u64 {
            assert(self.rows > 0);
            assert(self.cols > 0);
            return @as(u64, self.rows) * (self.cols / 2);
        }

        /// Bytes the per-16 block scales occupy: `rows * cols / 16`.
        pub fn scaleBytes(self: PackedMatrix) u64 {
            assert(self.rows > 0);
            assert(self.cols > 0);
            return @as(u64, self.rows) * (self.cols / 16);
        }
    };

    /// One routed expert's three projections, packed, where the tier holds them.
    pub const RoutedSlab = struct {
        gate: PackedMatrix,
        up: PackedMatrix,
        down: PackedMatrix,
    };

    /// What a provider serves, and therefore which arithmetic the routed block
    /// runs over it. The two are not interchangeable: a `.slab` provider hands
    /// packed NVFP4 views the device multiplies in place, a `.staged` provider
    /// dequantises on the host into bf16 matrices. A provider asked for the
    /// other one refuses by name (`error.ProviderPurposeMismatch`) rather than
    /// answering from a path the caller did not ask for.
    pub const Purpose = enum {
        /// The loaded forward's hot path: packed NVFP4 read where it lies.
        slab,
        /// The reference and measurement path: host-dequantised bf16.
        staged,
    };

    /// The device route path's provider face: the three device tables the
    /// resolver reads, the status record it writes, and the one call that books
    /// a resolved layer.
    ///
    /// A provider publishes this when its tier has a residency directory the
    /// resolver can read; `null` is a provider that has none (a staged oracle, a
    /// streamed tier, the prefetch ring), and `deviceRouteEligible` is the only
    /// reader of that `null`. The tables belong to the provider because the
    /// provider is what knows residency: it fills the directory at open and
    /// rewrites an entry whenever its own `prepare` plans a move or an eviction.
    pub const RouteProvider = struct {
        /// u32 `[layers * owners]`: the residency directory, a slot number per
        /// (layer, expert) and `moe.route_no_slot` where this rank holds no
        /// such slab. The residency bit is the slot itself, so a stale slot
        /// number cannot be read as valid.
        dir: cuda_context.DeviceBuffer,
        /// f32 `[layers * owners * 2]`: gate/up and down `weight_scale_2` per
        /// (layer, expert). Immutable: a scale never moves.
        scale2: cuda_context.DeviceBuffer,
        /// u64 `[layers * route_extents]`: twelve intra-slab byte extents per
        /// layer. One row a layer because every expert of a layer has the same
        /// in-image layout (`shard.requireSameLayout`).
        extents: cuda_context.DeviceBuffer,
        /// The per-layer status records, `u32 [layers * route_status_stride_words]`
        /// starting at `route_status_offset_bytes` inside the model's
        /// `finite_mask` page: each layer's record is `miss_flag` then the
        /// resolved slot per router slot. Sharing the mask's page is what lets
        /// the speculative step (A2) read the finiteness mask and every layer's
        /// record in the one copy `finishFiniteness` already makes.
        status: cuda_context.DeviceBuffer,
        /// The **rows** route form's per-layer status records, one
        /// `route_rows_status_stride_bytes` a layer: `miss_flag`, the distinct
        /// expert count, then the resolved slot per distinct expert ascending.
        /// A verify's union of up to 90 experts does not fit one of the
        /// one-row's 80-byte records, so it starts at
        /// `route_rows_status_offset_bytes` in the same `finite_mask` page and
        /// the speculative step reads it in the one copy `finishFiniteness`
        /// makes.
        rows_status: cuda_context.DeviceBuffer,
        /// The hot region and the fetch pool are two allocations
        /// (`multi.ExpertTier.deviceSlot`): a slot below `hot_slots` is
        /// `hot_base + slot * slot_stride`, any other `pool_base + (slot -
        /// hot_slots) * slot_stride`.
        hot_base: u64,
        pool_base: u64,
        slot_stride: u64,
        hot_slots: u32,
        /// The global layer the tier's local layer 0 is, and how many layers
        /// the directory covers.
        first_layer: u32,
        layers: u32,
        /// Experts per layer the directory is addressed by.
        owners: u32,
        /// Books one layer the device resolved, from the slot numbers the
        /// resolver returned: the counters `prepare` would have kept (the route
        /// mass, the route bitset, the hot/cold split, the profile), and the
        /// per-slot read markers `noteReads` records. Called once per layer,
        /// after the products that read those slots are queued on the stream.
        resolved: *const fn (
            user: *anyopaque,
            layer: u32,
            slots: []const u32,
        ) anyerror!void,
    };

    /// The routed block's weight source. It owns *where* an expert's bytes
    /// live — the hot/cold tier in `model/multi.zig`, driven by `model/loaded.zig`
    /// — and this file owns the arithmetic. There is one expert path per
    /// `purpose`: the router's ids are what `prepare` receives for either, and
    /// a selected expert then arrives either as packed views (`slab`) or as
    /// bf16 matrices (`fetch`). The field that the provider's own purpose does
    /// not serve refuses with `error.ProviderPurposeMismatch`, so a mismatch is
    /// a named refusal instead of an empty buffer.
    pub const ExpertProvider = struct {
        user: *anyopaque,
        /// Experts that can be resident at once: the caller's fetch-pool size.
        capacity: u32,
        /// Which arithmetic this provider serves; see `Purpose`.
        purpose: Purpose,
        /// Makes a batch of one token's selected experts of `layer` resident
        /// before the products. Never called with more than `capacity` ids.
        /// The layer is named because the tier's address space spans the whole
        /// model: an expert id alone cannot say which layer's slab to read.
        prepare: *const fn (
            user: *anyopaque,
            layer: u32,
            selected: []const u32,
        ) anyerror!void,
        /// The **prefetch ring's** issuer: fetches the next tranche of `layer`'s
        /// own route — `remaining` is that route from the batch about to run to
        /// its end — ahead of the walk. Called twice per layer batch: once
        /// before the batch loop, so the layer's first batches are already on
        /// the wire when the shared expert launches, and once after each
        /// batch's `noteReads`, so the window refills as the walk consumes it.
        ///
        /// `null` is the shipped pipeline, in which `prepare` is the only issuer
        /// and one batch (min(pool, top_k) experts) is the whole lookahead. It
        /// changes *when* a slab arrives and never what it holds, so it cannot
        /// move a result: `ROW-DIGEST` must be identical with it on and off.
        ringAhead: ?*const fn (
            user: *anyopaque,
            layer: u32,
            remaining: []const u32,
        ) anyerror!void,
        /// Called **once after every product of a batch has been queued** on
        /// the stream `slab` reads, and before the next `prepare` can plan an
        /// eviction: the read side of I-044's ordering. The provider records
        /// the compute stream's position after those products for each fetch
        /// slot the batch read, so the fetch lane that later overwrites the
        /// slot waits that event instead of the whole compute queue. `selected`
        /// is the batch `prepare` was given, in the same order.
        noteReads: *const fn (
            user: *anyopaque,
            layer: u32,
            selected: []const u32,
        ) anyerror!void,
        /// The dequantised, device-resident bf16 weights of one selected expert
        /// of `layer`. Only a `.staged` provider serves it.
        fetch: *const fn (
            user: *anyopaque,
            layer: u32,
            expert: u32,
        ) anyerror!RoutedExpert,
        /// The packed NVFP4 views of one selected expert of `layer`, live while
        /// the expert is resident. Only a `.slab` provider serves it.
        slab: *const fn (
            user: *anyopaque,
            layer: u32,
            expert: u32,
        ) anyerror!RoutedSlab,
        /// The residency directory a decode step's route can be resolved
        /// against on the device (`RouteProvider`), or `null` when this provider
        /// has none. Read only by `deviceRouteEligible`.
        route: ?RouteProvider,
        /// Called after one (expert, token)'s products, before the next expert
        /// overwrites the per-expert scratch: `[2 * intermediate]`,
        /// `[intermediate]` and `[hidden]` f32 views. Only a `.staged` provider
        /// serves it: it is the measurement path's oracle hook.
        observe: *const fn (
            user: *anyopaque,
            expert: u32,
            token: u32,
            gate_up: cuda_context.DeviceBuffer,
            act: cuda_context.DeviceBuffer,
            down: cuda_context.DeviceBuffer,
        ) anyerror!void,
    };

    /// One layer's routed pairs as the slab form batches them: the layer's
    /// distinct experts and, per expert id, its span of the pair list (see
    /// `planRoutedPairs`).
    ///
    /// It borrows `Model`'s own host scratch, so it is valid from
    /// `planRoutedPairs` until the next layer's call - which is the whole of
    /// `moeRoutedSlab`'s use.
    const RoutePlan = struct {
        /// The layer's distinct experts, ascending.
        experts: []const u32,
        /// Indexed by expert id: the pair index its span starts at.
        first: []const u32,
        /// Indexed by expert id: how many of the layer's pairs select it.
        count: []const u32,
    };

    /// Where one batch of the grouped MMA's schedule lives: its slice of the
    /// layer's pair list, of `moe_grouped_schedule` and of
    /// `moe_grouped_tables`.
    ///
    /// A batch is at most the slab tier's `capacity` experts, so a layer's
    /// route takes `ceil(distinct / capacity)` of them and their row spaces are
    /// **disjoint** ranges of the schedule but each start at row 0 of the
    /// per-batch scratch: the tile maps carry rows local to their batch, which
    /// is what lets one set of product buffers serve every batch.
    const GroupedBatch = struct {
        /// The batch's first pair index in `route_pairs`' two halves.
        pair_first: u32,
        pair_count: u32,
        /// Its first row in the schedule's gather and destination half.
        row_first: u32,
        /// Its gathered rows, a multiple of `moe.mma_rows`.
        rows: u32,
        /// Its first entry in each of the schedule's three tile arrays.
        tile_first: u32,
        tiles: u32,
        /// Its index in `moe_grouped_tables`, one `capacity`-wide table group.
        table_index: u32,
    };

    /// The three arithmetics a routed MoE can run, chosen by the shape and then
    /// asserted: `gemv` is decode's row-batched GEMV (untouched) and the A/B arm
    /// for a chunk, `int8_mma` is the prefill default (`routedExpertSlabInt8`),
    /// `dequant_hmma` is I-123's refused-bf16-activation arm and `fp4_mma` is
    /// I-119's refused W4A4 arm.
    const RoutedPrefillPath = enum { gemv, int8_mma, dequant_hmma, fp4_mma };

    /// The prefill ladder: every arithmetic the routed experts have, named once
    /// so one binary can run any rung against any other.
    ///
    /// The four rungs are priced against their own instruction ceilings on this
    /// card, not against each other, because they are different MMA families
    /// (`tools/bench/mma_family_rate.cu`, medians of 7, one card: bf16
    /// `m16n8k16` 55.73 TFLOP/s, int8 `m16n8k32` 220.72, `kind::mxf8f6f4`
    /// W4A8 219.78, `kind::mxf4nvf4` 439.53; re-run at 8,192 rounds on
    /// 2026-12-10 the same probe reads 55.52 / 219.63 / 218.56 / 436.17, i.e.
    /// every ceiling below reproduces within 0.8 %). A rung's achieved rate
    /// divided by *its* ceiling is the only comparable number; the ratio between
    /// rungs is a property of the tile, not of the instruction.
    ///
    /// | rung | ceiling | operand precision |
    /// |---|---:|---|
    /// | `bf16` | 55.73 | bf16 activation, weights dequantised bit-exactly |
    /// | `q8` | 220.72 | Q8_1 activation, weights exact in int8 |
    /// | `fp4` | 439.53 | FP4 activation, weights in place |
    /// | `w4a8` | 219.78 block-scaled / 110.65 unscaled | FP8 activation, weights in place -- **killed by operand format** |
    ///
    /// `gemv` is the fifth value and the control: decode's row-batched GEMV,
    /// bit-exact against the f32 forms, so it is the arm the other four are
    /// *correctness*-compared against even where they cannot be speed-compared.
    ///
    /// **`w4a8` is an explicit refusal, and the reason is measured rather than
    /// read.** `ptxas` accepts the mixed family in exactly one scale form,
    /// `scale_vec::1X` + `ue8m0` (one power-of-two scale per 32), while the
    /// checkpoint carries one `e4m3` per 16: every other spelling is rejected
    /// by name (`scale_vec::2X` as an illegal modifier, the `ue4m3` forms as an
    /// instruction type mismatch). Its unscaled form can read the slab in place
    /// but issues at **half** the block-scaled rate, and a per-16 scale then
    /// needs K split at 16, which is 2 MMAs per 32-K -- 1.00x bf16 before the
    /// extra epilogue. So there is no in-place W4A8 on this card; reaching one
    /// would mean requantising every expert to MXFP4 at load time, a weight
    /// format change refused against a 0.00053 KLD margin. Full proof and
    /// reproduction: `.agents/tasks/w4a8-format-closure.md`. Asking for it here
    /// returns `error.ExpertMmaUnavailable` instead of quietly running
    /// something else.
    const ExpertMma = enum { gemv, bf16, q8, fp4, fp4_two_term };

    /// Whether a prefill router's logits come from the **bf16 tensor-core tile**
    /// (`moe_router_logits`, `bf16_gemm_tile<1>`) instead of the f32 FFMA exact
    /// path (`moe_dense_f32_gemm`). **On by default**; `INFERNO_ROUTER_HMMA=0`
    /// restores the FFMA path, which is the A/B arm.
    ///
    /// The router is 6.37 ms a layer against the peer engine's 1.00 - the largest
    /// per-layer ratio left in the ledger - and 5.85 of that 6.37 is the GEMM.
    /// At the production shape (M 4,096 tokens, N 512 experts, K 2,560 hidden,
    /// 192 launches a forward) `tools/bench/router_shape` measures the FFMA path
    /// at **1.4856 ms a launch = 7.23 TF = 31 % of the 23.3 TF f32 FFMA peak**,
    /// and `moe_router_logits` at **0.3453 ms = 31.1 TF = 94.5 % of the 32.9 TF
    /// bf16 probe peak**. The cast the bf16 operand needs is 0.1383 ms a launch,
    /// because the engine's residual stream is f32 and the checkpoint's router
    /// rows are bf16.
    ///
    /// | arm | logits | + cast + top-k | x4 slices, a layer | vs FFMA |
    /// |---|---:|---:|---:|---:|
    /// | FFMA (`INFERNO_ROUTER_HMMA=0`) | 1.4856 | 1.6091 | 6.4366 ms | 1.00x |
    /// | bf16 HMMA (shipped) | 0.3453 | 0.6069 | **2.4276 ms** | **2.65x** |
    ///
    /// **Measured on the engine, not just the bench.** The router family's
    /// per-layer device time is 6.41-6.43 -> **2.43-2.44 ms** in the layer-cost
    /// table, cluster Σ **304.4 -> 116.1 ms** (rank 3 69.8 -> 26.6, i.e. 6.35 ->
    /// 2.42 ms a layer against basalt's 1.00: **6.37x -> 2.42x**), and the wall
    /// **6,096.488 -> 5,997.545 ms** (-98.9 ms, -1.62 %, 2,687 -> 2,732 t/s).
    ///
    /// The arithmetic does change, so the gate is KLD and not identity: the
    /// weights are bf16 in the checkpoint either way, and the one new term is
    /// the f32 -> bf16 rounding of the **activation**, which
    /// `tools/bench/router_shape` measures at **1.354e-3 of the tile's largest
    /// logit** (3.01e-2 absolute). The repo already gates exactly this operand
    /// precision: `moe.zig`'s `the router matches the oracle on random and tied
    /// logits` runs `launchRouterLogits` over an input rounded to bf16 and
    /// asserts the **selected ids are exact** against the f32 oracle. The KLD
    /// pair at the recorded gate condition (100 chunks, T 512, `
    /// INFERNO_SHARD_LOAD=1`) is **0.05491 -> 0.05456**, i.e. the rounding is not
    /// a cost: top-1 92.35 -> 92.22 % (base 92.26), ln(PPL/base) 0.00474 ->
    /// 0.00434, margin to the 0.05568 bar 0.00077 -> **0.00112**.
    ///
    /// Decode is not on this path: `loadedRouter` keeps the one-row kernel
    /// (`moe_dense_f32_gemm_row`) at one token, where a 64-row tile is 64x the
    /// arithmetic the step needs, so no decode arm is owed.
    fn routerHmmaEnabled() bool {
        // `INFERNO_ROUTER_HMMA=0` selects the FFMA arm. The oracle rounds its
        // own router activation on the same branch (`ref_moe.RouterOperand`,
        // asked through `routerRunsBf16`), so the device's route and the
        // oracle's are compared at one precision: `real_layers`'
        // `RouteDisagreement` is a finding about the kernels, not about the
        // rounding this tile deliberately takes.
        const value = std.posix.getenv("INFERNO_ROUTER_HMMA") orelse return true;
        return !std.mem.eql(u8, value, "0") and value.len > 0;
    }

    /// Whether a **prefilling** router whose bound matrix is `router`
    /// multiplies a bf16-rounded activation - the branch `loadedRouter` takes,
    /// asked here so the oracle can ask it too.
    ///
    /// The decode form is never on this path: `loadedRouter` keeps the one-row
    /// kernel (`moe_dense_f32_gemm_row`) while `tokens` is inside the decode
    /// form's row bound (`decode_rows_max`, which is `INFERNO_MTP_K + 1`), where
    /// a 64-row tile is 64x the arithmetic the step needs. A router that is not
    /// bound bf16 (or not bound at all) also answers false, because the tile
    /// reads the checkpoint's own bf16 rows.
    pub fn routerRunsBf16(
        router: Weight,
        tokens: u32,
        decode_rows_max: u32,
    ) bool {
        assert(tokens > 0);
        assert(router.rows() > 0);
        assert(decode_rows_max >= 1 and decode_rows_max <= mtp_k_max + 1);

        if (tokens <= decode_rows_max) {
            return false;
        } else {
            assert(tokens > decode_rows_max);
        }
        if (!routerHmmaEnabled()) {
            return false;
        } else {
            assert(routerHmmaEnabled());
        }
        return std.meta.activeTag(router) == .bf16;
    }

    /// Whether a layer's router is a plain bf16 matrix, which is what the fused
    /// one-token launch `moe_router_row_topk` multiplies. A requantised router
    /// (`.fp8`, `.q8`) keeps the two-launch path, whose GEMV is that format's
    /// own kernel.
    fn routerIsPlainBf16(self: *const Model, layer: LoadedLayer) bool {
        assert(self.layerIndexOk(layer.index));
        const router = layer.findKind(.router) orelse {
            assert(self.layerIndexOk(layer.index));
            return false;
        };
        assert(router.rows() > 0 and router.cols() > 0);
        return std.meta.activeTag(router) == .bf16;
    }

    /// The decode router's logits **and** top-k in one launch: the
    /// one-row exact GEMM and the warp selection it feeds, `moe_router_row_topk`.
    /// One token's pair is 15.7 us as two launches and 12.8 us as one
    /// (`tools/bench/router_pair_shape`, cold rotation); the arithmetic is the
    /// two kernels' own, so `moe_logits`, `moe_indices` and `moe_weights` are
    /// their bits exactly.
    fn loadedRouterRowTopk(self: *Model, layer: LoadedLayer) !void {
        assert(self.layerIndexOk(layer.index));
        self.cost_family.setPhase(.router);

        const hidden: u32 = self.config.hidden_size;
        const router = layer.findKind(.router) orelse return error.LayerNotBound;
        assert(router.cols() == hidden);
        assert(router.rows() == self.config.num_experts);
        assert(std.meta.activeTag(router) == .bf16);
        const matrix = router.bf16;
        assert(self.moe_selected.len >= self.config.num_experts_per_tok);
        assert(self.router_arrived.pointer != 0);
        try moe.launchRouterRowTopk(
            &self.moe_kernels,
            &self.ple.stream,
            &self.state.stream_in.raw,
            &matrix.data,
            &self.state.moe_logits,
            &self.state.moe_indices,
            &self.state.moe_weights,
            &self.router_arrived,
            1.0,
            self.config.num_experts,
            hidden,
            self.config.num_experts_per_tok,
        );
    }

    /// The decode **rows** router: the logits and the top-k in one launch
    /// (`moe_router_rows_topk`) over the `tokens` 2..=`dense_row_rows_max` of a
    /// verify forward, the row-batched form of `loadedRouterRowTopk`.
    ///
    /// It replaces the pair `loadedRouter` + `launchRouterTopk` this shape
    /// otherwise runs: one launch and one selection a row, on the logits the
    /// row-batched GEMM produces. The arithmetic is those two launches' own
    /// (`moe.zig`'s `the fused rows router is bit-identical to the two
    /// launches`), and the shape guards are the kernel's: a plain bf16 router,
    /// `n_experts <= 512` and `top_k <= 16`.
    fn loadedRouterRowsTopk(self: *Model, layer: LoadedLayer, tokens: u32) !void {
        assert(self.layerIndexOk(layer.index));
        assert(tokens > 1 and tokens <= moe.dense_row_rows_max);
        assert(self.decodeForm(tokens));
        self.cost_family.setPhase(.router);

        const hidden: u32 = self.config.hidden_size;
        const router = layer.findKind(.router) orelse return error.LayerNotBound;
        assert(router.cols() == hidden);
        assert(router.rows() == self.config.num_experts);
        assert(std.meta.activeTag(router) == .bf16);
        const matrix = router.bf16;
        assert(self.router_arrived.pointer != 0);
        try moe.launchRouterRowsTopk(
            &self.moe_kernels,
            &self.ple.stream,
            &self.state.stream_in.raw,
            &matrix.data,
            &self.state.moe_logits,
            &self.state.moe_indices,
            &self.state.moe_weights,
            &self.router_arrived,
            1.0,
            tokens,
            self.config.num_experts,
            hidden,
            self.config.num_experts_per_tok,
        );
    }

    /// The MoE block's router logits on a loaded layer (the shared-expert and
    /// routed halves both read them).
    fn loadedRouter(self: *Model, layer: LoadedLayer, tokens: u32) !void {
        assert(tokens > 0);
        assert(layer.index < self.plan.layer_count);
        self.cost_family.setPhase(.router);

        const hidden: u32 = self.config.hidden_size;
        const router = layer.findKind(.router) orelse return error.LayerNotBound;
        if (router.cols() != hidden or
            router.rows() != self.config.num_experts)
        {
            return error.LayerNotBound;
        } else {
            assert(router.cols() == hidden);
        }
        if (self.decodeForm(tokens)) {
            try self.denseF32RowRows(
                &self.state.stream_in.raw,
                router,
                &self.state.moe_logits,
                tokens,
                1.0,
                self.config.num_experts,
                0,
            );
        } else if (routerRunsBf16(router, tokens, self.mtp_rows_max)) {
            // The bf16 tile's operand is the checkpoint's own weight rows, and
            // the activation is the residual stream rounded once - the cast the
            // linear-attention and indexed blocks already take at their own
            // start, repeated here because this launch must not depend on
            // another block having left `stream_bf16` current.
            const matrix = router.bf16;
            try glue.launchCastF32Bf16(
                &self.glue_kernels,
                self.ple.stream.handle,
                self.state.stream_in.raw.pointer,
                self.state.stream_bf16.raw.pointer,
                tokens * hidden,
            );
            try moe.launchRouterLogits(
                &self.moe_kernels,
                &self.ple.stream,
                &self.state.stream_bf16.raw,
                &matrix.data,
                &self.state.moe_logits,
                tokens,
                self.config.num_experts,
                hidden,
            );
        } else {
            try self.denseF32(
                &self.state.stream_in.raw,
                router,
                &self.state.moe_logits,
                tokens,
                1.0,
            );
        }
    }

    /// The one-row Q8 shared gate/up pair and its `moe_silu_mul` in one launch.
    /// Returns false for every other shape so the existing pair plus silu path
    /// remains the fallback; the fused launch writes `moe_shared_act` directly.
    /// `INFERNO_SHARED_GATE_UP_SILU=0` is the isolated A/B control for this arm.
    fn sharedGateUpSilu(
        self: *Model,
        gate: Weight,
        up: Weight,
        first: u32,
        tokens: u32,
    ) !bool {
        if (tokens != 1 or !self.decodeForm(tokens)) return false;
        if (std.posix.getenv("INFERNO_SHARED_GATE_UP_SILU")) |fuse_value| {
            // The default is the fused path; an empty value is treated as
            // disabled, matching the existing expert-fusion A/B switches.
            if (fuse_value.len == 0 or std.mem.eql(u8, fuse_value, "0")) return false;
        }
        if (std.meta.activeTag(gate) != .q8 or std.meta.activeTag(up) != .q8) {
            return false;
        }
        const left = gate.q8;
        const right = up.q8;
        if (left.rows != right.rows or left.cols != right.cols) return false;

        const row_bytes: u64 = @as(u64, left.cols) * f32_bytes;
        const activation = state_module.view(
            &self.state.stream_in.raw,
            @as(u64, first) * row_bytes,
            row_bytes,
        );
        const act = state_module.view(
            &self.state.moe_shared_act,
            0,
            @as(u64, tokens) * left.rows * f32_bytes,
        );
        try gemv.launchGemvQ8PairF32xSilu(
            &self.gemv_kernels,
            &self.ple.stream,
            &left.codes,
            &left.scales,
            &right.codes,
            &right.scales,
            &activation,
            &act,
            .{ .n = left.rows, .k = left.cols },
        );
        return true;
    }

    /// The shared expert's gate, up, `silu`, down and sigmoid gate weight, with
    /// no combine: the routed half adds its sum through the same
    /// `model_moe_combine` launch.
    fn loadedSharedExpert(self: *Model, layer: LoadedLayer, tokens: u32) !void {
        assert(tokens > 0);
        assert(self.layerIndexOk(layer.index));
        self.cost_family.setPhase(.shared_expert);

        const hidden: u32 = self.config.hidden_size;
        const shared: u32 = self.config.shared_expert_intermediate_size;
        const gate = layer.findKind(.shared_gate) orelse
            return error.LayerNotBound;
        const up = layer.findKind(.shared_up) orelse return error.LayerNotBound;
        const down = layer.findKind(.shared_down) orelse
            return error.LayerNotBound;
        if (layer.params.shared_gate == null) {
            return error.LayerNotBound;
        } else {
            assert(layer.params.shared_gate != null);
        }
        if (gate.rows() != shared or up.rows() != shared or
            gate.cols() != hidden or up.cols() != hidden or
            down.rows() != hidden or down.cols() != shared)
        {
            // A rank-sliced bind is the reversal path and needs a peer gather
            // before the down projection contracts; it is never answered from
            // a partial activation.
            return error.SharedExpertNeedsGather;
        } else {
            assert(down.cols() == shared);
        }
        // **The expert's gate/up and `silu * up` are one gather tile wide.** Those
        // two buffers were 7,680 B/token of the arena (126 MB at a 16,384-token
        // chunk) for a stage whose rows are independent: the projections, the
        // activation and the down product are all per row, and the down product
        // lands in `moe_shared_out` at the row the tile starts at, which the
        // combine then reads the whole chunk of. So a wide chunk runs the expert
        // in tiles with the weights resident - the same arithmetic per row, the
        // same launches, fewer rows each.
        // The MoE block's boundary span starts at the shared expert's first
        // launch (`INFERNO_MOE_SPAN`, no-op unless that instrument is armed).
        // A layer outside the plan (the MTP draft layer) has no combine on
        // this path, so it is left out rather than opened and orphaned.
        if (layer.index < self.plan.layer_count) {
            self.moe_span.beginBlock(self.ple.stream, layer.index, tokens);
        }
        const tile: u32 = forward_arena.moe_tile_tokens;
        assert(tile > 0);
        var start: u32 = 0;
        while (start < tokens) {
            const rows: u32 = @min(tile, tokens - start);
            assert(rows > 0);
            const fused_silu = try self.sharedGateUpSilu(gate, up, start, rows);
            if (!fused_silu) {
                try self.sharedGateUp(gate, up, start, rows);
                try moe.launchSiluMul(
                    &self.moe_kernels,
                    &self.ple.stream,
                    &self.state.moe_shared_gate_up,
                    rows,
                    shared,
                    &self.state.moe_shared_act,
                );
            }
            const hidden_bytes: u64 = @as(u64, hidden) * @sizeOf(f32);
            if (self.decodeForm(rows)) {
                // The tile's own destination rows: `denseF32RowRows` addresses
                // row `r` of what it is handed, so the chunk offset is a view.
                const rows_out = state_module.view(
                    &self.state.moe_shared_out,
                    @as(u64, start) * hidden_bytes,
                    @as(u64, rows) * hidden_bytes,
                );
                try self.denseF32RowRows(
                    &self.state.moe_shared_act,
                    down,
                    &rows_out,
                    rows,
                    1.0,
                    hidden,
                    0,
                );
                start += rows;
                continue;
            }
            const destination = state_module.view(
                &self.state.moe_shared_out,
                @as(u64, start) * hidden_bytes,
                @as(u64, rows) * hidden_bytes,
            );
            try self.denseF32(
                &self.state.moe_shared_act,
                down,
                &destination,
                rows,
                1.0,
            );
            start += rows;
        }
        assert(start == tokens);
    }

    /// One combine launch: the routed sum in router slot order plus the
    /// sigmoid-gated shared expert. `top_k = 0` is the routed-absent form.
    fn combineLoaded(
        self: *Model,
        layer: LoadedLayer,
        tokens: u32,
        top_k: u32,
        out: *const cuda_context.DeviceBuffer,
        injection: ?glue.InjectionRecord,
    ) !void {
        assert(tokens > 0);
        self.cost_family.setPhase(.routed_experts);
        assert(self.layerIndexOk(layer.index));

        const logit = layer.params.shared_gate orelse
            return error.LayerNotBound;
        assert(out.bytes >= @as(u64, tokens) * self.config.hidden_size * 4);
        // The combine's index array and the buffer's layout are one choice:
        // `.slot` reads the slot out of `moe_slots`, `.expert` the expert id out
        // of `moe_indices`. Passing the other one reads another expert's
        // product, so the two are selected together and nowhere else.
        const index = switch (self.state.combine_layout) {
            .slot => self.state.moe_slots.pointer,
            .expert => self.state.moe_indices.pointer,
        };
        assert(index != 0);
        try glue.launchMoeCombine(
            &self.glue_kernels,
            self.ple.stream.handle,
            self.state.moe_expert_out.raw.pointer,
            index,
            self.state.moe_weights.pointer,
            self.state.moe_shared_out.pointer,
            logit.pointer,
            self.state.stream_in.raw.pointer,
            out.pointer,
            tokens,
            self.config.hidden_size,
            top_k,
            injection,
        );
        // The MoE block's boundary span ends after the combine launch
        // (`INFERNO_MOE_SPAN`, no-op unless armed).
        self.moe_span.endBlock(self.ple.stream, layer.index, tokens);
    }

    fn moeBlockLoaded(self: *Model, layer: LoadedLayer, tokens: u32) !void {
        assert(tokens > 0);
        assert(layer.index < self.plan.layer_count);

        try self.loadedRouter(layer, tokens);
        try self.loadedSharedExpert(layer, tokens);
        try self.combineLoaded(layer, tokens, 0, &self.state.moe_shared_gated, null);
    }

    /// The **whole** routed MoE block over a loaded layer: router logits and
    /// top-k, the shared expert, every selected expert fetched through the
    /// tier's provider, and the one combine that adds them. Writes
    /// `stream_out`; this is the loaded path's MoE, not a second one.
    ///
    /// The provider is called once per token (`prepare`) so a token's selected
    /// experts are resident together, then once per selected expert
    /// (`fetch`), and once after each expert's products (`observe`). That
    /// ordering is what lets a 12-slab fetch pool serve a 10-expert route.
    pub fn runLoadedMoe(
        self: *Model,
        index: u32,
        tokens: u32,
        provider: ExpertProvider,
    ) !void {
        const loaded = switch (self.weights) {
            .loaded => |source| source,
            .fixture => return error.NotLoaded,
        };
        assert(tokens > 0);
        assert(tokens <= self.state.tokens_max);
        const layer = loaded.layer(index) orelse return error.LayerNotBound;
        try self.moeBlockRouted(layer, tokens, provider, null);
    }

    /// Whether one layer's route runs on the device: the resolver writes the
    /// grouped GEMV's own tables and a residency flag, and the host reads the
    /// flag instead of the ids.
    ///
    /// **One predicate, named once.** Every term is either a shape this kernel
    /// does not serve or an instrument that reads the host route:
    ///
    /// * `tokens` 1..=`dense_row_rows_max` - the decode step or a verify's
    ///   rows; a chunk keeps the row-batched prefill path. A verify row count
    ///   must be in the decode form (`decodeForm`), which is the form whose
    ///   products read the row-batched grouped GEMV this resolver feeds.
    /// * `.slot` - `.expert` is expert-parallel, whose route names peers'
    ///   experts this rank's directory has no entry for: a peer is not a miss,
    ///   and the resolver cannot tell the two apart.
    /// * `capacity == top_k` - one batch is the whole route, which is what makes
    ///   `group_count = top_k` the layer's whole product (one token) and the
    ///   rows table's `tokens * top_k` capacity the route's bound.
    /// * `ringAhead == null` - the prefetch ring issues copies the resolver's
    ///   launch does not wait for (`awaitPending` orders a planned move, and the
    ///   device path plans none).
    /// * no instrument that reads the host route: `route_audit`, `route_dump`,
    ///   `route_stats`, `host_gap`.
    /// * the layer is inside the tier's own range, which is what makes the
    ///   directory's row `layer - first_layer`.
    /// The terms of `deviceRouteEligible` that do not name a layer: the shape
    /// the resolver serves and the instruments that read the host route. One
    /// spelling for the per-layer predicate and for `routeSpecArmed`, which
    /// asks the same question about the whole step before it commits to a
    /// snapshot capture and a cross-rank miss agreement.
    fn routeTermsHold(
        self: *const Model,
        tokens: u32,
        provider: ExpertProvider,
        top_k: u32,
    ) bool {
        assert(tokens > 0);
        assert(top_k > 0);

        if (tokens > moe.dense_row_rows_max) return false;
        if (tokens != 1 and !self.decodeForm(tokens)) return false;
        if (provider.purpose != .slab) return false;
        if (provider.route == null) return false;
        if (self.state.combine_layout != .slot) return false;
        if (provider.capacity != top_k) return false;
        if (provider.ringAhead != null) return false;
        if (self.route_audit.enabled or self.route_dump.enabled or
            self.route_stats.enabled or self.host_gap.enabled)
        {
            return false;
        }
        return true;
    }

    fn deviceRouteEligible(
        self: *const Model,
        layer: LoadedLayer,
        tokens: u32,
        provider: ExpertProvider,
        top_k: u32,
    ) bool {
        assert(tokens > 0);
        assert(top_k > 0);
        assert(self.layerIndexOk(layer.index));

        if (!self.routeTermsHold(tokens, provider, top_k)) return false;
        const route = provider.route.?;
        if (layer.index < route.first_layer or
            layer.index >= route.first_layer + route.layers)
        {
            return false;
        }
        return true;
    }

    /// The device route path for one layer: the resolver, the status readback,
    /// and - when every selected expert was resident - the two grouped launches
    /// over the tables the resolver wrote.
    ///
    /// Returns `true` when the layer is done (products queued and the route
    /// booked) and `false` when a selected expert is not resident, in which case
    /// the caller takes the eager path: the ids are read back and the layer runs
    /// exactly as it did before. A miss costs one extra ids readback on the
    /// layer that missed, and nothing at all on the layers that do not.
    ///
    /// **What the host no longer does per layer.** `planRoutedPairs`' counting
    /// sort, ten `provider.slab` metadata walks, the record build in pinned host
    /// memory, both H2D table copies and the pinned ring's event poll. What it
    /// still does is one readback and one barrier (`route_ids`' site), the
    /// shared expert, two launches and one booking call - the barrier is A1's
    /// and what A2 removes.
    fn moeRoutedDevice(
        self: *Model,
        layer: LoadedLayer,
        tokens: u32,
        provider: ExpertProvider,
        top_k: u32,
    ) !bool {
        assert(tokens == 1);
        assert(layer.index < self.plan.layer_count);
        assert(provider.purpose == .slab);
        assert(provider.capacity == top_k);
        assert(self.state.combine_layout == .slot);
        assert(top_k <= moe.route_resolve_max_topk);
        const route = provider.route orelse
            return error.ProviderPurposeMismatch;
        assert(layer.index >= route.first_layer and
            layer.index < route.first_layer + route.layers);

        const hidden: u32 = self.config.hidden_size;
        const intermediate: u32 = self.config.moe_intermediate_size;
        const pair_bytes: u64 = gemv.f32_group_pair_bytes;
        const group_bytes: u64 = gemv.f32_group_bytes;
        // Two regions of the one scratch `routedExpertSlabGrouped` fills: the
        // fused gate/up records, then the down records. The resolver writes
        // both, so there is no host table and no copy.
        const pair_width: u64 = @as(u64, top_k) * pair_bytes;
        const table_bytes: u64 = @as(u64, top_k) * group_bytes;
        assert(self.state.moe_gemv_groups.bytes >= pair_width + table_bytes);
        const pairs = state_module.view(&self.state.moe_gemv_groups, 0, pair_width);
        const groups = state_module.view(
            &self.state.moe_gemv_groups,
            pair_width,
            table_bytes,
        );

        const local_layer = layer.index - route.first_layer;
        assert(local_layer < route.layers);
        // This layer's own status record inside the mask page's tail, where
        // the resolver writes its miss flag and resolved slots. A1 reads it
        // per layer; a speculative step leaves it for `finishFiniteness`'s
        // single end-of-step read.
        assert((@as(u64, top_k) + 1) * 4 <= route_status_stride_bytes);
        const status_record = state_module.view(
            &route.status,
            @as(u64, local_layer) * route_status_stride_bytes,
            route_status_stride_bytes,
        );
        try moe.launchRouteResolve(
            &self.moe_kernels,
            &self.ple.stream,
            .{
                .indices = &self.state.moe_indices,
                .dir = &route.dir,
                .scale2 = &route.scale2,
                .extents = &route.extents,
                .hot_base = route.hot_base,
                .pool_base = route.pool_base,
                .slot_stride = route.slot_stride,
                .hot_slots = route.hot_slots,
                .local_layer = local_layer,
                .owners = route.owners,
                .x = &self.state.stream_in.raw,
                .act = &self.state.moe_act.raw,
                .expert_out = &self.state.moe_expert_out.raw,
                .pairs = &pairs,
                .groups = &groups,
                .status = &status_record,
                .hidden = hidden,
                .intermediate = intermediate,
                .top_k = top_k,
                // `.slot` is the predicate's own shape; the kernel takes the
                // layout rather than assuming it, so the `.expert` row rule is
                // a tested branch and not a dead one.
                .expert_layout = self.state.combine_layout == .expert,
            },
        );
        if (self.route_spec_active) {
            // **A2: the speculative path.** No status readback and no host
            // barrier: the shared expert and the two grouped launches queue
            // straight behind the resolver on the compute stream, so the
            // stream never drains at the layer. The products read the tables
            // the resolver wrote in launch order; a miss row is an inert
            // `x == null` record the kernels zero rather than dereference, so
            // the void token stays finite until the end-of-step flag read
            // (`finishFiniteness`) sees the record and retries it eagerly.
            try self.pumpIncomingHop();
            try self.loadedSharedExpert(layer, tokens);
            self.cost_family.setPhase(.routed_experts);
            try gemv.launchGemvNvfp4F32SplitGroupedGateUp(
                &self.gemv_kernels,
                &self.ple.stream,
                &pairs,
                intermediate,
                hidden,
                top_k,
            );
            try gemv.launchGemvNvfp4F32SplitGrouped(
                &self.gemv_kernels,
                &self.ple.stream,
                &groups,
                hidden,
                intermediate,
                top_k,
            );
            assert(local_layer < 64);
            self.route_spec_mask |= @as(u64, 1) << @intCast(local_layer);
            return true;
        }
        // **The shared expert is route-independent, so it is queued before
        // the readback wait.** Its three launches read `stream_in` and write
        // only their own buffers; the resolver writes the tables and the
        // status record, and the routed products read those. Queuing the
        // shared chain here, while the device is still running the router and
        // resolver, keeps the host ahead of its 12.6 + 0.3 + 6.3 us of device
        // work instead of racing it launch-by-launch after the synchronise has
        // drained the queue (W13-OMEAS §2.3's two seams, ~0.5 ms/token).
        // A miss still takes the eager path below, which queues the same
        // shared launches after its own prepare; the same values are written
        // twice, so the arithmetic and the combine's input are unchanged.
        try self.loadedSharedExpert(layer, tokens);
        self.cost_family.setPhase(.routed_experts);
        // **The route readback, now the residency flag.** The same site and the
        // same one barrier per layer the ids paid; the record carries the
        // status word and the slots the booking call needs, so the host never
        // builds a route to read it.
        var status: [1 + moe.route_resolve_max_topk]u32 = undefined;
        const status_words = status[0 .. @as(usize, top_k) + 1];
        assert(status_words.len * 4 <= status_record.bytes);
        var route_timer = std.time.Timer.start() catch null;
        try self.state.downloadRawAt(
            &status_record,
            std.mem.sliceAsBytes(status_words),
            .route_ids,
        );
        const miss = status_words[0] != 0;
        if (route_timer) |*timer| {
            const lap = timer.read();
            self.timings.route_ns += lap;
            if (self.cost.enabled) self.cost.route_ns[layer.index] += lap;
        }
        if (miss) {
            self.route_eager_miss = true;
            // A selected expert this rank does not hold: the layer runs the
            // eager path from the top, ids and all. The resolver's table rows
            // are discarded with the layer's other scratch.
            return false;
        }
        // The readback just blocked the host while the device ran this layer;
        // if the next slice is published by now its hop copy can move beside
        // the rest of the layer (`moeBlockRouted`'s own note).
        try self.pumpIncomingHop();
        try gemv.launchGemvNvfp4F32SplitGroupedGateUp(
            &self.gemv_kernels,
            &self.ple.stream,
            &pairs,
            intermediate,
            hidden,
            top_k,
        );
        try gemv.launchGemvNvfp4F32SplitGrouped(
            &self.gemv_kernels,
            &self.ple.stream,
            &groups,
            hidden,
            intermediate,
            top_k,
        );
        // The route is booked from the slots the resolver returned: the
        // counters `prepare` would have kept, and the per-slot read markers
        // `noteReads` records - after the products that read them are queued.
        try route.resolved(
            provider.user,
            layer.index,
            status_words[1..][0..top_k],
        );
        return true;
    }

    /// The device route path for a **verify** (`tokens` 2..=`dense_row_rows_max`):
    /// the rows form of `moeRoutedDevice`. The resolver builds the union group
    /// table and the route-pair table on the device from the `tokens * top_k`
    /// ids `launchRouterTopk` wrote, one record per distinct expert in the
    /// order `planRoutedPairs` + `routedExpertSlabGroupedRows` build on the
    /// host, and the host reads back the status record
    /// (`[miss_flag, distinct, slots...]`) instead of the ids.
    ///
    /// Returns `false` on a miss - any selected expert whose directory entry is
    /// `route_no_slot` - so the caller runs the eager path for the layer
    /// unchanged, exactly as the one-row form does. On a hit the two
    /// row-batched grouped launches run over `distinct` groups in one launch
    /// each, and the distinct experts' slots are booked through
    /// `route.resolved`. With `route_spec_active` no status readback happens:
    /// the resolver zeroes a miss's destination rows so the void rows stay
    /// finite and `finishFiniteness` retries the step.
    fn moeRoutedDeviceRows(
        self: *Model,
        layer: LoadedLayer,
        tokens: u32,
        provider: ExpertProvider,
        top_k: u32,
    ) !bool {
        assert(tokens > 1 and tokens <= moe.dense_row_rows_max);
        assert(tokens <= self.mtp_rows_max);
        assert(self.decodeForm(tokens));
        assert(layer.index < self.plan.layer_count);
        assert(provider.purpose == .slab);
        assert(provider.capacity == top_k);
        assert(self.state.combine_layout == .slot);
        assert(top_k > 0 and top_k <= moe.route_resolve_max_topk);
        const route = provider.route orelse
            return error.ProviderPurposeMismatch;
        assert(layer.index >= route.first_layer and
            layer.index < route.first_layer + route.layers);

        const hidden: u32 = self.config.hidden_size;
        const intermediate: u32 = self.config.moe_intermediate_size;
        const pairs: u32 = tokens * top_k;
        const pair_bytes: u64 = gemv.f32_group_pair_rows_bytes;
        const group_bytes: u64 = gemv.f32_group_rows_bytes;
        // Two regions of the one scratch `routedExpertSlabGroupedRows` fills:
        // the fused gate/up records, then the down records. The resolver writes
        // both, so there is no host table and no copy.
        const pair_width: u64 = @as(u64, pairs) * pair_bytes;
        const groups_width: u64 = @as(u64, pairs) * group_bytes;
        assert(self.state.moe_gemv_groups.bytes >= pair_width + groups_width);
        const pair_table = state_module.view(
            &self.state.moe_gemv_groups,
            0,
            pair_width,
        );
        const group_table = state_module.view(
            &self.state.moe_gemv_groups,
            pair_width,
            groups_width,
        );
        // The route-pair table the records point into: sources then
        // destinations, `[2][tokens * top_k]`, the region the eager path
        // uploads from `planRoutedPairs`.
        const route_table = state_module.view(
            &self.state.moe_route,
            0,
            @as(u64, pairs) * 2 * @sizeOf(u32),
        );

        const local_layer = layer.index - route.first_layer;
        assert(local_layer < route.layers);
        assert((@as(u64, pairs) + 2) * 4 <= route_rows_status_stride_bytes);
        const status_record = state_module.view(
            &route.rows_status,
            @as(u64, local_layer) * route_rows_status_stride_bytes,
            route_rows_status_stride_bytes,
        );
        try moe.launchRouteResolve(
            &self.moe_kernels,
            &self.ple.stream,
            .{
                .indices = &self.state.moe_indices,
                .dir = &route.dir,
                .scale2 = &route.scale2,
                .extents = &route.extents,
                .hot_base = route.hot_base,
                .pool_base = route.pool_base,
                .slot_stride = route.slot_stride,
                .hot_slots = route.hot_slots,
                .local_layer = local_layer,
                .owners = route.owners,
                .x = &self.state.stream_in.raw,
                .act = &self.state.moe_act.raw,
                .expert_out = &self.state.moe_expert_out.raw,
                .pairs = &pair_table,
                .groups = &group_table,
                .status = &status_record,
                .hidden = hidden,
                .intermediate = intermediate,
                .top_k = top_k,
                // `.slot` is the predicate's own shape; the kernel takes the
                // layout rather than assuming it, so the `.expert` row rule is
                // a tested branch and not a dead one.
                .expert_layout = self.state.combine_layout == .expert,
                .tokens = tokens,
                .route_table = &route_table,
            },
        );
        if (self.route_spec_active) {
            // **A2 on the rows form.** No status readback and no host wait:
            // the shared expert and the two row-batched grouped launches queue
            // straight behind the resolver on the compute stream. The grouped
            // launches read `distinct` from the resolver's status record on
            // the device (`launchGemv...RowsCounted`), so the grid is a one
            // wave shaped from the real count instead of the route's pair
            // bound; a miss's destination rows are zeroed by the resolver, so
            // the void rows stay finite until `finishFiniteness` reads the
            // miss flag and retries the step eagerly.
            try self.pumpIncomingHop();
            try self.loadedSharedExpert(layer, tokens);
            self.cost_family.setPhase(.routed_experts);
            try gemv.launchGemvNvfp4F32SplitGroupedGateUpRowsCounted(
                &self.gemv_kernels,
                &self.ple.stream,
                &pair_table,
                &status_record,
                &self.state.stream_in.raw,
                &self.state.moe_act.raw,
                intermediate,
                hidden,
                pairs,
            );
            try gemv.launchGemvNvfp4F32SplitGroupedRowsCounted(
                &self.gemv_kernels,
                &self.ple.stream,
                &group_table,
                &status_record,
                &self.state.moe_act.raw,
                &self.state.moe_expert_out.raw,
                hidden,
                intermediate,
                pairs,
            );
            assert(local_layer < 64);
            self.route_spec_mask |= @as(u64, 1) << @intCast(local_layer);
            return true;
        }
        // The shared expert is route-independent, so it is queued before the
        // status readback wait and overlaps the router and resolver on the
        // device (the one-row form's order, MOESEAM B).
        try self.loadedSharedExpert(layer, tokens);
        self.cost_family.setPhase(.routed_experts);
        var status_words: [route_rows_status_stride_words]u32 = undefined;
        const words = status_words[0 .. @as(usize, pairs) + 2];
        assert(words.len * 4 <= status_record.bytes);
        var route_timer = std.time.Timer.start() catch null;
        try self.state.downloadRawAt(
            &status_record,
            std.mem.sliceAsBytes(words),
            .route_ids,
        );
        if (route_timer) |*timer| {
            const lap = timer.read();
            self.timings.route_ns += lap;
            if (self.cost.enabled) self.cost.route_ns[layer.index] += lap;
        }
        if (words[0] != 0) {
            self.route_eager_miss = true;
            // A selected expert this rank does not hold: the layer takes the
            // eager path from the top, ids and all, exactly as the one-row
            // form does. The tables written above are discarded with the
            // layer's other scratch.
            return false;
        }
        try self.pumpIncomingHop();
        const distinct: u32 = words[1];
        assert(distinct > 0 and distinct <= pairs);
        try gemv.launchGemvNvfp4F32SplitGroupedGateUpRows(
            &self.gemv_kernels,
            &self.ple.stream,
            &pair_table,
            &self.state.stream_in.raw,
            &self.state.moe_act.raw,
            intermediate,
            hidden,
            distinct,
        );
        try gemv.launchGemvNvfp4F32SplitGroupedRows(
            &self.gemv_kernels,
            &self.ple.stream,
            &group_table,
            &self.state.moe_act.raw,
            &self.state.moe_expert_out.raw,
            hidden,
            intermediate,
            distinct,
        );
        try route.resolved(
            provider.user,
            layer.index,
            words[2..][0..@as(usize, distinct)],
        );
        return true;
    }

    /// The routed MoE block's one implementation: router, shared expert,
    /// top-k, every selected expert through the provider, one combine into
    /// `stream_out`. `forwardLayer` reaches it from `moeBlock`, with the
    /// provider the loaded model installed; the stage-L harness reaches it
    /// through `runLoadedMoe`, with a provider that also accumulates its
    /// oracle. One body, one spelling of the arithmetic.
    ///
    /// The provider's `purpose` decides how a selected expert's weights are
    /// multiplied: `.slab` reads the tier's packed NVFP4 where it lies, and
    /// `.staged` runs the bf16 reference product over host-dequantised weights.
    /// The routing, the shared expert and the combine are the same code either
    /// way, which is what makes the two comparable at all.
    fn moeBlockRouted(
        self: *Model,
        layer: LoadedLayer,
        tokens: u32,
        provider: ExpertProvider,
        injection: ?glue.InjectionRecord,
    ) !void {
        assert(tokens > 0);
        assert(tokens <= self.state.tokens_max);
        const hidden: u32 = self.config.hidden_size;
        const intermediate: u32 = self.config.moe_intermediate_size;
        const top_k: u32 = self.config.num_experts_per_tok;
        assert(top_k > 0);

        // One launch for the pair when the router is a plain bf16 product: the
        // one-row `moe_router_row_topk` at one token and the row-batched
        // `moe_router_rows_topk` on the decode form's verify rows, each writing
        // the logits and the top-k together. Every other shape and weight keeps
        // the two launches.
        const router_rows_topk = tokens > 1 and tokens <= moe.dense_row_rows_max and
            self.decodeForm(tokens) and self.routerIsPlainBf16(layer);
        const row_topk = tokens == 1 and self.routerIsPlainBf16(layer);
        if (row_topk) {
            try self.loadedRouterRowTopk(layer);
        } else if (router_rows_topk) {
            try self.loadedRouterRowsTopk(layer, tokens);
        } else {
            try self.loadedRouter(layer, tokens);
        }
        // The route is downloaded **before** the shared expert is launched, and
        // that order is load-bearing for the fetch pipeline (I-060). The ids
        // are what the tier plans its fetch from, so every kernel queued before
        // the download is a kernel the fetch cannot overlap; downloading first
        // makes the router's own wait the only one. The shared expert's launch
        // then goes *inside* the first batch's loop, after that batch's
        // `prepare` and before its products. The fetch lanes wait the
        // per-slot read markers of the previous batch, which are recorded
        // before this layer's router and shared expert are queued, so the
        // copies run under the shared expert instead of behind it. Nothing
        // about the arithmetic changes - the shared expert writes its own
        // buffers and the combine reads both halves after every product is
        // queued.
        if (row_topk) {
            assert(tokens == 1);
        } else if (router_rows_topk) {
            assert(tokens > 1);
            assert(self.decodeForm(tokens));
        } else {
            try moe.launchRouterTopk(
                &self.moe_kernels,
                &self.ple.stream,
                &self.state.moe_logits,
                &self.state.moe_indices,
                &self.state.moe_weights,
                tokens,
                self.config.num_experts,
                self.config.num_experts,
                top_k,
            );
        }
        // Expert parallel: this rank owns a contiguous range of the experts and
        // computes only those. `shard` is what makes `moeRoutedSlab`'s pair plan
        // skip a peer's experts - they are not in this rank's tier, so a batch
        // that named one would address another expert's slab.
        //
        // The gather runs on **every** rank, including a rank whose shard served
        // no selected expert of this layer (its range still has to be copied),
        // and the combine then reads the whole `[num_experts]` buffer by expert
        // id. That is the `.expert` layout's whole purpose: one contiguous range
        // per peer, one copy per peer per layer, no per-token routing on the
        // receiving side.
        //
        // **Both** conditions, because a joined cluster is not enough: the
        // replica deployment also joins one (for the vocabulary-band head
        // gather, `forwardHeadBf16`) and still computes the whole route on every
        // rank. It is the `.expert` layout that says the products are exchanged.
        const expert_parallel =
            self.cluster != null and self.state.combine_layout == .expert;
        const shard: ?ClusterShard = if (expert_parallel)
            .{
                .first = self.cluster.?.expert_first,
                .count = self.cluster.?.expert_count,
            }
        else
            null;
        // **The device route path.** When the provider publishes a residency
        // directory, one decode token's route is resolved on the device: the
        // resolver writes the grouped GEMV's own tables and a residency flag,
        // and the host reads the flag instead of the ids. `deviceRouteEligible`
        // is the whole condition, named once; a layer it refuses - and a layer
        // whose route names an expert this rank does not hold - runs the eager
        // path below unchanged.
        const gap = tokens == 1 and self.host_gap.enabled;
        const device_route = if (self.deviceRouteEligible(layer, tokens, provider, top_k))
            if (tokens == 1)
                try self.moeRoutedDevice(layer, tokens, provider, top_k)
            else
                try self.moeRoutedDeviceRows(layer, tokens, provider, top_k)
        else
            false;
        if (device_route) {
            // The device path is the `.slot` form (one token or a verify's
            // rows): the route is this rank's whole, so there is no shard to
            // skip and no peer product to gather, and no host-gap phase to lap
            // (`deviceRouteEligible` excludes the instrument).
            assert(!expert_parallel and shard == null);
            assert(!gap);
            assert(self.state.combine_layout == .slot);
            assert(provider.capacity == top_k);
        } else {
            const count: usize = @as(usize, tokens) * top_k;
            assert(self.moe_selected.len >= count);
            // The mark is queued on the compute stream ahead of the ids copy, so
            // once the copy's synchronise returns the mark is complete and the
            // span to the previous layer's mark is the device's own per-layer
            // time. See `RouteAudit`.
            const copy_before = self.state.copy_ns;
            const wait_before = self.state.wait_ns;
            if (self.route_audit.enabled and tokens == 1) {
                try self.markRoute();
            } else {
                assert(!self.route_audit.enabled or tokens > 1);
            }
            var route_timer = std.time.Timer.start() catch null;
            try self.state.downloadRawAt(
                &self.state.moe_indices,
                std.mem.sliceAsBytes(self.moe_selected[0..count]),
                .route_ids,
            );
            // The post-readback phase table (`INFERNO_HOST_GAP`) starts here: the
            // stream is drained, so every host nanosecond until the next launch
            // reaches the device is device idle time.
            if (gap) self.host_gap.mark();
            // The readback just blocked the host while the device ran this layer;
            // if the next slice is published by now its hop copy can move beside
            // the rest of the layer, so ask the pump before queueing the products.
            try self.pumpIncomingHop();
            if (gap) self.host_gap.lap(&self.host_gap.pump_ns);
            if (route_timer) |*timer| {
                const lap = timer.read();
                self.timings.route_ns += lap;
                if (gap) self.host_gap.route_ns += lap;
                if (self.cost.enabled) self.cost.route_ns[layer.index] += lap;
            }
            if (self.route_audit.enabled and tokens == 1) {
                try self.noteRouteReadback(layer.index, copy_before, wait_before);
            } else {
                assert(!self.route_audit.enabled or tokens > 1);
            }
            // The route is now on the host, so it is both this layer's fetch plan
            // and the next layer's only available prediction. The call records the
            // prediction statistics when they are asked for and does nothing else.
            self.observeRoute(layer.index, tokens, top_k);
            assert(provider.capacity > 0);
            if (provider.capacity > top_k) {
                return error.ProviderCapacityTooLarge;
            } else {
                assert(provider.capacity <= top_k);
            }
            // The two purposes batch differently and cannot share an iteration
            // order: `.slab` groups the layer's pairs by expert (`moeRoutedSlab`,
            // one launch chain per expert) and `.staged` walks one token's route at
            // a time (`moeRoutedStaged`, one chain per pair, which is what its
            // per-pair oracle hook records).
            switch (provider.purpose) {
                .slab => try self.moeRoutedSlab(layer, tokens, provider, top_k, shard),
                .staged => try self.moeRoutedStaged(layer, tokens, provider, top_k),
            }
            if (gap) self.host_gap.lap(&self.host_gap.routed_ns);
        }

        if (expert_parallel) {
            const cluster = self.cluster.?;
            try cluster.gather_experts(
                cluster.user,
                &self.state.moe_expert_out.raw,
                tokens,
                hidden,
            );
            if (gap) self.host_gap.lap(&self.host_gap.gather_ns);
        } else {
            assert(shard == null);
        }
        try self.combineLoaded(layer, tokens, top_k, &self.state.stream_out, injection);
        if (gap) {
            self.host_gap.lap(&self.host_gap.combine_ns);
            self.host_gap.moe_ns += self.host_gap.last_ns - self.host_gap.mark_ns;
            self.host_gap.armed = false;
        } else {
            assert(!gap);
        }
        assert(self.state.stream_out.bytes >=
            @as(u64, tokens) * hidden * 4);
        assert(self.state.moe_expert_out.raw.bytes >=
            @as(u64, self.state.combine_layout.rows(
                self.config.num_experts,
                self.config.num_experts_per_tok,
            )) * tokens * hidden * 4);
        assert(intermediate <= self.config.moe_intermediate_size);
    }

    /// Starts a layer walk's route statistics. A multi-token walk is a
    /// prefill, whose per-token routes are not decode steps: it voids the
    /// history. A single-token walk keeps the last `route_lag_max` steps.
    fn beginRouteStats(self: *Model, tokens: u32) void {
        assert(tokens > 0);
        assert(self.state.tokens_max > 0);

        const stats = &self.route_stats;
        stats.walk_active = true;
        if (!stats.enabled) return;
        if (tokens == 1) {
            stats.history_available = @min(stats.steps_recorded, route_lag_max);
        } else {
            stats.steps_recorded = 0;
            stats.history_available = 0;
        }
        @memset(&stats.lag_hits, 0);
        @memset(&stats.lag_entries, 0);
        @memset(&stats.window_hits, 0);
        @memset(&stats.window_entries, 0);
        @memset(&stats.union_slabs, 0);
        assert(stats.history.len >=
            @as(usize, self.plan.layer_count) * route_lag_max *
                self.config.num_experts_per_tok);
    }

    /// Records one layer's route for this walk. The cross-layer predictor was
    /// measured at 1.8 % (prefill) and 3.8 % (decode) against a 1.95 % chance
    /// and is not repeated here: the two layers' ids name different parameters.
    /// The actionable predictor is the same layer's recent routes, so a
    /// single-token walk records them and counts the lag and window coverage.
    fn observeRoute(self: *Model, layer: u32, tokens: u32, top_k: u32) void {
        assert(layer < self.plan.layer_count);
        assert(tokens > 0 and top_k > 0);
        assert(self.config.num_experts <= route_experts_max);

        const stats = &self.route_stats;
        assert(self.moe_selected.len >= @as(usize, tokens) * top_k);
        if (self.route_dump.enabled and tokens == 1) {
            self.printRouteDumpLine(layer, top_k);
        } else {
            assert(!self.route_dump.enabled or tokens > 1);
        }
        if (!stats.enabled or !stats.walk_active) return;
        if (tokens == 1) {
            self.observeStepUnion(layer, top_k);
            self.observeStepRoute(layer, top_k);
        } else {
            assert(tokens > 1);
        }
    }

    /// One decode step's route for one layer, as one line: the rank, the
    /// absolute position the step writes (its key inside the stream, since a
    /// decode step is one token), the layer and the selected expert ids in
    /// router order. Read by `tools/concurrency/route_union.py`.
    fn printRouteDumpLine(self: *const Model, layer: u32, top_k: u32) void {
        assert(layer < self.plan.layer_count);
        assert(top_k > 0 and top_k <= self.config.num_experts_per_tok);
        assert(top_k <= route_dump_ids_max);
        assert(self.moe_selected.len >= top_k);

        var text: [route_dump_ids_max * 11]u8 = undefined;
        var length: usize = 0;
        for (self.moe_selected[0..top_k], 0..) |expert, index| {
            if (index > 0) {
                text[length] = ',';
                length += 1;
            }
            assert(length < text.len);
            const written = std.fmt.bufPrint(text[length..], "{d}", .{expert}) catch {
                assert(false);
                return;
            };
            length += written.len;
        }
        assert(length > 0 and length <= text.len);
        state_module.printLineOnce(
            "route dump rank={d} pos={d} layer={d} ids={s}\n",
            .{ self.rank, self.state.length, layer, text[0..length] },
        );
    }

    /// One layer's route against the same layer's previous routes: the lag
    /// overlap and, per window, the coverage and the distinct-slab count a
    /// perfect cache of that window would need.
    fn observeStepRoute(self: *Model, layer: u32, top_k: u32) void {
        assert(layer < self.plan.layer_count);
        assert(top_k > 0 and top_k <= route_experts_max);

        const stats = &self.route_stats;
        const current = self.moe_selected[0..top_k];
        const base: usize = @as(usize, layer) * route_lag_max * top_k;
        assert(base + @as(usize, route_lag_max) * top_k <= stats.history.len);
        assert(layer < self.plan.layer_count);

        for (route_lags, 0..) |lag, lag_index| {
            if (stats.history_available < lag) continue;
            const age: usize = @intCast(lag - 1);
            const previous = stats.history[base + age * top_k ..][0..top_k];
            const slot = lag_index * fixtures.layers_max + layer;
            assert(slot < stats.lag_hits.len);
            stats.lag_hits[slot] += routeMatches(previous, current, top_k);
            stats.lag_entries[slot] += top_k;
        }
        for (route_windows, 0..) |window, window_index| {
            if (stats.history_available < window) continue;
            var seen: [route_experts_max / 32]u32 = @splat(0);
            for (0..window) |age| {
                const previous = stats.history[base + @as(usize, age) * top_k ..][0..top_k];
                for (previous) |expert| setRouteBit(&seen, expert);
            }
            var covered: u32 = 0;
            for (current) |expert| {
                if (hasRouteBit(&seen, expert)) covered += 1;
            }
            stats.window_hits[window_index] += covered;
            stats.window_entries[window_index] += top_k;
            stats.union_slabs[window_index] += countRouteBits(&seen);
        }
        var age = @min(stats.history_available, route_lag_max - 1);
        while (age > 0) : (age -= 1) {
            const target = stats.history[base + @as(usize, age) * top_k ..][0..top_k];
            const source = stats.history[base + @as(usize, age - 1) * top_k ..][0..top_k];
            @memcpy(target, source);
        }
        @memcpy(stats.history[base..][0..top_k], current);
    }

    /// The verify union of the current route with the previous `n - 1`, for
    /// every union window `n`: how many distinct experts a `n`-row speculative
    /// verify would read on this layer. `history` is read before the shift, so
    /// age 0 is the previous step's route.
    fn observeStepUnion(self: *Model, layer: u32, top_k: u32) void {
        assert(layer < self.plan.layer_count);
        assert(top_k > 0 and top_k <= route_experts_max);

        const stats = &self.route_stats;
        const current = self.moe_selected[0..top_k];
        const base: usize = @as(usize, layer) * route_lag_max * top_k;
        for (route_union_windows, 0..) |window, window_index| {
            if (stats.history_available < window - 1) continue;
            var seen: [route_experts_max / 32]u32 = @splat(0);
            for (current) |expert| setRouteBit(&seen, expert);
            for (0..window - 1) |age| {
                const previous = stats.history[base + age * top_k ..][0..top_k];
                for (previous) |expert| setRouteBit(&seen, expert);
            }
            const slot = window_index * fixtures.layers_max + layer;
            assert(slot < stats.union_rows.len);
            stats.union_rows[slot] += countRouteBits(&seen);
            stats.union_counts[slot] += 1;
        }
    }

    /// Queues this layer's route mark on the compute stream, ahead of the ids
    /// copy: once that copy's synchronise returns, the mark is complete and
    /// the elapsed time to the previous layer's mark is the device's own
    /// per-layer span. See `RouteAudit`.
    fn markRoute(self: *Model) !void {
        assert(self.route_audit.enabled);
        assert(self.route_mark_slot < 2);

        const mark = self.route_marks[self.route_mark_slot] orelse
            return error.RouteMarkMissing;
        try mark.record(&self.ple.stream);
    }

    /// Prints the route readback attribution of the single-token forward that
    /// just finished, then starts a fresh table: one line per decode step, so
    /// the spread across steps is visible as well as across layers.
    pub fn printRouteAudit(self: *Model) void {
        assert(self.route_audit.enabled);
        assert(self.plan.layer_count > 0);

        const audit = &self.route_audit;
        if (audit.layers == 0) return;
        const layers: u64 = audit.layers;
        std.debug.print(
            "route audit: {d} readbacks, copy {d} us/layer, sync {d} us/layer " ++
                "[min {d}, max {d}], device span {d} us/layer [min {d}, max {d}], " ++
                "sync shorter than the span on {d} of {d} layers\n",
            .{
                audit.layers,
                audit.copy_ns / 1000 / layers,
                audit.wait_ns / 1000 / layers,
                audit.wait_min_ns / 1000,
                audit.wait_max_ns / 1000,
                audit.span_ns / 1000 / layers,
                audit.span_min_ns / 1000,
                audit.span_max_ns / 1000,
                audit.wait_short_layers,
                audit.layers,
            },
        );
        self.printRouteLayerSpans();
        audit.restart();
        self.route_mark_recorded = false;
        self.route_prev_layer = fixtures.layers_max;
    }

    /// Prints the device span of every layer of the step that just finished,
    /// and names the layers that carry the tail. Stage 67 recorded the spread
    /// (`568-3,005 us`) and could not say *which* layers, which is the one fact
    /// a fetch-attribution lane needs from it: a layer whose span is three
    /// times its neighbours' is a layer whose fetch the device waited for.
    ///
    /// Two lines and no accumulation: `rows` is one step's, printed before
    /// `printRouteAudit` restarts it.
    fn printRouteLayerSpans(self: *const Model) void {
        assert(self.route_audit.enabled);
        assert(self.route_audit.layers > 0);

        const rows = &self.route_audit.rows;
        std.debug.print("route spans by layer (us):", .{});
        var layer: u32 = 0;
        while (layer < self.plan.layer_count) : (layer += 1) {
            std.debug.print(" {d}:{d}", .{ layer, rows[layer].span_ns / 1000 });
        }
        std.debug.print("\nroute tail by span:", .{});
        // The four largest spans, named. A step is 48 layers, so the tail a
        // reader wants is the handful that dominate it, not a sort.
        var shown: u64 = 0;
        var printed: u32 = 0;
        while (printed < route_tail_printed) : (printed += 1) {
            var best: u32 = self.plan.layer_count;
            var best_ns: u64 = 0;
            layer = 0;
            while (layer < self.plan.layer_count) : (layer += 1) {
                if (shown & (@as(u64, 1) << @intCast(layer)) != 0) continue;
                if (rows[layer].span_ns <= best_ns) continue;
                best = layer;
                best_ns = rows[layer].span_ns;
            }
            if (best == self.plan.layer_count or best_ns == 0) break;
            shown |= @as(u64, 1) << @intCast(best);
            std.debug.print(
                " {d}:{d}",
                .{ best, rows[best].span_ns / 1000 },
            );
        }
        std.debug.print("\n", .{});
        assert(printed <= route_tail_printed);
    }

    fn noteRouteReadback(
        self: *Model,
        layer: u32,
        copy_before: u64,
        wait_before: u64,
    ) !void {
        assert(self.route_audit.enabled);
        assert(self.state.copy_ns >= copy_before);
        assert(self.state.wait_ns >= wait_before);
        assert(self.route_mark_slot < 2);
        assert(layer < fixtures.layers_max);

        const audit = &self.route_audit;
        const copy_ns = self.state.copy_ns - copy_before;
        const wait_ns = self.state.wait_ns - wait_before;
        const now = self.route_marks[self.route_mark_slot] orelse
            return error.RouteMarkMissing;
        const previous = if (self.route_mark_recorded)
            self.route_marks[1 - self.route_mark_slot]
        else
            null;
        self.route_mark_slot = 1 - self.route_mark_slot;
        self.route_mark_recorded = true;
        audit.layers += 1;
        audit.copy_ns += copy_ns;
        audit.wait_ns += wait_ns;
        audit.wait_min_ns = @min(audit.wait_min_ns, wait_ns);
        audit.wait_max_ns = @max(audit.wait_max_ns, wait_ns);
        audit.rows[layer].copy_ns = copy_ns;
        audit.rows[layer].wait_ns = wait_ns;
        // The first mark of a walk has no predecessor, so a walk contributes
        // `layers - 1` spans; the layer count and the span count differ by one
        // by construction rather than by a missed record.
        if (previous) |mark| {
            const span_ns = try cuda_context.Event.elapsed_nanoseconds(&mark, &now);
            audit.span_ns += span_ns;
            audit.span_min_ns = @min(audit.span_min_ns, span_ns);
            audit.span_max_ns = @max(audit.span_max_ns, span_ns);
            if (wait_ns < span_ns) audit.wait_short_layers += 1;
            // The span is the work between the two routers, which is the
            // *previous* layer's: its row is where a reader looking for "the
            // layers that carry the tail" has to find it.
            if (self.route_prev_layer < fixtures.layers_max) {
                audit.rows[self.route_prev_layer].span_ns += span_ns;
            } else {
                assert(self.route_prev_layer == fixtures.layers_max);
            }
        } else {
            // The first readback of a walk: no predecessor, so no span.
            assert(previous == null);
        }
        self.route_prev_layer = layer;
        assert(self.route_prev_layer < fixtures.layers_max);
    }

    /// Prints the route statistics of the walk that just finished. The lag and
    /// window rows exist only for a single-token step; a prefill prints none.
    /// Prints one forward's post-readback host table (`INFERNO_HOST_GAP`): the
    /// interval from the readback's return to the first launch the host issues,
    /// split by the phase that filled it, beside the MoE block's whole
    /// post-readback host time and the layer's own.
    ///
    /// One line, one write (`printLineOnce`): a decode step is one forward and a
    /// burst is hundreds, so the table is read per layer and the line is the
    /// mean over the rank's single-token layers of this forward.
    /// Prints the boundary-only MoE block span of the recorded forward
    /// (`INFERNO_MOE_SPAN`): one line a rank, a no-op unless armed.
    pub fn printMoeSpan(self: *Model, tokens: u32) void {
        assert(tokens > 0);
        if (tokens != 1) return;
        self.moe_span.print();
    }

    pub fn printHostGap(self: *const Model, tokens: u32) void {
        assert(tokens > 0);
        assert(self.plan.layer_count > 0);

        const gap = &self.host_gap;
        if (!gap.enabled or tokens != 1 or gap.layers == 0) return;
        const layers = gap.layers;
        assert(gap.first_ns <= gap.moe_ns);
        state_module.printLineOnce(
            "host gap rank={d} layers={d} first_us={d} (pump {d}, plan {d}, " ++
                "prepare {d}, shared {d}) after_us={d} (table {d}, copies {d}, " ++
                "routed {d}, note {d}, gather {d}, combine {d}) moe_us={d} " ++
                "layer_us={d} route_us={d} sel_us={d} sel_layers={d}\n",
            .{
                self.rank,
                layers,
                gap.first_ns / 1000 / layers,
                gap.pump_ns / 1000 / layers,
                gap.plan_ns / 1000 / layers,
                gap.prepare_ns / 1000 / layers,
                gap.shared_ns / 1000 / layers,
                (gap.moe_ns - gap.first_ns) / 1000 / layers,
                gap.table_ns / 1000 / layers,
                gap.copies_ns / 1000 / layers,
                gap.routed_ns / 1000 / layers,
                gap.note_ns / 1000 / layers,
                gap.gather_ns / 1000 / layers,
                gap.combine_ns / 1000 / layers,
                gap.moe_ns / 1000 / layers,
                gap.layer_ns / 1000 / layers,
                gap.route_ns / 1000 / layers,
                if (gap.sel_layers == 0) 0 else gap.sel_ns / 1000 / gap.sel_layers,
                gap.sel_layers,
            },
        );
    }

    pub fn printRouteStats(self: *const Model, tokens: u32) void {
        assert(tokens > 0);
        assert(self.plan.layer_count > 0);

        const stats = &self.route_stats;
        if (!stats.enabled) return;
        if (tokens == 1) {
            printRouteLags(&stats.lag_hits, &stats.lag_entries);
            printRouteWindows(
                &stats.window_hits,
                &stats.window_entries,
                &stats.union_slabs,
            );
        } else {
            assert(tokens > 1);
        }
    }

    /// One line: each lag's overlap, aggregate over the layers in the walk.
    fn printRouteLags(
        hits: *const [route_lags.len * fixtures.layers_max]u32,
        entries: *const [route_lags.len * fixtures.layers_max]u32,
    ) void {
        assert(hits.len == entries.len);
        assert(hits.len > 0);

        std.debug.print("route stats (lag):", .{});
        for (route_lags, 0..) |lag, lag_index| {
            var total_hits: u64 = 0;
            var total_entries: u64 = 0;
            for (0..fixtures.layers_max) |layer| {
                const slot = lag_index * fixtures.layers_max + layer;
                total_hits += hits[slot];
                total_entries += entries[slot];
            }
            if (total_entries == 0) {
                std.debug.print(" lag{d}:na", .{lag});
            } else {
                std.debug.print(
                    " lag{d}:{d:.1}% ({d}/{d})",
                    .{
                        lag,
                        100.0 * @as(f64, @floatFromInt(total_hits)) /
                            @as(f64, @floatFromInt(total_entries)),
                        total_hits,
                        total_entries,
                    },
                );
            }
        }
        std.debug.print("\n", .{});
    }

    /// One table: per layer, the mean distinct expert count of the verify union
    /// for each window `n` (`route_union_windows`), over every decode step this
    /// model recorded. Printed once, when the model closes: it is a property of
    /// the stream, not of one step, and the per-step rows already exist.
    pub fn printRouteUnionFinal(self: *const Model) void {
        assert(self.plan.layer_count > 0);
        assert(self.route_stats.union_rows.len ==
            self.route_stats.union_counts.len);

        const stats = &self.route_stats;
        if (!stats.enabled) return;
        var any: u32 = 0;
        for (stats.union_counts) |count| any += count;
        if (any == 0) return;
        std.debug.print(
            "route union (rank={d}, mean distinct experts per verify union):\n",
            .{self.rank},
        );
        for (0..self.plan.layer_count) |layer| {
            std.debug.print("route union layer={d}", .{layer});
            for (route_union_windows, 0..) |window, window_index| {
                const slot = window_index * fixtures.layers_max + layer;
                const count = stats.union_counts[slot];
                if (count == 0) {
                    std.debug.print(" U{d}:na", .{window});
                } else {
                    std.debug.print(" U{d}:{d:.2} ({d} steps)", .{
                        window,
                        @as(f64, @floatFromInt(stats.union_rows[slot])) /
                            @as(f64, @floatFromInt(count)),
                        count,
                    });
                }
            }
            std.debug.print("\n", .{});
        }
    }

    /// One line: per window, how much of the current route the last `k` routes
    /// cover and how many distinct slabs those routes reference.
    fn printRouteWindows(
        hits: *const [route_windows.len]u32,
        entries: *const [route_windows.len]u32,
        union_slabs: *const [route_windows.len]u32,
    ) void {
        assert(hits.len == entries.len);
        assert(hits.len == union_slabs.len);

        std.debug.print("route stats (window):", .{});
        for (route_windows, 0..) |window, index| {
            if (entries[index] == 0) {
                std.debug.print(" k{d}:na", .{window});
            } else {
                std.debug.print(
                    " k{d}:{d:.1}% of {d} slabs",
                    .{
                        window,
                        100.0 * @as(f64, @floatFromInt(hits[index])) /
                            @as(f64, @floatFromInt(entries[index])),
                        union_slabs[index],
                    },
                );
            }
        }
        std.debug.print("\n", .{});
    }

    /// Counts the entries of `predicted` that also appear in the same token's
    /// `actual` block. Each predicted entry counts at most once per token: the
    /// question is whether the predicted slab is read at all, not how many
    /// times the route repeats it.
    fn routeMatches(
        predicted: []const u32,
        actual: []const u32,
        top_k: u32,
    ) u32 {
        assert(predicted.len == actual.len);
        assert(top_k > 0 and predicted.len % top_k == 0);

        var hits: u32 = 0;
        var token: usize = 0;
        while (token < predicted.len) : (token += top_k) {
            for (predicted[token..][0..top_k]) |expert| {
                for (actual[token..][0..top_k]) |candidate| {
                    if (expert == candidate) {
                        hits += 1;
                        break;
                    } else {
                        assert(expert != candidate);
                    }
                }
            }
        }
        assert(hits <= predicted.len);
        return hits;
    }

    /// The routed MoE's `.staged` form: the pairs of one token at a time, each
    /// a full per-pair launch chain over host-dequantised bf16 weights. This is
    /// the oracle's path, so its order is the pair's: `observe` records the
    /// products of exactly one (expert, token) before the next one overwrites
    /// the scratch, and `prepare`/`noteReads` bracket one token's route.
    fn moeRoutedStaged(
        self: *Model,
        layer: LoadedLayer,
        tokens: u32,
        provider: ExpertProvider,
        top_k: u32,
    ) !void {
        assert(provider.purpose == .staged);
        assert(layer.index < self.plan.layer_count);
        assert(top_k > 0);

        for (0..tokens) |token_index| {
            const token: u32 = @intCast(token_index);
            const selected = self.moe_selected[token_index * top_k ..][0..top_k];
            // The fetch pool is smaller than one token's route in the worst
            // case, so the route is prepared and computed in pool-sized
            // batches. An expert computed in an earlier batch is already in
            // `moe_expert_out`, so nothing is recomputed.
            var first: usize = 0;
            while (first < selected.len) {
                const end = @min(first + provider.capacity, selected.len);
                const batch = selected[first..end];
                assert(batch.len <= provider.capacity);
                try provider.prepare(provider.user, layer.index, batch);
                // Once per layer, between the first batch's `prepare` (which
                // queues the fetch) and its products. See the note at the top
                // of `moeBlockRouted`.
                if (token == 0 and first == 0) {
                    try self.loadedSharedExpert(layer, tokens);
                } else {
                    assert(token != 0 or first != 0);
                }
                for (batch) |expert| {
                    const weights = try provider.fetch(
                        provider.user,
                        layer.index,
                        expert,
                    );
                    try self.routedExpertRow(
                        weights,
                        expert,
                        self.state.combine_layout.combineRow(first, batch, expert),
                        token,
                        tokens,
                        provider,
                    );
                }
                // The other half of I-044's ordering: every product that
                // reads this batch's slabs is now queued, so the tier may
                // mark the compute stream position after them. The next
                // `prepare` is what may evict a slot, and it can only run
                // after this call returns.
                try provider.noteReads(
                    provider.user,
                    layer.index,
                    batch,
                );
                first = end;
            }
        }
    }

    /// The routed MoE's `.slab` form, **batched per (layer, expert)**: for each
    /// expert the layer's route selects, one prepared fetch slot serves every
    /// token that selects it, and each of its three projections is one
    /// row-batched GEMV over those tokens' activation rows.
    ///
    /// Four launches per (token, expert) pair became four per expert, and an
    /// expert that a chunk's worth of tokens route to was issuing its weight
    /// reads once per pair. This is the launch-count lever, not a new
    /// arithmetic: `gemv_nvfp4_f32_split_rows` runs the same block function on
    /// every row, the gather names the same `stream_in` rows in the same token
    /// order, and each product lands at the same `moe_expert_out` row its
    /// per-pair form wrote (`planRoutedPairs`), so the combine reads the same
    /// values at the same addresses in the same slot order.
    ///
    /// The fetch pipeline is the same protocol at a coarser unit: `prepare`
    /// takes up to `capacity` experts (unchanged - it is the pool's batch), the
    /// shared expert is launched between the first `prepare` and the first
    /// products so the copies overlap it, and `noteReads` is called after every
    /// product that reads the group, before the next `prepare` can evict.
    fn moeRoutedSlab(
        self: *Model,
        layer: LoadedLayer,
        tokens: u32,
        provider: ExpertProvider,
        top_k: u32,
        shard: ?ClusterShard,
    ) !void {
        assert(provider.purpose == .slab);
        assert(layer.index < self.plan.layer_count);
        assert(top_k > 0);
        self.cost_family.setPhase(.routed_experts);
        const gap = tokens == 1 and self.host_gap.enabled;

        const plan = try self.planRoutedPairs(tokens, top_k, shard);
        if (gap) self.host_gap.lap(&self.host_gap.plan_ns);
        // An expert-parallel rank can own **none** of a layer's selected
        // experts; its plan is then empty, its shard still has to be gathered
        // (it contributes no row), and the shared expert - replicated whole on
        // every rank - still has to run, so it is launched here rather than
        // skipped with the batch loop. A single-rank or replica plan is never
        // empty: it names every selected expert.
        assert(plan.experts.len > 0 or shard != null);
        if (plan.experts.len == 0) {
            assert(shard != null);
            try self.loadedSharedExpert(layer, tokens);
            return;
        } else {
            assert(plan.experts.len > 0);
        }
        // The chunk size selects the arithmetic: a single token is the decode
        // step and keeps the row-batched GEMV the decode path has run since
        // stage 30, a chunk of more than one token takes the int8 prefill GEMM
        // by default (`int8PrefillEnabled`), the dequantise-into-shared HMMA or
        // the refused W4A4 block-scaled MMA when a flag asks for the A/B arm.
        // Selected here and **asserted** below, so a forward cannot run a family
        // its shape does not name.
        const path = try self.routedPrefillPath(tokens);
        // The two block-scheduled MMA paths carry a per-layer tile map; the int8
        // GEMM is driven one expert at a time by the batch loop below, so it
        // needs no schedule and no grouped row space.
        const grouped = path == .dequant_hmma or path == .fp4_mma;
        const schedule = if (grouped)
            try self.planGroupedSchedule(plan, tokens, top_k, provider.capacity)
        else
            &[_]GroupedBatch{};
        if (grouped) {
            assert(schedule.len > 0);
            assert(tokens > 1);
            assert(path == .dequant_hmma or path == .fp4_mma);
            if (self.cost_family.recording and moeScheduleTraceEnabled()) {
                traceMoeSchedule(self.rank, layer.index, tokens, provider.capacity, plan, schedule);
            }
        } else {
            // The row-batched GEMV serves both shapes: one token per expert is
            // the decode step, and a chunk reaches it either because every
            // prefill GEMM is off (`INFERNO_INT8_PREFILL=0` and the others) or
            // because a flag asked for an A/B arm.
            // The int8 GEMM takes this branch too - it needs no schedule - so
            // the flag it asserts is the one that would have *taken* the branch
            // away, not the one that selects it.
            assert(schedule.len == 0);
            assert(self.decodeForm(tokens) or !dequantPrefillEnabled());
            assert(tokens > 0);
        }
        // One `Q8_1` plane per layer serves every expert: the GEMM gathers its
        // rows through `activation_rows`, so quantising the chunk's token rows
        // once is enough and a per-expert gather would do it ten times over.
        if (path == .int8_mma) {
            try self.prepareInt8Activations(tokens);
        } else {
            assert(path != .int8_mma);
        }
        // `INFERNO_MOE_TOKEN_FRAG`: the slice's token rows quantised **once**,
        // into the plane every entry's gather reads - before the batch loop, so
        // the cost is one pass a layer-slice instead of one pass a group.
        //
        // The plane is addressed in **MMA row tiles** (16 rows a block), so it
        // is defined on a slice that is a whole number of them. A ragged slice
        // is an ordinary shape - a prompt's last chunk is one whenever its
        // length is not a multiple of 16, and the head-band fixture's 66-token
        // forward is one - so it runs the per-entry quantise instead, which is
        // exactly the arithmetic this arm replaced. Rounding the pass up over
        // the tail instead would quantise `stream_in` rows this forward never
        // wrote, and the two-term quantiser's residual path asserts on the
        // magnitude it finds there.
        const token_fragment = path == .fp4_mma and tokenFragmentEnabled() and
            tokens % moe.mma_rows == 0;
        if (token_fragment) {
            try self.prepareTokenFragment(tokens);
        } else {
            assert(!token_fragment);
        }
        // The ring's first tranche, before the walk asks for anything: the
        // layer's whole route is already on the host, so the depth is spent
        // here rather than one batch at a time.
        if (provider.ringAhead) |ahead| {
            try ahead(provider.user, layer.index, plan.experts);
        } else {
            assert(provider.ringAhead == null);
        }
        var first: usize = 0;
        while (first < plan.experts.len) {
            const end = @min(first + provider.capacity, plan.experts.len);
            const batch = plan.experts[first..end];
            assert(batch.len <= provider.capacity);
            // One call site for the fetch, so which slots are filled cannot
            // depend on which path asked: an expert-parallel forward goes
            // through the cluster hook (the same tier call, over this rank's own
            // experts), every other forward straight to the provider. `shard` is
            // the expert-parallel marker - the condition `moeBlockRouted` set,
            // null exactly when the batch is already this rank's own.
            if (shard != null) {
                try self.cluster.?.prepare_experts(
                    self.cluster.?.user,
                    layer.index,
                    batch,
                );
            } else {
                try provider.prepare(provider.user, layer.index, batch);
            }
            if (gap) self.host_gap.lap(&self.host_gap.prepare_ns);
            if (first == 0) {
                try self.loadedSharedExpert(layer, tokens);
                if (gap) self.host_gap.lap(&self.host_gap.shared_ns);
                // Back to the routed half: the shared expert is one launch chain
                // inside the first batch's loop, not this batch's family.
                self.cost_family.setPhase(.routed_experts);
            } else {
                assert(first != 0);
            }
            if (grouped) {
                // The schedule walks the same `capacity`-wide expert cut, one
                // **entry per (batch, gather tile)**: every entry naming this
                // batch's `table_index` runs here, back to back, with the batch's
                // weights already resident. A batch whose rows fit one tile - the
                // shape every chunk below the tile has - presents exactly one.
                const index = first / provider.capacity;
                assert(first % provider.capacity == 0);
                assert(index < schedule.len);
                var entry: usize = 0;
                while (entry < schedule.len and
                    schedule[entry].table_index < index)
                {
                    entry += 1;
                }
                assert(entry < schedule.len);
                assert(schedule[entry].table_index == index);
                while (entry < schedule.len and schedule[entry].table_index == index) {
                    try self.groupedBatchProducts(
                        provider,
                        layer.index,
                        batch,
                        schedule[entry],
                        tokens,
                        top_k,
                        path,
                        token_fragment,
                    );
                    entry += 1;
                }
            } else if (path == .int8_mma) {
                for (batch) |expert| {
                    try self.routedExpertSlabInt8(
                        provider,
                        layer.index,
                        expert,
                        plan,
                        tokens,
                    );
                }
            } else {
                if (tokens == 1) {
                    // Decode: one activation row per expert, so every expert of
                    // the batch shares one launch per projection. The offset
                    // `plan.first[expert]` is the pair index either way, so the
                    // two forms read the same `route_pairs` entries and write
                    // the same `moe_expert_out` rows.
                    try self.routedExpertSlabGrouped(
                        provider,
                        layer.index,
                        batch,
                        plan,
                        top_k,
                    );
                } else if (self.decodeForm(tokens)) {
                    // A `k + 1`-row verify: the same grouped grid, each expert
                    // over every row routed to it, the weight read once per
                    // expert.
                    try self.routedExpertSlabGroupedRows(
                        provider,
                        layer.index,
                        batch,
                        plan,
                        tokens,
                        top_k,
                    );
                } else for (batch) |expert| {
                    try self.routedExpertSlabRows(provider, layer.index, expert, plan, tokens);
                }
            }
            try provider.noteReads(provider.user, layer.index, batch);
            if (gap) self.host_gap.lap(&self.host_gap.note_ns);
            first = end;
            // Refill the ring with the rest of this layer's route: the window
            // the next batches read from is issued here, while this batch's
            // products are still queued on the compute stream.
            if (provider.ringAhead) |ahead| {
                try ahead(provider.user, layer.index, plan.experts[first..]);
            } else {
                assert(provider.ringAhead == null);
            }
        }
    }

    /// `count` `F32Group` records over one pinned table region.
    ///
    /// The region is page-aligned and every region starts on a multiple of the
    /// record size (40 bytes, which divides the 1.2 KB table), so the cast's
    /// alignment claim is a property of the two callers' arithmetic rather than
    /// a hope; both assert it with `@alignCast`'s trap.
    fn groupRecords(base: [*]u8, count: usize, group_bytes: u64) []gemv.F32Group {
        assert(count > 0);
        assert(group_bytes == gemv.f32_group_bytes);
        assert(@intFromPtr(base) % @sizeOf(u64) == 0);

        const records: [*]gemv.F32Group = @ptrCast(@alignCast(base));
        return records[0..count];
    }

    /// `count` `F32GroupPair` records over one pinned table region - the fused
    /// gate/up table, with the same alignment claim `groupRecords` makes: the
    /// region starts on a multiple of the 56-byte record.
    fn groupPairRecords(base: [*]u8, count: usize, pair_bytes: u64) []gemv.F32GroupPair {
        assert(count > 0);
        assert(pair_bytes == gemv.f32_group_pair_bytes);
        assert(@intFromPtr(base) % @sizeOf(u64) == 0);

        const records: [*]gemv.F32GroupPair = @ptrCast(@alignCast(base));
        return records[0..count];
    }

    /// `count` `F32GroupPairRows` records over one pinned table region - the
    /// row-batched fused gate/up table, with the same alignment claim
    /// `groupRecords` makes: the region starts on a multiple of the 64-byte
    /// record.
    fn groupPairRowsRecords(
        base: [*]u8,
        count: usize,
        pair_bytes: u64,
    ) []gemv.F32GroupPairRows {
        assert(count > 0);
        assert(pair_bytes == gemv.f32_group_pair_rows_bytes);
        assert(@intFromPtr(base) % @sizeOf(u64) == 0);

        const records: [*]gemv.F32GroupPairRows = @ptrCast(@alignCast(base));
        return records[0..count];
    }

    /// `count` `F32GroupRows` records over one pinned table region - the
    /// row-batched down table, 40 bytes a record like `groupRecords`.
    fn groupRowsRecords(
        base: [*]u8,
        count: usize,
        group_bytes: u64,
    ) []gemv.F32GroupRows {
        assert(count > 0);
        assert(group_bytes == gemv.f32_group_rows_bytes);
        assert(@intFromPtr(base) % @sizeOf(u64) == 0);

        const records: [*]gemv.F32GroupRows = @ptrCast(@alignCast(base));
        return records[0..count];
    }

    /// One layer's routed pairs, transposed to expert-major order: the plan the
    /// slab form's row-batched launches are addressed by.
    ///
    /// `plan.experts` is the layer's distinct experts, ascending, and
    /// `plan.first`/`plan.count` (indexed by expert id) give each one's span of
    /// the pair list. The span is in **token order**, because the per-pair path
    /// walked tokens in order, and pair `i`'s destination is the row
    /// `combineRow` gives it - the same expression, through the same function,
    /// so a product cannot land one row away from where it used to. Together
    /// those two make the batched pass a re-launch, not a re-ordering: the same
    /// arithmetic per row, the same values, the same addresses.
    ///
    /// Both row lists go to the device in **one** copy per layer (`moe_route`:
    /// the gather half then the scatter half), because the alternative - an
    /// upload per expert - would put back a host call per expert, which is what
    /// the batching removed.
    fn planRoutedPairs(
        self: *Model,
        tokens: u32,
        top_k: u32,
        shard: ?ClusterShard,
    ) !RoutePlan {
        const experts: usize = self.config.num_experts;
        const pairs: usize = @as(usize, tokens) * top_k;
        assert(experts > 0);
        assert(pairs > 0);
        assert(self.route_pairs.len >= 2 * pairs);
        assert(self.route_counts.len >= experts);
        assert(self.route_cursor.len >= experts);
        assert(self.route_experts.len >= experts);
        assert(self.moe_selected.len >= pairs);

        const selected = self.moe_selected[0..pairs];
        const counts = self.route_counts[0..experts];
        @memset(counts, 0);
        for (selected) |expert| {
            assert(expert < experts);
            // A peer's expert is not in this rank's tier: its pair is left out
            // of the plan entirely, so neither the fetch nor the product can
            // name an address this rank does not hold. The peer computes it and
            // `gather_experts` carries the product over.
            if (shard) |owned| {
                if (expert < owned.first or
                    expert >= owned.first + owned.count)
                {
                    continue;
                } else {
                    assert(expert >= owned.first and
                        expert < owned.first + owned.count);
                }
            } else {
                assert(shard == null);
            }
            counts[expert] += 1;
        }
        // Counting sort: `cursor[e]` is where e's span starts, and the span
        // sizes are the counts this pass just took.
        var total: u32 = 0;
        var distinct: usize = 0;
        for (counts, 0..) |count, expert| {
            self.route_cursor[expert] = total;
            total += count;
            if (count > 0) {
                self.route_experts[distinct] = @intCast(expert);
                distinct += 1;
            }
        }
        // A single-rank plan keeps every pair; an expert-parallel one keeps
        // only its shard's, and the difference is the pairs its peers compute -
        // including **all** of them for a layer whose route names no expert this
        // rank owns, which is an empty plan and not a defect.
        const owned_pairs: usize = if (shard != null) total else pairs;
        assert(total == owned_pairs);
        assert(owned_pairs > 0 or shard != null);

        const sources = self.route_pairs[0..pairs];
        const destinations = self.route_pairs[pairs..][0..pairs];
        const layout = self.state.combine_layout;
        const combine_rows = layout.rows(
            self.config.num_experts,
            self.config.num_experts_per_tok,
        );
        for (0..tokens) |token_index| {
            const token: u32 = @intCast(token_index);
            const selection = self.moe_selected[token_index * top_k ..][0..top_k];
            for (selection, 0..) |expert, slot| {
                // This rank does not own the expert, so it has no product and
                // no row to place; the owner wrote it and the gather carries it.
                if (shard) |owned| {
                    if (expert < owned.first or
                        expert >= owned.first + owned.count)
                    {
                        continue;
                    } else {
                        assert(expert >= owned.first and
                            expert < owned.first + owned.count);
                    }
                } else {
                    assert(shard == null);
                }
                // This pair's combine row, through the one mapping both forms
                // share: a one-element batch makes `combineRow` return the slot
                // (`.slot`) or the expert (`.expert`), which is exactly the row
                // the per-pair form writes.
                const single = [_]u32{expert};
                const combine_row = layout.combineRow(slot, &single, expert);
                assert(combine_row < combine_rows);
                const destination = combine_row * tokens + token;
                assert(destination < combine_rows * tokens);
                const place = self.route_cursor[expert];
                self.route_cursor[expert] += 1;
                sources[place] = token;
                destinations[place] = destination;
            }
        }
        // The placement pass consumed the cursor; restore it to each span's
        // start, which is what every later access to `first` means.
        for (0..experts) |expert| {
            self.route_cursor[expert] -= counts[expert];
        }
        var listed: usize = 0;
        for (self.route_experts[0..distinct]) |expert| {
            assert(self.route_counts[expert] > 0);
            listed += self.route_counts[expert];
        }
        assert(listed == owned_pairs);

        // One row per expert (decode) reads its rows as views, so the lists
        // are only needed when an expert serves more than one: no host copy and
        // no sync per layer on the step that can least afford them.
        if (tokens > 1) {
            // Both halves at their full stride: the kernels address the scatter
            // half at `pairs + first` (`routedExpertSlabRows`), so the upload
            // is the whole `2 * pairs` table. Entries past `owned_pairs` hold a
            // previous layer's values and no span names them.
            try self.state.uploadRawAt(
                &self.state.moe_route,
                std.mem.sliceAsBytes(self.route_pairs[0 .. 2 * pairs]),
                .route_pairs,
            );
        } else {
            assert(tokens == 1);
        }

        return .{
            .experts = self.route_experts[0..distinct],
            .first = self.route_cursor[0..experts],
            .count = self.route_counts[0..experts],
        };
    }

    /// Quantises the slice's **token** rows once, into the token-major plane
    /// every entry's gather reads (`INFERNO_MOE_TOKEN_FRAG`).
    ///
    /// The shipped quantiser with the identity row map: over a slice's own rows
    /// the gather the kernel applies is the identity, so this is the same kernel,
    /// the same fragment layout and the same rule - one pass instead of one pass
    /// per expert group. 140.3 us a layer-slice measured, against 27 x 63 us.
    ///
    /// `tokens` is a whole number of MMA row tiles, one block each; a ragged
    /// slice never reaches here (`moeRoutedSlab` sends it down the per-entry
    /// quantise rather than rounding this pass over rows the forward never
    /// wrote), so the asserts below are the invariant and not a hope.
    fn prepareTokenFragment(self: *Model, tokens: u32) !void {
        assert(tokens > 0);
        assert(tokens % moe.mma_rows == 0);
        assert(tokens <= self.state.tokens_max);
        assert(self.state.moe_token_rows.bytes >=
            @as(u64, tokens) * @sizeOf(u32));

        const rows = state_module.view(
            &self.state.moe_token_rows,
            0,
            @as(u64, tokens) * @sizeOf(u32),
        );
        try moe.launchQuantizeGatheredF32(
            &self.moe_kernels,
            &self.ple.stream,
            &self.state.stream_in,
            &rows,
            tokens / moe.mma_rows,
            self.config.hidden_size,
            &self.state.moe_token_frag,
            &self.state.moe_token_scale,
            expertMmaTerms(),
        );
    }

    /// Which arithmetic the routed experts run at this shape.
    ///
    /// **The decode form never takes a prefill GEMM**: its row-batched GEMV
    /// (`gemv_nvfp4_f32_split_rows`, one row of the batch per selected expert's
    /// token) is the right kernel at one token and at the `k + 1` rows of a
    /// verify, where the prefill MMA would quantise four activation rows to fp4
    /// and read every weight tile through the tensor pipe for them. The two
    /// forms are the same `gemv_nvfp4_f32_block` arithmetic per row - the
    /// grouped decode launch is documented bit-identical to the single-row
    /// launch, and the batched rows form to the launches it replaces - so the
    /// verify's products are the single-token products.
    /// A chunk takes the **dequantise-into-shared HMMA** (`groupedBatchProducts`
    /// -> `launchGroupedDequantHmma`), and the refused W4A4 block-scaled MMA is
    /// reachable only through `INFERNO_GROUPED_PREFILL=1`, which is I-119's A/B
    /// arm rather than a deployment mode.
    fn routedPrefillPath(
        self: *const Model,
        tokens: u32,
    ) error{ExpertMmaUnavailable}!RoutedPrefillPath {
        assert(tokens > 0);
        assert(self.mtp_rows_max >= 1);
        if (tokens == 1 or self.decodeForm(tokens)) {
            return .gemv;
        } else {
            assert(tokens > 1);
        }
        return switch (try expertMmaSetting()) {
            .gemv => .gemv,
            .bf16 => .dequant_hmma,
            .q8 => .int8_mma,
            .fp4, .fp4_two_term => .fp4_mma,
        };
    }

    /// How many FP4 activation terms the `fp4` rung quantises: 1 is the
    /// single-term W4A4 that measured KLD 0.09125 against a 0.05568 bar, 2 is
    /// the two-term split (a second plane holding the residual of the first
    /// rounding, multiplied by the same weight tile) that buys ~8 bits of
    /// activation instead of ~4.
    ///
    /// The two terms cost **2x the MMA issues and no extra weight bytes**: the
    /// k loop stages each weight tile once and multiplies it by both activation
    /// terms into one accumulator, which is what makes the two products add up
    /// to the 8-bit one rather than to two 4-bit ones.
    fn expertMmaTerms() u32 {
        // Read off the **selector**, not the variable: the shipped default is
        // the two-term rung (`defaultExpertMma`), so a variable nobody set must
        // still quantise two terms. A terms count that disagreed with the
        // arithmetic would compute half of the shipped product.
        const setting = expertMmaSetting() catch return 2;
        return if (setting == .fp4_two_term) 2 else 1;
    }

    /// The routed prefill's arithmetic **when no variable names one**: the
    /// two-term FP4 block-scaled MMA.
    ///
    /// Measured against the dequantise-into-shared HMMA it replaces, on the
    /// shipped shape (chunk 16,384 / walk 4,096 / split 17/11/9/11, 6 samples
    /// plus 12 warm-ups, `mass` policy): wall **9,109.8 -> 8,531.2 ms
    /// (-578.6 ms, -6.35 %, 1,798 -> 1,920 t/s)** and KLD **0.05552 -> 0.05490**
    /// against the 0.05568 bar - the rung is not a quality trade, it is
    /// *better on both axes*, because two FP4 terms approximate the routed
    /// product more accurately than one bf16 rounding of the activation. The
    /// margin to the bar moves 0.00016 -> 0.00078. `moe_grouped_gemm_inplace`
    /// and its pair form are 44.7 % faster than the dequant-HMMA pair+down
    /// (307.5 against 556.6 ms of rank 0's device time), and the per-gathered-row
    /// quantiser it needs costs 49.6 ms of the 199.5 ms the family saves.
    ///
    /// The three older per-arm variables still select their rungs when set, so
    /// every recorded A/B arm is unchanged; `INFERNO_EXPERT_MMA=bf16` is the
    /// override back to the dequant-HMMA path.
    fn defaultExpertMma() ExpertMma {
        if (std.posix.getenv("INFERNO_INT8_PREFILL") != null) return legacyExpertMma();
        if (std.posix.getenv("INFERNO_GROUPED_PREFILL") != null) return legacyExpertMma();
        if (std.posix.getenv("INFERNO_DEQUANT_PREFILL") != null) return legacyExpertMma();
        return .fp4_two_term;
    }

    /// The ladder's selector: `INFERNO_EXPERT_MMA` = `gemv` | `bf16` | `q8` |
    /// `fp4`.
    ///
    /// Unset, the three older per-arm variables still decide, in the order they
    /// always did (`INFERNO_INT8_PREFILL`, `INFERNO_GROUPED_PREFILL`,
    /// `INFERNO_DEQUANT_PREFILL`), so every existing script and recorded arm is
    /// unchanged. Set, it overrides all three and an unrecognised value is
    /// refused rather than defaulted: a flag whose typo silently runs the
    /// shipped arm is a gate that cannot fail.
    ///
    /// `w4a8` is named in the refusal because it is the rung a reader will
    /// reach for next; `ExpertMma` records why it does not exist yet.
    fn expertMmaSetting() error{ExpertMmaUnavailable}!ExpertMma {
        const value = std.posix.getenv("INFERNO_EXPERT_MMA") orelse
            return defaultExpertMma();
        if (value.len > 0) {
            assert(value.len > 0);
        }
        if (std.mem.eql(u8, value, "gemv")) {
            return .gemv;
        } else if (std.mem.eql(u8, value, "bf16")) {
            return .bf16;
        } else if (std.mem.eql(u8, value, "q8")) {
            return .q8;
        } else if (std.mem.eql(u8, value, "fp4")) {
            return .fp4;
        } else if (std.mem.eql(u8, value, "fp4x2")) {
            return .fp4_two_term;
        }
        return error.ExpertMmaUnavailable;
    }

    /// The pre-`INFERNO_EXPERT_MMA` selection, unchanged, including
    /// `INFERNO_DEQUANT_PREFILL=0`'s GEMV arm.
    fn legacyExpertMma() ExpertMma {
        if (int8PrefillEnabled()) {
            return .q8;
        }
        if (groupedPrefillEnabled()) {
            return .fp4;
        }
        assert(!int8PrefillEnabled() or !groupedPrefillEnabled());
        if (!dequantPrefillEnabled()) {
            return .gemv;
        } else {
            assert(dequantPrefillEnabled());
        }
        return .bf16;
    }

    /// Whether a chunk's routed experts read a **token-major** activation
    /// fragment: the slice's token rows quantised once, and each entry's rows
    /// gathered out of that plane (`moe_gather_frag`).
    ///
    /// **On by default; `INFERNO_MOE_TOKEN_FRAG=0` (or `off`/`false`) is the
    /// A/B arm.** It read KLD 5.33 at `--kld-t 512` and a moved digest
    /// `0291bead54de443d` from 12:53 to 23:00 on 2026-12-15 because
    /// `State.reset` zero-fills the forward region and refilled the combine's
    /// slot pattern but not this map's: `moe_token_rows` came back as
    /// `tokens_max` zeroes, so every identity row read token 0 and every tile
    /// of the plane held token 0's rows. `State.reset` now refills it
    /// (`fillTokenRows`, with the regression test in `tiny_check.zig`), and the
    /// engine reproduces the fragment-off digest `58d29f013e3f87df` at 16,384
    /// tokens / walk 2,048 and the fragment-off KLD **0.07743** (top-1 93.92 %,
    /// 4 chunks, T 512). `.agents/tasks/moe-token-frag-fix-2026-12-15.md`.
    ///
    /// The gathered quantiser was the cheapest movable term left in the routed
    /// family, and the mechanism is not its launch: `tools/bench/moe_quantize_shape`
    /// measures the per-launch tail at **3.64 us of a 57-63 us launch** (1.06x
    /// for deleting all 5,189 of them), and the memory term at 4.14 us. What the
    /// quantiser pays for is that its rows are **gathered**: a token's row is
    /// quantised once per expert it routes to, 40,960 gathered rows a
    /// layer-slice against 4,096 distinct ones, and the price is strictly
    /// proportional to the gathered count (22,672 rows cost 5.31x what 4,096
    /// cost, the row ratio to 4 %). Quantising the slice once (140.3 us) and
    /// gathering each entry's rows out of it (16.7 us an entry against the
    /// quantiser's 57-63) is **2.9x on the family, -1.9 % on the wall**.
    ///
    /// Byte-identical **by construction** - the gather moves `write_fragment`'s
    /// own words and touches no value - so the only gate the numbers owe is the
    /// one that says so: `test-moe`'s identity arm is **0 of 51,200** words
    /// differing. No KLD is owed. `.agents/tasks/MOE-LAUNCHES.md` §5.
    ///
    /// The plane is addressed in MMA row tiles, so `moeRoutedSlab` takes it only
    /// for a slice that is a whole number of them; a ragged slice keeps the
    /// per-entry quantise.
    fn tokenFragmentEnabled() bool {
        const value = std.posix.getenv("INFERNO_MOE_TOKEN_FRAG") orelse
            return true;
        return value.len > 0 and
            !std.mem.eql(u8, value, "0") and
            !std.mem.eql(u8, value, "off") and
            !std.mem.eql(u8, value, "false");
    }

    /// Whether a chunk's routed experts run the **int8 prefill GEMM**
    /// (`kernels/expert_int8_mma.cu`), which is the shipped arithmetic from
    /// stage 102 on.
    ///
    /// **The arithmetic is `expert_int8.zig`'s, not the GEMV's.** The weight
    /// requant is exact - an E2M1 magnitude doubled is an integer and the block
    /// scale absorbs the factor of two - so the only lossy step is the
    /// activation: `Q8_1`, one `amax/127` scale per 32 elements, which is the
    /// competitor's own step and the one the KLD arms owe a number for. The
    /// kernel's integer path is bit-identical to `expert_int8.dotInt8Row` on
    /// the same `Q8_1` input - measured, `tools/bench/expert_int8_grouped.cu`,
    /// 0 of 460,800 sampled output elements differ - and it is **not**
    /// bit-identical to the f32 GEMV it replaces, because a different
    /// arithmetic that quantises the activation cannot be.
    ///
    /// What it measures. On real layer-0 weights, one grouped launch per
    /// expert-set: **0.2071 ms/token** for the family at the grouped shape of a
    /// 4,096-token chunk (512 experts, ~64 rows each) against the GEMV's
    /// **8.00**, at 26.8 TFLOP/s on the padded FLOP. **In the forward it is
    /// 0.757 ms/token**, because this path launches once per expert - the tier's
    /// slabs are pool slots, so there is no device pointer table to group over -
    /// and a 30-block launch on 36 SMs is latency-bound: 4.1 us per block
    /// against the grouped launch's 0.55. That gap is the next step, not a
    /// mystery (`INFERNO_KERNEL_AUDIT=1` prints the family at 0.122 ms a
    /// launch).
    ///
    /// The wall it buys, one card, chunk/context 4,096, ids
    /// `925e9008f57ca325`, 12 warm-ups, 6 samples: **21,167.5 ms = 5.168
    /// ms/token = 193.6 t/s** against the row-batched GEMV's **43,075.0 ms =
    /// 10.516 ms/token = 95.03 t/s** - 2.03x. The expert family is then 14.5 %
    /// of the wall; hyper-connections (27.4 %), the dense f32 GEMVs (23.6 %) and
    /// GDN prefill (17.6 %) are what is left.
    ///
    /// `INFERNO_INT8_PREFILL=0` restores the row-batched GEMV, which is the A/B
    /// arm and the 43.07 s/chunk baseline.
    fn int8PrefillEnabled() bool {
        // **Off until the KLD arm is measured.** The kernel is 2.03x on the wall and
        // bit-identical to `expert_int8.dotInt8Row` (0 of 161,280 gate/up and 0 of
        // 322,560 down elements), but its activation is Q8_1, so it cannot be
        // bit-identical to the f32 GEMV it replaces, and the W4A8 error we hold
        // (rel RMS 9.3e-3) was measured on *drawn* activations. The bar is KLD
        // <= 0.05568 and it has not been taken; a fast arm that ships without its
        // quality measurement is how this project accumulated numbers nobody could
        // stand behind. `INFERNO_INT8_PREFILL=1` is the A/B arm.
        const value = std.posix.getenv("INFERNO_INT8_PREFILL") orelse return false;
        return !std.mem.eql(u8, value, "0") and value.len > 0;
    }

    /// Whether the routed prefill runs the grouped W4A4 MMA.
    ///
    /// **Off by default and it must stay there.** With the flag on, prompt A's
    /// greedy chain through the real checkpoint is exact
    /// (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`) and `moe.zig`'s in-place
    /// A/B is word-for-word identical to the fragment image at M = 32, but the
    /// path quantises the **activation** to FP4 as well as the weight, and
    /// I-119 measured what that costs: prefix KL 9.0522e-3 -> 8.8996e-2,
    /// natural top-1 9/10 -> 7/10, and the 64-id chunk-equivalence gate fails
    /// (3.141e-1 relative against a 0.25 ceiling). W4A4 is on the refused list;
    /// the flag exists to re-run the A/B, not to ship.
    fn groupedPrefillEnabled() bool {
        const value = std.posix.getenv("INFERNO_GROUPED_PREFILL") orelse return false;
        return !std.mem.eql(u8, value, "0") and value.len > 0;
    }

    /// Whether a chunk may take the dequantise-into-shared HMMA (I-123).
    ///
    /// **Off by default, and I-123 is why: it fails the routed-exactness gate.**
    /// The kernel is fast - the family falls from ~10 s of the chunk's kernels
    /// to **225.2 ms of 2,421 audited ms (9.3 %)**, 1,698 launches at 0.10-0.15 ms
    /// each, 9.8-11.8 TFLOP/s per launch (30-36 % of the 32.9 TFLOP/s bf16 peak,
    /// so 35-42 % of the 84.5 % the microbenchmark reaches) - but `moe.cu`'s
    /// shared tile rounds the **activation** to bf16, and
    /// `real_layers::the_staged_layers_bind_real_bytes_and_match_the_f32_oracle`
    /// measures the routed product at **rel_rms 1.436e-3 against its 1.0e-3
    /// ceiling**. That is the same 1.38e-3 the shared expert measured for one
    /// bf16 round (design §7c), and its fix is the same: a two-term high/low
    /// split of the activation operand, not a wider gate. Until that lands the
    /// row-batched GEMV is the shipped arithmetic and this is its A/B arm.
    /// **On by default, and the KLD arm is why.** With the activation left in
    /// bf16 (never quantised) the expert arithmetic is the GEMV's own at every
    /// operand, so this path is the one that meets the bar: `qualitygate
    /// --chunks 100` against basalt's 0.05568 measures **0.05462** (0.00106 inside, top-1 92.26 % against their 92.26 %), while the
    /// `Q8_1` activation of the `int8_mma` path measures 0.05577 and is
    /// rejected (`issue-148-int8-expert-prefill-arm`). The wall it buys is
    /// 8.302 -> 3.073 ms/token (120.45 -> 325 t/s). `INFERNO_DEQUANT_PREFILL=0`
    /// restores the row-batched GEMV, which is the bit-exact A/B arm;
    /// `INFERNO_INT8_PREFILL=1` still selects the int8 tile, which is checked
    /// first.
    fn dequantPrefillEnabled() bool {
        const value = std.posix.getenv("INFERNO_DEQUANT_PREFILL") orelse return true;
        return !std.mem.eql(u8, value, "0") and value.len > 0;
    }

    /// Whether a chunk's routed experts take the **fused** gate/up and
    /// down/scatter form (I-153): two launches an entry instead of five.
    ///
    /// The fused pair computes the same two projections the separate launches
    /// compute - one staged activation tile instead of two, `silu(gate) * up` in
    /// its epilogue instead of a third pass over a `[gate | up]` intermediate -
    /// and the down launch writes each live row at the combine row the scatter
    /// used to copy it to. The arithmetic per output element is unchanged: the
    /// same dequantisation, the same MMA over the same k order, the same two
    /// per-tensor scales, and a scatter that was a pure move. So this is a launch
    /// and activation-traffic change, and **byte-identity is its gate**.
    ///
    /// `INFERNO_EXPERT_FUSE=0` restores the five-launch form, which is the A/B
    /// arm the identity check is taken against (`host/tests/real_determinism.rs`
    /// at both chunk sizes, plus a logits digest against the same tree with the
    /// flag off).
    fn expertFuseEnabled() bool {
        const value = std.posix.getenv("INFERNO_EXPERT_FUSE") orelse return true;
        return !std.mem.eql(u8, value, "0") and value.len > 0;
    }

    /// Whether the dense w8a16 prefill may take the dequantising HMMA tile
    /// (`gemv_fp8_rows_hmma`, I-133).
    ///
    /// **Off by default, and `INFERNO_DENSE_HMMA=1` is the A/B arm.** The
    /// operands are the FFMA tile's own - the activation is BF16 already and
    /// E4M3 is a subset of BF16, so the shared tile holds the checkpoint's
    /// weight bit-for-bit and only the accumulation order changes - and it is
    /// **4.12x the FFMA tile at the GDN `in_proj_qkv` shape** (10.17 ms against
    /// 41.87 ms, 21.11 TFLOP/s against 5.13, 64.2 % of the bf16 peak against
    /// 15.6 %), which is **3,953.9 -> 809.7 ms of the chunk's kernels and
    /// 24,960.5 -> 21,767.9 ms of the 4,096-token wall (164.1 -> 188.2 t/s)**.
    ///
    /// **Why it is not on: what it costs the quality numbers.** The gate the
    /// acceptance names is unchanged - the 5-position prefix KL is 9.0522e-3 on
    /// both arms, because a 5-token forward is shorter than the tile and takes
    /// the FFMA path either way, so that number says nothing about this kernel.
    /// The forwards that *do* reach it move in opposite directions: natural-text
    /// mean KL 1.4686e-1 -> 1.7446e-1 (top-1 9/10 unchanged, dPPL 1.034 ->
    /// 1.087) and the 2,103-id run 2.9998e-1 -> 2.2198e-1 (top-1 47/60 ->
    /// 49/60). Both are inside the spread `plan.md` 7i records for this
    /// parameter - one 1-ulp residual perturbation moves the logits by 1.109 and
    /// the natural top-1 to 8/10, and the reference differs from itself by 0.149
    /// rms at row 4 - but a KL that moved is a KL that moved, so the arm stayed
    /// opt-in until a run with a measured noise floor said it was amplification.
    /// **That run happened (stage 101d) and it came back the other way.** Three
    /// chunk widths on the unchanged arm - 66, 32 and 64 tokens - give
    /// byte-identical long-context KL 2.9998e-1 and top-1 47/60, so chunking
    /// contributes no movement at all; the arm itself measures KL 2.2198e-1 and
    /// top-1 49/60, i.e. **better than shipped**, and 7.4 % faster (46,302 ->
    /// 43,090 ms at chunk 4,096 on one card). It ships on. Its sibling
    /// `denseF32xHmmaEnabled` is 8.0 % faster but measures KL 3.2295e-1, worse
    /// by 7.7 %, and stays off.
    fn denseHmmaEnabled() bool {
        const value = std.posix.getenv("INFERNO_DENSE_HMMA") orelse return true;
        return !std.mem.eql(u8, value, "0") and value.len > 0;
    }

    /// Whether the f32-activation dense blocks may take the dequantising HMMA
    /// tile with a two-term activation split (`gemv_fp8_rows_hmma_f32x`,
    /// I-135).
    ///
    /// **Off by default, and `INFERNO_DENSE_F32X_HMMA=1` is the A/B arm.** This is
    /// the family that reads the **f32 residual stream** - attention `q_proj`'s 48
    /// head blocks, `o_proj`, and the shared expert's three projections - and its
    /// operand is why I-133 skipped it: a single BF16 round costs 1.38e-3
    /// relative, which is the number that failed I-123's routed-exactness gate.
    /// The kernel therefore stages `round_bf16(x)` **and** `round_bf16(x - hi)`
    /// and accumulates both, so the operand keeps ~2^-17 of `x` at two passes of
    /// tensor-core work.
    ///
    /// **It is inert on the BF16 dense arm, and that is not a refusal it owes.**
    /// `INFERNO_DENSE_FP8=0` leaves the whitelist tensors BF16, so their `Weight`
    /// carries the `.bf16` tag and `projectBlock` / `denseF32` take the BF16
    /// branch (`ple.projectRows`, `moe.launchDenseF32*`); `launchFp8F32x` is
    /// reachable only from the `.fp8` tag, so on that arm no call reaches this
    /// flag and no weight tile is ever staged as E4M3. There is nothing to
    /// refuse: the arm's arithmetic is unchanged, which is what
    /// `real_layers`' BF16 probe requires. What the arm *does* need is the
    /// memory a plan sized for BF16 dense weights asks for - 8.74 GB/rank when
    /// another process holds the cards, against 16.5 GB/rank on a quiet box -
    /// and that shortfall is the load's own `vram_below_resident_set` refusal,
    /// not this kernel's.
    fn denseF32xHmmaEnabled() bool {
        const value = std.posix.getenv("INFERNO_DENSE_F32X_HMMA") orelse return false;
        return !std.mem.eql(u8, value, "0") and value.len > 0;
    }

    /// Whether the **int8** dense blocks may take their tensor-core arm
    /// (`gemv_q8_rows_mma_f32x` / `gemv_q8_rows_mma`, I-147).
    ///
    /// `.q8` is the only dense family with no tensor-core tile: the E4M3
    /// whitelist has had one since I-133/I-135 and the int8 one has been running
    /// `gemv_q8_rows_*` FFMA all along, which is what the int8 dense arm's 7.59 %
    /// wall against the e4m3 arm is made of (`issue-147-int8-dense-kernel.md`).
    /// The tile is `expert_int8_mma`'s arithmetic at a dense shape: int8 MMAs,
    /// exact int32 accumulation, one scale multiply per 32-element block after
    /// it.
    ///
    /// **The one operand that is not the FFMA tile's is the activation.** That
    /// tile reads the f32 (or BF16) row itself; the MMA tile quantises it to
    /// `Q8_1` per 32, the regime document's designated lossy step, because int8
    /// operands are what the instruction takes. So the product is **not**
    /// bit-identical to the FFMA one - see `launchQ8F32x` - and the quality arm,
    /// not the wall, is what decides whether this ships.
    fn denseInt8MmaEnabled() bool {
        // **On, and the KLD arm is why.** `qualitygate --chunks 100` against
        // basalt's 0.05568 bar: the FFMA tile measures 0.05457 and this one
        // measures **0.05507**, 0.00061 inside, with top-1 92.21 % against their
        // 92.26 % and ln(PPL/base) 0.00433 against their 0.00491. It is the
        // `Q8_1` activation operand that costs the 0.0005, and the wall it buys
        // is 42,364.1 -> 36,215.5 ms (10.343 -> 8.842 ms/token, 96.69 ->
        // 113.10 t/s). `INFERNO_DENSE_INT8_MMA=0` restores the FFMA tile, which
        // is the A/B arm and the bit-identical one.
        const value = std.posix.getenv("INFERNO_DENSE_INT8_MMA") orelse return true;
        return !std.mem.eql(u8, value, "0") and value.len > 0;
    }

    /// Whether the int8 dense arm takes its **staged** tile
    /// (`gemv_q8_rows_mma_staged_f32x` / `gemv_q8_rows_mma_staged`, I-147b): the
    /// same arithmetic as `INFERNO_DENSE_INT8_MMA`'s tile, over a `Q8_1` plane
    /// quantised once per call instead of once per output tile.
    ///
    /// **It is not a numerics arm.** The staged and inline tiles read the same
    /// quantiser's codes for the same rows, so the gate asserts they are
    /// bit-identical and the KLD either one carries is the activation
    /// quantisation's, identical between them. It is a *speed* switch: the inline
    /// tile re-quantises every activation row once per output tile, which is the
    /// whole of the gap between its 10.2-10.5 TFLOP/s and the 34.9 the same tile
    /// reaches with its activation reads removed.
    ///
    /// Off by default, its own variable, and independent of the inline arm's.
    /// Whether `projectQHeads` quantises its activation plane **once** for the
    /// whole head loop instead of once a launch. Default **off**: the shipped
    /// path is unchanged, and this is the A/B arm.
    ///
    /// The measured reason, on the shipped tree at chunk 16,384 / walk 4,096:
    /// `q_proj` is the checkpoint's interleaved `[(query, gate) per head]`
    /// matrix, so the block issues **two launches a head** (24 heads, 48
    /// launches) and each of them went through `launchQ8F32xStaged`, which
    /// quantises the whole `[tokens][hidden]` activation plane before its tile
    /// reads it. All 48 read the *same* rows with the same `k`, so 47 of the 48
    /// quantisations compute the same buffer and throw it away: rank 0's QSA
    /// projection family is 51 `gemv_q8_rows_mma32_batched_f32x` launches at
    /// 197 us and 51 `gemv_q8_quantize_rows_f32` launches at 164 us a
    /// layer-slice - **401.7 ms of 994.2 ms of the family, 3.4 % of the device
    /// sum, is one conversion of one buffer repeated 51 times**.
    ///
    /// The products are bit-identical: the plane this holds is the codes and
    /// scales `launchQ8F32xStaged` would have written, and the tile reads them
    /// in the same order. `projectQHeadsPlane` keeps the lifetime the staged
    /// contract states - written immediately before the launches that read it,
    /// on the same stream, overwritten by the next call - by being one function.
    /// Heads of one parity one `q_proj` launch covers when the plane is staged:
    /// the checkpoint interleaves the query and gate blocks of each head, so a
    /// head's block is `head_dim` rows and the per-head form is one launch of a
    /// `head_dim / 64 x tokens / 64` grid - 4 x 32 = **128 blocks over 36 SMs at
    /// a 7-block/SM limit**, 3.6 blocks a SM, at the engine's 2,048-token walk.
    /// Four heads raise it to 16 x 32 = 512 blocks and measure **3.292 -> 2.771
    /// ms (1.188x)** for the launch sequence
    /// (`tools/bench/gemv_qsa_projections.cu`, k 2,560, n 12,288); eight heads is
    /// 2.769 ms, no further gain, and the whole matrix in one launch is
    /// **7.024 ms** because the 31.4 MB weight stops fitting the 32 MiB L2 and
    /// its 32 token-tiles re-read it.
    const q8_head_group: u32 = 4;

    fn q8HeadPlaneEnabled() bool {
        // **On by default.** The plane holds the same codes and scales the
        // per-head launch wrote, and the tile reads them in the same order, so
        // the arm is byte-identical (`row digest` held) while the quantiser
        // launches fall 2,448 -> 192 and the wall moves 6,293.802 ->
        // 6,097.499 ms (-3.12 %). `INFERNO_Q8_HEAD_PLANE=0` restores the
        // per-head quantise, which is the A/B arm.
        const value = std.posix.getenv("INFERNO_Q8_HEAD_PLANE") orelse return true;
        return !std.mem.eql(u8, value, "0") and value.len > 0;
    }

    fn denseInt8MmaStagedEnabled() bool {
        // **On by default.** The plane holds the same `Q8_1` codes and the same
        // scales as the inline tile, computed once per token tile instead of
        // once per output tile, so the 100-chunk arm measures **KLD 0.05462** -
        // identical to the inline arm's 0.05462 to the digit - while the wall
        // moves 2.911 -> 2.542 ms/token. `INFERNO_DENSE_INT8_MMA_STAGED=0`
        // restores the inline tile, which is the A/B arm.
        const value = std.posix.getenv("INFERNO_DENSE_INT8_MMA_STAGED") orelse return true;
        return !std.mem.eql(u8, value, "0") and value.len > 0;
    }

    /// One layer's grouped-MMA schedule, built on the host and uploaded in one
    /// copy: every batch's padded gather, its combine destinations and its
    /// three row-tile arrays.
    ///
    /// The row-batched GEMV needed none of this. It read `stream_in` rows
    /// through `moe_route` and wrote `moe_expert_out` rows through the same
    /// list, one expert at a time. A grouped MMA launch instead needs the
    /// activation **quantised in fragment order from a gathered row index**
    /// (`moe_quantize_gathered`), a tile map saying which expert each 16-row
    /// tile belongs to, and - because the epilogue writes gathered order while
    /// the combine reads by (row, token) - each gathered row's own destination.
    /// The loaded path has no device-side permute (`moe_permute` /
    /// `moe_build_tiles` are the fixture path's), so all three are built here
    /// and cost one upload per layer instead of one per batch.
    ///
    /// The batches are the ones `moeRoutedSlab` then runs: `capacity` experts
    /// wide, in `plan.experts` order. Their row ranges in this schedule are
    /// disjoint, but each **entry's** tile rows are local to row 0, which is what
    /// lets the product buffers be reused entry by entry.
    ///
    /// **A batch is walked in gather tiles.** Every entry is one (expert batch,
    /// gather tile) pair: same `table_index` (so the tier fetch and the weight
    /// tables are per batch, untouched), its own `row_first`/`tile_first` and at
    /// most `forward_arena.moe_tile_tokens` worth of rows. `moeRoutedSlab` runs
    /// the entries of a batch back to back with its weights resident, so a row
    /// tile costs launches, not wire.
    fn planGroupedSchedule(
        self: *Model,
        plan: RoutePlan,
        tokens: u32,
        top_k: u32,
        capacity: u32,
    ) ![]const GroupedBatch {
        assert(tokens > 1);
        assert(top_k > 0);
        assert(capacity > 0 and capacity <= top_k);
        assert(plan.experts.len > 0);

        const pairs: usize = @as(usize, tokens) * top_k;
        assert(self.route_pairs.len >= 2 * pairs);
        const row_max: u32 = moe.rowsUpper(tokens, top_k, self.config.num_experts);
        const tile_max: u32 = row_max / moe.mma_rows;
        // **One entry per (expert batch, gather tile).** A batch's rows are cut
        // into tiles of at most `tile_rows_max` gathered rows, so the product
        // buffers the launches write are one tile wide instead of one batch wide
        // (see `forward_arena.moe_tile_tokens`). Entries of the same batch share
        // its weight tables (`table_index`), so the tier fetch still happens once
        // per batch; entries never straddle a batch, so a tile map never names an
        // expert the resident tables do not hold. An entry is at least one
        // block, so there are never more entries than blocks.
        assert(self.grouped_batches.len >= tile_max);
        const words: u64 = @as(u64, row_max) * 2 + @as(u64, tile_max) * 3;
        assert(words * 4 <= self.state.moe_grouped_schedule.bytes);
        assert(self.grouped_schedule_host.len >= words);
        const batch_row_max: u32 = moe.batchRowsUpper(tokens, top_k, capacity);
        const tile_rows_max: u32 = @min(batch_row_max, moe.batchRowsUpper(
            @min(tokens, forward_arena.moe_tile_tokens),
            top_k,
            capacity,
        ));
        assert(tile_rows_max > 0 and tile_rows_max % moe.mma_rows == 0);
        assert(tile_rows_max <= batch_row_max);

        const sources = self.route_pairs[0..pairs];
        const destinations = self.route_pairs[pairs..][0..pairs];
        const index = self.grouped_schedule_host[0..row_max];
        const dest = self.grouped_schedule_host[row_max..][0..row_max];
        const tile_expert = self.grouped_schedule_host[row_max * 2 ..][0..tile_max];
        const tile_base = self.grouped_schedule_host[row_max * 2 + tile_max ..][0..tile_max];
        const tile_live = self.grouped_schedule_host[row_max * 2 + tile_max * 2 ..][0..tile_max];

        var batches: usize = 0;
        var table_index: u32 = 0;
        var first: usize = 0;
        var row_cursor: u32 = 0;
        var tile_cursor: u32 = 0;
        while (first < plan.experts.len) {
            const end = @min(first + capacity, plan.experts.len);
            const batch = plan.experts[first..end];
            assert(batch.len > 0 and batch.len <= capacity);
            // The open entry: its row 0, its first tile map slot and its first
            // pair. `open` is false only before the batch's first block, so a
            // batch always records at least one entry; `pair_cursor` counts the
            // batch's live pairs (the padding rows a block adds are not pairs).
            var open = false;
            var entry_row_first: u32 = row_cursor;
            var entry_tile_first: u32 = tile_cursor;
            var entry_pair_first: u32 = 0;
            var pair_cursor: u32 = plan.first[batch[0]];
            for (batch, 0..) |expert, slot| {
                const count: u32 = plan.count[expert];
                assert(count > 0);
                var pair: u32 = plan.first[expert];
                var remaining: u32 = count;
                while (remaining > 0) {
                    // The expert's rows are cut into MMA row tiles as they
                    // always were; a **block** takes two consecutive tiles of
                    // this same expert, which is what lets one weight stage
                    // serve both warps. An expert whose last cut is a single
                    // tile keeps a one-tile block - its second warp has no live
                    // rows and only its epilogue is dropped - so the schedule's
                    // row and tile counts, and every bound sized from them, are
                    // the ones a 16-row cut produced.
                    const live = @min(remaining, moe.tile_rows);
                    const advance: u32 = if (live > moe.mma_rows)
                        moe.tile_rows
                    else
                        moe.mma_rows;
                    if (!open or row_cursor - entry_row_first + advance > tile_rows_max) {
                        if (open) {
                            self.recordGroupedEntry(&batches, .{
                                .table_index = table_index,
                                .pair_first = entry_pair_first,
                                .pair_count = pair_cursor - entry_pair_first,
                                .row_first = entry_row_first,
                                .rows = row_cursor - entry_row_first,
                                .tile_first = entry_tile_first,
                                .tiles = tile_cursor - entry_tile_first,
                            });
                        }
                        entry_row_first = row_cursor;
                        entry_tile_first = tile_cursor;
                        entry_pair_first = pair_cursor;
                        open = true;
                    }
                    assert(row_cursor + advance <= row_max);
                    assert(tile_cursor < tile_max);
                    assert(row_cursor - entry_row_first + advance <= tile_rows_max);
                    // **One map entry per block**, carrying the block's whole
                    // live row count (up to `tile_rows`): a block occupies one
                    // slot whatever its size, so entry `k` is block `k` and the
                    // pairing can never straddle two experts.
                    tile_expert[tile_cursor] = @intCast(slot);
                    // Rows local to the entry: the product buffers restart at
                    // row 0 for every gather tile.
                    tile_base[tile_cursor] = row_cursor - entry_row_first;
                    tile_live[tile_cursor] = live;
                    tile_cursor += 1;
                    for (0..advance) |row_index| {
                        const row: u32 = row_cursor + @as(u32, @intCast(row_index));
                        if (row_index < live) {
                            assert(pair < pairs);
                            index[row] = sources[pair];
                            dest[row] = destinations[pair];
                            pair += 1;
                        } else {
                            index[row] = moe.row_invalid;
                            dest[row] = moe.row_invalid;
                        }
                    }
                    remaining -= live;
                    row_cursor += advance;
                    pair_cursor += live;
                }
                assert(pair == plan.first[expert] + count);
            }
            assert(open);
            self.recordGroupedEntry(&batches, .{
                .table_index = table_index,
                .pair_first = entry_pair_first,
                .pair_count = pair_cursor - entry_pair_first,
                .row_first = entry_row_first,
                .rows = row_cursor - entry_row_first,
                .tile_first = entry_tile_first,
                .tiles = tile_cursor - entry_tile_first,
            });
            assert(pair_cursor == plan.first[batch[batch.len - 1]] +
                plan.count[batch[batch.len - 1]]);
            table_index += 1;
            first = end;
        }
        assert(batches > 0 and batches <= self.grouped_batches.len);
        assert(batches <= tile_max);
        assert(table_index == (plan.experts.len + capacity - 1) / capacity);
        // One copy for the whole layer, the shape the pair list already uses:
        // an upload per batch would be a host call and a stream wait per batch,
        // and the wait would drain the compute queue the fetch overlaps.
        try self.state.uploadRawAt(
            &self.state.moe_grouped_schedule,
            std.mem.sliceAsBytes(self.grouped_schedule_host[0..words]),
            .grouped_schedule,
        );
        return self.grouped_batches[0..batches];
    }

    /// Prints one layer-slice's grouped schedule (`INFERNO_MOE_SCHEDULE`): the
    /// launch geometry the pair and down kernels actually receive. One schedule
    /// entry is one pair launch with grid `(intermediate / 32, entry.tiles)`, so
    /// the per-launch block count and the per-expert row counts a bench must
    /// reproduce are read off this line instead of assumed uniform. Off unless
    /// the environment asks, and only on the `INFERNO_LAYER_FAMILY` recorded
    /// forward, so an instrumented arm prints one line a layer-slice.
    fn traceMoeSchedule(
        rank: u32,
        layer: u32,
        tokens: u32,
        capacity: u32,
        plan: RoutePlan,
        schedule: []const GroupedBatch,
    ) void {
        assert(tokens > 1);
        assert(capacity > 0);
        assert(plan.experts.len > 0 and plan.experts.len <= 512);
        assert(schedule.len > 0 and schedule.len <= plan.experts.len);
        var tiles: u32 = 0;
        var pairs: u32 = 0;
        for (schedule) |entry| {
            assert(entry.tiles > 0 and entry.tiles <= entry.rows / moe.mma_rows);
            tiles += entry.tiles;
            pairs += entry.pair_count;
        }
        // One `std.debug.print` call: each call holds the stdErr lock, so a
        // four-rank forward's line would otherwise be spliced mid-field by
        // another rank's print and the schedule unreadable.
        var line_buffer: [16384]u8 = undefined;
        var line_stream = std.io.fixedBufferStream(&line_buffer);
        const writer = line_stream.writer();
        writer.print(
            "moe schedule rank={d} layer={d} tokens={d} experts={d} capacity={d} entries={d} tiles={d} pairs={d}",
            .{ rank, layer, tokens, plan.experts.len, capacity, schedule.len, tiles, pairs },
        ) catch unreachable;
        writer.print(" tiles=[", .{}) catch unreachable;
        for (schedule) |entry| writer.print("{d},", .{entry.tiles}) catch unreachable;
        writer.print("] rows=[", .{}) catch unreachable;
        for (schedule) |entry| writer.print("{d},", .{entry.rows}) catch unreachable;
        writer.print("] pairs=[", .{}) catch unreachable;
        for (schedule) |entry| writer.print("{d},", .{entry.pair_count}) catch unreachable;
        writer.print("] counts=[", .{}) catch unreachable;
        for (plan.experts) |expert| writer.print("{d},", .{plan.count[expert]}) catch unreachable;
        writer.print("]\n", .{}) catch unreachable;
        std.debug.print("{s}", .{line_stream.getWritten()});
    }

    /// Whether `INFERNO_MOE_SCHEDULE` asks for the grouped schedule trace.
    fn moeScheduleTraceEnabled() bool {
        const text = std.posix.getenv("INFERNO_MOE_SCHEDULE") orelse return false;
        return text.len > 0 and !std.mem.eql(u8, text, "0");
    }

    /// Appends one `GroupedBatch` to the schedule's host list.
    ///
    /// The entry's own bounds are asserted here rather than at the two call
    /// sites that close one, so "every entry is a non-empty whole number of MMA
    /// row tiles that maps into the batch's weight tables" has one spelling.
    fn recordGroupedEntry(self: *Model, count: *usize, entry: GroupedBatch) void {
        assert(count.* < self.grouped_batches.len);
        assert(entry.rows > 0 and entry.rows % moe.mma_rows == 0);
        assert(entry.tiles > 0);
        assert(entry.tiles <= entry.rows / moe.mma_rows);
        assert(entry.pair_count > 0 and entry.pair_count <= entry.rows);

        self.grouped_batches[count.*] = entry;
        count.* += 1;
    }

    /// One batch of this layer's routed products through the grouped,
    /// block-scaled FP4 MMA, reading the slab tier's packed bytes **in place**.
    ///
    /// Three launches serve every (token, expert) pair of the batch: the
    /// gather's FP4 activation quantisation once (gate and up read the same
    /// operand), the gate/up pair whose epilogue quantises `silu(gate) * up`
    /// straight into the down stage's fragments, and down - which writes the
    /// product at the combine rows the route gave it. The row-batched GEMV
    /// issued four launches per *expert* and did its arithmetic in scalar FFMA
    /// at ~0.5 TFLOP/s; this is the tensor-core path over the same operand
    /// bytes (I-076 steps 1-2 hold the in-place read to the fragment image bit
    /// for bit).
    ///
    /// **The launch count is the number this path is judged by.** Five launches
    /// were measured at 262 k as +4,265 launches, 503 ms of wall, against the
    /// family's 171 ms saving - so gate and up are one launch
    /// (`moe_grouped_gemm_inplace_pair`) and the second activation pass is gone
    /// from the command stream entirely.
    ///
    /// Two things are the tier's, not this file's:
    /// `prepare`/`noteReads` bracket exactly as before, and the six `u64` bases
    /// per expert can only be read **after** `prepare` has placed the slabs,
    /// because a slot moves with every eviction. Each batch writes its own
    /// slice of the pinned table staging and enqueues one small copy: no stream
    /// wait, so `noteReads` still lets the next batch's fetch start while this
    /// one's products drain.
    fn groupedBatchProducts(
        self: *Model,
        provider: ExpertProvider,
        layer: u32,
        batch: []const u32,
        schedule: GroupedBatch,
        tokens: u32,
        top_k: u32,
        path: RoutedPrefillPath,
        token_fragment: bool,
    ) !void {
        assert(provider.purpose == .slab);
        assert(layer < self.plan.layer_count);
        assert(batch.len > 0 and batch.len <= provider.capacity);
        assert(tokens > 1);
        assert(path == .dequant_hmma or path == .fp4_mma);
        assert(schedule.rows > 0 and schedule.rows % moe.mma_rows == 0);
        // One schedule entry per **block** (`moe.tile_rows` rows, or an expert's
        // last single-tile block), and MMA row tiles are what the quantisers and
        // the scatter address: `sub_tiles` grids their launches, `tiles` grids
        // the GEMM's.
        const sub_tiles: u32 = schedule.rows / moe.mma_rows;
        assert(schedule.tiles > 0 and schedule.tiles <= sub_tiles);
        // One FP4 activation term, or two (`INFERNO_EXPERT_MMA=fp4x2`).
        const terms = expertMmaTerms();
        assert(terms == 1 or terms == 2);

        const stream = &self.ple.stream;
        const hidden: u32 = self.config.hidden_size;
        const intermediate: u32 = self.config.moe_intermediate_size;
        const capacity: u32 = provider.capacity;
        const pairs: u64 = @as(u64, tokens) * top_k;
        assert(@as(u64, schedule.pair_first) + schedule.pair_count <= pairs);
        const row_max: u32 = moe.rowsUpper(tokens, top_k, self.config.num_experts);
        const tile_max: u32 = row_max / moe.mma_rows;
        assert(schedule.row_first + schedule.rows <= row_max);
        assert(schedule.tile_first + schedule.tiles <= tile_max);
        const word: u64 = @sizeOf(u32);
        const schedule_buffer = self.state.moe_grouped_schedule;
        const index_rows = state_module.view(
            &schedule_buffer,
            @as(u64, schedule.row_first) * word,
            @as(u64, schedule.rows) * word,
        );
        const destination_rows = state_module.view(
            &schedule_buffer,
            (@as(u64, row_max) + schedule.row_first) * word,
            @as(u64, schedule.rows) * word,
        );
        const tile_expert = state_module.view(
            &schedule_buffer,
            (@as(u64, row_max) * 2 + schedule.tile_first) * word,
            @as(u64, schedule.tiles) * word,
        );
        const tile_row_base = state_module.view(
            &schedule_buffer,
            (@as(u64, row_max) * 2 + tile_max + schedule.tile_first) * word,
            @as(u64, schedule.tiles) * word,
        );
        const tile_rows_live = state_module.view(
            &schedule_buffer,
            (@as(u64, row_max) * 2 + tile_max * 2 + schedule.tile_first) * word,
            @as(u64, schedule.tiles) * word,
        );

        // The batch's tables: six `u64` bases per expert, then the three
        // per-tensor scales.
        const stride: u64 = placement.forwardGroupedTableStride(capacity);
        const bases_bytes = @as(u64, capacity) * 6 * @sizeOf(u64);
        const table_offset = @as(u64, schedule.table_index) * stride;
        assert(table_offset + stride <= self.state.moe_grouped_tables.bytes);
        assert(table_offset + stride <= self.grouped_tables_pinned.bytes);
        const table = self.grouped_tables_pinned.pointer + table_offset;
        const tables: []u64 = @alignCast(std.mem.bytesAsSlice(
            u64,
            table[0..bases_bytes],
        ));
        const scales: []f32 = @alignCast(std.mem.bytesAsSlice(
            f32,
            table[bases_bytes..][0 .. @as(u64, capacity) * 3 * @sizeOf(f32)],
        ));
        for (batch, 0..) |expert, slot| {
            const slab = try provider.slab(provider.user, layer, expert);
            slab.gate.check();
            slab.up.check();
            slab.down.check();
            if (slab.gate.rows != intermediate or slab.gate.cols != hidden or
                slab.up.rows != intermediate or slab.up.cols != hidden or
                slab.down.rows != hidden or slab.down.cols != intermediate)
            {
                return error.LayerNotBound;
            } else {
                assert(slab.down.rows == hidden);
            }
            tables[slot] = slab.gate.packed_weights.pointer;
            tables[capacity + slot] = slab.gate.scales.pointer;
            tables[capacity * 2 + slot] = slab.up.packed_weights.pointer;
            tables[capacity * 3 + slot] = slab.up.scales.pointer;
            tables[capacity * 4 + slot] = slab.down.packed_weights.pointer;
            tables[capacity * 5 + slot] = slab.down.scales.pointer;
            scales[slot] = slab.gate.scale_2;
            scales[capacity + slot] = slab.up.scale_2;
            scales[capacity * 2 + slot] = slab.down.scale_2;
        }
        if (schedule.table_index == 0 and schedule.row_first == 0) {
            // The pinned table staging holds one layer's tables, so the previous
            // layer's copies must have read it before this layer's first write.
            // Once per layer, before the first write: inside a layer every
            // batch has its own slice, and every gather tile of a batch shares
            // its batch's slice. Waiting per batch instead would drain the
            // compute queue between batches and take the fetch overlap with it.
            try stream.synchronize();
        }
        // The unused tail of a narrow batch is left as it was: no tile map names
        // an entry past `batch.len`, and the group is otherwise scratch.
        {
            const staged = cuda_context.PinnedHostBuffer{
                .pointer = table,
                .bytes = stride,
            };
            const device = state_module.view(
                &self.state.moe_grouped_tables,
                table_offset,
                stride,
            );
            try stream.copy_h_to_d(&device, &staged, stride);
        }
        const tables_device = self.state.moe_grouped_tables;
        const bases_offset = @as(u64, capacity) * @sizeOf(u64);
        // The three per-tensor scales start where the six `u64` tables end,
        // which is the layout `groupedBatchProducts` wrote: `bases_offset * 6`
        // is the group's float section, one `capacity`-wide table each.
        const scales_offset = bases_offset * 6;
        // gate, up, down: the weight table then the scale table of each, in the
        // order `tables` was filled, and the three per-tensor scales after them.
        const gate_weight = state_module.view(
            &tables_device,
            table_offset,
            bases_offset,
        );
        const gate_scale = state_module.view(
            &tables_device,
            table_offset + bases_offset,
            bases_offset,
        );
        const up_weight = state_module.view(
            &tables_device,
            table_offset + bases_offset * 2,
            bases_offset,
        );
        const up_scale = state_module.view(
            &tables_device,
            table_offset + bases_offset * 3,
            bases_offset,
        );
        const down_weight = state_module.view(
            &tables_device,
            table_offset + bases_offset * 4,
            bases_offset,
        );
        const down_scale = state_module.view(
            &tables_device,
            table_offset + bases_offset * 5,
            bases_offset,
        );
        const scalars: [3]cuda_context.DeviceBuffer = .{
            state_module.view(
                &tables_device,
                table_offset + scales_offset + @as(u64, capacity) * @sizeOf(f32) * 0,
                @as(u64, capacity) * @sizeOf(f32),
            ),
            state_module.view(
                &tables_device,
                table_offset + scales_offset + @as(u64, capacity) * @sizeOf(f32) * 1,
                @as(u64, capacity) * @sizeOf(f32),
            ),
            state_module.view(
                &tables_device,
                table_offset + scales_offset + @as(u64, capacity) * @sizeOf(f32) * 2,
                @as(u64, capacity) * @sizeOf(f32),
            ),
        };

        if (path == .dequant_hmma) {
            try self.groupedBatchProductsDequant(
                schedule,
                tokens,
                index_rows,
                destination_rows,
                tile_expert,
                tile_row_base,
                tile_rows_live,
                .{
                    .gate = .{
                        .weight = &gate_weight,
                        .scale = &gate_scale,
                        .scalar = &scalars[0],
                    },
                    .up = .{
                        .weight = &up_weight,
                        .scale = &up_scale,
                        .scalar = &scalars[1],
                    },
                    .down = .{
                        .weight = &down_weight,
                        .scale = &down_scale,
                        .scalar = &scalars[2],
                    },
                },
            );
            return;
        } else {
            assert(path == .fp4_mma);
        }
        // One gathered FP4 quantisation serves gate and up: both read the same
        // `stream_in` rows, and a fragment is an operand of the MMA, not of a
        // particular weight. The rows are **f32** - `state.stream_in`'s dtype,
        // the one the row GEMV reads and every other MoE operand is in - so the
        // f32 entry point is the one this caller can hand them to.
        try self.dumpMoeActivation(layer, hidden);
        if (token_fragment) {
            assert(path == .fp4_mma);
            try moe.launchGatherFragment(
                &self.moe_kernels,
                stream,
                &self.state.moe_token_frag,
                &self.state.moe_token_scale,
                tokens,
                &index_rows,
                sub_tiles,
                hidden,
                &self.state.moe_a_frag,
                &self.state.moe_a_scale,
                terms,
            );
        } else {
            try moe.launchQuantizeGatheredF32(
                &self.moe_kernels,
                stream,
                &self.state.stream_in,
                &index_rows,
                sub_tiles,
                hidden,
                &self.state.moe_a_frag,
                &self.state.moe_a_scale,
                terms,
            );
        }
        // Gate and up in one launch, and the down stage's operand quantised in
        // its epilogue: the two projections read the same activation fragments,
        // and `silu(gate) * up` is computed where the two products already are,
        // so neither the second A read nor the `2 * intermediate`-wide f32 plane
        // between the stages exists any more. That plane is entered only when
        // `dumpMoeGateUp` is going to read it (`INFERNO_MOE_ACT_DUMP`).
        const gate_up_capture: ?*const typed.Buffer(f32) =
            if (!act_dump_done and actDumpDirectory() != null)
                &self.state.moe_gate_up
            else
                null;
        try moe.launchGroupedGemmInPlacePair(
            &self.moe_kernels,
            stream,
            &self.state.moe_a_frag,
            &self.state.moe_a_scale,
            &gate_weight,
            &gate_scale,
            &scalars[0],
            &up_weight,
            &up_scale,
            &scalars[1],
            &tile_expert,
            &tile_row_base,
            &tile_rows_live,
            gate_up_capture,
            &self.state.moe_down_frag,
            &self.state.moe_down_scale,
            schedule.tiles,
            intermediate,
            hidden,
            terms,
        );
        try self.dumpMoeGateUp(layer, intermediate);
        // The down stage writes its gathered rows **straight at the combine
        // rows** the route gave them (`destination_rows`), which is what
        // `launchScatterRows` used to do as a second launch over the same
        // bytes: `moe_scatter_rows` was 465.8 ms of a 16,384-token forward and
        // a pure move, so the row map applies in the epilogue exactly as it does
        // in the dequantising down stage (`moe_grouped_dequant_hmma`).
        try moe.launchGroupedGemmInPlace(
            &self.moe_kernels,
            stream,
            &self.state.moe_down_frag,
            &self.state.moe_down_scale,
            &down_weight,
            &down_scale,
            &scalars[2],
            &tile_expert,
            &tile_row_base,
            &tile_rows_live,
            &destination_rows,
            &self.state.moe_expert_out,
            schedule.tiles,
            hidden,
            intermediate,
            hidden,
            0,
            terms,
        );
    }

    /// Rows the FP4 activation capture keeps: two MMA row tiles of gathered
    /// activation, 81,920 f32 of `stream_in` and 40,960 of the `[gate | up]`
    /// product.
    const act_dump_rows: u32 = 32;

    /// Staging for one captured plane: `act_dump_rows` rows of the wider of the
    /// two (2,560 columns of f32). A fixed buffer, because the capture is a
    /// fixture producer and the forward path allocates nothing after init.
    var act_dump_scratch: [act_dump_rows * moe.hidden_size * @sizeOf(f32)]u8 = undefined;
    /// Whether this process has already written the capture, so a forward that
    /// walks every layer and every batch writes it once.
    var act_dump_done: bool = false;
    /// `INFERNO_MOE_ACT_DUMP` read once: the capture is asked for on every routed
    /// batch, and a `getenv` scan per batch would be a cost the arm that enables
    /// it pays and the others do not.
    var act_dump_directory: ?[]const u8 = null;
    var act_dump_probed: bool = false;

    fn actDumpDirectory() ?[]const u8 {
        if (!act_dump_probed) {
            act_dump_probed = true;
            act_dump_directory = std.posix.getenv("INFERNO_MOE_ACT_DUMP");
        }
        return act_dump_directory;
    }

    /// One captured activation plane: `rows` x `width` f32 from the start of
    /// `plane`, written to `<dir>/<name>` where `dir` is `INFERNO_MOE_ACT_DUMP`.
    ///
    /// The two-term split (`INFERNO_EXPERT_MMA=fp4x2`) changes the activation
    /// arithmetic, so byte-identity is unavailable for it: its gate measures the
    /// quantiser's own error on the bytes the engine reads (`kernels/moe.zig`,
    /// "the second activation term buys back what the first rounding loses").
    /// This is where those bytes come from - a real forward's `stream_in` rows
    /// and its `silu(gate) * up` products - and `ref/tests.zig`'s
    /// `INFERNO_GEMM_FIXTURE` is the same contract: a capture nothing in the
    /// engine depends on, off unless asked for.
    fn dumpActivationPlane(
        self: *Model,
        plane: *const cuda_context.DeviceBuffer,
        rows: u32,
        width: u32,
        name: []const u8,
    ) !void {
        assert(rows == act_dump_rows);
        assert(width > 0);
        assert(name.len > 0);
        const directory = actDumpDirectory() orelse return;
        const bytes: usize = @as(usize, rows) * width * @sizeOf(f32);
        assert(bytes <= act_dump_scratch.len);
        assert(bytes <= plane.bytes);
        const source = state_module.view(plane, 0, bytes);
        try self.state.downloadRaw(&source, act_dump_scratch[0..bytes]);
        var path_buffer: [1024]u8 = undefined;
        const path = try std.fmt.bufPrint(
            &path_buffer,
            "{s}/{s}",
            .{ directory, name },
        );
        const file = try std.fs.cwd().createFile(path, .{});
        defer file.close();
        try file.writeAll(act_dump_scratch[0..bytes]);
    }

    /// The gate/up operand (`stream_in`), captured on layer 0's first routed
    /// batch; see `dumpActivationPlane`.
    fn dumpMoeActivation(self: *Model, layer: u32, hidden: u32) !void {
        assert(layer < self.plan.layer_count);
        assert(hidden > 0);
        if (act_dump_done) return;
        if (actDumpDirectory() == null) return;
        try self.dumpActivationPlane(
            &self.state.stream_in.raw,
            act_dump_rows,
            hidden,
            "stream-in.f32",
        );
    }

    /// The down stage's operand: `silu(gate) * up` in f32 as
    /// `moe_silu_quantize` reads it, captured on layer 0's first routed batch
    /// and completing the capture `dumpMoeActivation` starts.
    fn dumpMoeGateUp(self: *Model, layer: u32, intermediate: u32) !void {
        assert(layer < self.plan.layer_count);
        assert(intermediate > 0);
        if (act_dump_done) return;
        if (actDumpDirectory() == null) return;
        try self.dumpActivationPlane(
            &self.state.moe_gate_up.raw,
            act_dump_rows,
            2 * intermediate,
            "gate-up.f32",
        );
        act_dump_done = true;
    }

    /// The three per-expert weight tables one batch's products read, each one a
    /// packed-weights base table, a ue4m3 scale table and a per-tensor scale
    /// table (`groupedBatchProducts`' pinned staging).
    const DequantTables = struct {
        gate: Projection,
        up: Projection,
        down: Projection,

        const Projection = struct {
            weight: *const cuda_context.DeviceBuffer,
            scale: *const cuda_context.DeviceBuffer,
            scalar: *const cuda_context.DeviceBuffer,
        };
    };

    /// One batch's routed products through the **dequantise-into-shared HMMA**
    /// (I-123), which is the prefill default: gate and up over the chunk's
    /// **f32** activation rows, `silu(gate) * up` in f32, down over those rows,
    /// then the move from gathered order onto the combine rows.
    ///
    /// Three GEMM launches and two elementwise ones, against the W4A4 arm's six:
    /// the FP4 path had to quantise the activation twice (`moe_quantize_gathered_f32`
    /// before the gate/up pair and `moe_silu_quantize` before the down stage)
    /// because a block-scaled 4-bit MMA needs 4-bit operands on both sides. This
    /// path keeps the activation in f32 and lets the kernel round it to bf16 as
    /// it stages it, so the only precision given up against the FFMA GEMV is that
    /// one rounding - 2^-9 per element, against a 4-bit weight - and the weights
    /// themselves are the checkpoint's exact `e2m1 * ue4m3` values.
    ///
    /// `index_rows` is the batch's gather (gathered row -> `stream_in` row), which
    /// the gate and up launches read directly: no gathered activation buffer
    /// exists. The down stage's rows are already gathered, so it passes `null`
    /// and reads `moe_act` row for row.
    ///
    /// **Two launches an entry, not five** (`expertFuseEnabled`): the gate and up
    /// projections become one kernel that stages the shared activation tile once
    /// and forms `silu(gate) * up` in its own epilogue, and the down kernel
    /// writes its gathered rows straight at the combine rows the scatter used to
    /// move them to. Both are the same products in the same order - the fused
    /// pair's accumulator chains are the two launches' own, and the scatter was a
    /// pure move - so the route is bit-identical to the five-launch form, which
    /// `INFERNO_EXPERT_FUSE=0` still runs as the A/B arm.
    fn groupedBatchProductsDequant(
        self: *Model,
        schedule: GroupedBatch,
        tokens: u32,
        index_rows: cuda_context.DeviceBuffer,
        destination_rows: cuda_context.DeviceBuffer,
        tile_expert: cuda_context.DeviceBuffer,
        tile_row_base: cuda_context.DeviceBuffer,
        tile_rows_live: cuda_context.DeviceBuffer,
        tables: DequantTables,
    ) !void {
        assert(schedule.rows > 0 and schedule.rows % moe.mma_rows == 0);
        assert(schedule.tiles > 0);
        assert(tokens > 1);
        assert(index_rows.bytes >= @as(u64, schedule.rows) * @sizeOf(u32));

        const stream = &self.ple.stream;
        const hidden: u32 = self.config.hidden_size;
        const intermediate: u32 = self.config.moe_intermediate_size;
        if (expertFuseEnabled()) {
            try moe.launchGroupedDequantHmmaPair(
                &self.moe_kernels,
                stream,
                &self.state.stream_in,
                &index_rows,
                tables.gate.weight,
                tables.gate.scale,
                tables.gate.scalar,
                tables.up.weight,
                tables.up.scale,
                tables.up.scalar,
                &tile_expert,
                &tile_row_base,
                &tile_rows_live,
                &self.state.moe_act,
                schedule.rows,
                schedule.tiles,
                intermediate,
                hidden,
            );
            // The down stage reads the activation rows already gathered, so it
            // passes `null` for the gather and the batch's combine rows for the
            // destination: the product lands where the combine reads it, which is
            // what the scatter launch did after the fact.
            try moe.launchGroupedDequantHmma(
                &self.moe_kernels,
                stream,
                &self.state.moe_act,
                null,
                tables.down.weight,
                tables.down.scale,
                tables.down.scalar,
                &tile_expert,
                &tile_row_base,
                &tile_rows_live,
                &destination_rows,
                &self.state.moe_expert_out,
                schedule.rows,
                schedule.tiles,
                hidden,
                intermediate,
                hidden,
                0,
            );
            return;
        }
        // gate at column 0 and up at `intermediate` of the same
        // `2 * intermediate`-wide row: the layout `moe_silu_mul` reads, which is
        // the one the GEMV path's two row strides wrote.
        const halves = [2]struct {
            projection: DequantTables.Projection,
            first: u32,
        }{
            .{ .projection = tables.gate, .first = 0 },
            .{ .projection = tables.up, .first = intermediate },
        };
        for (halves) |half| {
            try moe.launchGroupedDequantHmma(
                &self.moe_kernels,
                stream,
                &self.state.stream_in,
                &index_rows,
                half.projection.weight,
                half.projection.scale,
                half.projection.scalar,
                &tile_expert,
                &tile_row_base,
                &tile_rows_live,
                null,
                &self.state.moe_gate_up,
                schedule.rows,
                schedule.tiles,
                intermediate,
                hidden,
                intermediate * 2,
                half.first,
            );
        }
        try moe.launchSiluMul(
            &self.moe_kernels,
            stream,
            &self.state.moe_gate_up.raw,
            schedule.rows,
            intermediate,
            &self.state.moe_act.raw,
        );
        try moe.launchGroupedDequantHmma(
            &self.moe_kernels,
            stream,
            &self.state.moe_act,
            null,
            tables.down.weight,
            tables.down.scale,
            tables.down.scalar,
            &tile_expert,
            &tile_row_base,
            &tile_rows_live,
            null,
            &self.state.moe_down_out,
            schedule.rows,
            schedule.tiles,
            hidden,
            intermediate,
            hidden,
            0,
        );
        try moe.launchScatterRows(
            &self.moe_kernels,
            stream,
            &self.state.moe_down_out,
            &destination_rows,
            schedule.rows,
            hidden,
            &self.state.moe_expert_out,
        );
    }

    /// One expert's products for **every token of this layer's route that
    /// selects it**, from the **packed NVFP4 slab the provider holds on the
    /// device**: gate, up, `silu * up`, down, each projection one row-batched
    /// launch over the expert's whole row set.
    ///
    /// Not one weight byte crosses PCIe here and nothing is dequantised on the
    /// host. The GEMV decodes the E2M1 nibbles and E4M3 block scales in the
    /// kernel and multiplies them by the f32 activation, so the residual
    /// against `routedExpertRow` (which rounds the same values to bf16 first) is
    /// the weights' bf16 rounding and f32 accumulation order — the slab path is
    /// the closer of the two to `ref/moe.zig`.
    ///
    /// The rows are `planRoutedPairs`' span for this expert, in token order:
    /// `sources` names the `stream_in` row each batch row reads and
    /// `destinations` the `moe_expert_out` row its product lands in, so the
    /// gather is a read index and the scatter is a write index over the same
    /// pair list. Nothing is sorted, moved or recombined here.
    ///
    /// A `.staged` provider is refused by name: it has no packed views, and
    /// reading its dequantised buffers here would be the reference path with
    /// the fast path's name on it.
    fn routedExpertSlabRows(
        self: *Model,
        provider: ExpertProvider,
        layer: u32,
        expert: u32,
        plan: RoutePlan,
        tokens: u32,
    ) !void {
        assert(layer < self.plan.layer_count);
        assert(expert < self.config.num_experts);
        assert(tokens > 0 and expert < plan.first.len and expert < plan.count.len);

        if (provider.purpose != .slab) {
            return error.ProviderPurposeMismatch;
        } else {
            assert(provider.purpose == .slab);
        }
        const rows: u32 = plan.count[expert];
        const first: u32 = plan.first[expert];
        assert(rows > 0);
        assert(rows <= tokens);
        const pairs: u64 = @as(u64, tokens) * self.config.num_experts_per_tok;
        assert(@as(u64, first) + rows <= pairs);
        const hidden: u32 = self.config.hidden_size;
        const intermediate: u32 = self.config.moe_intermediate_size;
        const slab = try provider.slab(provider.user, layer, expert);
        slab.gate.check();
        slab.up.check();
        slab.down.check();
        if (slab.gate.rows != intermediate or slab.gate.cols != hidden or
            slab.up.rows != intermediate or slab.up.cols != hidden or
            slab.down.rows != hidden or slab.down.cols != intermediate)
        {
            return error.LayerNotBound;
        } else {
            assert(slab.down.rows == hidden);
        }
        // One row per expert is decode, and it needs no index list at all: the
        // row *is* the token, so the same views the per-pair form passed are
        // the right ones and `planRoutedPairs` skips its upload. That keeps the
        // decode step free of the per-layer host copy and its sync - the
        // batching buys nothing there anyway, because a token selects an expert
        // at most once.
        const single = rows == 1;
        const source = if (single)
            self.state.stream_in.view(
                @as(u64, self.route_pairs[first]) * hidden * 4,
                @as(u64, hidden) * 4,
            )
        else
            self.state.stream_in;
        const source_rows = if (single) null else state_module.view(
            &self.state.moe_route,
            @as(u64, first) * 4,
            @as(u64, rows) * 4,
        );
        const destination_rows = if (single) null else state_module.view(
            &self.state.moe_route,
            (pairs + first) * 4,
            @as(u64, rows) * 4,
        );
        const down = if (single)
            self.state.moe_expert_out.view(
                @as(u64, self.route_pairs[pairs + first]) * hidden * 4,
                @as(u64, hidden) * 4,
            )
        else
            self.state.moe_expert_out;
        // gate and up land in the interleaved `[gate | up]` slots
        // `moe_silu_mul` reads — gate at `2 * row`, up at `2 * row + 1` of an
        // `intermediate`-wide pair — so the shared expert and the routed expert
        // still spell the activation once, and the batched form needs no second
        // layout: the row stride is the whole difference.
        const gate_up = self.state.moe_gate_up.view(
            0,
            @as(u64, rows) * 2 * intermediate * 4,
        );
        const up = self.state.moe_gate_up.view(
            @as(u64, intermediate) * 4,
            self.state.moe_gate_up.raw.bytes - @as(u64, intermediate) * 4,
        );
        const act = self.state.moe_act.view(
            0,
            @as(u64, rows) * intermediate * 4,
        );
        try self.slabGemvRows(
            slab.gate,
            &source,
            source_rows,
            &gate_up,
            null,
            2,
            rows,
        );
        try self.slabGemvRows(
            slab.up,
            &source,
            source_rows,
            &up,
            null,
            2,
            rows,
        );
        // `moe_silu_mul` is not one of the tagged wrappers (its other callers
        // are the shared expert's untagged buffers), so the unwrap is named
        // here rather than assumed.
        try moe.launchSiluMul(
            &self.moe_kernels,
            &self.ple.stream,
            &gate_up.raw,
            rows,
            intermediate,
            &act.raw,
        );
        try self.slabGemvRows(
            slab.down,
            &act,
            null,
            &down,
            destination_rows,
            1,
            rows,
        );
    }

    /// The layer's `Q8_1` activation plane, quantised once: token rows in
    /// token order, which the GEMM gathers through `activation_rows`.
    ///
    /// Quantising per expert instead would write the same rows ten times over -
    /// a chunk routes 4,096 tokens to 40,960 (token, expert) pairs - so the
    /// plane is the chunk's own rows and the gather is an index the kernel
    /// already reads.
    ///
    /// **The planes are borrowed.** `moe_a_frag` and `moe_a_scale` are the FP4
    /// MMA path's fragment staging; that path and this one never run in the same
    /// forward (`routedPrefillPath` names exactly one), and the staging is sized
    /// for a *batch's gathered rows* at a 16-byte fragment granularity, which is
    /// larger than `tokens * hidden` int8 at every chunk the plan admits. The
    /// two assertions are the whole of that claim, so a plan that ever outgrows
    /// it fails here rather than scribbling on a neighbour.
    fn prepareInt8Activations(self: *Model, tokens: u32) !void {
        assert(tokens > 1);
        assert(self.config.hidden_size > 0);
        assert(self.config.hidden_size % int8_mma.activation_block == 0);

        const hidden: u32 = self.config.hidden_size;
        const plane_bytes: u64 = @as(u64, tokens) * hidden;
        const scale_bytes: u64 = @as(u64, tokens) *
            (hidden / int8_mma.activation_block) * @sizeOf(f32);
        assert(plane_bytes <= self.state.moe_a_frag.raw.bytes);
        assert(scale_bytes <= self.state.moe_a_scale.raw.bytes);
        assert(self.state.stream_in.raw.bytes >= plane_bytes * @sizeOf(f32));

        const values = state_module.view(&self.state.moe_a_frag.raw, 0, plane_bytes);
        const scales = state_module.view(&self.state.moe_a_scale.raw, 0, scale_bytes);
        try int8_mma.launchQuantizeRows(
            &self.int8_kernels,
            &self.ple.stream,
            &self.state.stream_in.raw,
            &values,
            &scales,
            hidden,
            tokens,
        );
    }

    /// One expert's three projections through the int8 prefill GEMM.
    ///
    /// The same row space the row-batched GEMV read, so the products land where
    /// the combine already looks for them: `activation_rows` is the expert's
    /// span of `moe_route`'s source half (a token per row), gate and up write the
    /// interleaved `[row][gate | up]` row `moe_silu_mul` reads, and the down
    /// launch scatters through the destination half straight into
    /// `moe_expert_out`'s combine layout. Nothing here allocates, gathers or
    /// copies: the only per-expert work is three launches.
    fn routedExpertSlabInt8(
        self: *Model,
        provider: ExpertProvider,
        layer: u32,
        expert: u32,
        plan: RoutePlan,
        tokens: u32,
    ) !void {
        assert(layer < self.plan.layer_count);
        assert(expert < self.config.num_experts);
        assert(tokens > 1);
        assert(expert < plan.first.len and expert < plan.count.len);
        assert(provider.purpose == .slab);

        const rows: u32 = plan.count[expert];
        const first: u32 = plan.first[expert];
        assert(rows > 0 and rows <= tokens);
        const pairs: u64 = @as(u64, tokens) * self.config.num_experts_per_tok;
        assert(@as(u64, first) + rows <= pairs);
        const hidden: u32 = self.config.hidden_size;
        const intermediate: u32 = self.config.moe_intermediate_size;
        const slab = try provider.slab(provider.user, layer, expert);
        slab.gate.check();
        slab.up.check();
        slab.down.check();
        if (slab.gate.rows != intermediate or slab.gate.cols != hidden or
            slab.up.rows != intermediate or slab.up.cols != hidden or
            slab.down.rows != hidden or slab.down.cols != intermediate)
        {
            return error.LayerNotBound;
        } else {
            assert(slab.down.rows == hidden);
        }
        assert(intermediate % int8_mma.columns_per_tile == 0);
        assert(hidden % int8_mma.columns_per_tile == 0);

        const word: u64 = @sizeOf(u32);
        const activation_rows = state_module.view(
            &self.state.moe_route,
            @as(u64, first) * word,
            @as(u64, rows) * word,
        );
        const destination_rows = state_module.view(
            &self.state.moe_route,
            (pairs + first) * word,
            @as(u64, rows) * word,
        );
        const gate_up = self.state.moe_gate_up.view(
            0,
            @as(u64, rows) * 2 * intermediate * @sizeOf(f32),
        );
        // The down projection's `Q8_1` activation is this expert's rows only, so
        // it is a slice of the FP4 down staging and not the whole of it.
        const act_bytes: u64 = @as(u64, rows) * intermediate;
        const act_scale_bytes: u64 = @as(u64, rows) *
            (intermediate / int8_mma.activation_block) * @sizeOf(f32);
        assert(act_bytes <= self.state.moe_down_frag.raw.bytes);
        assert(act_scale_bytes <= self.state.moe_down_scale.raw.bytes);
        const act = state_module.view(&self.state.moe_down_frag.raw, 0, act_bytes);
        const act_scales = state_module.view(
            &self.state.moe_down_scale.raw,
            0,
            act_scale_bytes,
        );
        const plane_bytes: u64 = @as(u64, tokens) * hidden;
        const plane_scales: u64 = @as(u64, tokens) *
            (hidden / int8_mma.activation_block) * @sizeOf(f32);
        const values = state_module.view(&self.state.moe_a_frag.raw, 0, plane_bytes);
        const scales = state_module.view(&self.state.moe_a_scale.raw, 0, plane_scales);

        try int8_mma.launchGateUp(
            &self.int8_kernels,
            &self.ple.stream,
            &values,
            &scales,
            activation_rows,
            &slab.gate.packed_weights,
            &slab.gate.scales,
            slab.gate.scale_2,
            &slab.up.packed_weights,
            &slab.up.scales,
            slab.up.scale_2,
            &gate_up.raw,
            hidden,
            intermediate,
            rows,
        );
        try int8_mma.launchSiluMulQuantize(
            &self.int8_kernels,
            &self.ple.stream,
            &gate_up.raw,
            &act,
            &act_scales,
            intermediate,
            rows,
        );
        try int8_mma.launchDown(
            &self.int8_kernels,
            &self.ple.stream,
            &act,
            &act_scales,
            null,
            &slab.down.packed_weights,
            &slab.down.scales,
            slab.down.scale_2,
            &self.state.moe_expert_out.raw,
            destination_rows,
            intermediate,
            hidden,
            rows,
        );
    }

    /// The routed MoE's **decode** form: one launch per projection for the
    /// whole batch of experts instead of one per expert.
    ///
    /// The family this replaces is 1,440 launches a token (48 layers x 10
    /// experts x 3 projections) at 80 blocks each for the 640x2560 gate and up,
    /// i.e. 2.2 blocks per SM, at 16.652 ms for 1,327.1 MB - 79.7 GB/s, 18.7 %
    /// of the 427 GB/s roofline. Every projection now carries its ten experts'
    /// weight bytes in one launch, which is the shape that measured **1.91x**
    /// (ten launches of n=640 at 95.7 GB/s against one of n=6400 at 182.9).
    ///
    /// **The arithmetic does not move.** `gemv_nvfp4_f32_split_grouped` runs
    /// `gemv_nvfp4_f32_block` with the same warps and the same `blockIdx.x`, and
    /// `blockIdx.y` only says which expert's matrix a block reads - the same
    /// kind of change `blockIdx.y` already made for the row-batched form, and
    /// bit-identical for the same reason (one test compares the bytes of every
    /// group against one launch per expert). The k order, the weights and the
    /// activation rows are the ones the per-expert form read.
    ///
    /// The scratch is **re-indexed, not resized**: gate lands in row `2 * slot`
    /// of `moe_gate_up` and up in `2 * slot + 1` - the interleave
    /// `moe_silu_mul` already reads - and the activation in row `slot` of
    /// `moe_act`, where the per-expert form had every expert overwrite rows 0
    /// and 1 because it ran one expert at a time. Both buffers hold
    /// `forwardGroupedRows` (160 at one token) rows, so a batch of ten experts
    /// fits ten times over.
    ///
    /// The group table is the one thing that must be built on the host: the
    /// slab tier's device slot for an expert moves with every eviction, so the
    /// base pointers can only be read **after** `prepare` placed them, exactly
    /// as the grouped MMA's tables are. It is 1.2 KB per layer, one upload per
    /// projection, and it goes through a ring of pinned slots because a pinned
    /// source may not be rewritten until the copy that read it completed.
    ///
    /// **Measured, and the wall is the finding**: paired on one tree in one
    /// session, the family went 1,440 -> **144 launches** and 18.2022 ->
    /// **7.3946 ms** (72.9 -> 179.5 GB/s), and the audited device total fell
    /// 54.98 -> 42.27 ms - yet the decode wall read **77.633 -> 77.500
    /// ms/token** (-0.17 %). The 12.7 ms came off a path the step does not
    /// wait on: the kernels are 42.27 ms of a 77.5 ms step, and what paces it
    /// is the 33.4 ms expert fetch (268.2 MB at 8.0 GB/s) plus the host's
    /// per-layer route readback (~540-630 us x 48). The lever is real and the
    /// next one is not in this family.
    fn routedExpertSlabGrouped(
        self: *Model,
        provider: ExpertProvider,
        layer: u32,
        batch: []const u32,
        plan: RoutePlan,
        top_k: u32,
    ) !void {
        assert(provider.purpose == .slab);
        assert(layer < self.plan.layer_count);
        assert(batch.len > 0 and batch.len <= provider.capacity);
        assert(top_k > 0);

        const stream = &self.ple.stream;
        const hidden: u32 = self.config.hidden_size;
        const intermediate: u32 = self.config.moe_intermediate_size;
        // One token, so the layer's pair list is its route: `route_pairs`' two
        // halves are the token and the combine row of each of `top_k` pairs.
        const pairs: u64 = top_k;
        const group_bytes: u64 = gemv.f32_group_bytes;
        const pair_bytes: u64 = gemv.f32_group_pair_bytes;
        // Two regions: the fused gate/up pair records, then the down records.
        // Both are `capacity` records wide, and the pair record is larger than
        // the single-matrix one, so the pair region plus the down region is
        // `capacity * 96` against the `capacity * 120` the three single-matrix
        // regions this replaces occupied.
        const width: u64 = @as(u64, provider.capacity) * group_bytes;
        const pair_width: u64 = @as(u64, provider.capacity) * pair_bytes;
        assert(self.state.moe_gemv_groups.bytes >= pair_width + width);
        assert(self.gemv_groups_open);
        assert(self.gemv_groups_pinned.bytes >=
            @as(u64, gemv_group_ring) * 3 * width);

        // The slot's copy must have been read before the slot is rewritten. In
        // steady state this is `gemv_group_ring` layers of GPU work behind the
        // host and the query answers immediately; a synchronise here is the
        // fallback, not the path.
        const slot_index = self.gemv_group_slot;
        assert(slot_index < gemv_group_ring);
        self.gemv_group_slot = (slot_index + 1) % gemv_group_ring;
        if (self.gemv_group_events[slot_index]) |event| {
            if (!try event.completed()) {
                try stream.synchronize();
            }
        }

        const slot_base = self.gemv_groups_pinned.pointer +
            @as(usize, slot_index) * @as(usize, 3 * width);
        const gate_up_groups = groupPairRecords(slot_base, batch.len, pair_bytes);
        const down_groups = groupRecords(slot_base + pair_width, batch.len, group_bytes);

        // The scratch bounds this form owns. They are views for the assert in
        // `state.view`, and their pointers are what the records are offset
        // from, so the address arithmetic and the bound cannot disagree.
        const act = self.state.moe_act.view(
            0,
            @as(u64, batch.len) * intermediate * f32_bytes,
        );

        for (batch, 0..) |expert, index| {
            assert(plan.count[expert] == 1);
            const first = plan.first[expert];
            assert(@as(u64, first) + 1 <= pairs);
            const source_row = self.route_pairs[first];
            const destination_row = self.route_pairs[pairs + first];
            const slab = try provider.slab(provider.user, layer, expert);
            slab.gate.check();
            slab.up.check();
            slab.down.check();
            if (slab.gate.rows != intermediate or slab.gate.cols != hidden or
                slab.up.rows != intermediate or slab.up.cols != hidden or
                slab.down.rows != hidden or slab.down.cols != intermediate)
            {
                return error.LayerNotBound;
            } else {
                assert(slab.down.rows == hidden);
            }
            const source = self.state.stream_in.view(
                @as(u64, source_row) * hidden * f32_bytes,
                @as(u64, hidden) * f32_bytes,
            );
            const destination = self.state.moe_expert_out.view(
                @as(u64, destination_row) * hidden * f32_bytes,
                @as(u64, hidden) * f32_bytes,
            );
            gate_up_groups[index] = .{
                .w_packed_gate = slab.gate.packed_weights.pointer,
                .w_scales_gate = slab.gate.scales.pointer,
                .w_packed_up = slab.up.packed_weights.pointer,
                .w_scales_up = slab.up.scales.pointer,
                .x = source.raw.pointer,
                .y = act.raw.pointer +
                    @as(u64, index) * intermediate * f32_bytes,
                .gate_scale_2 = slab.gate.scale_2,
                .up_scale_2 = slab.up.scale_2,
            };
            down_groups[index] = .{
                .w_packed = slab.down.packed_weights.pointer,
                .w_scales = slab.down.scales.pointer,
                .x = act.raw.pointer +
                    @as(u64, index) * intermediate * f32_bytes,
                .y = destination.raw.pointer,
                .scale_2 = slab.down.scale_2,
                .pad = 0,
            };
        }

        // One copy per region on the compute stream, in the order the launches
        // read them: the stream orders the tables against their launches, the
        // ring orders the pinned source against the copies.
        if (self.host_gap.enabled) self.host_gap.lap(&self.host_gap.table_ns);
        const table_bytes: u64 = @as(u64, batch.len) * group_bytes;
        const pair_table_bytes: u64 = @as(u64, batch.len) * pair_bytes;
        const pair_staged = cuda_context.PinnedHostBuffer{
            .pointer = slot_base,
            .bytes = pair_table_bytes,
        };
        const pair_view = state_module.view(
            &self.state.moe_gemv_groups,
            0,
            pair_table_bytes,
        );
        try stream.copy_h_to_d(&pair_view, &pair_staged, pair_table_bytes);
        const down_staged = cuda_context.PinnedHostBuffer{
            .pointer = slot_base + pair_width,
            .bytes = table_bytes,
        };
        const down_device = state_module.view(
            &self.state.moe_gemv_groups,
            pair_width,
            table_bytes,
        );
        try stream.copy_h_to_d(&down_device, &down_staged, table_bytes);
        if (self.host_gap.enabled) self.host_gap.lap(&self.host_gap.copies_ns);
        // Gate, up and `moe_silu_mul` in one launch: `gemv_nvfp4_f32_split_grouped_gate_up`
        // computes both matrices per block off one activation stage and writes
        // `act` itself, so the `[gate | up]` scratch is not read or written by
        // this path at all.
        try gemv.launchGemvNvfp4F32SplitGroupedGateUp(
            &self.gemv_kernels,
            stream,
            &pair_view,
            intermediate,
            hidden,
            @intCast(batch.len),
        );
        try gemv.launchGemvNvfp4F32SplitGrouped(
            &self.gemv_kernels,
            stream,
            &down_device,
            hidden,
            intermediate,
            @intCast(batch.len),
        );
        if (self.gemv_group_events[slot_index]) |event| {
            try event.record(stream);
        }
        if (self.host_gap.enabled) self.host_gap.lap(&self.host_gap.routed_ns);
    }

    /// One layer's **decode-form rows** over the packed slabs: every distinct
    /// expert of `batch`, each over all the rows routed to it, in **two
    /// launches** - the fused gate/up/`silu * mul` and the down projection.
    ///
    /// This is `routedExpertSlabGrouped`'s grid at `k + 1` rows (the verify
    /// form, I-058 scope item 4): a group is one expert and carries the span of
    /// the layer's route pairs that selected it, so its weight stream is read
    /// once for every row that selected it. The per-expert form it replaces
    /// (`routedExpertSlabRows`) issued 49.5 launches a layer at two rows (16.5
    /// distinct experts x 3 projections) and measured 8.04 ms of device time on
    /// rank 0 against the one-row step's 1.06 ms.
    ///
    /// Per row the arithmetic is `routedExpertSlabRows`': the `act` rows are one
    /// per (expert, row) pair from `act_first`, the gather is the route-pair
    /// table's source half and the scatter its destination half, so the products
    /// are the per-row launches' words (`the row-batched grouped nvfp4 gemv is
    /// bit-identical to one launch per expert and row`) and the default
    /// one-token path is untouched (`decodeForm` is false for a chunk).
    fn routedExpertSlabGroupedRows(
        self: *Model,
        provider: ExpertProvider,
        layer: u32,
        batch: []const u32,
        plan: RoutePlan,
        tokens: u32,
        top_k: u32,
    ) !void {
        assert(provider.purpose == .slab);
        assert(layer < self.plan.layer_count);
        assert(batch.len > 0 and batch.len <= provider.capacity);
        assert(tokens > 1);
        assert(self.decodeForm(tokens));
        assert(top_k > 0);

        const stream = &self.ple.stream;
        const hidden: u32 = self.config.hidden_size;
        const intermediate: u32 = self.config.moe_intermediate_size;
        const pairs: u64 = @as(u64, tokens) * top_k;
        const group_bytes: u64 = gemv.f32_group_rows_bytes;
        const pair_bytes: u64 = gemv.f32_group_pair_rows_bytes;
        // Two regions in the slot: the fused gate/up pair records, then the
        // down records. `capacity x (56 + 40)` fits the `3 x capacity x 40` the
        // one-row form's three regions reserve, which is what the arena sizes
        // `moe_gemv_groups` to at least (`3 * top_k * 40`, widened to the rows
        // union's `dense_row_rows_max * top_k` records).
        const width: u64 = @as(u64, provider.capacity) * gemv.f32_group_bytes;
        const pair_width: u64 = @as(u64, provider.capacity) * pair_bytes;
        const rows_width: u64 = @as(u64, provider.capacity) * group_bytes;
        assert(pair_width + rows_width <= 3 * width);
        assert(self.state.moe_gemv_groups.bytes >= 3 * width);
        assert(self.gemv_groups_open);
        assert(self.gemv_groups_pinned.bytes >=
            @as(u64, gemv_group_ring) * 3 * width);

        // The slot's copy must have been read before the slot is rewritten, as
        // the one-row grouped form's ring does: steady state is `gemv_group_ring`
        // layers of GPU work behind the host.
        const slot_index = self.gemv_group_slot;
        assert(slot_index < gemv_group_ring);
        self.gemv_group_slot = (slot_index + 1) % gemv_group_ring;
        if (self.gemv_group_events[slot_index]) |event| {
            if (!try event.completed()) {
                try stream.synchronize();
            }
        }

        const slot_base = self.gemv_groups_pinned.pointer +
            @as(usize, slot_index) * @as(usize, 3 * width);
        const gate_up_groups =
            groupPairRowsRecords(slot_base, batch.len, pair_bytes);
        const down_groups =
            groupRowsRecords(slot_base + pair_width, batch.len, group_bytes);

        // The `act` rows this batch writes are one per (expert, row) pair, back
        // to back from row 0 of `moe_act`, whose depth is `moe_rows >= tokens *
        // top_k`.
        const act_rows: u64 = self.state.moe_act.elements() / intermediate;
        assert(act_rows >= pairs);
        var act_row: u32 = 0;
        for (batch, 0..) |expert, index| {
            assert(expert < self.config.num_experts);
            const first: u32 = plan.first[expert];
            const rows: u32 = plan.count[expert];
            assert(rows > 0 and rows <= tokens);
            assert(@as(u64, first) + rows <= pairs);
            assert(@as(u64, act_row) + rows <= act_rows);
            const slab = try provider.slab(provider.user, layer, expert);
            slab.gate.check();
            slab.up.check();
            slab.down.check();
            if (slab.gate.rows != intermediate or slab.gate.cols != hidden or
                slab.up.rows != intermediate or slab.up.cols != hidden or
                slab.down.rows != hidden or slab.down.cols != intermediate)
            {
                return error.LayerNotBound;
            } else {
                assert(slab.down.rows == hidden);
            }
            gate_up_groups[index] = .{
                .w_packed_gate = slab.gate.packed_weights.pointer,
                .w_scales_gate = slab.gate.scales.pointer,
                .w_packed_up = slab.up.packed_weights.pointer,
                .w_scales_up = slab.up.scales.pointer,
                .x_rows = self.state.moe_route.pointer +
                    @as(u64, first) * @sizeOf(u32),
                .gate_scale_2 = slab.gate.scale_2,
                .up_scale_2 = slab.up.scale_2,
                .act_first = @intCast(act_row),
                .m = @intCast(rows),
            };
            down_groups[index] = .{
                .w_packed = slab.down.packed_weights.pointer,
                .w_scales = slab.down.scales.pointer,
                .y_rows = self.state.moe_route.pointer +
                    (pairs + first) * @sizeOf(u32),
                .scale_2 = slab.down.scale_2,
                .x_first = @intCast(act_row),
                .m = @intCast(rows),
                .pad = 0,
            };
            act_row += rows;
        }

        // One copy per region on the compute stream, in the order the launches
        // read them, exactly as the one-row grouped form orders its two.
        if (self.host_gap.enabled) self.host_gap.lap(&self.host_gap.table_ns);
        const pair_table_bytes: u64 = @as(u64, batch.len) * pair_bytes;
        const rows_table_bytes: u64 = @as(u64, batch.len) * group_bytes;
        const pair_staged = cuda_context.PinnedHostBuffer{
            .pointer = slot_base,
            .bytes = pair_table_bytes,
        };
        const pair_view = state_module.view(
            &self.state.moe_gemv_groups,
            0,
            pair_table_bytes,
        );
        try stream.copy_h_to_d(&pair_view, &pair_staged, pair_table_bytes);
        const rows_staged = cuda_context.PinnedHostBuffer{
            .pointer = slot_base + pair_width,
            .bytes = rows_table_bytes,
        };
        const rows_view = state_module.view(
            &self.state.moe_gemv_groups,
            pair_width,
            rows_table_bytes,
        );
        try stream.copy_h_to_d(&rows_view, &rows_staged, rows_table_bytes);
        if (self.host_gap.enabled) self.host_gap.lap(&self.host_gap.copies_ns);
        try gemv.launchGemvNvfp4F32SplitGroupedGateUpRows(
            &self.gemv_kernels,
            stream,
            &pair_view,
            &self.state.stream_in.raw,
            &self.state.moe_act.raw,
            intermediate,
            hidden,
            @intCast(batch.len),
        );
        try gemv.launchGemvNvfp4F32SplitGroupedRows(
            &self.gemv_kernels,
            stream,
            &rows_view,
            &self.state.moe_act.raw,
            &self.state.moe_expert_out.raw,
            hidden,
            intermediate,
            @intCast(batch.len),
        );
        if (self.gemv_group_events[slot_index]) |event| {
            try event.record(stream);
        }
        if (self.host_gap.enabled) self.host_gap.lap(&self.host_gap.routed_ns);
    }

    /// One packed NVFP4 projection of an expert's slab over `rows` activation
    /// rows: gate, up and down all go through here, so the grid and the row
    /// addressing are chosen in one place instead of three.
    ///
    /// **One launch per projection per expert, not per (token, expert) pair.**
    /// The kernel is `gemv_nvfp4_f32_split_rows`, whose per-row arithmetic is
    /// `gemv_nvfp4_f32_split`'s bit for bit (the test `the row-batched f32 nvfp4
    /// gemv is bit-identical to one launch per row` compares every word at both
    /// decode shapes under a permuted gather and a scattered write). What the
    /// batching removes is the host's launch call, of which this forward was
    /// issuing 1,326,130 per 448-token chunk - 54 % of its wall.
    ///
    /// `x_rows` names the activation row each batch row reads when the caller's
    /// rows are a gather (the gate and up of a routed expert); `y_rows` names
    /// the row each product lands in when it is not contiguous (the down
    /// projection's scatter into `moe_expert_out`). `y_row_stride` is the
    /// `[gate | up]` interleave, used only when `y_rows` is null.
    fn slabGemvRows(
        self: *Model,
        matrix: PackedMatrix,
        x: *const typed.Buffer(f32),
        x_rows: ?cuda_context.DeviceBuffer,
        y: *const typed.Buffer(f32),
        y_rows: ?cuda_context.DeviceBuffer,
        y_row_stride: u32,
        rows: u32,
    ) !void {
        assert(matrix.rows > 0);
        assert(matrix.cols % 32 == 0);
        assert(matrix.scale_2 > 0);
        assert(rows > 0);

        // The expert family takes the row-batched form at every row count,
        // including a full prefill chunk. Stage 53 measured the alternative:
        // token-tiling cut the passes 4.6x (456 -> 99.6 GB per 448-token
        // chunk) and made the family 2.3 % SLOWER (3.460 -> 3.542 s), because
        // a `(layer, expert)` launch already reads a 0.92 MB slice that hits
        // L2 across its ~23 rows - the traffic was never the cost. The family
        // runs at 2 % of fp32 FFMA peak, launch-shape and latency bound, so
        // its lever is batching experts per launch (a grouped GEMM), not
        // reuse. `launchGemvNvfp4F32SplitRowsTiled` stays in the kernel for
        // the dense family, where the reuse is real (14.2x, stage 53).
        try gemv.launchGemvNvfp4F32SplitRows(
            &self.gemv_kernels,
            &self.ple.stream,
            &matrix.packed_weights,
            &matrix.scales,
            matrix.scale_2,
            &x.raw,
            x_rows,
            &y.raw,
            y_rows,
            y_row_stride,
            matrix.rows,
            matrix.cols,
            rows,
        );
    }

    /// One selected expert's products for one token, into the
    /// `[expert][token][hidden]` combine layout. The per-expert scratch is
    /// reused, so `observe` runs before the next expert overwrites it.
    fn routedExpertRow(
        self: *Model,
        weights: RoutedExpert,
        expert: u32,
        combine_row: u32,
        token: u32,
        tokens: u32,
        provider: ExpertProvider,
    ) !void {
        assert(token < tokens);
        assert(expert < self.config.num_experts);
        assert(combine_row < self.state.combine_layout.rows(
            self.config.num_experts,
            self.config.num_experts_per_tok,
        ));
        if (provider.purpose != .staged) {
            return error.ProviderPurposeMismatch;
        } else {
            assert(provider.purpose == .staged);
        }

        const hidden: u32 = self.config.hidden_size;
        const intermediate: u32 = self.config.moe_intermediate_size;
        assert(weights.gate_up.rows == 2 * intermediate);
        assert(weights.gate_up.cols == hidden);
        assert(weights.down.rows == hidden);
        assert(weights.down.cols == intermediate);
        assert(weights.gate_up_scale > 0);
        assert(weights.down_scale > 0);
        const row = state_module.view(
            &self.state.stream_in.raw,
            @as(u64, token) * hidden * 4,
            @as(u64, hidden) * 4,
        );
        const gate_up = state_module.view(
            &self.state.moe_gate_up.raw,
            0,
            @as(u64, 2 * intermediate) * 4,
        );
        const act = state_module.view(
            &self.state.moe_act.raw,
            0,
            @as(u64, intermediate) * 4,
        );
        try self.denseF32(
            &row,
            .{ .bf16 = weights.gate_up },
            &gate_up,
            1,
            weights.gate_up_scale,
        );
        try moe.launchSiluMul(
            &self.moe_kernels,
            &self.ple.stream,
            &gate_up,
            1,
            intermediate,
            &act,
        );
        const down = state_module.view(
            &self.state.moe_expert_out.raw,
            (@as(u64, combine_row) * tokens + token) * hidden * 4,
            @as(u64, hidden) * 4,
        );
        try self.denseF32(
            &act,
            .{ .bf16 = weights.down },
            &down,
            1,
            weights.down_scale,
        );
        try provider.observe(
            provider.user,
            expert,
            token,
            gate_up,
            act,
            down,
        );
    }

    /// The shared expert's gate and up projections into the interleaved
    /// `[token][gate | up]` layout `moe_silu_mul` reads. One launch per
    /// projection per chunk: `moe_dense_f32_gemm_rows` writes its 640-column
    /// product `intermediate` elements into a `2 * intermediate`-wide row, so a
    /// token's two halves land in the slot its consumer reads.
    ///
    /// The decode step's two products are **one launch**
    /// (`launchGemvFp8PairF32x`): `gate` and `up` read the same activation row,
    /// nothing orders them against each other, and `moe_silu_mul` is the only
    /// consumer of either — so a pair of launches that was two host calls is one
    /// row space with a parity. A BF16 pair keeps the two `denseF32Row` calls.
    fn sharedGateUp(
        self: *Model,
        gate: Weight,
        up: Weight,
        first: u32,
        tokens: u32,
    ) !void {
        assert(tokens > 0);
        assert(gate.rows() == up.rows());
        assert(gate.rows() > 0 and gate.cols() > 0);
        assert(up.cols() == gate.cols());

        const rows: u32 = gate.rows();
        const row_bytes = @as(u64, gate.cols()) * 4;
        const slot_bytes = 2 * @as(u64, rows) * 4;
        assert(@as(u64, tokens) * slot_bytes <=
            self.state.moe_shared_gate_up.bytes);
        // The activation rows this call reads: `first` is the chunk row the tile
        // starts at, and the gate/up scratch is the tile's own, so it restarts at
        // row 0.
        const activation = state_module.view(
            &self.state.stream_in.raw,
            @as(u64, first) * row_bytes,
            @as(u64, tokens) * row_bytes,
        );
        if (self.decodeForm(tokens)) {
            // **One pair launch over every row** at a `k + 1`-row verify: the
            // decode form's pair launch with the rows on the grid
            // (`gemv_q8_pair_f32x_rows`), whose words are the one-row launch's
            // row for row. The decode step - one token - keeps the one-row
            // launch it shipped.
            assert(tokens * slot_bytes <= self.state.moe_shared_gate_up.bytes);
            if (tokens > 1) {
                try self.denseF32RowPairRows(
                    &activation,
                    gate,
                    up,
                    &self.state.moe_shared_gate_up,
                    tokens,
                    2 * rows,
                );
                return;
            }
            assert(tokens == 1);
            // One pair launch a row: the decode step's own form, which is the
            // same bits per row however many rows are asked for.
            var row: u32 = 0;
            while (row < tokens) : (row += 1) {
                const at = @as(u64, row);
                const input = state_module.view(
                    &activation,
                    at * row_bytes,
                    row_bytes,
                );
                const gate_row = state_module.view(
                    &self.state.moe_shared_gate_up,
                    at * slot_bytes,
                    @as(u64, rows) * 4,
                );
                const up_row = state_module.view(
                    &self.state.moe_shared_gate_up,
                    at * slot_bytes + @as(u64, rows) * 4,
                    @as(u64, rows) * 4,
                );
                const gate_up_narrow = try self.denseF32RowPair(
                    &input,
                    gate,
                    &gate_row,
                    up,
                    &up_row,
                    null,
                );
                assert(!gate_up_narrow);
            }
            return;
        }
        const stride: u32 = 2 * rows;
        // The gate and up projections contract the **same** activation rows over
        // the same width, and a `Q8_1` weight's staged tile quantises its
        // activation once per call: two calls quantise identical bytes twice.
        // That quantiser is 23 % of the shared expert's device time (7.76 of
        // 33.35 ms on rank 0, 156 launches), so the second call's copy is a
        // third of it. One plane, both projections: the same kernel, the same
        // plane bytes and the same launch arguments `launchQ8F32x`'s staged arm
        // passes, so both products are bit-identical.
        if (std.meta.activeTag(gate) == .q8 and
            std.meta.activeTag(up) == .q8 and
            self.q8StagedTileServes(.{ .n = rows, .k = gate.cols() }, tokens))
        {
            const plane = try self.quantizeQ8PlaneF32(
                &activation,
                .{ .n = rows, .k = gate.cols() },
                tokens,
            );
            try self.projectQ8BlockPlane(
                gate.block(0, rows),
                plane,
                tokens,
                &self.state.moe_shared_gate_up,
                stride,
                0,
            );
            try self.projectQ8BlockPlane(
                up.block(0, rows),
                plane,
                tokens,
                &self.state.moe_shared_gate_up,
                stride,
                rows,
            );
            return;
        }
        try self.denseF32Rows(
            &activation,
            gate,
            &self.state.moe_shared_gate_up,
            tokens,
            1.0,
            stride,
            0,
        );
        try self.denseF32Rows(
            &activation,
            up,
            &self.state.moe_shared_gate_up,
            tokens,
            1.0,
            stride,
            rows,
        );
    }

    /// `out = scale * activation x weight^T` through the exact f32 path over a
    /// bound weight. One row per token, `weight.rows()` columns, `weight.cols()`
    /// deep. `scale` is the checkpoint's per-tensor `weight_scale_2` for a
    /// routed expert and 1 for every dense/shared weight.
    ///
    /// The dtype is the tag's: a BF16 weight keeps `moe_dense_f32_gemm_rows`, an
    /// E4M3 one reads the f32-activation w8a16 family (`gemv_fp8_rows_f32x`),
    /// whose product is the same f32 arithmetic with the row scale applied at
    /// accumulation. The E4M3 kernels carry the quantiser's own scale and no
    /// second one, so a converted weight with a per-tensor scale is refused
    /// rather than quietly multiplied by 1.
    fn denseF32(
        self: *Model,
        x: *const cuda_context.DeviceBuffer,
        weight: Weight,
        out: *const cuda_context.DeviceBuffer,
        tokens: u32,
        scale: f32,
    ) !void {
        assert(tokens > 0);
        assert(weight.cols() == self.config.hidden_size or
            weight.cols() == self.config.shared_expert_intermediate_size or
            weight.cols() == self.config.moe_intermediate_size);
        assert(x.bytes >= @as(u64, tokens) * weight.cols() * 4);
        assert(out.bytes >= @as(u64, tokens) * weight.rows() * 4);
        assert(scale > 0);
        weight.check();

        switch (weight) {
            .bf16 => |matrix| try moe.launchDenseF32(
                &self.moe_kernels,
                &self.ple.stream,
                x,
                &matrix.data,
                out,
                scale,
                tokens,
                matrix.rows,
                matrix.cols,
            ),
            .fp8 => |matrix| try self.denseFp8F32x(
                x,
                matrix,
                out,
                tokens,
                scale,
                matrix.rows,
                0,
            ),
            .q8 => |matrix| try self.denseQ8F32x(
                x,
                matrix,
                out,
                tokens,
                scale,
                matrix.rows,
                0,
            ),
            // The dense MoE products (router, shared expert) are BF16 in the
            // checkpoint and named by no hc8 whitelist.
            .hc8 => return error.WeightConverted,
        }
    }

    /// `denseF32` with each product row placed `first` elements into an
    /// `row_stride`-wide caller row: the shared expert's interleaved
    /// `[token][gate | up]` layout, written by one launch per projection.
    fn denseF32Rows(
        self: *Model,
        x: *const cuda_context.DeviceBuffer,
        weight: Weight,
        out: *const cuda_context.DeviceBuffer,
        tokens: u32,
        scale: f32,
        row_stride: u32,
        first: u32,
    ) !void {
        assert(tokens > 0);
        assert(row_stride >= first + weight.rows());
        assert(x.bytes >= @as(u64, tokens) * weight.cols() * 4);
        assert(out.bytes >= @as(u64, tokens) * row_stride * 4);
        assert(scale > 0);
        weight.check();

        switch (weight) {
            .bf16 => |matrix| try moe.launchDenseF32Rows(
                &self.moe_kernels,
                &self.ple.stream,
                x,
                &matrix.data,
                out,
                scale,
                tokens,
                matrix.rows,
                matrix.cols,
                row_stride,
                first,
            ),
            .fp8 => |matrix| try self.denseFp8F32x(
                x,
                matrix,
                out,
                tokens,
                scale,
                row_stride,
                first,
            ),
            .q8 => |matrix| try self.denseQ8F32x(
                x,
                matrix,
                out,
                tokens,
                scale,
                row_stride,
                first,
            ),
            .hc8 => return error.WeightConverted,
        }
    }

    /// One token's `scale * activation x weight^T` through the one-row exact
    /// kernel: the decode shape of `denseF32`.
    ///
    /// The fused kernel's grid is `weight.rows / 64` blocks and it multiplies
    /// all 64 rows of its tile whatever `tokens` is, so at one token it costs
    /// 64x the arithmetic the step needs on 10 blocks - `moe_dense_f32_gemm_row`
    /// gives each output column one thread and is bit-identical. Callers pass
    /// the forward's own token count, so this is the decode branch only.
    fn denseF32Row(
        self: *Model,
        x: *const cuda_context.DeviceBuffer,
        weight: Weight,
        out: *const cuda_context.DeviceBuffer,
        scale: f32,
    ) !void {
        assert(weight.cols() == self.config.hidden_size or
            weight.cols() == self.config.shared_expert_intermediate_size or
            weight.cols() == self.config.moe_intermediate_size);
        assert(x.bytes >= @as(u64, weight.cols()) * 4);
        assert(out.bytes >= @as(u64, weight.rows()) * 4);
        assert(scale > 0);
        weight.check();

        switch (weight) {
            .bf16 => |matrix| try moe.launchDenseF32Row(
                &self.moe_kernels,
                &self.ple.stream,
                x,
                &matrix.data,
                out,
                scale,
                matrix.rows,
                matrix.cols,
            ),
            // The row-batched w8a16 kernel is already the one-row shape: one
            // launch, `weight.rows` output rows, no tile to pad.
            .fp8 => |matrix| try self.denseFp8F32x(
                x,
                matrix,
                out,
                1,
                scale,
                matrix.rows,
                0,
            ),
            .q8 => |matrix| try self.denseQ8F32x(
                x,
                matrix,
                out,
                1,
                scale,
                matrix.rows,
                0,
            ),
            .hc8 => return error.WeightConverted,
        }
    }

    /// `denseF32Row` over `tokens` rows, **one launch for the whole batch**.
    /// Each product row is placed `row_stride` elements apart at column `first`.
    ///
    /// `moe_dense_f32_gemm_row` gives each output column one thread and sums the
    /// contraction in order, so a row's product is the same bits however many
    /// rows are asked for. That is what lets a `k + 1`-row verify take the
    /// one-row kernel instead of the 64-row tile (`denseF32`), which costs
    /// +264 us a layer - +12.7 ms a verify - for rows it computes and discards
    /// (design doc §6; I-065 audit). `row_stride` and `first` are the caller's
    /// layout: the router's logits are contiguous, the shared expert's
    /// `[token][gate | up]` pair is not.
    ///
    /// **Every family's row-batched kernel already is the batch**: the converted
    /// blocks compute their own row (`blockIdx.y`), and
    /// `moe_dense_f32_gemm_row_rows` stages the BF16 weight once for `tokens`
    /// accumulators, so one launch writes the words one launch a row would.
    /// It replaces the per-row loop this used to be (`moe_dense_f32_gemm_row_staged`
    /// was 28 launches at two rows and 56 at four, rank 0's fourteen layers).
    fn denseF32RowRows(
        self: *Model,
        x: *const cuda_context.DeviceBuffer,
        weight: Weight,
        out: *const cuda_context.DeviceBuffer,
        tokens: u32,
        scale: f32,
        row_stride: u32,
        first: u32,
    ) !void {
        assert(tokens > 0);
        assert(row_stride >= first + weight.rows());
        assert(x.bytes >= @as(u64, tokens) * weight.cols() * 4);
        assert(out.bytes >= @as(u64, tokens) * row_stride * 4);
        weight.check();

        switch (weight) {
            .q8 => |matrix| return self.denseQ8F32x(
                x,
                matrix,
                out,
                tokens,
                scale,
                row_stride,
                first,
            ),
            .fp8 => |matrix| return self.denseFp8F32x(
                x,
                matrix,
                out,
                tokens,
                scale,
                row_stride,
                first,
            ),
            .bf16 => |matrix| {
                assert(first == 0);
                assert(row_stride == matrix.rows);
                assert(tokens <= moe.dense_row_rows_max);
                // The BF16 family's row-batched form writes `[rows][n_cols]`:
                // the router's contiguous logits are the caller that has it.
                const target = state_module.view(
                    out,
                    0,
                    @as(u64, tokens) * matrix.rows * 4,
                );
                return moe.launchDenseF32RowRows(
                    &self.moe_kernels,
                    &self.ple.stream,
                    x,
                    &matrix.data,
                    &target,
                    scale,
                    tokens,
                    matrix.rows,
                    matrix.cols,
                );
            },
            // The hc8 format is the hyper mix matrices' alone, so no dense row
            // product is bound to it.
            .hc8 => return error.WeightConverted,
        }
    }

    /// Two one-row products that nothing orders against each other, in **one**
    /// launch: `gemv_fp8_pair_f32x`'s two halves for an E4M3 checkpoint and
    /// `gemv_q8_pair_f32x`'s for the shipped int8 one.
    ///
    /// The pair has to be one converted family on both sides and equal in shape,
    /// which is what makes one grid's two `blockIdx.y` halves cover them;
    /// otherwise this is the two calls it replaces, in the same order. Nothing
    /// else about the products moves: both read `x` and write a contiguous
    /// `weight.rows()`-long row, and each destination is the caller's view (the
    /// shared expert's `[gate | up]` halves are two such views of one buffer).
    /// Returns whether `second_bf16` was written: the int8 pair kernel carries
    /// the bf16 copy of its second product as a tail, and every other arm
    /// refuses a non-null destination rather than leaving its caller to skip a
    /// cast that never ran.
    fn denseF32RowPair(
        self: *Model,
        x: *const cuda_context.DeviceBuffer,
        first: Weight,
        first_out: *const cuda_context.DeviceBuffer,
        second: Weight,
        second_out: *const cuda_context.DeviceBuffer,
        second_bf16: ?*const cuda_context.DeviceBuffer,
    ) !bool {
        assert(first.cols() == second.cols());
        assert(first.rows() > 0 and second.rows() > 0);
        assert(x.bytes >= @as(u64, first.cols()) * 4);
        assert(first_out.bytes >= @as(u64, first.rows()) * 4);
        assert(second_out.bytes >= @as(u64, second.rows()) * 4);
        first.check();
        second.check();

        if (first.rows() == second.rows()) {
            switch (first) {
                .fp8 => |left| switch (second) {
                    .fp8 => |right| {
                        assert(second_bf16 == null);
                        assert(left.rows == right.rows);
                        assert(left.cols == right.cols);
                        try gemv.launchGemvFp8PairF32x(
                            &self.gemv_kernels,
                            &self.ple.stream,
                            &left.codes,
                            &left.scales,
                            first_out,
                            &right.codes,
                            &right.scales,
                            second_out,
                            x,
                            .{ .n = left.rows, .k = left.cols },
                        );
                        return false;
                    },
                    .bf16, .q8, .hc8 => {},
                },
                .q8 => |left| switch (second) {
                    .q8 => |right| {
                        assert(left.rows == right.rows);
                        assert(left.cols == right.cols);
                        try gemv.launchGemvQ8PairF32x(
                            &self.gemv_kernels,
                            &self.ple.stream,
                            &left.codes,
                            &left.scales,
                            first_out,
                            &right.codes,
                            &right.scales,
                            second_out,
                            second_bf16,
                            x,
                            .{ .n = left.rows, .k = left.cols },
                        );
                        if (self.host_gap.enabled) self.host_gap.firstLaunch();
                        return second_bf16 != null;
                    },
                    .bf16, .fp8, .hc8 => {},
                },
                .bf16, .hc8 => {},
            }
        }
        assert(second_bf16 == null);
        try self.denseF32Row(x, first, first_out, 1.0);
        try self.denseF32Row(x, second, second_out, 1.0);
        return false;
    }

    /// `denseF32RowPair` over `tokens` rows in one launch: the two products'
    /// rows interleaved `[token][first | second]` in a `row_stride`-wide
    /// accumulator - the shared expert's `gate`/`up` pair at a `k + 1`-row
    /// verify, where one launch a row was 56 launches for rank 0's fourteen
    /// layers at four rows.
    ///
    /// Only the int8 pair has a rows kernel (`gemv_q8_pair_f32x_rows`): every
    /// word is the single-row pair's word for the same (row, half), and
    /// anything else keeps the per-row calls, in the same order. No rows caller
    /// carries the second half's bf16 copy, which is the one-token attention
    /// arm's tail.
    fn denseF32RowPairRows(
        self: *Model,
        x: *const cuda_context.DeviceBuffer,
        first: Weight,
        second: Weight,
        out: *const cuda_context.DeviceBuffer,
        tokens: u32,
        row_stride: u32,
    ) !void {
        assert(tokens > 0);
        assert(first.cols() == second.cols());
        assert(first.rows() > 0 and second.rows() > 0);
        assert(row_stride >= first.rows() + second.rows());
        assert(x.bytes >= @as(u64, tokens) * first.cols() * 4);
        assert(out.bytes >= @as(u64, tokens) * row_stride * 4);
        first.check();
        second.check();

        if (first.rows() == second.rows() and
            std.meta.activeTag(first) == .q8 and
            std.meta.activeTag(second) == .q8)
        {
            const left = first.q8;
            const right = second.q8;
            assert(left.rows == right.rows and left.cols == right.cols);
            // The second half's view starts one `left.rows` into the buffer and
            // reaches the last row's own tail: `(tokens - 1) * row_stride +
            // left.rows` elements of it are written.
            const start: u64 = @as(u64, left.rows) * 4;
            const second_out = state_module.view(
                out,
                start,
                @as(u64, tokens) * row_stride * 4 - start,
            );
            // A `k + 1`-row verify's pair at a small `n` takes the **split**
            // grid: the shared expert's 640-row `gate`/`up` half is 20
            // full-width blocks in x on a 36-SM card. Every output word is the
            // full grid's (pinned by `the split paired int8 rows gemv is
            // bit-identical to the whole-block grid`); one row keeps the grid
            // the decode step has always measured, and a wide `n` keeps it
            // because the x grid is no longer the cost
            // (`gemv.rows_split_max_n`).
            if (tokens > 1 and tokens <= gemv.shared_tokens_max and
                left.rows <= gemv.rows_split_max_n)
            {
                try gemv.launchGemvQ8PairF32xRowsSplit(
                    &self.gemv_kernels,
                    &self.ple.stream,
                    &left.codes,
                    &left.scales,
                    out,
                    &right.codes,
                    &right.scales,
                    &second_out,
                    x,
                    .{ .n = left.rows, .k = left.cols },
                    tokens,
                    row_stride,
                );
                return;
            }
            try gemv.launchGemvQ8PairF32xRows(
                &self.gemv_kernels,
                &self.ple.stream,
                &left.codes,
                &left.scales,
                out,
                &right.codes,
                &right.scales,
                &second_out,
                x,
                .{ .n = left.rows, .k = left.cols },
                tokens,
                row_stride,
            );
            return;
        }
        assert(std.meta.activeTag(first) != .q8 or
            std.meta.activeTag(second) != .q8 or
            first.rows() != second.rows());

        const in_row: u64 = @as(u64, first.cols()) * 4;
        const out_row: u64 = @as(u64, row_stride) * 4;
        const first_bytes: u64 = @as(u64, first.rows()) * 4;
        const second_bytes: u64 = @as(u64, second.rows()) * 4;
        var row: u32 = 0;
        while (row < tokens) : (row += 1) {
            const at = @as(u64, row);
            const source = state_module.view(x, at * in_row, in_row);
            const first_row = state_module.view(out, at * out_row, first_bytes);
            const second_row = state_module.view(
                out,
                at * out_row + @as(u64, first.rows()) * 4,
                second_bytes,
            );
            const narrow = try self.denseF32RowPair(
                &source,
                first,
                &first_row,
                second,
                &second_row,
                null,
            );
            assert(!narrow);
        }
        assert(row == tokens);
    }

    /// One converted weight's f32-activation product: `gemv_fp8_rows_f32x`, the
    /// row-batched form below a tile of tokens and the tiled one at or above it,
    /// each product row placed `first` elements into a `row_stride`-wide row.
    ///
    /// `scale` is the caller's per-tensor multiplier, and the E4M3 family has
    /// none: the row scale `dense_fp8` chose *is* the quantiser's, so a converted
    /// weight asked for a second factor is a refusal, never a product.
    fn denseFp8F32x(
        self: *Model,
        x: *const cuda_context.DeviceBuffer,
        matrix: Fp8Matrix,
        out: *const cuda_context.DeviceBuffer,
        tokens: u32,
        scale: f32,
        row_stride: u32,
        first: u32,
    ) !void {
        assert(tokens > 0);
        assert(row_stride >= first + matrix.rows);
        assert(x.bytes >= @as(u64, tokens) * matrix.cols * 4);
        assert(out.bytes >= @as(u64, tokens) * row_stride * 4);
        matrix.check();
        if (scale != 1.0) {
            std.debug.print(
                "exec: an E4M3 weight with a per-tensor scale {d}\n",
                .{scale},
            );
            return error.Fp8WeightScale;
        } else {
            assert(scale == 1.0);
        }

        const shape = gemv.Shape{ .n = matrix.rows, .k = matrix.cols };
        try self.launchFp8F32x(
            x,
            &matrix.codes,
            &matrix.scales,
            out,
            shape,
            tokens,
            row_stride,
            first,
        );
    }

    /// One **int8 block-scaled** weight's f32-activation product: the row-batched
    /// `gemv_q8_rows_f32x` below a tile of tokens and the tiled
    /// `gemv_q8_rows_tiled_f32x` at or above it, each product row placed `first`
    /// elements into a `row_stride`-wide row.
    ///
    /// `scale` is the caller's per-tensor multiplier, and the int8 family has
    /// none either: the block scales `dense_int8` chose *are* the quantiser's, so
    /// a converted weight asked for a second factor is a refusal, never a
    /// product — the same rule `denseFp8F32x` applies and for the same reason.
    fn denseQ8F32x(
        self: *Model,
        x: *const cuda_context.DeviceBuffer,
        matrix: Q8Matrix,
        out: *const cuda_context.DeviceBuffer,
        tokens: u32,
        scale: f32,
        row_stride: u32,
        first: u32,
    ) !void {
        assert(tokens > 0);
        assert(row_stride >= first + matrix.rows);
        assert(x.bytes >= @as(u64, tokens) * matrix.cols * 4);
        assert(out.bytes >= @as(u64, tokens) * row_stride * 4);
        matrix.check();
        if (scale != 1.0) {
            std.debug.print(
                "exec: an int8 weight with a per-tensor scale {d}\n",
                .{scale},
            );
            return error.Q8WeightScale;
        } else {
            assert(scale == 1.0);
        }

        try self.launchQ8F32x(
            x,
            &matrix.codes,
            &matrix.scales,
            out,
            gemv.Shape{ .n = matrix.rows, .k = matrix.cols },
            tokens,
            row_stride,
            first,
            null,
        );
    }

    /// Whether the arena's `Q8_1` plane reaches a `shape.k`-deep matrix at
    /// `tokens` rows.
    ///
    /// The claim is sized at the **deepest** dense contraction (`max(hidden,
    /// value_dim)`, the GDN `out_proj`'s 6,144), so every whitelisted projection
    /// fits and this is a checked assertion rather than a menu: a matrix deeper
    /// than the claim - a new tensor class, or a config whose `value_dim` exceeds
    /// what the arena was built for - falls back to the inline tile instead of
    /// scribbling past the claim.
    fn q8PlaneFits(self: *const Model, shape: gemv.Shape, tokens: u32) bool {
        assert(tokens > 0);
        assert(shape.k > 0);

        const needed = gemv.q8PlaneCodesBytes(shape, tokens) +
            gemv.q8PlaneScaleBytes(shape, tokens);
        return needed <= self.state.dense_q8_plane.bytes;
    }

    /// The **staged** int8 tile: `Q8_1`-quantise this call's activation rows into
    /// the arena's plane once (`int8_mma.launchQuantizeRows`), then run the tile
    /// over it.
    ///
    /// **Once per call, and the call is the invalidator.** The plane belongs to
    /// this launch pair and nothing else: it is written immediately before the
    /// tile reads it, on the same stream, and the next call - the next
    /// projection, the next token tile, the next layer - overwrites it before
    /// reading. There is no plane state to invalidate because there is no plane
    /// state kept: a caller that reordered these two launches would be reading
    /// another projection's codes, so they are one function.
    fn launchQ8F32xStaged(
        self: *Model,
        x: *const cuda_context.DeviceBuffer,
        codes: *const cuda_context.DeviceBuffer,
        scales: *const cuda_context.DeviceBuffer,
        out: *const cuda_context.DeviceBuffer,
        shape: gemv.Shape,
        tokens: u32,
        row_stride: u32,
        first: u32,
    ) !void {
        assert(tokens > 0);
        assert(shape.k > 0);
        assert(shape.k % gemv.q8_mma_stage_k == 0);
        assert(self.q8PlaneFits(shape, tokens));

        const codes_bytes = gemv.q8PlaneCodesBytes(shape, tokens);
        const scale_bytes = gemv.q8PlaneScaleBytes(shape, tokens);
        const plane = state_module.view(&self.state.dense_q8_plane, 0, codes_bytes);
        const plane_scales = state_module.view(
            &self.state.dense_q8_plane,
            codes_bytes,
            scale_bytes,
        );
        try gemv.launchQ8QuantizeRowsF32(
            &self.gemv_kernels,
            &self.ple.stream,
            x,
            &plane,
            &plane_scales,
            shape.k,
            tokens,
        );
        try gemv.launchGemvQ8RowsMmaStagedF32x(
            &self.gemv_kernels,
            &self.ple.stream,
            codes,
            scales,
            &plane,
            &plane_scales,
            out,
            null,
            row_stride,
            first,
            shape,
            tokens,
        );
    }

    /// The arena's `Q8_1` plane as the two buffers a launch takes: the codes and
    /// the scales `launchQ8F32xStaged` hands its tile, named so a caller that
    /// covers **several** launches can hold them across its own loop.
    const Q8Plane = struct {
        codes: cuda_context.DeviceBuffer,
        scales: cuda_context.DeviceBuffer,
    };

    /// `launchQ8F32xStaged`'s first half without its second: the `Q8_1` codes
    /// and scales of this call's activation rows, in the arena's plane.
    fn quantizeQ8PlaneF32(
        self: *Model,
        x: *const cuda_context.DeviceBuffer,
        shape: gemv.Shape,
        tokens: u32,
    ) !Q8Plane {
        assert(tokens > 0);
        assert(shape.k > 0);
        assert(shape.k % gemv.q8_mma_stage_k == 0);
        assert(self.q8PlaneFits(shape, tokens));

        const codes_bytes = gemv.q8PlaneCodesBytes(shape, tokens);
        const scale_bytes = gemv.q8PlaneScaleBytes(shape, tokens);
        const plane = Q8Plane{
            .codes = state_module.view(&self.state.dense_q8_plane, 0, codes_bytes),
            .scales = state_module.view(
                &self.state.dense_q8_plane,
                codes_bytes,
                scale_bytes,
            ),
        };
        try gemv.launchQ8QuantizeRowsF32(
            &self.gemv_kernels,
            &self.ple.stream,
            x,
            &plane.codes,
            &plane.scales,
            shape.k,
            tokens,
        );
        return plane;
    }

    /// The same plane out of a **BF16** activation row set, for the GDN
    /// projections whose source is `stream_bf16`: `launchQ8Bf16Staged`'s
    /// first half. The F32 form reads `x` as f32 and refuses a bf16 buffer on
    /// its own byte assert; the two quantisers differ only in the dtype of the
    /// rows they read, and the codes and scales they write are the same layout.
    fn quantizeQ8PlaneBf16(
        self: *Model,
        x: *const cuda_context.DeviceBuffer,
        shape: gemv.Shape,
        tokens: u32,
    ) !Q8Plane {
        assert(tokens > 0);
        assert(shape.k > 0);
        assert(shape.k % gemv.q8_mma_stage_k == 0);
        assert(self.q8PlaneFits(shape, tokens));

        const codes_bytes = gemv.q8PlaneCodesBytes(shape, tokens);
        const scale_bytes = gemv.q8PlaneScaleBytes(shape, tokens);
        const plane = Q8Plane{
            .codes = state_module.view(&self.state.dense_q8_plane, 0, codes_bytes),
            .scales = state_module.view(
                &self.state.dense_q8_plane,
                codes_bytes,
                scale_bytes,
            ),
        };
        try gemv.launchQ8QuantizeRowsBf16(
            &self.gemv_kernels,
            &self.ple.stream,
            x,
            &plane.codes,
            &plane.scales,
            shape.k,
            tokens,
        );
        return plane;
    }

    /// Whether the staged tile is the one `launchQ8F32x` would pick for this
    /// shape at this token count - the same predicate, spelled once so the
    /// plane-sharing loop cannot cover a launch the selector would have sent
    /// somewhere else.
    fn q8StagedTileServes(self: *Model, shape: gemv.Shape, tokens: u32) bool {
        assert(tokens > 0);
        assert(shape.n > 0 and shape.k > 0);

        return denseInt8MmaStagedEnabled() and tokens >= gemv.q8_mma_tokens and
            shape.n % gemv.q8_mma_rows == 0 and
            shape.k % gemv.q8_mma_stage_k == 0 and
            self.q8PlaneFits(shape, tokens);
    }

    /// One int8 block's product out of a plane the caller already quantised.
    /// The launcher is `launchQ8F32x`'s staged arm, argument for argument; only
    /// the quantise is the caller's.
    fn projectQ8BlockPlane(
        self: *Model,
        block: WeightBlock,
        plane: Q8Plane,
        tokens: u32,
        destination: *const cuda_context.DeviceBuffer,
        row_width: u32,
        first_row: u32,
    ) !void {
        assert(block.kind == .q8);
        assert(block.rows > 0);
        assert(block.cols > 0);
        assert(tokens > 0);
        assert(row_width >= first_row + block.rows);
        assert(destination.bytes >= @as(u64, tokens) * row_width * 4);

        const weight = block.weightBuffer();
        const block_scale = block.scaleBuffer();
        try gemv.launchGemvQ8RowsMmaStagedF32x(
            &self.gemv_kernels,
            &self.ple.stream,
            &weight,
            &block_scale,
            &plane.codes,
            &plane.scales,
            destination,
            null,
            row_width,
            first_row,
            .{ .n = block.rows, .k = block.cols },
            tokens,
        );
    }

    /// One group of heads' same-parity `q_proj` blocks out of a plane the caller
    /// already quantised: `projectQ8BlockPlane`'s sibling, one launch for
    /// `out_rows / head_rows` heads instead of one a head.
    ///
    /// `block` is the group's weight view and spans to its **last** head, whose
    /// block is `2 * head_rows` past the one before it - `out_rows` output rows
    /// read `out_rows + head_rows * (out_rows / head_rows - 1)` weight rows.
    fn projectQ8HeadGroupPlane(
        self: *Model,
        block: WeightBlock,
        plane: Q8Plane,
        tokens: u32,
        destination: *const cuda_context.DeviceBuffer,
        row_width: u32,
        first_row: u32,
        head_rows: u32,
        out_rows: u32,
    ) !void {
        assert(block.kind == .q8);
        assert(tokens > 0);
        assert(head_rows > 0 and out_rows > 0 and out_rows % head_rows == 0);
        assert(block.rows >= out_rows + head_rows * (out_rows / head_rows - 1));
        assert(row_width >= first_row + out_rows);
        assert(destination.bytes >= @as(u64, tokens) * row_width * 4);

        const weight = block.weightBuffer();
        const block_scale = block.scaleBuffer();
        try gemv.launchGemvQ8RowsMma32HeadGroupF32x(
            &self.gemv_kernels,
            &self.ple.stream,
            &weight,
            &block_scale,
            &plane.codes,
            &plane.scales,
            destination,
            null,
            row_width,
            first_row,
            .{ .n = out_rows, .k = block.cols },
            tokens,
            head_rows,
        );
    }

    /// The staged tile over a **BF16** activation plane: the GDN projections'
    /// half of the dense int8 family (`gemv_q8_rows_mma`), quantised once per
    /// call by `gemv_q8_quantize_rows_bf16`.
    ///
    /// Same contract as `launchQ8F32xStaged`: the plane is written immediately
    /// before the tile reads it, on the same stream, and the next call overwrites
    /// it - which is why the two launches are one function.
    fn launchQ8Bf16Staged(
        self: *Model,
        x: *const cuda_context.DeviceBuffer,
        codes: *const cuda_context.DeviceBuffer,
        scales: *const cuda_context.DeviceBuffer,
        out: *const cuda_context.DeviceBuffer,
        shape: gemv.Shape,
        tokens: u32,
        row_stride: u32,
    ) !void {
        assert(tokens > 0);
        assert(shape.k % (gemv.q8_mma_stage_k * 4) == 0);
        assert(self.q8PlaneFits(shape, tokens));

        const codes_bytes = gemv.q8PlaneCodesBytes(shape, tokens);
        const scale_bytes = gemv.q8PlaneScaleBytes(shape, tokens);
        const plane = state_module.view(&self.state.dense_q8_plane, 0, codes_bytes);
        const plane_scales = state_module.view(
            &self.state.dense_q8_plane,
            codes_bytes,
            scale_bytes,
        );
        try gemv.launchQ8QuantizeRowsBf16(
            &self.gemv_kernels,
            &self.ple.stream,
            x,
            &plane,
            &plane_scales,
            shape.k,
            tokens,
        );
        try gemv.launchGemvQ8RowsMmaStaged(
            &self.gemv_kernels,
            &self.ple.stream,
            codes,
            scales,
            &plane,
            &plane_scales,
            out,
            null,
            row_stride,
            shape,
            tokens,
        );
    }

    /// One int8 weight's f32-activation product, whichever form this shape
    /// picks: the int8 tensor-core tile (`gemv_q8_rows_mma_f32x`, I-147) when
    /// `INFERNO_DENSE_INT8_MMA` is on and the shape is a whole number of its
    /// tiles, else the token-tiled FFMA kernel at or above a tile of tokens and
    /// the row-batched one below it.
    ///
    /// The three are **not** the same product: the MMA tile quantises its
    /// activation to `Q8_1` per 32 and the FFMA forms read it as the f32 it is.
    /// Everything else - the int8 weight codes, the per-32 block scale folded
    /// once after the accumulator, the f32 accumulation of the block terms - is
    /// the same arithmetic, and the difference is bounded by the activation's
    /// own quantisation (`block_amax / 254` per element).
    fn launchQ8F32x(
        self: *Model,
        x: *const cuda_context.DeviceBuffer,
        codes: *const cuda_context.DeviceBuffer,
        scales: *const cuda_context.DeviceBuffer,
        out: *const cuda_context.DeviceBuffer,
        shape: gemv.Shape,
        tokens: u32,
        row_stride: u32,
        first: u32,
        inject_record: ?gemv.RowInjection,
    ) !void {
        assert(tokens > 0);
        assert(row_stride >= first + shape.n);
        assert(shape.n > 0 and shape.k > 0);
        if (denseInt8MmaStagedEnabled() and tokens >= gemv.q8_mma_tokens and
            shape.n % gemv.q8_mma_rows == 0 and
            shape.k % gemv.q8_mma_stage_k == 0 and
            self.q8PlaneFits(shape, tokens))
        {
            assert(inject_record == null);
            try self.launchQ8F32xStaged(
                x,
                codes,
                scales,
                out,
                shape,
                tokens,
                row_stride,
                first,
            );
            return;
        }
        // The fold-free layout is one FP32 weight scale per output row and one
        // per token, which only the fold-free tile reads: no FFMA form and no
        // per-block MMA tile can read those bytes as per-block scales. A shape
        // the tile does not serve is therefore a refusal rather than a quiet
        // wrong product (`dense_int8.foldfree_variable`).
        if (dense_int8.foldfreeEnabled()) {
            std.debug.print(
                "exec: q8 fold-free needs the staged mma tile (n {d}, k {d}, " ++
                    "tokens {d})\n",
                .{ shape.n, shape.k, tokens },
            );
            return error.Q8FoldfreeNeedsTile;
        }
        if (denseInt8MmaEnabled() and tokens >= gemv.q8_mma_tokens and
            shape.n % gemv.q8_mma_rows == 0 and
            shape.k % gemv.q8_mma_stage_k == 0)
        {
            assert(inject_record == null);
            try gemv.launchGemvQ8RowsMmaF32x(
                &self.gemv_kernels,
                &self.ple.stream,
                codes,
                scales,
                x,
                null,
                out,
                null,
                row_stride,
                first,
                shape,
                tokens,
            );
            return;
        }
        if (tokens >= gemv.tile_tokens) {
            assert(inject_record == null);
            try gemv.launchGemvQ8RowsTiledF32x(
                &self.gemv_kernels,
                &self.ple.stream,
                codes,
                scales,
                x,
                null,
                out,
                null,
                row_stride,
                first,
                shape,
                tokens,
            );
        } else {
            assert(tokens < gemv.tile_tokens);
            // The small-N int8 tile first (`INFERNO_Q8_ROWS_MMA`, default off):
            // the same rows the FFMA shared-band and split forms below serve,
            // on the tensor pipe at the verify's own shape. Its activation is
            // `Q8_1`-quantised inside the tile, which is the arm's KLD cost.
            if (tokens > 1 and tokens <= gemv.shared_tokens_max and
                self.decodeForm(tokens) and inject_record == null and
                gemv.q8SmallTileServes(shape, tokens))
            {
                try gemv.launchGemvQ8RowsMmaSmallF32x(
                    &self.gemv_kernels,
                    &self.ple.stream,
                    codes,
                    scales,
                    x,
                    out,
                    row_stride,
                    first,
                    shape,
                    tokens,
                );
                return;
            }
            // At the verify's row counts a **wide `n`** shares the weight row
            // across the batch instead: two output rows a lane over the weight
            // read once (`launchGemvQ8RowsF32xSharedRows2`). The decode step
            // (one row) and an injected `out_proj` keep the row-batched grid;
            // the shared form is pinned row for row by `the shared-band rows2
            // f32x gemv is bit-identical to the row-batched launch`.
            if (tokens > 1 and tokens <= gemv.shared_tokens_max and
                self.decodeForm(tokens) and inject_record == null and
                shape.n > gemv.rows_split_max_n)
            {
                try gemv.launchGemvQ8RowsF32xSharedRows2(
                    &self.gemv_kernels,
                    &self.ple.stream,
                    codes,
                    scales,
                    x,
                    out,
                    row_stride,
                    first,
                    shape,
                    tokens,
                );
                return;
            }
            // A `k + 1`-row verify takes the **split** grid for a small `n`: the
            // full-width grid puts 32 rows in a block, which leaves the
            // attention's 640-row `out_proj` on 20 blocks of a 36-SM card and its
            // 512-row `k`/`v` on 16, and the rows form is latency-bound rather
            // than byte-bound there. Every output word is the full grid's (pinned
            // by `the split int8 f32x rows gemv is bit-identical to the
            // whole-block grid`); one row keeps the whole-block grid the decode
            // step has always measured, and a wide `n` keeps it because the
            // grid is no longer the cost (`gemv.rows_split_max_n`).
            if (tokens > 1 and tokens <= gemv.shared_tokens_max and
                shape.n <= gemv.rows_split_max_n)
            {
                try gemv.launchGemvQ8RowsF32xSplit(
                    &self.gemv_kernels,
                    &self.ple.stream,
                    codes,
                    scales,
                    x,
                    null,
                    out,
                    null,
                    row_stride,
                    first,
                    shape,
                    tokens,
                    inject_record,
                );
                return;
            }
            try gemv.launchGemvQ8RowsF32x(
                &self.gemv_kernels,
                &self.ple.stream,
                codes,
                scales,
                x,
                null,
                out,
                null,
                row_stride,
                first,
                shape,
                tokens,
                inject_record,
            );
        }
    }

    /// One converted weight's f32-activation product, whichever kernel this shape
    /// and `INFERNO_DENSE_F32X_HMMA` pick: the tensor-core tile (`gemv_fp8_rows_
    /// hmma_f32x`, I-135), the token-tiled FFMA kernel, or below a tile of tokens
    /// the row-batched one. Each product row is placed `first` elements into a
    /// `row_stride`-wide row.
    ///
    /// The three are the same arithmetic up to accumulation order, so this is a
    /// choice of pipe and nothing else. A shape the tensor-core tile cannot cover
    /// - fewer than `hmma_tokens` rows, or an `n` that is not a whole number of
    /// output tiles - stays on FFMA, which is why the condition is spelled here
    /// rather than left to the launcher's assertions.
    fn launchFp8F32x(
        self: *Model,
        x: *const cuda_context.DeviceBuffer,
        codes: *const cuda_context.DeviceBuffer,
        scales: *const cuda_context.DeviceBuffer,
        out: *const cuda_context.DeviceBuffer,
        shape: gemv.Shape,
        tokens: u32,
        row_stride: u32,
        first: u32,
    ) !void {
        assert(tokens > 0);
        assert(row_stride >= first + shape.n);
        assert(shape.n > 0 and shape.k > 0);
        if (denseF32xHmmaEnabled() and tokens >= gemv.hmma_tokens and
            shape.n % gemv.hmma_rows == 0 and shape.k % gemv.hmma_stage_k == 0)
        {
            try gemv.launchGemvFp8RowsHmmaF32x(
                &self.gemv_kernels,
                &self.ple.stream,
                codes,
                scales,
                x,
                null,
                out,
                null,
                row_stride,
                first,
                shape,
                tokens,
            );
            return;
        }
        if (tokens >= gemv.tile_tokens) {
            try gemv.launchGemvFp8RowsTiledF32x(
                &self.gemv_kernels,
                &self.ple.stream,
                codes,
                scales,
                x,
                null,
                out,
                null,
                row_stride,
                first,
                shape,
                tokens,
            );
        } else {
            assert(tokens < gemv.tile_tokens);
            try gemv.launchGemvFp8RowsF32x(
                &self.gemv_kernels,
                &self.ple.stream,
                codes,
                scales,
                x,
                null,
                out,
                null,
                row_stride,
                first,
                shape,
                tokens,
            );
        }
    }

    /// The MoE block's router and whole shared expert over a loaded layer:
    /// `gate`/`up` over the full 640 intermediate columns, `silu(gate) * up`,
    /// the down projection, and the sigmoid `shared_expert_gate` applied by
    /// `model_moe_combine`'s routed-absent form.
    pub fn runLoadedMoeShared(self: *Model, index: u32, tokens: u32) !void {
        const loaded = switch (self.weights) {
            .loaded => |source| source,
            .fixture => return error.NotLoaded,
        };
        assert(tokens > 0);
        assert(tokens <= self.state.tokens_max);
        const layer = loaded.layer(index) orelse return error.LayerNotBound;
        try self.moeBlockLoaded(layer, tokens);
    }

    /// The head-only forward the real path can run today: gather, project,
    /// widen. It is `forward`'s first and last phase and nothing else: the
    /// decoder layer's GDN block is wired (`runLoadedBlock`), but the phases
    /// around it are the tiny fixture's, and a loaded model refuses a full
    /// `forwardLayers`.
    ///
    /// **Chunked by the state's token bound, not by `ids.len`.** The state's
    /// buffers are carved out of the placement's reserved region, and that
    /// reservation is what decides how many tokens one forward covers (see
    /// `token_bound` in `model/loaded.zig`: five at context 4,096). The head is
    /// banded arithmetic — one gather, one `forwardHeadBand`, one copy per
    /// `forward_arena.logits_rows` rows — so the chunk size changes the loop,
    /// not the numbers, and `stats` sums what the chunks did rather than
    /// reporting the last chunk. The chunk size is the state's (`tokens_max`),
    /// so there is one sizing source: raising it is a plan change, not an
    /// argument here.
    ///
    /// **Two barriers per band, not two per token (I-125).** This path used to
    /// run `forwardHeadRow` and then a one-row `downloadRaw` per token: a launch
    /// and a full stream synchronise per row, 4,096 of each for a 4,096-token
    /// call. It now runs one batched launch per `logits_rows` band and one
    /// `downloadRaw` of that band, which the state's bulk window serves as one
    /// copy and one synchronise. The rows the caller gets are the same rows the
    /// per-token form wrote, bit for bit: `gemv_bf16_rows_f32` is
    /// byte-identical to `gemv_bf16` followed by the widen
    /// (`gemv.zig`'s `checkBf16RowsAgree`), which is why every row of the chunk
    /// is kept for a teacher-forced caller rather than only the last one.
    ///
    /// `out` is `[ids.len][loaded.head.rows]` f32 row-major.
    pub fn runHeadOnly(
        self: *Model,
        ids: []const u32,
        out: []f32,
        stats: *HeadStats,
    ) !void {
        const loaded = switch (self.weights) {
            .loaded => |source| source,
            .fixture => return error.NotLoaded,
        };
        assert(ids.len > 0);
        assert(out.len >= ids.len * (loaded.head orelse
            return error.NoModelTailOnStage).rows());
        assert(self.state.tokens_max > 0);
        self.checkConfigAgrees(loaded);

        var timer = try std.time.Timer.start();
        const rows: usize = (loaded.head orelse
            return error.NoModelTailOnStage).rows();
        const barriers_before = self.state.host_copy_barriers;
        stats.* = .{};
        var done: usize = 0;
        while (done < ids.len) {
            const chunk: usize = @min(ids.len - done, self.state.tokens_max);
            assert(chunk > 0);
            assert(chunk <= self.state.tokens_max);
            try self.loadEmbeddingBf16(loaded, ids[done..][0..chunk]);
            var first: usize = 0;
            while (first < chunk) {
                const band: u32 = @intCast(@min(
                    chunk - first,
                    forward_arena.logits_rows,
                ));
                // A compact band: the caller's `out` is `[rows]` per token, so
                // the stride is the slice's row count and the offset zero.
                try self.forwardHeadBand(
                    loaded,
                    @intCast(first),
                    band,
                    @intCast(rows),
                    0,
                );
                const values: usize = @as(usize, band) * rows;
                const source = state_module.view(
                    &self.state.logits,
                    0,
                    @as(u64, values) * @sizeOf(f32),
                );
                try self.state.downloadRawAt(
                    &source,
                    std.mem.sliceAsBytes(
                        out[(done + first) * rows ..][0..values],
                    ),
                    .head_band,
                );
                first += band;
            }
            assert(first == chunk);
            stats.embed_bytes += @as(u64, @intCast(chunk)) *
                loaded.hidden * bf16_bytes;
            const head = loaded.head orelse return error.NoModelTailOnStage;
            stats.head_bytes += head.slotBytes() * @as(u64, @intCast(chunk));
            // The stored stride, for callers that check coverage: `slotBytes` is
            // the whole slice's stored size, so dividing by its row count gives
            // the packed bytes per row (2,880 at hidden 2,560, against 5,120
            // unpacked) - see `HeadStats.head_row_bytes`.
            stats.head_row_bytes = head.slotBytes() / @max(head.rows(), 1);
            done += chunk;
        }
        assert(done == ids.len);
        assert(stats.embed_bytes >= ids.len * loaded.hidden * bf16_bytes);
        stats.elapsed_ns = timer.read();
        assert(stats.elapsed_ns > 0);
        std.debug.print(
            "head thread: {d} host copy barriers for {d} tokens ({d} per 1000 tokens); " ++
                "one launch and one copy per {d}-row band\n",
            .{
                self.state.host_copy_barriers - barriers_before,
                ids.len,
                (self.state.host_copy_barriers - barriers_before) * 1000 /
                    ids.len,
                forward_arena.logits_rows,
            },
        );
    }

    /// The gather's row width and the id bound come from `config`; the table and
    /// the vocabulary come from `loaded`. A disagreement would compute a stride
    /// over the wrong bytes and no kernel would notice, so it is a named stop.
    fn checkConfigAgrees(self: *const Model, loaded: Loaded) void {
        assert(self.config.hidden_size > 0);
        assert(loaded.hidden > 0);

        if (loaded.hidden != self.config.hidden_size or
            loaded.vocab != self.config.vocab_size)
        {
            std.debug.print(
                "loaded: the bound views say hidden {d} vocab {d}; the " ++
                    "forward's config says {d} {d}\n",
                .{
                    loaded.hidden,
                    loaded.vocab,
                    self.config.hidden_size,
                    self.config.vocab_size,
                },
            );
            @panic("loaded: the forward's config and the bound views disagree");
        } else {
            assert(loaded.vocab == self.config.vocab_size);
        }
    }

    /// `out = x @ weight^T` through the f32 matmul the PLE module carries.
    fn project(
        self: *Model,
        x: *const cuda_context.DeviceBuffer,
        weight: load.Matrix,
        out: *const cuda_context.DeviceBuffer,
        rows: u32,
    ) !void {
        assert(rows > 0);
        assert(weight.rows > 0);
        assert(weight.cols > 0);
        assert(weight.cols * @as(u64, rows) * 4 <= x.bytes);
        assert(weight.rows * @as(u64, rows) * 4 <= out.bytes);

        try self.ple.project(.{
            .x = x.pointer,
            .weight = weight.data.pointer,
            .out = out.pointer,
            .rows = rows,
            .in_features = weight.cols,
            .out_features = weight.rows,
        });
    }

    /// The routed MoE block over `stream_in`, writing `stream_out`.
    fn moeBlock(
        self: *Model,
        index: u32,
        tokens: u32,
        injection: ?glue.InjectionRecord,
    ) !void {
        assert(index < self.plan.layer_count);
        assert(tokens > 0);
        self.cost_family.setPhase(.router);

        var timer = try std.time.Timer.start();
        switch (self.weights) {
            .fixture => {},
            .loaded => |loaded| {
                const layer = loaded.layer(index) orelse
                    return error.LayerNotBound;
                const provider = self.expert_provider orelse
                    return error.ExpertTierNotWired;
                try self.moeBlockRouted(layer, tokens, provider, injection);
                const lap = timer.lap();
                self.timings.moe_ns += lap;
                if (self.cost.enabled) self.cost.moe_ns[index] += lap;
                return;
            },
        }
        const weights = &self.fixture().layers[index].moe;
        try self.project(
            &self.state.stream_in.raw,
            weights.router,
            &self.state.moe_logits,
            tokens,
        );
        try moe.launchRouterTopk(
            &self.moe_kernels,
            &self.ple.stream,
            &self.state.moe_logits,
            &self.state.moe_indices,
            &self.state.moe_weights,
            tokens,
            self.config.num_experts,
            self.config.num_experts,
            self.config.num_experts_per_tok,
        );
        try self.sharedExpert(index, weights, tokens);
        if (self.cluster) |cluster| {
            // Expert parallel: this rank computes the experts of its shard that
            // the router selected, from the bytes the expert tier placed, and
            // every rank gathers all shards' slots before combining. The
            // combine reads only the selected slots, so an unselected slot's
            // staleness is unobservable, and no partial sum is added: each
            // selected slot is computed exactly once, by its owner.
            const selected = try self.selectedExperts(tokens);
            try cluster.prepare_experts(cluster.user, index, selected);
            var local: u32 = 0;
            while (local < cluster.expert_count) : (local += 1) {
                const expert = cluster.expert_first + local;
                assert(expert < self.config.num_experts);
                if (selectedExpert(selected, expert)) {
                    const slice = try cluster.expert_weights(
                        cluster.user,
                        index,
                        expert,
                    );
                    try self.routedExpertMatrices(
                        slice.gate_up,
                        slice.down,
                        expert,
                        tokens,
                    );
                } else {
                    assert(!selectedExpert(selected, expert));
                }
            }
            try cluster.gather_experts(
                cluster.user,
                &self.state.moe_expert_out.raw,
                tokens,
                self.config.hidden_size,
            );
        } else {
            for (0..self.config.num_experts) |expert| {
                try self.routedExpert(weights, @intCast(expert), tokens);
            }
        }
        try glue.launchMoeCombine(
            &self.glue_kernels,
            self.ple.stream.handle,
            self.state.moe_expert_out.raw.pointer,
            self.state.moe_indices.pointer,
            self.state.moe_weights.pointer,
            self.state.moe_shared_out.pointer,
            weights.shared_gate_logit.pointer,
            self.state.stream_in.raw.pointer,
            self.state.stream_out.pointer,
            tokens,
            self.config.hidden_size,
            self.config.num_experts_per_tok,
            null,
        );
        const lap = timer.lap();
        self.timings.moe_ns += lap;
        if (self.cost.enabled) self.cost.moe_ns[index] += lap;
    }

    /// The sigmoid-gated shared expert: `shared_out` without the gate.
    ///
    /// Split across ranks this is column parallel over the intermediate width:
    /// each rank computes its gate and up rows over the full hidden (so each
    /// product is complete), the silu product of its own columns, and the
    /// gather rebuilds the whole activation before the shared down projection
    /// runs. The down projection therefore reads exactly the single-device
    /// activation, in the same column order.
    fn sharedExpert(
        self: *Model,
        index: u32,
        weights: *const load.MoeWeights,
        tokens: u32,
    ) !void {
        assert(index < self.plan.layer_count);
        assert(tokens > 0);
        assert(weights.shared_gate_up.rows ==
            2 * self.config.shared_expert_intermediate_size);

        // The same rule as the dense block: only a **split** shared expert
        // gathers. `weights/shard.zig` replicates the shared expert whole in
        // every mode, so on the loaded path `shared_rows` is the whole
        // intermediate width and the single-device projection below runs.
        const shared_split = if (self.cluster) |cluster|
            cluster.shared_rows < self.config.shared_expert_intermediate_size
        else
            false;
        if (shared_split) {
            const cluster = self.cluster.?;
            assert(index < cluster.shared_gate_up.len);
            assert(cluster.shared_rows > 0);
            assert(self.config.shared_expert_intermediate_size %
                cluster.shared_rows == 0);
            assert(cluster.shared_first + cluster.shared_rows <=
                self.config.shared_expert_intermediate_size);
            const shard = cluster.shared_gate_up[index];
            try self.project(
                &self.state.stream_in.raw,
                shard,
                &cluster.shared_gate_up_slice,
                tokens,
            );
            try moe.launchSiluMul(
                &self.moe_kernels,
                &self.ple.stream,
                &cluster.shared_gate_up_slice,
                tokens,
                cluster.shared_rows,
                &cluster.shared_act_slice,
            );
            try cluster.gather_shared(
                cluster.user,
                &self.state.moe_shared_act,
                tokens,
                self.config.shared_expert_intermediate_size,
            );
            try self.project(
                &self.state.moe_shared_act,
                weights.shared_down,
                &self.state.moe_shared_out,
                tokens,
            );
        } else {
            try self.project(
                &self.state.stream_in.raw,
                weights.shared_gate_up,
                &self.state.moe_shared_gate_up,
                tokens,
            );
            try moe.launchSiluMul(
                &self.moe_kernels,
                &self.ple.stream,
                &self.state.moe_shared_gate_up,
                tokens,
                self.config.shared_expert_intermediate_size,
                &self.state.moe_shared_act,
            );
            try self.project(
                &self.state.moe_shared_act,
                weights.shared_down,
                &self.state.moe_shared_out,
                tokens,
            );
        }
        assert(self.state.moe_shared_out.bytes >=
            @as(u64, tokens) * self.config.hidden_size * 4);
    }

    /// The router's selected expert ids of this forward, read back to the host.
    ///
    /// The ids are what the expert tier prefetches on; the combine still reads
    /// them on the device, so this copy exists for the placement decision, not
    /// for the arithmetic.
    fn selectedExperts(self: *Model, tokens: u32) ![]const u32 {
        assert(tokens > 0);
        assert(self.cluster != null);
        assert(self.config.num_experts_per_tok > 0);

        const count: usize = @as(usize, tokens) *
            self.config.num_experts_per_tok;
        assert(self.moe_selected.len >= count);
        try self.state.downloadRawAt(
            &self.state.moe_indices,
            std.mem.sliceAsBytes(self.moe_selected[0..count]),
            .selected_experts,
        );
        for (self.moe_selected[0..count]) |expert| {
            assert(expert < self.config.num_experts);
        }
        return self.moe_selected[0..count];
    }

    /// One routed expert, from the checkpoint's own matrices.
    fn routedExpert(
        self: *Model,
        weights: *const load.MoeWeights,
        expert: u32,
        tokens: u32,
    ) !void {
        assert(expert < self.config.num_experts);
        assert(tokens > 0);

        try self.routedExpertMatrices(
            weights.expert_gate_up[expert],
            weights.expert_down[expert],
            expert,
            tokens,
        );
    }

    /// One routed expert, written into its slot of the `[expert][token]`
    /// combine buffer. The engine runs every expert densely on one device: the
    /// router's weights are what select, and `moe_combine` applies them, so the
    /// sum is the reference's slot-order sum even when two experts would have
    /// been dispatched. Split across ranks the matrices come from the expert
    /// tier's device slot instead, but the arithmetic is the same one.
    fn routedExpertMatrices(
        self: *Model,
        gate_up: load.Matrix,
        down: load.Matrix,
        expert: u32,
        tokens: u32,
    ) !void {
        assert(expert < self.config.num_experts);
        assert(tokens > 0);
        assert(gate_up.rows == 2 * self.config.moe_intermediate_size);
        assert(down.rows == self.config.hidden_size);
        assert(down.cols == self.config.moe_intermediate_size);

        const hidden: u64 = self.config.hidden_size;
        // `model_moe_combine` reads `[experts][token][hidden]` packed by this
        // forward's token count, so the slot stride is `tokens`, not the
        // buffer's `tokens_max` capacity: a wider stride would make the
        // combine read another expert's (or an earlier forward's) rows for
        // every expert but the first.
        const offset = @as(u64, expert) * tokens * hidden * 4;
        const slot = state_module.view(
            &self.state.moe_expert_out.raw,
            offset,
            @as(u64, tokens) * hidden * 4,
        );
        try self.project(
            &self.state.stream_in.raw,
            gate_up,
            &self.state.moe_gate_up.raw,
            tokens,
        );
        try moe.launchSiluMul(
            &self.moe_kernels,
            &self.ple.stream,
            &self.state.moe_gate_up.raw,
            tokens,
            self.config.moe_intermediate_size,
            &self.state.moe_act.raw,
        );
        try self.project(&self.state.moe_act.raw, down, &slot, tokens);
        assert(self.state.moe_expert_out.raw.bytes >= offset + tokens * hidden * 4);
    }

    /// The indexed-attention block over `stream_in`, writing `stream_out`.
    /// The indexed-attention block over `stream_in`, writing `stream_out`: one
    /// dispatch on the weight source, as `gdnBlock` is. The fixture's f32 upload
    /// goes through the f32 matmul; the checkpoint's BF16 views through the
    /// kernels the real decode path reads them with, and the four vectors the
    /// group norms read in f32 are widened once at bind.
    /// `stream_bf16_current` is `gdnBlock`'s precondition: `stream_bf16`
    /// already holds the bf16 of the block's f32 input, which is what the
    /// decode split of the mixer's `up` phase leaves behind.
    fn attentionBlock(
        self: *Model,
        index: u32,
        tokens: u32,
        past: u32,
        stream_bf16_current: bool,
        inject_record: ?gemv.RowInjection,
    ) !void {
        self.cost_family.setPhase(.qsa_projections);
        assert(index < self.plan.layer_count);
        assert(tokens > 0);
        // The fixture's blocks are f32 matmuls and never carry the tail.
        if (self.weights == .fixture) assert(inject_record == null);

        switch (self.weights) {
            .fixture => try self.attentionBlockFixture(index, tokens, past),
            .loaded => |loaded| {
                const layer = loaded.layer(index) orelse
                    return error.LayerNotBound;
                try self.attentionBlockLoaded(
                    layer,
                    tokens,
                    past,
                    stream_bf16_current,
                    inject_record,
                );
            },
        }
    }

    /// The block on the checkpoint's own bytes: `q_proj` split per head (the
    /// checkpoint interleaves the query and gate blocks of each head, so the
    /// split is two launches into the buffers their consumers already read, not
    /// a copy), `k_proj`/`v_proj` whole, `q_norm`/`k_norm` on the widened
    /// parameters, mRoPE and the KV append, the indexer, the gathered softmax
    /// and this rank's `o_proj` rows.
    /// The draft (MTP) module's own pre-final-mixer multi-stream for the next
    /// chained step: `state.hyper` row `hidden_row`, copied into
    /// `draft_scratch.h`, and the draft KV row `draft_position` the next
    /// `draftStep` writes. A rank without the module does nothing.
    ///
    /// The pair the module reads is `(h_t, a_t)` at one position `t`, so
    /// `draft_position` is that position: the decode loop seeds
    /// `(row, position - 1)` after every round (the last accepted position),
    /// and the draft prefill seeds `(i, i)` for every prompt position.
    pub fn seedDraft(
        self: *Model,
        hidden_row: u32,
        draft_position: u32,
    ) !void {
        const scratch = if (self.draft_scratch) |*value| value else return;
        if (draft_position >= self.state.arena_length) {
            return error.DraftPositionOutOfRange;
        } else {
            assert(draft_position < self.state.arena_length);
        }
        if (hidden_row >= self.last_rows) return error.OutOfRange;
        const hyper: u64 = self.config.hyper_size();
        const row_bytes: u64 = hyper * @sizeOf(f32);
        assert(self.state.hyper.bytes >= @as(u64, hidden_row + 1) * row_bytes);
        const source = state_module.view(
            &self.state.hyper,
            @as(u64, hidden_row) * row_bytes,
            row_bytes,
        );
        try cuda_context.Stream.copy_d_to_d(
            &self.ple.stream,
            &scratch.h,
            &source,
            row_bytes,
        );
        self.draft_cursor = draft_position;
    }

    /// One MTP draft step, `tokens == 1`: `(h_t, a_t)` → the module's hidden
    /// and, when the caller will read it, its sample row.
    ///
    /// `h_t` is `draft_scratch.h` — the target's pre-final-mixer multi-stream
    /// that `seedDraft` put there, or the previous chained step's own pre-mixer
    /// streams. `token` is the token at `h_t`'s position: the checkpoint pairs
    /// them (`MTP(h_t, a_t) -> a_{t+1}`), so step 1's is the last accepted
    /// token and every later step's is the draft the step before it proposed.
    ///
    /// The arithmetic is the module's, straight from the checkpoint
    /// (`tools/mtp/mtp_acceptance.py` is its f32 oracle):
    ///
    ///   e     = gemma_rms(embed[a_t], pre_fc_norm_embedding)  -> fc_embedding
    ///   h_n   = gemma_rms(h_t, pre_fc_norm_hidden)            -> fc_hidden x 4
    ///   hyper = multi + tile(x_embed)                          [4, hidden]
    ///   ... one indexed-attention layer, with the module's own `state.draft`
    ///       KV/indexer at `draft_cursor` ...
    ///   ... the module's own mixer: the sample row [hidden] for `lm_head` ...
    ///
    /// On return `draft_scratch.h` holds the module's own pre-mixer
    /// multi-stream, the next step's `h_t`. When `sample_row` is true,
    /// `state.stream_bf16` row 0 also holds the bf16 sample row — the tail
    /// rank's `lm_head` band input, which the caller hands to the band
    /// rendezvous. A round's first step (`draft_advance`) is the chain's
    /// advance: its id would only predict the `pending` token the round already
    /// holds, so the caller skips the band and its sample row is never read.
    /// The final mixer and the sample cast write only `state.mixed` and
    /// `state.stream_bf16`, which the next chained step overwrites at its
    /// embedding upload before reading either, so they are dead work on that
    /// advance and are skipped (`sample_row == false`). Everything the next
    /// step reads — the draft KV row and `draft_scratch.h` — is still written.
    pub fn draftStep(self: *Model, token: u32, sample_row: bool) !void {
        const loaded = switch (self.weights) {
            .loaded => |source| source,
            .fixture => return error.NotLoaded,
        };
        const draft = loaded.draft orelse return error.DraftNotBound;
        const scratch = if (self.draft_scratch) |*value|
            value
        else
            return error.DraftNotBound;
        if (self.state.draft == null) return error.DraftNotCached;
        assert(draft.layer.index == draft_layer_index);

        const config = &self.config;
        const hidden: u32 = config.hidden_size;
        const hyper: u32 = config.hc_count * hidden;
        const streams: u32 = config.hc_count;
        const eps: f32 = config.rms_norm_eps;
        const position: u32 = self.draft_cursor;
        if (position >= self.state.arena_length) {
            return error.DraftPositionOutOfRange;
        } else {
            assert(position < self.state.arena_length);
        }

        // ---- 1. the module's input ----
        try self.loadEmbeddingBf16(loaded, &[_]u32{token});
        try moe.launchConvertF32(
            &self.moe_kernels,
            &self.ple.stream,
            &self.state.stream_bf16.raw,
            hidden,
            &self.state.stream_in.raw,
        );
        try elementwise.launchRmsnorm(
            &self.elementwise_kernels,
            self.ple.stream.handle,
            .{
                .x = self.state.stream_in.raw.pointer,
                .weight = draft.pre_norm_embedding_f32.pointer,
                .out = scratch.embed_norm.pointer,
            },
            .{ .rows = 1, .columns = hidden, .group = hidden },
            eps,
        );
        try self.denseF32Row(
            &scratch.embed_norm,
            .{ .bf16 = draft.fc_embedding },
            &scratch.x_embed,
            1.0,
        );
        try elementwise.launchRmsnorm(
            &self.elementwise_kernels,
            self.ple.stream.handle,
            .{
                .x = scratch.h.pointer,
                .weight = draft.pre_norm_hidden_f32.pointer,
                .out = scratch.hidden_norm.pointer,
            },
            .{ .rows = 1, .columns = hyper, .group = hyper },
            eps,
        );
        try self.denseF32RowRows(
            &scratch.hidden_norm,
            .{ .bf16 = draft.fc_hidden },
            &scratch.multi,
            streams,
            1.0,
            hidden,
            0,
        );
        // `hyper = multi + tile(x_embed)` on every stream: the multi stream is
        // copied into `state.hyper` row 0 and the embed added with the residual
        // update's own kernel and unit weights (`1.0f` products are exact).
        try cuda_context.Stream.copy_d_to_d(
            &self.ple.stream,
            &self.state.hyper,
            &scratch.multi,
            @as(u64, hyper) * @sizeOf(f32),
        );
        try glue.launchInject(
            &self.glue_kernels,
            self.ple.stream.handle,
            scratch.x_embed.pointer,
            scratch.ones.pointer,
            self.state.hyper.pointer,
            1,
            hidden,
            0,
            hidden,
            streams,
            null,
        );

        // ---- 2. the module's one indexed layer, as the main model runs one ----
        // The rotation reads its position from `state.positions` (the cos/sin
        // grid is built once for the whole arena), and the target's last upload
        // is the *target's* position: the draft's row is its own.
        try self.uploadPositions(1, position);
        const want_bf16 = self.mixedBf16Ready(1);
        const attn = try layerHyperViews(draft.layer, .attn);
        try self.launchHyperMixLoaded(
            attn.weights,
            attn.inject,
            1,
            &self.state.stream_in.raw,
            want_bf16,
            false,
        );
        try self.attentionBlockLoaded(draft.layer, 1, position, want_bf16, null);
        try glue.launchInject(
            &self.glue_kernels,
            self.ple.stream.handle,
            self.state.stream_out.pointer,
            self.state.injection.pointer,
            self.state.hyper.pointer,
            1,
            hidden,
            0,
            hidden,
            streams,
            null,
        );
        const mlp = try layerHyperViews(draft.layer, .mlp);
        try self.launchHyperMixLoaded(
            mlp.weights,
            mlp.inject,
            1,
            &self.state.stream_in.raw,
            want_bf16,
            false,
        );
        try self.draftMoe(draft, scratch);
        try glue.launchInject(
            &self.glue_kernels,
            self.ple.stream.handle,
            self.state.stream_out.pointer,
            self.state.injection.pointer,
            self.state.hyper.pointer,
            1,
            hidden,
            0,
            hidden,
            streams,
            null,
        );
        // The module's own pre-mixer multi-stream: the next chained step's `h_t`.
        try cuda_context.Stream.copy_d_to_d(
            &self.ple.stream,
            &scratch.h,
            &self.state.hyper,
            @as(u64, hyper) * @sizeOf(f32),
        );

        // ---- 3. the module's mixer and the sample row the head reads ----
        // On the chain's advance (`sample_row == false`) the band is skipped
        // and nothing reads a sample row: the next chained step overwrites
        // `state.stream_bf16` at its embedding upload, so the mixer and cast
        // are dead work there. The advance's `draft_scratch.h` copy above is
        // what the next step consumes.
        if (sample_row) {
            try self.launchHyperMixLoaded(
                draft.mixer.block(),
                null,
                1,
                &self.state.mixed,
                false,
                false,
            );
            assert(self.state.mixed.bytes >= @as(u64, hidden) * @sizeOf(f32));
            assert(self.state.stream_bf16.raw.bytes >= @as(u64, hidden) * bf16_bytes);
            try glue.launchCastF32Bf16(
                &self.glue_kernels,
                self.ple.stream.handle,
                self.state.mixed.pointer,
                self.state.stream_bf16.raw.pointer,
                hidden,
            );
        }
        self.draft_cursor = position + 1;
        assert(self.draft_cursor == position + 1);
    }

    /// The module's MoE block at `tokens == 1`: the router's logits and top-k
    /// in one launch, the shared expert, the ten selected E4M3-blockwise
    /// experts resolved on device and run by two grouped launches
    /// (`gemv_fp8_blockwise_grouped_gate_up_rows`, `..._rows`) and one combine
    /// into `state.stream_out`, all in the target's own MoE scratch.
    ///
    /// **No host route readback.** The router's top-k (`moe_indices`) stays on
    /// the device; the route resolver reads it in stream order, fills the two
    /// grouped GEMV record tables from the module's own pointer table, and the
    /// two products queue behind it. Every expert of the module is resident,
    /// so there is no miss to report and no status word to read.
    fn draftMoe(self: *Model, draft: LoadedDraft, scratch: *DraftScratch) !void {
        const hidden: u32 = self.config.hidden_size;
        const intermediate: u32 = self.config.moe_intermediate_size;
        const top_k: u32 = self.config.num_experts_per_tok;
        assert(draft.experts.len == self.config.num_experts);
        assert(top_k > 0 and top_k <= self.config.num_experts);
        const logit = draft.layer.params.shared_gate orelse
            return error.LayerNotBound;
        assert(self.state.moe_expert_out.raw.bytes >=
            @as(u64, self.config.num_experts) * hidden * @sizeOf(f32) or
            self.state.moe_expert_out.raw.bytes >=
                @as(u64, top_k) * hidden * @sizeOf(f32));
        assert(scratch.expert_ptrs.bytes >=
            @as(u64, draft.experts.len) * gemv.draft_expert_pointers_bytes);
        assert(scratch.act_bf16_rows.bytes >=
            @as(u64, top_k) * intermediate * bf16_bytes);
        assert(scratch.fp8_pairs.bytes >=
            @as(u64, top_k) * gemv.fp8_block_group_pair_rows_bytes);
        assert(scratch.fp8_groups.bytes >=
            @as(u64, top_k) * gemv.fp8_block_group_rows_bytes);

        try self.loadedRouterRowTopk(draft.layer);
        try self.loadedSharedExpert(draft.layer, 1);
        // The experts' activation row: one cast of the mixed row, read by all
        // ten (the FP8 kernel's operand is bf16).
        try glue.launchCastF32Bf16(
            &self.glue_kernels,
            self.ple.stream.handle,
            self.state.stream_in.raw.pointer,
            scratch.x_bf16.pointer,
            hidden,
        );
        try gemv.launchGemvFp8BlockwiseRouteResolve(
            &self.gemv_kernels,
            &self.ple.stream,
            &self.state.moe_indices,
            &scratch.expert_ptrs,
            &scratch.x_rows,
            &scratch.dest_rows,
            &scratch.fp8_pairs,
            &scratch.fp8_groups,
            top_k,
            self.state.combine_layout == .expert,
        );
        try gemv.launchGemvFp8BlockwiseGroupedGateUpRows(
            &self.gemv_kernels,
            &self.ple.stream,
            &scratch.fp8_pairs,
            &scratch.x_bf16,
            &scratch.act_bf16_rows,
            intermediate,
            hidden,
            top_k,
        );
        try gemv.launchGemvFp8BlockwiseGroupedRows(
            &self.gemv_kernels,
            &self.ple.stream,
            &scratch.fp8_groups,
            &scratch.act_bf16_rows,
            &self.state.moe_expert_out.raw,
            hidden,
            intermediate,
            top_k,
        );
        const index = switch (self.state.combine_layout) {
            .slot => self.state.moe_slots.pointer,
            .expert => self.state.moe_indices.pointer,
        };
        assert(index != 0);
        try glue.launchMoeCombine(
            &self.glue_kernels,
            self.ple.stream.handle,
            self.state.moe_expert_out.raw.pointer,
            index,
            self.state.moe_weights.pointer,
            self.state.moe_shared_out.pointer,
            logit.pointer,
            self.state.stream_in.raw.pointer,
            self.state.stream_out.pointer,
            1,
            hidden,
            top_k,
            null,
        );
    }

    fn attentionBlockLoaded(
        self: *Model,
        layer: LoadedLayer,
        tokens: u32,
        past: u32,
        stream_bf16_current: bool,
        inject_record: ?gemv.RowInjection,
    ) !void {
        assert(tokens > 0);
        assert(tokens <= self.state.tokens_max);
        assert(self.layerIndexOk(layer.index));
        self.cost_family.setPhase(.qsa_projections);

        var timer = try std.time.Timer.start();
        const config = &self.config;
        const heads: u32 = config.num_attention_heads;
        const head_dim: u32 = config.head_dim;
        const width: u32 = heads * head_dim;
        const kv_dim: u32 = config.num_key_value_heads * head_dim;
        // The draft module's one layer is a clone of a main indexed-attention
        // layer (`exec.LoadedDraft`), not an entry of the plan: its own cache is
        // `state.draft` and the per-layer cost table has no row for it.
        const draft_layer = layer.index == draft_layer_index;
        if (draft_layer) {
            assert(self.state.draft != null);
        } else if (self.plan.layer(layer.index).kind != .indexed_attention) {
            return error.LayerKind;
        } else {
            assert(self.plan.layer(layer.index).kind == .indexed_attention);
        }
        const params = layer.params;
        if (!params.isAttentionComplete()) {
            return error.ParameterNotBound;
        } else {
            assert(params.isAttentionComplete());
        }
        const q_weight = layer.findKind(.attn_q_proj) orelse
            return error.LayerNotBound;
        const k_weight = layer.findKind(.attn_k_proj) orelse
            return error.LayerNotBound;
        const v_weight = layer.findKind(.attn_v_proj) orelse
            return error.LayerNotBound;
        const index_weight = layer.findKind(.index_qk_proj) orelse
            return error.LayerNotBound;
        const out_weight = layer.findTensor(.out_proj) orelse
            return error.LayerNotBound;
        out_weight.matrix.check();
        q_weight.check();
        k_weight.check();
        v_weight.check();
        index_weight.check();
        assert(q_weight.rows() == 2 * width);
        assert(q_weight.cols() == config.hidden_size);
        assert(k_weight.rows() == kv_dim and v_weight.rows() == kv_dim);
        assert(out_weight.matrix.cols() == width);
        assert(index_weight.cols() == config.hidden_size);
        assert(out_weight.first_row + out_weight.matrix.rows() <=
            config.hidden_size);
        // The scope is the loaded model's: a layer it reserved no cache for is
        // a named refusal, not a dereference of an absent optional.
        const cache = if (draft_layer) blk: {
            break :blk if (self.state.draft) |*draft_cache|
                draft_cache
            else
                return error.LayerNotCached;
        } else if (self.state.hasLayer(layer.index))
            &self.state.layers[layer.index].attention.?
        else
            return error.LayerNotCached;

        var value_cast_folded = false;
        try self.projectQHeads(q_weight, tokens);
        // `k` and `v` are one launch on the decode step: same activation row,
        // same destination width, nothing ordering one against the other before
        // the norms read them (`launchGemvFp8PairF32x`, `launchGemvQ8PairF32x`).
        // The multi-token and BF16 cases keep the two calls.
        // The value's bf16 staging row is the same value rounded, so an arm that
        // carries the copy writes it in the pair launch and the cast below is
        // skipped. The fp16 KV cache rounds through another kernel with another
        // mantissa width, so that arm keeps its cast.
        // **Only a Q8 pair folds the value's bf16 staging row.** That is the
        // one pair kernel with a bf16 destination (`launchGemvQ8PairF32x`'s
        // tail); an E4M3 pair refuses one and a BF16 pair - the draft module's
        // k/v - takes the two `denseF32Row` calls and the cast below. The ask
        // has to say which, or `denseF32RowPair` is handed a destination the
        // form it takes does not write.
        const pair_folds_value_cast = !self.attention.kv_fp16 and
            std.meta.activeTag(k_weight) == .q8 and
            std.meta.activeTag(v_weight) == .q8;
        if (tokens == 1 and k_weight.rows() == v_weight.rows()) {
            assert(k_weight.rows() == kv_dim);
            value_cast_folded = try self.denseF32RowPair(
                &self.state.stream_in.raw,
                k_weight,
                &self.state.attn_key,
                v_weight,
                &self.state.attn_value,
                if (pair_folds_value_cast)
                    &self.state.attn_value_rows
                else
                    null,
            );
        } else {
            try self.projectRows(k_weight, tokens, &self.state.attn_key, kv_dim, 0);
            try self.projectRows(v_weight, tokens, &self.state.attn_value, kv_dim, 0);
        }
        // The query norm's bf16 destination is the word the rotation below reads:
        // the norm already holds the f32 word in a register, and its
        // `__float2bfloat16_rn` is the word `model_cast_f32_bf16` wrote from
        // `attn_out_f32`. The key norm's cast is bf16 unless the fp16 KV arm is
        // on, which stores the cache in ten mantissa bits through
        // `model_cast_f32_fp16` - a different rounding, so that arm keeps its own
        // launch.
        const key_cast_folded = !self.attention.kv_fp16;
        const query_norm = elementwise.NormTensors{
            .x = self.state.attn_query.pointer,
            .weight = params.q_norm.?.pointer,
            .out = self.state.attn_out_f32.pointer,
            .out_bf16 = self.state.attn_query_bf16.pointer,
        };
        const key_norm = elementwise.NormTensors{
            .x = self.state.attn_key.pointer,
            .weight = params.k_norm.?.pointer,
            .out = self.state.gdn_normed_f32.pointer,
            .out_bf16 = if (key_cast_folded)
                self.state.attn_key_rows.pointer
            else
                0,
        };
        const query_shape = elementwise.NormShape{
            .rows = tokens,
            .columns = width,
            .group = head_dim,
        };
        const key_shape = elementwise.NormShape{
            .rows = tokens,
            .columns = kv_dim,
            .group = head_dim,
        };
        // **One launch for both norms.** They read two projections of the same
        // activation row and nothing orders one against the other, and the pair
        // kernel runs each block's own norm, so the words are the words two
        // launches wrote.
        try elementwise.launchRmsnormPair(
            &self.elementwise_kernels,
            self.ple.stream.handle,
            query_norm,
            query_shape,
            key_norm,
            key_shape,
            config.rms_norm_eps,
        );
        if (!key_cast_folded) {
            try self.castKvRows(
                self.state.gdn_normed_f32.pointer,
                self.state.attn_key_rows.pointer,
                tokens * kv_dim,
            );
        } else {
            assert(!self.attention.kv_fp16);
        }
        if (!value_cast_folded) {
            try self.castKvRows(
                self.state.attn_value.pointer,
                self.state.attn_value_rows.pointer,
                tokens * kv_dim,
            );
        } else {
            assert(tokens == 1 and !self.attention.kv_fp16);
        }
        try self.ropeAndCache(tokens, past, cache);
        // The indexer's projection is not in the converted set (its class is
        // `index_qk_proj`, and `dense_fp8`'s whitelist has no such tensor), so
        // an E4M3 tag here would mean the whitelist and the forward disagree:
        // it is refused rather than read as BF16 words.
        const index_view = switch (index_weight) {
            .bf16 => |matrix| matrix.data,
            .fp8, .q8, .hc8 => return error.IndexerWeightConverted,
        };
        self.cost_family.setPhase(.indexer);
        try self.indexer(
            tokens,
            past,
            index_view,
            params.index_q_norm.?,
            params.index_k_norm.?,
            cache,
            stream_bf16_current,
        );
        self.cost_family.setPhase(.qsa_attention);
        try self.attend(tokens, past, cache);
        self.cost_family.setPhase(.qsa_projections);
        try self.attentionOutputLoaded(tokens, out_weight, inject_record);
        const lap = timer.lap();
        self.timings.attention_ns += lap;
        if (self.cost.enabled and !draft_layer) {
            self.cost.attention_ns[layer.index] += lap;
        }
    }

    /// The interleaved `q_proj` of the checkpoint, split per head into the
    /// buffers the norm and the rotation read: `(((query, gate) per head))`.
    ///
    /// The decode step is **one launch for the whole matrix**: the 48 row blocks
    /// of 24 heads are one kernel's row space with a parity to say which
    /// destination half a block goes to (`launchGemvFp8QSplitF32x`), because
    /// they are the same arithmetic over the same activation row and the host
    /// was issuing one launch per block - 576 of a decode step's 756 launches in
    /// the f32-activation family. Every row block still goes through
    /// `projectBlock` when the weight is BF16 or the forward carries more than
    /// one token: a multi-token block's destination rows are a `[tokens][width]`
    /// accumulator's head block, which is what the stride and offset are for, and
    /// the grouped launch covers the one-row shape only.
    fn projectQHeads(self: *Model, weight: Weight, tokens: u32) !void {
        assert(tokens > 0);
        assert(weight.rows() > 0);

        const config = &self.config;
        const heads: u32 = config.num_attention_heads;
        const head_dim: u32 = config.head_dim;
        const width: u32 = heads * head_dim;
        const hidden: u32 = config.hidden_size;
        weight.check();
        assert(weight.rows() == 2 * width);
        assert(weight.cols() == hidden);
        try self.checkQHeadBuffers(tokens);
        const query = &self.state.attn_query;
        const gate = &self.state.attn_gate;
        switch (weight) {
            .q8 => |matrix| {
                // The decode step is **one launch for the whole matrix**, as it
                // is for an E4M3 checkpoint: the 48 row blocks of 24 heads are
                // one kernel's row space with a parity to say which destination
                // half a block goes to (`launchGemvQ8QSplitF32x`). The per-head
                // loop below issued 48 launches of an 8-block grid for this one
                // matrix, 697 us a layer at 76 GB/s against 343 GB/s for the GDN
                // sibling's read of a weight of the same kind, and every one of
                // them is the same arithmetic over a different row block.
                if (tokens == 1) {
                    assert(tokens == 1);
                    try gemv.launchGemvQ8QSplitF32x(
                        &self.gemv_kernels,
                        &self.ple.stream,
                        &matrix.codes,
                        &matrix.scales,
                        &self.state.stream_in.raw,
                        query,
                        gate,
                        .{ .n = matrix.rows, .k = matrix.cols },
                        head_dim,
                    );
                    return;
                }
                // A `k + 1`-row verify is the decode form. The row-batched
                // launch put the row on `blockIdx.y` - one launch a matrix, but
                // each row read the 31.5 MB `q_proj` again: 0.38 ms at two rows
                // and 0.64 at four on rank 0's three indexed layers. The
                // shared-band form reads it once and keeps an accumulator a
                // row, and a word is the row-batched launch's.
                //
                // Two output rows a lane (`launchGemvQ8QSplitF32xSharedRows2`)
                // halves what is left: the shared band's f32 activation is read
                // once per **output** row, `n_rows x k x 4 B x rows` = 377 MB a
                // layer at three rows against 31.5 MB of weights, which is what
                // capped it at 55 % of the read ceiling there (bench 126 -> 86 us
                // a launch, 1.47x; bit-identical).
                if (tokens > 1 and tokens <= gemv.shared_tokens_max and
                    self.decodeForm(tokens))
                {
                    try gemv.launchGemvQ8QSplitF32xSharedRows2(
                        &self.gemv_kernels,
                        &self.ple.stream,
                        &matrix.codes,
                        &matrix.scales,
                        &self.state.stream_in.raw,
                        query,
                        gate,
                        .{ .n = matrix.rows, .k = matrix.cols },
                        head_dim,
                        tokens,
                        width,
                    );
                    return;
                }
                if (self.decodeForm(tokens)) {
                    try gemv.launchGemvQ8QSplitF32xRows(
                        &self.gemv_kernels,
                        &self.ple.stream,
                        &matrix.codes,
                        &matrix.scales,
                        &self.state.stream_in.raw,
                        query,
                        gate,
                        .{ .n = matrix.rows, .k = matrix.cols },
                        head_dim,
                        tokens,
                        width,
                    );
                    return;
                }
                if (q8HeadPlaneEnabled() and
                    self.q8StagedTileServes(.{ .n = head_dim, .k = hidden }, tokens))
                {
                    const plane = try self.quantizeQ8PlaneF32(
                        &self.state.stream_in.raw,
                        .{ .n = head_dim, .k = hidden },
                        tokens,
                    );
                    const group: u32 = q8_head_group;
                    if (heads % group == 0 and head_dim % gemv.q8_mma_rows == 0 and
                        self.q8StagedTileServes(
                            .{ .n = head_dim * group, .k = hidden },
                            tokens,
                        ))
                    {
                        var head: u32 = 0;
                        while (head < heads) : (head += group) {
                            const start: u32 = head * 2 * head_dim;
                            const first: u32 = head * head_dim;
                            // The view runs to the group's **last** head, whose
                            // block is `2 * head_dim` past the one before it.
                            const span: u32 = head_dim * (2 * group - 1);
                            try self.projectQ8HeadGroupPlane(
                                weight.block(start, span),
                                plane,
                                tokens,
                                query,
                                width,
                                first,
                                head_dim,
                                head_dim * group,
                            );
                            try self.projectQ8HeadGroupPlane(
                                weight.block(start + head_dim, span),
                                plane,
                                tokens,
                                gate,
                                width,
                                first,
                                head_dim,
                                head_dim * group,
                            );
                        }
                        return;
                    }
                    for (0..heads) |head| {
                        const start: u32 = @intCast(head * 2 * head_dim);
                        const first: u32 = @intCast(head * head_dim);
                        try self.projectQ8BlockPlane(
                            weight.block(start, head_dim),
                            plane,
                            tokens,
                            query,
                            width,
                            first,
                        );
                        try self.projectQ8BlockPlane(
                            weight.block(start + head_dim, head_dim),
                            plane,
                            tokens,
                            gate,
                            width,
                            first,
                        );
                    }
                    return;
                }
            },
            .fp8 => |matrix| if (tokens == 1) {
                assert(tokens == 1);
                try gemv.launchGemvFp8QSplitF32x(
                    &self.gemv_kernels,
                    &self.ple.stream,
                    &matrix.codes,
                    &matrix.scales,
                    &self.state.stream_in.raw,
                    query,
                    gate,
                    .{ .n = matrix.rows, .k = matrix.cols },
                    head_dim,
                );
                return;
            },
            .bf16 => |matrix| if (tokens == 1) {
                assert(tokens == 1);
                assert(matrix.rows == 2 * width);
                assert(matrix.cols == hidden);
                matrix.check();
                try self.ple.projectQHeadsBf16(.{
                    .x = self.state.stream_in.raw.pointer,
                    .weight = matrix.data.pointer,
                    .query = query.pointer,
                    .gate = gate.pointer,
                    .heads = heads,
                    .head_dim = head_dim,
                    .in_features = hidden,
                });
                return;
            },
            // `q_proj` is not in the hc8 whitelist: an hc8 slot here is a
            // whitelist defect, not a missing arm.
            .hc8 => return error.WeightConverted,
        }
        // One launch per head and half over every token: the per-token form
        // issued 2 launches per (token, head) - 21,504 per layer at a 448-token
        // chunk - and re-read a 1.25 MB weight block per token. The product
        // rows are the `[tokens][width]` accumulator's head block, which is
        // what the stride and offset are for. The block's two pointers are the
        // tag's: a converted weight's codes and row scales, a BF16 one's words.
        for (0..heads) |head| {
            const start: u32 = @as(u32, @intCast(head)) * 2 * head_dim;
            const first: u32 = @intCast(@as(u64, head) * head_dim);
            try self.projectBlock(
                &self.state.stream_in.raw,
                weight.block(start, head_dim),
                tokens,
                query,
                width,
                first,
                null,
            );
            try self.projectBlock(
                &self.state.stream_in.raw,
                weight.block(start + head_dim, head_dim),
                tokens,
                gate,
                width,
                first,
                null,
            );
        }
    }

    /// The refusal a weights/state disagreement over the interleaved `q_proj`
    /// split earns: it names the buffer and the value that is short. The
    /// accumulators are `[tokens][width]` f32 from the config both sides were
    /// built with, so a short one is a state/carve defect, never a smaller
    /// attention block.
    fn checkQHeadBuffers(self: *Model, tokens: u32) !void {
        assert(tokens > 0);
        assert(self.config.num_attention_heads > 0);

        const config = &self.config;
        const width: u32 = config.num_attention_heads * config.head_dim;
        const needed: u64 = @as(u64, tokens) * width * 4;
        const query = self.state.attn_query.bytes;
        const gate = self.state.attn_gate.bytes;
        if (query < needed or gate < needed) {
            std.debug.print(
                "attention: q heads: {d} tokens x {d} cols x 4 B = {d} B; " ++
                    "attn_query has {d} B, attn_gate {d} B\n",
                .{ tokens, width, needed, query, gate },
            );
            return error.AttentionBufferTooSmall;
        } else {
            assert(query >= needed);
            assert(gate >= needed);
        }
    }

    /// A whole bound weight applied to the f32 residual over **every** token in
    /// one launch, this rank's `weight.rows()` rows of `destination` starting at
    /// `first_row`. The product rows are slices of the `[tokens][row_width]`
    /// accumulator, which is why the launch takes the stride.
    fn projectRows(
        self: *Model,
        weight: Weight,
        tokens: u32,
        destination: *const cuda_context.DeviceBuffer,
        row_width: u32,
        first_row: u32,
    ) !void {
        assert(tokens > 0);
        assert(row_width > 0);
        assert(weight.rows() > 0);

        const config = &self.config;
        const hidden: u32 = config.hidden_size;
        weight.check();
        assert(weight.cols() == hidden);
        assert(first_row + weight.rows() <= row_width);
        assert(destination.bytes >= @as(u64, tokens) * row_width * 4);
        try self.projectBlock(
            &self.state.stream_in.raw,
            weight.block(0, weight.rows()),
            tokens,
            destination,
            row_width,
            first_row,
            null,
        );
    }

    /// One row block of a bound weight against f32 activation rows: the product
    /// the attention and shared-expert blocks read, written into `destination`
    /// rows `row_width` wide from `first_row`. The block is a slice of a wider
    /// matrix for the interleaved `q_proj`, so a caller names the rows it covers
    /// instead of a view whose byte count would not be the block's.
    ///
    /// **The kernel family is the block's tag and nothing else.** A BF16 block
    /// keeps the fused f32-activation GEMM the BF16 path has always read; an
    /// E4M3 block reads `gemv_fp8_rows_f32x`, the f32-activation w8a16 family,
    /// tiled by rows the way the BF16 row-batched path is chosen by rows.
    fn projectBlock(
        self: *Model,
        x: *const cuda_context.DeviceBuffer,
        block: WeightBlock,
        tokens: u32,
        destination: *const cuda_context.DeviceBuffer,
        row_width: u32,
        first_row: u32,
        inject_record: ?gemv.RowInjection,
    ) !void {
        assert(x.pointer != 0);
        assert(block.rows > 0);
        assert(block.cols > 0);
        assert(tokens > 0);
        assert(row_width >= first_row + block.rows);
        assert(destination.bytes >= @as(u64, tokens) * row_width * 4);
        assert(x.bytes >= @as(u64, tokens) * block.cols * 4);
        // Only the int8 row-batched kernel carries the residual-injection tail;
        // every other family answers null or refuses rather than dropping it.
        if (block.kind != .q8) assert(inject_record == null);

        switch (block.kind) {
            // The hc8 format is the hyper-connection mix matrices' and reads
            // through its own launchers; no dense block is bound to it, and a
            // block that is refuses here rather than being read as codes by a
            // dense kernel.
            .hc8 => return error.WeightConverted,
            .bf16 => try self.ple.projectRows(.{
                .x = x.pointer,
                .weight = block.first,
                .out = destination.pointer,
                .rows = tokens,
                .in_features = block.cols,
                .out_features = block.rows,
                .out_row_stride = row_width,
                .out_first = first_row,
            }),
            .e4m3 => {
                const weight = block.weightBuffer();
                const row_scale = block.scaleBuffer();
                try self.launchFp8F32x(
                    x,
                    &weight,
                    &row_scale,
                    destination,
                    .{ .n = block.rows, .k = block.cols },
                    tokens,
                    row_width,
                    first_row,
                );
            },
            .q8 => {
                const weight = block.weightBuffer();
                const block_scale = block.scaleBuffer();
                try self.launchQ8F32x(
                    x,
                    &weight,
                    &block_scale,
                    destination,
                    .{ .n = block.rows, .k = block.cols },
                    tokens,
                    row_width,
                    first_row,
                    inject_record,
                );
            },
        }
    }

    /// `attn_out * sigmoid(gate)`, then this rank's `o_proj` rows into
    /// `stream_out` at the row offset the bound view names.
    fn attentionOutputLoaded(
        self: *Model,
        tokens: u32,
        out: LoadedTensor,
        inject_record: ?gemv.RowInjection,
    ) !void {
        assert(tokens > 0);
        assert(out.kind == .out_proj);
        // The tail addresses the whole `hidden` row this projection writes,
        // which is the layout a record is built for (`attnInjectionRidesInOutProj`).
        if (inject_record) |record| {
            assert(out.first_row == 0);
            assert(out.matrix.rows() == record.hidden);
        }

        const config = &self.config;
        const width: u32 = config.num_attention_heads * config.head_dim;
        const hidden: u32 = config.hidden_size;
        const elements: u32 = tokens * width;
        const rows: u32 = out.matrix.rows();
        out.matrix.check();
        assert(out.matrix.cols() == width);
        assert(out.first_row + rows <= hidden);
        const source = state_module.view(
            &self.state.attn_out,
            0,
            @as(u64, elements) * bf16_bytes,
        );
        // The gate reads the block's bf16 output directly: the widen into
        // `attn_out_f32` had this gate as its only reader (a bf16 -> f32 widen
        // is exact, so the products are the same words).
        try glue.launchSigmoidMulBf16(
            &self.glue_kernels,
            self.ple.stream.handle,
            source.pointer,
            self.state.attn_gate.pointer,
            self.state.attn_gated.pointer,
            elements,
        );
        assert(self.state.attn_gated.bytes >= @as(u64, elements) * 4);
        // One launch for this rank's `o_proj` rows over every token, into the
        // residual row's `first_row` offset; a decode step's whole-stream
        // launch carries the `.attn` residual injection as its tail.
        try self.projectBlock(
            &self.state.attn_gated,
            out.matrix.block(0, rows),
            tokens,
            &self.state.stream_out,
            hidden,
            out.first_row,
            inject_record,
        );
    }

    /// The fixture's block: f32 projections through the f32 matmul.
    fn attentionBlockFixture(self: *Model, index: u32, tokens: u32, past: u32) !void {
        assert(index < self.plan.layer_count);
        assert(tokens > 0);

        var timer = try std.time.Timer.start();
        const weights = &self.fixture().layers[index].attention.?;
        const cache = &self.state.layers[index].attention.?;
        const heads: u32 = self.config.num_attention_heads;
        const head_dim: u32 = self.config.head_dim;
        const width: u32 = heads * head_dim;
        const kv_dim: u32 = self.config.num_key_value_heads * head_dim;

        try self.project(&self.state.stream_in.raw, weights.q_only, &self.state.attn_query, tokens);
        try self.project(&self.state.stream_in.raw, weights.q_gate, &self.state.attn_gate, tokens);
        try self.project(&self.state.stream_in.raw, weights.k_proj, &self.state.attn_key, tokens);
        try self.project(&self.state.stream_in.raw, weights.v_proj, &self.state.attn_value, tokens);
        try elementwise.launchRmsnorm(
            &self.elementwise_kernels,
            self.ple.stream.handle,
            .{
                .x = self.state.attn_query.pointer,
                .weight = weights.q_norm.pointer,
                .out = self.state.attn_out_f32.pointer,
            },
            .{ .rows = tokens, .columns = width, .group = head_dim },
            self.config.rms_norm_eps,
        );
        try elementwise.launchRmsnorm(
            &self.elementwise_kernels,
            self.ple.stream.handle,
            .{
                .x = self.state.attn_key.pointer,
                .weight = weights.k_norm.pointer,
                .out = self.state.gdn_normed_f32.pointer,
            },
            .{ .rows = tokens, .columns = kv_dim, .group = head_dim },
            self.config.rms_norm_eps,
        );
        try glue.launchCastF32Bf16(
            &self.glue_kernels,
            self.ple.stream.handle,
            self.state.attn_out_f32.pointer,
            self.state.attn_query_bf16.pointer,
            tokens * width,
        );
        try self.castKvRows(
            self.state.gdn_normed_f32.pointer,
            self.state.attn_key_rows.pointer,
            tokens * kv_dim,
        );
        try self.castKvRows(
            self.state.attn_value.pointer,
            self.state.attn_value_rows.pointer,
            tokens * kv_dim,
        );
        try self.ropeAndCache(tokens, past, cache);
        try self.indexer(
            tokens,
            past,
            weights.index_qk_proj,
            weights.q_layernorm,
            weights.k_layernorm,
            cache,
            false,
        );
        try self.attend(tokens, past, cache);
        try self.attentionOutput(tokens, weights);
        const lap = timer.lap();
        self.timings.attention_ns += lap;
        if (self.cost.enabled) self.cost.attention_ns[index] += lap;
    }

    /// Hands the executor's queue over to the attention module's stream: every
    /// attention-stream operation issued after this call waits for the work
    /// the executor has already queued, with **no host round trip**.
    ///
    /// An event rather than a `cuStreamSynchronize` because the two streams
    /// have six hand-overs per indexed layer (rope, indexer, attention), and
    /// the host blocked at each one: the device was made to wait for the host
    /// to resume, which is what the decode step spent its 1.25 ms a layer on.
    /// The edge is the same one the synchronise drew - the attention stream is
    /// ordered after the compute stream's work up to this point - so the
    /// arithmetic and the launch order are unchanged.
    ///
    /// Null on the fixture path, which keeps the synchronise this replaced.
    fn attentionFeedFromCompute(self: *Model) !void {
        assert(self.ple.stream.handle != undefined);

        const event = self.attention_feed orelse {
            try self.ple.stream.synchronize();
            return;
        };
        try event.record(&self.ple.stream);
        try self.attention.stream.wait_event(&event);
    }

    /// The other direction: the executor's queue waits for the attention
    /// module's stream, so a copy or a kernel queued next reads what the
    /// attention kernels wrote. Same edge as the `synchronize` it replaced and
    /// the same no-host-wait property as `attentionFeedFromCompute`.
    fn attentionReturnToCompute(self: *Model) !void {
        assert(self.ple.stream.handle != undefined);

        const event = self.attention_return orelse {
            try self.attention.stream.synchronize();
            return;
        };
        try event.record(&self.attention.stream);
        try self.ple.stream.wait_event(&event);
    }

    /// Casts the step's key and value rows into the KV cache's dtype.
    ///
    /// One call for both arms because both are the same two bytes an element:
    /// bf16's seven mantissa bits and fp32 range shipped, fp16's ten and
    /// +-65,504 under `INFERNO_KV_FP16`. The query is not cast here - it stays
    /// bf16 (`attn_query_bf16`) under either arm - and neither is the indexer's
    /// own key cache.
    fn castKvRows(
        self: *Model,
        source: cuda_driver.DevicePtr,
        destination: cuda_driver.DevicePtr,
        count: u32,
    ) !void {
        assert(source != 0);
        assert(destination != 0);
        assert(count > 0);

        if (self.attention.kv_fp16) {
            try glue.launchCastF32Fp16(
                &self.glue_kernels,
                self.ple.stream.handle,
                source,
                destination,
                count,
            );
        } else {
            try glue.launchCastF32Bf16(
                &self.glue_kernels,
                self.ple.stream.handle,
                source,
                destination,
                count,
            );
        }
    }

    /// Applies mRoPE to the normed q/k and appends k/v to the layer's cache.
    fn ropeAndCache(
        self: *Model,
        tokens: u32,
        past: u32,
        cache: *const state_module.AttentionCache,
    ) !void {
        assert(tokens > 0);
        assert(past + tokens <= self.config.max_position_embeddings);

        const head_dim: u32 = self.config.head_dim;
        const kv_dim: u32 = self.config.num_key_value_heads * head_dim;
        // The bf16 casts this block runs were queued on the executor's stream
        // and the attention module owns its own, so the hand-over needs a
        // fence: without it the rotation reads the casts' output while they
        // are still running. The fence is an event edge, not a host wait.
        try self.attentionFeedFromCompute();
        // The bf16 arm rotates the query and the key in **one launch**: both
        // are bf16 rows over the same positions and tables, and each element's
        // rotation is the same expression. The fp16 KV cache rounds the key to
        // ten mantissa bits through another kernel, so that arm keeps two.
        if (self.attention.kv_fp16) {
            assert(self.attention.kv_fp16);
            try self.attention.applyRope(.{
                .values = self.state.attn_query_bf16.pointer,
                .cos = self.state.rope_cos,
                .sin = self.state.rope_sin,
                .positions = self.state.positions.pointer,
                .rows = tokens,
                .heads = self.config.num_attention_heads,
                .head_dim = head_dim,
                .rotary_dim = self.config.rotary_dim(),
            });
            try self.attention.applyRope(.{
                .values = self.state.attn_key_rows.pointer,
                .kv_fp16 = true,
                .cos = self.state.rope_cos,
                .sin = self.state.rope_sin,
                .positions = self.state.positions.pointer,
                .rows = tokens,
                .heads = self.config.num_key_value_heads,
                .head_dim = head_dim,
                .rotary_dim = self.config.rotary_dim(),
            });
        } else {
            try self.attention.applyRopePair(
                .{
                    .values = self.state.attn_query_bf16.pointer,
                    .cos = self.state.rope_cos,
                    .sin = self.state.rope_sin,
                    .positions = self.state.positions.pointer,
                    .rows = tokens,
                    .heads = self.config.num_attention_heads,
                    .head_dim = head_dim,
                    .rotary_dim = self.config.rotary_dim(),
                },
                .{
                    .values = self.state.attn_key_rows.pointer,
                    .cos = self.state.rope_cos,
                    .sin = self.state.rope_sin,
                    .positions = self.state.positions.pointer,
                    .rows = tokens,
                    .heads = self.config.num_key_value_heads,
                    .head_dim = head_dim,
                    .rotary_dim = self.config.rotary_dim(),
                },
            );
        }
        try self.attentionReturnToCompute();
        // The keys are roped in place, so the cache append is a straight copy
        // of this step's rows into the arena's `past` offset. The staging rows
        // already hold the cache's dtype, whichever arm that is.
        const bytes: u64 = @as(u64, tokens) * kv_dim * 2;
        const key_source = state_module.view(&self.state.attn_key_rows, 0, bytes);
        const value_source = state_module.view(&self.state.attn_value_rows, 0, bytes);
        const key_target = state_module.view(
            &cache.key,
            @as(u64, past) * kv_dim * 2,
            bytes,
        );
        const value_target = state_module.view(
            &cache.value,
            @as(u64, past) * kv_dim * 2,
            bytes,
        );
        try self.ple.stream.copy_d_to_d(&key_target, &key_source, bytes);
        try self.ple.stream.copy_d_to_d(&value_target, &value_source, bytes);
        assert(cache.key.bytes >= (@as(u64, past + tokens)) * kv_dim * 2);
    }

    /// Runs the indexer and, per row, the gathered attention.
    fn indexer(
        self: *Model,
        tokens: u32,
        past: u32,
        qk_proj: cuda_context.DeviceBuffer,
        q_layernorm: cuda_context.DeviceBuffer,
        k_layernorm: cuda_context.DeviceBuffer,
        cache: *const state_module.AttentionCache,
        stream_bf16_current: bool,
    ) !void {
        assert(tokens > 0);
        assert(past + tokens <= self.config.max_position_embeddings);

        const ratio: u32 = self.config.indexer_compress_ratio;
        // The indexer's projection reads bf16: the decode split of the mixer's
        // `up` phase wrote that word beside the f32 one (`mixedBf16Ready`), and
        // a prefill still casts here.
        if (!stream_bf16_current) {
            try glue.launchCastF32Bf16(
                &self.glue_kernels,
                self.ple.stream.handle,
                self.state.stream_in.raw.pointer,
                self.state.stream_bf16.raw.pointer,
                tokens * self.config.hidden_size,
            );
        } else {
            assert(self.mixedBf16Ready(tokens));
        }
        try self.attentionFeedFromCompute();
        try self.attention.indexerScores(.{
            .hidden = self.state.stream_bf16.raw.pointer,
            .weight = qk_proj.pointer,
            .projected = self.state.index_projected.pointer,
            .q_layernorm = q_layernorm.pointer,
            .k_layernorm = k_layernorm.pointer,
            .queries = self.state.index_query.pointer,
            .index_keys = cache.index_keys.pointer,
            .pooled = cache.index_pooled.pointer,
            .scores = self.state.index_scores.pointer,
            .partial = self.state.index_partial.pointer,
            .selected = self.state.index_selected.pointer,
            .positions = self.state.positions.pointer,
            .cos = self.state.rope_cos.pointer,
            .sin = self.state.rope_sin.pointer,
            .rows = tokens,
            .in_features = self.config.hidden_size,
            .arena_length = past + tokens,
            .first_block = past / ratio,
            .shapes = self.attentionShapes(),
        });
        // The selections the indexer wrote are read on the executor's queue
        // next (its attention kernels, and in a prefill the union's selection
        // lists), so the executor waits for the attention stream here.
        try self.attentionReturnToCompute();
        assert(self.state.index_scores.bytes > 0);
    }

    /// Attention for every row of this step: **one launch over the whole step**.
    ///
    /// Past the nesting window each row's QSA selection is its own - two rows of
    /// a chunk select different blocks - so a batch of query rows in one m-tile
    /// only shares a key set by unioning them, and the 16-row union is 6,736 keys
    /// where one row selects 2,049. `attn_prefill_rows` removes the union by
    /// taking its m extent from the **heads one KV head feeds** instead: one
    /// block per (query row, kv head), that row's own selection, no mask, and no
    /// gather (a selected cell is an address in the linear KV cache). The grid is
    /// `(tokens, kv_heads)`, so the whole step is one launch and there is no host
    /// round trip in it at all - the union needed a download of the layer's
    /// lists, a CPU union build, two uploads and a fence per sixteen rows.
    ///
    /// A geometry whose m extent cannot come from the head group - `head_dim`
    /// below the MMA's, or more than sixteen heads a KV head - keeps the loop
    /// this file has always run: batches that nest share one gather
    /// (`attendBatch`), the window past them shares the union of their selections
    /// with a per-row bitmap (`attendUnion`), and one row keeps one launch. That
    /// is `model.tiny_check`'s geometry, and it is why the union code is still
    /// here rather than deleted.
    fn attend(
        self: *Model,
        tokens: u32,
        past: u32,
        cache: *const state_module.AttentionCache,
    ) !void {
        assert(tokens > 0);
        assert(tokens <= self.state.tokens_max);

        const shapes = self.attentionShapes();
        // The KV rows this step attends to were appended on the executor's
        // queue; the attention kernels read them from the attention stream, so
        // that stream waits for the executor's queue here without the host
        // waiting for either.
        try self.attentionFeedFromCompute();
        // A `k + 1`-row verify (2..9 rows) is the decode form: `attendByBatch`
        // runs a row at a time, which is `attendRow`'s single-row launch, and
        // the MMA tile (`attn_prefill_rows`) is the prefill form and not this
        // arithmetic. Which rows the indexer selected for a row is the row's
        // own selection either way; only the form differs, so
        // `qsaAttnRowsEnabled` is what puts a decode-form step of two or more
        // rows through the rows kernel as well - one launch a layer, the cache
        // read directly, at the price of the prefill form's arithmetic.
        if (tokens > 1 and attention.prefillRowsUsesMma(shapes) and
            (!self.decodeForm(tokens) or qsaAttnRowsEnabled()))
        {
            const slots: u32 = shapes.slots();
            assert(self.state.index_selected.bytes >=
                @as(u64, tokens) * slots * 4);
            try self.attention.prefillRows(.{
                .queries = self.state.attn_query_bf16.pointer,
                .keys = cache.key.pointer,
                .values = cache.value.pointer,
                .selected = self.state.index_selected.pointer,
                .out = self.state.attn_out.pointer,
                .rows = tokens,
                .past = past,
                .slots = slots,
                .shapes = shapes,
            });
            try self.attentionReturnToCompute();
            return;
        }
        try self.attendByBatch(tokens, past, cache);
    }

    /// The pre-`attn_prefill_rows` loop: batches of up to `prefill_mma_rows` rows
    /// sharing one gather, then the union past the nesting window, then one row
    /// per launch. Kept for the geometries `attn_prefill_rows` cannot express.
    fn attendByBatch(
        self: *Model,
        tokens: u32,
        past: u32,
        cache: *const state_module.AttentionCache,
    ) !void {
        assert(tokens > 0);
        assert(tokens <= self.state.tokens_max);

        const ratio: u32 = self.config.indexer_compress_ratio;
        const block_topk: u32 = self.config.indexer_block_topk();
        const kv_dim: u32 =
            self.config.num_key_value_heads * self.config.head_dim;
        // The union gather reads its batch's selection lists on the host, so it
        // is a host round trip per m-tile unless the chunk's tail is read once.
        // `unionListsFirst` names the first row whose batch takes the union, and
        // the lists from there to the end of the chunk are **one** download and
        // one barrier for the layer instead of 127 at chunk 4,096 (I-129).
        // A decode-form step never enters the union loop - every row is its own
        // `attendRow`, reading the list on the device - so it downloads none.
        self.union_lists_first = unionListsFirst(
            tokens,
            past,
            ratio,
            block_topk,
            self.decodeForm(tokens),
        );
        if (self.union_lists_first < tokens) {
            try self.downloadUnionLists(self.union_lists_first, tokens);
            // The second window a decode step drains the stream in
            // (`INFERNO_HOST_GAP`): the selection readback returns with the
            // queue empty, so the host work to the end of the attention block is
            // `sel_us`.
            if (self.host_gap.enabled) self.host_gap.markSelection();
        } else {
            assert(self.union_lists_first == tokens);
        }
        var first: u32 = 0;
        while (first < tokens) {
            // The decode form over more than one row: one row per launch, the
            // arithmetic a single-token step runs.
            if (self.decodeForm(tokens)) {
                try self.attendRow(first, past, cache);
                first += 1;
                continue;
            }
            const batch: u32 = @min(
                tokens - first,
                attention.prefill_mma_rows,
            );
            // A batch's last row is the widest window it holds, and the
            // selection only grows with the window, so one test covers the
            // batch. A lone row keeps the single-row launch it always had,
            // which is what leaves decode (`tokens == 1`) untouched.
            if (batch > 1 and selectionsNest(past + first + batch, ratio, block_topk)) {
                try self.attendBatch(first, batch, past, cache);
                first += batch;
                continue;
            }
            // Past the nesting window: the union gather, which needs a full
            // m-tile of rows to pay for its bitmap and its host round trip.
            // `INFERNO_PREFILL_UNION=0` keeps the per-row launch instead, which
            // is the arithmetic this loop ran before the union existed; it is
            // the control side of the lane that measured the union's price and
            // is never the default.
            if (unionPrefillEnabled() and
                batch >= attention.prefill_mma_min_rows and
                try self.attendUnion(first, batch, past, cache))
            {
                first += batch;
                continue;
            }
            try self.attendRow(first, past, cache);
            first += 1;
        }
        // The selection window is the download's own: a step that read no list
        // (decode-form, or a prefill whose batches all nest) has no window.
        if (self.host_gap.enabled and self.union_lists_first < tokens) {
            self.host_gap.lapSelection();
        }
        try self.attentionReturnToCompute();
        const union_slots: u32 = attention.unionSlotsOf(
            self.attentionShapes(),
        );
        assert(self.state.gathered_key.bytes >= @as(u64, union_slots) * kv_dim * 2);
        assert(self.state.gather_index.bytes >= @as(u64, union_slots) * 4);
    }

    /// The first row whose selection lists this step's union gather reads, or
    /// `tokens` when it reads none.
    ///
    /// `selectionsNest` is monotone in the visible count, so the batches split
    /// into a nesting prefix and a union tail with one boundary; naming it up
    /// front is what lets the tail's selection lists be read in one copy. The
    /// loop still decides each batch, because a tail batch too short for a full
    /// m-tile keeps the per-row launch.
    ///
    /// **A decode-form step reads none.** Every row runs through `attendRow`,
    /// which gathers with the device-written `index_selected` list and never
    /// calls `attendUnion`. The batch predicate cannot say so: at one row
    /// `batch > 1` is false, so the prefill loop's boundary test named row 0
    /// and every decode step paid a D2H copy and stream synchronise per
    /// indexed layer - the `indexer_expand -> model_gather_key_value_bf16`
    /// seam - to download a list nothing read.
    fn unionListsFirst(
        tokens: u32,
        past: u32,
        ratio: u32,
        block_topk: u32,
        decode: bool,
    ) u32 {
        assert(tokens > 0);
        assert(ratio > 0);

        if (decode) return tokens;
        if (!unionPrefillEnabled()) return tokens;
        var first: u32 = 0;
        while (first < tokens) {
            const batch: u32 = @min(tokens - first, attention.prefill_mma_rows);
            if (batch > 1 and selectionsNest(past + first + batch, ratio, block_topk)) {
                first += batch;
                continue;
            }
            return first;
        }
        assert(first == tokens);
        return tokens;
    }

    /// Downloads rows `[first, tokens)` of `index_selected` - every selection
    /// list this layer's union gather reads - into `union_selected`.
    fn downloadUnionLists(self: *Model, first: u32, tokens: u32) !void {
        assert(first < tokens);
        assert(tokens <= self.state.tokens_max);

        const slots: usize = self.config.indexer_selected_slots();
        const rows: usize = tokens - first;
        assert(self.union_selected.len >= rows * slots);
        assert(self.state.index_selected.bytes >= @as(u64, tokens) * slots * 4);

        const lists = state_module.view(
            &self.state.index_selected,
            @as(u64, first) * slots * 4,
            @as(u64, rows) * slots * 4,
        );
        try self.state.downloadRawAt(
            &lists,
            std.mem.sliceAsBytes(self.union_selected[0 .. rows * slots]),
            .selection_lists,
        );
        self.union_lists_first = first;
        assert(self.union_lists_first < tokens);
    }

    /// One batched prefill launch over rows `[first, first + rows)`.
    ///
    /// While `selectionsNest` holds, each row of the batch selects the whole
    /// prefix it can see, so the last row's selection list contains every
    /// earlier row's and *is* the batch's union working set: one gather, one
    /// `attn_prefill_mma` launch, and the causal mask the kernel applies from
    /// each row's own `positions` entry is exactly that row's QSA selection. No
    /// per-row bitmap is needed here, and none is passed.
    fn attendBatch(
        self: *Model,
        first: u32,
        rows: u32,
        past: u32,
        cache: *const state_module.AttentionCache,
    ) !void {
        assert(rows > 1);
        assert(rows <= attention.prefill_mma_rows);

        const head_dim: u32 = self.config.head_dim;
        const kv_dim: u32 = self.config.num_key_value_heads * head_dim;
        const width: u32 = self.config.num_attention_heads * head_dim;
        const slots: u32 = self.attentionShapes().slots();
        const last: u32 = first + rows - 1;
        const visible: u32 = past + last + 1;
        const count = selectionCount(
            visible,
            self.config.indexer_compress_ratio,
            self.config.indexer_block_topk(),
        );
        assert(count > 0);
        assert(count <= slots);
        assert(last < self.state.tokens_max);
        const index = state_module.view(
            &self.state.index_selected,
            @as(u64, last) * slots * 4,
            @as(u64, count) * 4,
        );
        try self.gatherRow(cache, index, count, kv_dim);
        try self.attention.prefill(.{
            .queries = state_module.view(
                &self.state.attn_query_bf16,
                @as(u64, first) * width * 2,
                @as(u64, rows) * width * 2,
            ).pointer,
            .gathered_k = self.state.gathered_key.pointer,
            .gathered_v = self.state.gathered_value.pointer,
            .gather_index = index.pointer,
            .positions = state_module.view(
                &self.state.positions,
                @as(u64, first) * 4,
                @as(u64, rows) * 4,
            ).pointer,
            .out = state_module.view(
                &self.state.attn_out,
                @as(u64, first) * width * 2,
                @as(u64, rows) * width * 2,
            ).pointer,
            .violations = self.state.violations.pointer,
            .rows = rows,
            .count = count,
            .shapes = self.attentionShapes(),
        });
    }

    /// One batched prefill launch whose rows select **different** token sets.
    ///
    /// Past 2,051 visible tokens the indexer drops blocks by score, so the rows
    /// of a batch no longer share one selection list: the last row's list is not
    /// the batch's union, and the kernel's own causal mask is not each row's QSA
    /// selection. The gather becomes a union of the rows' selections and
    /// `selection_mask` becomes the per-row bitmap over it, which both prefill
    /// kernels score as `-inf` for a cleared bit. The keys a row attends to are
    /// then exactly the keys it selected — the only difference from the per-row
    /// launch is the order the union walks them in.
    ///
    /// Returns `false` when the union does not fit the gather buffers, which is
    /// the one case the rows' selections are wider than the reservation;
    /// the caller then runs the batch one row per launch, the arithmetic this
    /// loop ran before the batch shared a gather.
    ///
    /// The host round trip is what this costs: one download of the layer's
    /// selection lists ahead of its first batch, then per batch one build of the
    /// union, one upload of the union and its bitmap, and a fence so the
    /// previous batch's launch is finished before the uploads overwrite the
    /// buffers it reads. A device-side builder would keep the fence out of the
    /// loop but still needs the union count on the host before
    /// `attn_prefill_mma` can be launched, because `count` is a launch argument.
    fn attendUnion(
        self: *Model,
        first: u32,
        rows: u32,
        past: u32,
        cache: *const state_module.AttentionCache,
    ) !bool {
        assert(rows >= attention.prefill_mma_min_rows);
        assert(rows <= attention.prefill_mma_rows);
        assert(past + first + rows <= self.config.max_position_embeddings);

        const shapes = self.attentionShapes();
        const ratio: u32 = self.config.indexer_compress_ratio;
        const block_topk: u32 = self.config.indexer_block_topk();
        const slots: u32 = shapes.slots();
        const head_dim: u32 = self.config.head_dim;
        const kv_dim: u32 = self.config.num_key_value_heads * head_dim;
        const width: u32 = self.config.num_attention_heads * head_dim;
        assert(slots > 0);

        // How many entries each row's list really holds: `selectionCount` is
        // the rule `indexer_expand` wrote them with, and the padding beyond it
        // is `-1`.
        var counts: [attention.prefill_mma_rows]u32 = undefined;
        for (0..rows) |row| {
            counts[row] = selectionCount(
                past + first + @as(u32, @intCast(row)) + 1,
                ratio,
                block_topk,
            );
        }
        // The lists were read once for the layer, ahead of the first union
        // batch (`downloadUnionLists`), so this batch's rows are a slice of
        // what is already on the host: no copy and no barrier per m-tile.
        // A layer's first batch closes the previous layer's histogram: the
        // probe reports per indexed layer, not per forward.
        self.union_probe.begin();
        if (first == 0) self.union_probe.flush();
        const words: usize = @as(usize, rows) * slots;
        assert(first >= self.union_lists_first);
        assert(self.union_selected.len >=
            (@as(usize, first - self.union_lists_first) + rows) * slots);
        const lists = self.union_selected[@as(usize, first - self.union_lists_first) * slots ..][0..words];
        const gathered = (try self.buildUnion(lists, counts[0..rows], rows, slots)) orelse
            return false;
        assert(gathered.count > 0);
        assert(gathered.mask.len == @as(usize, rows) * gathered.stride);
        const tile_stride = try self.tileLists(gathered, rows);
        const tiles: u32 = if (tile_stride > 0)
            (rows + attention.prefill_mma_tile_rows - 1) / attention.prefill_mma_tile_rows
        else
            0;
        const index_len: u32 = gathered.count + tiles * tile_stride;
        // The previous batch's launch reads `gather_index` and `selection_mask`
        // on the attention queue, and these uploads overwrite both.
        try self.attention.stream.synchronize();
        const index = state_module.view(
            &self.state.gather_index,
            0,
            @as(u64, index_len) * 4,
        );
        const mask = state_module.view(
            &self.state.selection_mask,
            0,
            @as(u64, gathered.mask.len) * 4,
        );
        // Both uploads under one barrier: the launch below reads both, so one
        // synchronise serves the pair and the bytes that land are the same two
        // copies in the same order (I-129).
        try self.state.uploadRawPairAt(
            &index,
            std.mem.sliceAsBytes(self.union_index[0..index_len]),
            .selection_index,
            &mask,
            std.mem.sliceAsBytes(gathered.mask),
            .selection_mask,
        );
        try self.gatherRow(cache, index, gathered.count, kv_dim);
        try self.attention.prefill(.{
            .queries = state_module.view(
                &self.state.attn_query_bf16,
                @as(u64, first) * width * 2,
                @as(u64, rows) * width * 2,
            ).pointer,
            .gathered_k = self.state.gathered_key.pointer,
            .gathered_v = self.state.gathered_value.pointer,
            .gather_index = index.pointer,
            .positions = state_module.view(
                &self.state.positions,
                @as(u64, first) * 4,
                @as(u64, rows) * 4,
            ).pointer,
            .selection_mask = mask.pointer,
            .out = state_module.view(
                &self.state.attn_out,
                @as(u64, first) * width * 2,
                @as(u64, rows) * width * 2,
            ).pointer,
            .violations = self.state.violations.pointer,
            .rows = rows,
            .count = gathered.count,
            .tile_stride = tile_stride,
            // The lists sit behind the union in the buffer just uploaded, so a
            // block's list is `index + union.count`; with no lists the kernel
            // iterates the union's own order.
            .tile_slots = if (tile_stride > 0)
                index.pointer + @as(u64, gathered.count) * 4
            else
                null,
            .shapes = shapes,
        });
        return true;
    }

    /// Lays out the batch's per-m-tile key lists behind its union in
    /// `union_index`, and returns the launch's `tile_stride` - `0` when the
    /// lists do not fit the reservation, which leaves the blocks on the union's
    /// own order.
    ///
    /// Each list is the shared union's slots that **any** of the m-tile's
    /// sixteen rows marked, ascending, padded with `-1` to the widest tile. The
    /// padding names no key (`tile_key` is `-1` there, which the softmax scores
    /// `-inf`), so a narrow tile costs only the loop positions it cannot fill.
    fn tileLists(self: *Model, gathered: selection_union.Union, rows: u32) !u32 {
        assert(gathered.count > 0);
        assert(rows > 0);
        assert(rows <= attention.prefill_mma_rows);

        const tile_rows: u32 = attention.prefill_mma_tile_rows;
        const tiles: u32 = (rows + tile_rows - 1) / tile_rows;
        assert(tiles >= 1);
        assert(tiles <= attention.prefill_mma_tiles_max);
        assert(gathered.mask.len == @as(usize, rows) * gathered.stride);

        // Sizes first, and the fit decided before anything is written: the lists
        // and the union share one upload, so the layout is `count + tiles *
        // widest` entries of the reservation. Past it the batch keeps the union's
        // own order - a narrower launch, not a wider buffer (the reservation is a
        // constant the plan carries, and a deep-context union is the case that
        // reaches it).
        // The lists and the union share one upload, so the layout is
        // `count + tiles * widest` entries of the gather's reservation: what is
        // left of it after the union is the room the lists have.
        const room: u32 = @intCast(self.union_index.len - gathered.count);
        var widths: [attention.prefill_mma_tiles_max]u32 = undefined;
        var widest: u32 = 0;
        var tile: u32 = 0;
        while (tile < tiles) : (tile += 1) {
            const first = tile * tile_rows;
            const held = @min(tile_rows, rows - first);
            const width = selection_union.groupWidth(
                gathered.mask[@as(usize, first) * gathered.stride ..],
                held,
                gathered.stride,
                gathered.count,
            );
            assert(width > 0);
            assert(width <= gathered.count);
            widths[tile] = width;
            widest = @max(widest, width);
        }
        assert(widest > 0);
        if (@as(u64, widest) * tiles > room) return 0;

        // Emit the lists back to back behind the union, then re-lay them at
        // `widest` each.
        var base: u32 = gathered.count;
        tile = 0;
        while (tile < tiles) : (tile += 1) {
            const first = tile * tile_rows;
            const held = @min(tile_rows, rows - first);
            const written = selection_union.groupSlots(
                gathered.mask[@as(usize, first) * gathered.stride ..],
                held,
                gathered.stride,
                gathered.count,
                self.union_index[base..],
            );
            assert(written == widths[tile]);
            base += written;
        }
        assert(base <= self.union_index.len);

        // Re-lay at `widest` per tile. The lists were written ascending, so
        // moving from the last tile backwards cannot overwrite a list that has
        // not moved yet (`widest` is at least every width).
        var left = tiles;
        while (left > 0) {
            left -= 1;
            const width = widths[left];
            const source = self.union_index[base - width ..][0..width];
            base -= width;
            const target = self.union_index[gathered.count + left * widest ..][0..widest];
            std.mem.copyBackwards(i32, target[0..width], source);
            @memset(target[width..], -1);
        }
        assert(base == gathered.count);
        return widest;
    }

    /// Builds the batch's union - one gather every m-tile of the launch reads -
    /// or `null` when it is wider than the reservation, which is the case the
    /// caller answers with one row per launch.
    fn buildUnion(
        self: *Model,
        lists: []const i32,
        counts: []const u32,
        rows: u32,
        slots: u32,
    ) !?selection_union.Union {
        assert(rows > 0);
        assert(rows <= attention.prefill_mma_rows);
        assert(counts.len >= rows);

        const gathered = selection_union.build(
            lists,
            counts,
            rows,
            slots,
            self.union_seen,
            self.union_slot_of,
            self.union_index,
            self.union_mask,
        ) catch |err| switch (err) {
            error.UnionOverflow => return null,
            else => return err,
        };
        assert(gathered.count > 0);
        assert(gathered.count <= self.union_index.len);
        self.union_probe.add(
            @intCast(gathered.count),
            rows * slots,
        );
        self.union_probe.addMask(
            self.union_mask[0 .. @as(usize, rows) * gathered.stride],
            rows,
            gathered.count,
            gathered.stride,
        );
        return gathered;
    }

    /// One single-row prefill launch: gather this row's own selection and
    /// attend over it alone.
    /// Histogram of union widths, flushed at each indexed layer's first batch.
    /// Buckets are 1,024 slots wide - finer than the headroom question needs
    /// and coarse enough to keep the probe to a few hundred bytes of state.
    const UnionProbe = struct {
        checked: bool = false,
        enabled: bool = false,
        batches: u32 = 0,
        sum: u64 = 0,
        bound: u64 = 0,
        hist: [96]u32 = [_]u32{0} ** 96,
        layers: u32 = 0,
        /// Union width a group of 1, 2, 4, 8 and 16 rows actually touches: the
        /// arithmetic a finer row group could delete, which is a *reduction
        /// order* change and therefore a KLD arm.
        group_width: [5]u64 = [_]u64{0} ** 5,
        /// 16-key contraction steps and 64-key tiles of an m-tile whose sixteen
        /// rows select **no** key in them. These are the only deletions that
        /// keep every surviving key's MMA grouping, so they are the exact share.
        empty_steps: u64 = 0,
        empty_tiles: u64 = 0,
        steps_total: u64 = 0,
        tiles_total: u64 = 0,
        /// Rows and m-tiles the widths above were summed over, so each width
        /// divides by the number of **groups** that produced it.
        mask_rows: u64 = 0,
        mask_tiles: u64 = 0,

        fn begin(self: *UnionProbe) void {
            if (!self.checked) {
                self.checked = true;
                self.enabled = std.posix.getenv("INFERNO_UNION_PROBE") != null;
            }
        }

        /// Reads one batch's per-row bitmap and records what a finer row group
        /// would cost, and what can be deleted without regrouping anything.
        ///
        /// The widths are `union(group of g rows)` for g = 1, 2, 4, 8, 16. The
        /// engine scores its whole 64-key tile for all sixteen rows of an
        /// m-tile, so "width(16)" is the work a block pays and "width(1)" is the
        /// work the rows actually need; the ratio between them is the share of
        /// the kernel that is masked-out zeros.
        fn addMask(
            self: *UnionProbe,
            mask: []const u32,
            rows: u32,
            count: u32,
            stride: u32,
        ) void {
            if (!self.enabled) return;
            assert(rows > 0 and rows <= attention.prefill_mma_rows);
            assert(mask.len >= @as(usize, rows) * stride);
            assert(stride * 32 >= count);
            self.mask_rows += rows;
            self.mask_tiles += rows / attention.prefill_mma_tile_rows;
            const groups = [_]u32{ 1, 2, 4, 8, 16 };
            for (groups, 0..) |size, at| {
                if (rows % size != 0) continue;
                var total: u64 = 0;
                var first: u32 = 0;
                while (first < rows) : (first += size) {
                    var word: u32 = 0;
                    while (word < stride) : (word += 1) {
                        var bits: u32 = 0;
                        var row: u32 = 0;
                        while (row < size) : (row += 1) {
                            bits |= mask[@as(usize, first + row) * stride + word];
                        }
                        total += @popCount(bits);
                    }
                }
                self.group_width[at] += total;
            }
            // The deletions that keep every surviving key in its own MMA
            // grouping: a 16-key step or a 64-key tile that the m-tile's
            // sixteen rows select nothing in. Slot-major, so one OR per slot.
            var step_used = [_]u32{0} ** 160;
            var tile_used = [_]u32{0} ** 48;
            assert(count / 16 < step_used.len * 32);
            assert(count / 64 < tile_used.len * 32);
            var tile: u32 = 0;
            while (tile < rows / attention.prefill_mma_tile_rows) : (tile += 1) {
                @memset(&step_used, 0);
                @memset(&tile_used, 0);
                const first = tile * attention.prefill_mma_tile_rows;
                var slot: u32 = 0;
                while (slot < count) : (slot += 1) {
                    var used = false;
                    var row: u32 = 0;
                    while (row < attention.prefill_mma_tile_rows) : (row += 1) {
                        used = used or
                            ((mask[@as(usize, first + row) * stride + slot / 32] >>
                                @intCast(slot % 32)) & 1) != 0;
                    }
                    if (!used) continue;
                    step_used[(slot / 16) / 32] |= @as(u32, 1) << @intCast((slot / 16) % 32);
                    tile_used[(slot / 64) / 32] |= @as(u32, 1) << @intCast((slot / 64) % 32);
                }
                var word: u32 = 0;
                while (word < (count / 16 + 31) / 32) : (word += 1) {
                    self.empty_steps += @popCount(~step_used[word]);
                }
                word = 0;
                while (word < (count / 64 + 31) / 32) : (word += 1) {
                    self.empty_tiles += @popCount(~tile_used[word]);
                }
                self.steps_total += count / 16;
                self.tiles_total += count / 64;
            }
        }

        fn add(self: *UnionProbe, width: u32, bound: u32) void {
            if (!self.enabled) return;
            self.hist[@min(width / 1024, 95)] += 1;
            self.sum += width;
            self.bound += bound;
            self.batches += 1;
        }

        /// Print one line and reset, so each line is one indexed layer.
        fn flush(self: *UnionProbe) void {
            if (!self.enabled or self.batches == 0) {
                self.batches = 0;
                self.sum = 0;
                self.bound = 0;
                @memset(&self.hist, 0);
                return;
            }
            const bound_per_batch = self.bound / self.batches;
            const percentile = struct {
                fn at(hist: *const [96]u32, total: u32, num: u32, den: u32) u32 {
                    const target = (@as(u64, total) * num) / den;
                    var seen: u64 = 0;
                    for (hist, 0..) |count, bucket| {
                        seen += count;
                        if (seen >= target) return @as(u32, @intCast(bucket)) * 1024;
                    }
                    return 95 * 1024;
                }
            }.at;
            std.debug.print(
                "union-probe layer={d} batches={d} mean={d} p50={d} p90={d} disjoint={d} headroom={d:.1} percent\n",
                .{
                    self.layers,
                    self.batches,
                    self.sum / self.batches,
                    percentile(&self.hist, self.batches, 50, 100),
                    percentile(&self.hist, self.batches, 90, 100),
                    bound_per_batch,
                    if (bound_per_batch == 0) 0.0 else 100.0 * (1.0 - @as(f64, @floatFromInt(self.sum / self.batches)) /
                        @as(f64, @floatFromInt(bound_per_batch))),
                },
            );
            self.layers += 1;
            self.batches = 0;
            self.sum = 0;
            self.bound = 0;
            @memset(&self.hist, 0);
            // What a finer row group would cost: the union width a group of 1, 2,
            // 4, 8 or 16 rows touches, as a mean per m-tile of sixteen rows.
            const tiles = @max(self.mask_tiles, 1);
            std.debug.print(
                "union-width layer={d} selected={d} g1={d} g2={d} g4={d} g8={d} g16={d} keys a group touches\n",
                .{
                    self.layers - 1,
                    self.group_width[0] / @max(self.mask_rows, 1),
                    self.group_width[0] / (tiles * 16),
                    self.group_width[1] / (tiles * 8),
                    self.group_width[2] / (tiles * 4),
                    self.group_width[3] / (tiles * 2),
                    self.group_width[4] / tiles,
                },
            );
            std.debug.print(
                "union-delete layer={d} empty16keySteps={d}/{d} ({d:.1} percent) empty64keyTiles={d}/{d} ({d:.1} percent)\n",
                .{
                    self.layers - 1,
                    self.empty_steps,
                    self.steps_total,
                    percent(self.empty_steps, self.steps_total),
                    self.empty_tiles,
                    self.tiles_total,
                    percent(self.empty_tiles, self.tiles_total),
                },
            );
            self.group_width = [_]u64{0} ** 5;
            self.empty_steps = 0;
            self.empty_tiles = 0;
            self.steps_total = 0;
            self.tiles_total = 0;
            self.mask_rows = 0;
            self.mask_tiles = 0;
        }

        fn percent(part: u64, whole: u64) f64 {
            if (whole == 0) return 0.0;
            return 100.0 * @as(f64, @floatFromInt(part)) / @as(f64, @floatFromInt(whole));
        }
    };

    fn attendRow(
        self: *Model,
        row: u32,
        past: u32,
        cache: *const state_module.AttentionCache,
    ) !void {
        assert(row < self.state.tokens_max);
        assert(self.attentionShapes().slots() > 0);

        const head_dim: u32 = self.config.head_dim;
        const kv_dim: u32 = self.config.num_key_value_heads * head_dim;
        const width: u32 = self.config.num_attention_heads * head_dim;
        const slots: u32 = self.attentionShapes().slots();
        const visible: u32 = past + row + 1;
        const count = selectionCount(
            visible,
            self.config.indexer_compress_ratio,
            self.config.indexer_block_topk(),
        );
        assert(count > 0);
        assert(count <= slots);
        const index = state_module.view(
            &self.state.index_selected,
            @as(u64, row) * slots * 4,
            @as(u64, count) * 4,
        );
        try self.gatherRow(cache, index, count, kv_dim);
        try self.attention.prefill(.{
            .queries = state_module.view(
                &self.state.attn_query_bf16,
                @as(u64, row) * width * 2,
                @as(u64, width) * 2,
            ).pointer,
            .gathered_k = self.state.gathered_key.pointer,
            .gathered_v = self.state.gathered_value.pointer,
            .gather_index = index.pointer,
            .positions = state_module.view(
                &self.state.positions,
                @as(u64, row) * 4,
                4,
            ).pointer,
            .out = state_module.view(
                &self.state.attn_out,
                @as(u64, row) * width * 2,
                @as(u64, width) * 2,
            ).pointer,
            .violations = self.state.violations.pointer,
            .rows = 1,
            .count = count,
            .shapes = self.attentionShapes(),
        });
    }

    /// Gathers one row's selected keys and values into the shared gather
    /// buffers the row's prefill reads. The two launches share the attention
    /// queue with that prefill and with the next row's gather, which is what
    /// orders the overwrite after the last read.
    ///
    /// The gather copies rows of 16-bit elements and never converts one, so it
    /// is the same launch under either KV arm (`INFERNO_KV_FP16`); what the
    /// gather holds is whatever the cache holds, and the kernel that reads it is
    /// the one that has to know the dtype.
    fn gatherRow(
        self: *Model,
        cache: *const state_module.AttentionCache,
        index: cuda_context.DeviceBuffer,
        count: u32,
        kv_dim: u32,
    ) !void {
        assert(count > 0);
        assert(kv_dim > 0);
        assert(index.bytes >= @as(u64, count) * 4);

        // One launch for the row's keys and values: they share the selection
        // list, so the two gathers are one grid over the same index.
        try glue.launchGatherKeyValueBf16(
            &self.glue_kernels,
            self.attention.stream.handle,
            cache.key.pointer,
            cache.value.pointer,
            index.pointer,
            count,
            kv_dim,
            self.state.gathered_key.pointer,
            self.state.gathered_value.pointer,
        );
        assert(self.state.gathered_key.bytes >= @as(u64, count) * kv_dim * 2);
    }

    /// `attn_out * sigmoid(gate)`, then `o_proj` into `stream_out`.
    fn attentionOutput(
        self: *Model,
        tokens: u32,
        weights: *const load.AttentionWeights,
    ) !void {
        assert(tokens > 0);
        assert(weights.o_proj.rows == self.config.hidden_size);

        const width: u32 = self.config.num_attention_heads * self.config.head_dim;
        const elements: u32 = tokens * width;
        const source = state_module.view(
            &self.state.attn_out,
            0,
            @as(u64, elements) * 2,
        );
        const target = state_module.view(
            &self.state.attn_out_f32,
            0,
            @as(u64, elements) * 4,
        );
        try moe.launchConvertF32(
            &self.moe_kernels,
            &self.ple.stream,
            &source,
            elements,
            &target,
        );
        try glue.launchSigmoidMul(
            &self.glue_kernels,
            self.ple.stream.handle,
            target.pointer,
            self.state.attn_gate.pointer,
            self.state.attn_gated.pointer,
            elements,
        );
        try self.ple.project(.{
            .x = self.state.attn_gated.pointer,
            .weight = weights.o_proj.data.pointer,
            .out = self.state.stream_out.pointer,
            .rows = tokens,
            .in_features = width,
            .out_features = self.config.hidden_size,
        });
        assert(self.state.attn_gated.bytes >= @as(u64, elements) * 4);
    }

    /// The Gated DeltaNet block over `stream_in`, writing `stream_out`: one
    /// dispatch on the weight source. The fixture's f32 upload goes through the
    /// f32 matmul the PLE module carries; the checkpoint's BF16 views go
    /// through `gemv_bf16`, the kernel the real decode path reads them with.
    /// `stream_bf16_current` says `stream_bf16` already holds the bf16 of the
    /// block's f32 input, which is what the decode split of the mixer's `up`
    /// phase leaves behind (`mixedBf16Ready`); it is a precondition of the
    /// call, not a property of the shape, because a caller that uploads the
    /// block's input itself (`runLoadedBlock`) owes the cast.
    fn gdnBlock(
        self: *Model,
        index: u32,
        tokens: u32,
        recurrent_form: bool,
        stream_bf16_current: bool,
        inject_record: ?gemv.RowInjection,
    ) !void {
        assert(index < self.plan.layer_count);
        assert(tokens > 0);
        self.cost_family.setPhase(.gdn);
        // The fixture's blocks are f32 matmuls and never carry the tail.
        if (self.weights == .fixture) assert(inject_record == null);

        switch (self.weights) {
            .fixture => try self.gdnBlockFixture(index, tokens, recurrent_form),
            .loaded => |loaded| {
                const layer = loaded.layer(index) orelse
                    return error.LayerNotBound;
                try self.gdnBlockLoaded(
                    layer,
                    tokens,
                    recurrent_form,
                    stream_bf16_current,
                    inject_record,
                );
            },
        }
    }

    /// The block on the checkpoint's own bytes. The four input projections and
    /// the output projection are `gemv_bf16` over the bound BF16 views (no
    /// f32 weight copy); the conv, the decay and the gated norm read the four
    /// parameter vectors the loaded source widened to f32 once, at open.
    ///
    /// The projection products land where their consumer already reads them:
    /// `in_proj_qkv` straight into the BF16 conv input, `in_proj_z` straight
    /// into the BF16 gate, and only `in_proj_b`/`in_proj_a` — whose gates are
    /// f32 — pass through the one `gdn_stage_bf16` row buffer on their way to
    /// f32. `out_proj` writes this rank's rows of `stream_out`; the other ranks'
    /// rows are their own views of the same tensor (the peer gather is
    /// `Cluster.dense_slice`'s, not wired here).
    fn gdnBlockLoaded(
        self: *Model,
        layer: LoadedLayer,
        tokens: u32,
        recurrent_form: bool,
        stream_bf16_current: bool,
        inject_record: ?gemv.RowInjection,
    ) !void {
        assert(tokens > 0);
        assert(tokens <= self.state.tokens_max);
        assert(layer.index < self.plan.layer_count);
        // The injection tail writes the whole `hidden` row into the residual,
        // which is what `mixerBlockOutputIsBf16` means for the destination this
        // block's `out_proj` writes.
        if (inject_record != null) assert(self.mixerBlockOutputIsBf16(layer.index));

        var timer = try std.time.Timer.start();
        const config = &self.config;
        const heads: u32 = config.linear_num_value_heads;
        const k_heads: u32 = config.linear_num_key_heads;
        const k_head: u32 = config.linear_key_head_dim;
        const v_head: u32 = config.linear_value_head_dim;
        const hidden: u32 = config.hidden_size;
        const conv_dim: u32 = config.conv_dim();
        const value_dim: u32 = config.value_dim();
        assert(conv_dim == 2 * k_heads * k_head + heads * v_head);
        if (self.plan.layer(layer.index).kind != .linear_attention) {
            return error.LayerKind;
        } else {
            assert(self.plan.layer(layer.index).kind == .linear_attention);
        }
        const cache = &self.state.layers[layer.index].gdn.?;
        const params = layer.params;
        if (!params.isComplete()) {
            return error.ParameterNotBound;
        } else {
            assert(params.isComplete());
        }
        const conv_weight = params.conv.?;
        const norm_weight = params.norm.?;
        const a_log = params.a_log.?;
        const dt_bias = params.dt_bias.?;
        const qkv = layer.findKind(.in_proj_qkv) orelse
            return error.LayerNotBound;
        const z = layer.findKind(.in_proj_z) orelse return error.LayerNotBound;
        const b = layer.findKind(.in_proj_b) orelse return error.LayerNotBound;
        const a = layer.findKind(.in_proj_a) orelse return error.LayerNotBound;
        const out = layer.findTensor(.out_proj) orelse
            return error.LayerNotBound;
        out.matrix.check();
        assert(out.matrix.cols() == value_dim);
        assert(out.matrix.rows() <= hidden);
        assert(out.first_row + out.matrix.rows() <= hidden);
        assert(@as(u64, hidden) * bf16_bytes % 16 == 0);
        qkv.check();
        z.check();
        b.check();
        a.check();
        assert(qkv.cols() == hidden and z.cols() == hidden);
        assert(b.cols() == hidden and a.cols() == hidden);

        // The stream is f32 (the residual is f32); every projection reads
        // BF16, so the cast is once for the block - unless the mixer's `up`
        // phase wrote the bf16 word beside the f32 one (`mixedBf16Ready`).
        if (!stream_bf16_current) {
            try glue.launchCastF32Bf16(
                &self.glue_kernels,
                self.ple.stream.handle,
                self.state.stream_in.raw.pointer,
                self.state.stream_bf16.raw.pointer,
                tokens * hidden,
            );
        } else {
            assert(self.mixedBf16Ready(tokens));
        }
        // `in_proj_qkv` and `in_proj_z` read the same `stream_bf16` rows over the
        // same `k`, so the staged int8 tile's plane is quantised once for the two
        // (`projectGdnQkvZ`), and the decode step's one token runs them as one
        // paired rows launch (`projectGdnQkvZDecodePair`); the gates `b` and `a`
        // are the same shape and the load leaves their slots adjacent, so they
        // are one launch (`combineBf16Rows`).
        if (!try self.projectGdnQkvZ(qkv, z, tokens, conv_dim, value_dim)) {
            if (!try self.projectGdnQkvZDecodePair(
                qkv,
                z,
                tokens,
                conv_dim,
                value_dim,
            )) {
                try self.projectBf16Rows(qkv, tokens, &self.state.gdn_conv_in, conv_dim);
                try self.projectBf16Rows(z, tokens, &self.state.gdn_gate, value_dim);
            }
        }
        const combined = combineBf16Rows(a, b);
        if (combined) |gates| {
            try self.projectBf16Rows(gates, tokens, &self.state.gdn_stage_bf16, hidden);
        } else {
            try self.projectBf16Rows(a, tokens, &self.state.gdn_stage_bf16, hidden);
            try self.widenStage(tokens, heads, 0, &self.state.gdn_a);
            try self.projectBf16Rows(b, tokens, &self.state.gdn_stage_bf16, hidden);
            try self.widenStage(tokens, heads, 0, &self.state.gdn_b);
        }
        const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(k_head)));
        // **A decode step runs the prologue in one launch** when the two gates
        // came out of the combined projection: the bf16 rows that launch wrote
        // are what the gates kernel reads, so the two widens, the conv, the
        // prepare and the decay are one launch instead of five
        // (`glue.cu`'s `model_gdn_decode_prologue`).
        // **The verify's per-row restore points.** When a `k + 1`-row forward
        // is capturing them, both kernels write the state they hold at each row
        // boundary into this layer's slot: the recurrence
        // (`gdn_decode_reg_state_rows`) and the prologue's conv ring
        // (`model_gdn_decode_prologue_rows`). A round that rejects a draft
        // restores row `m` in place from them (`snapshot.RowPoints`) instead of
        // re-appending the rows that stood.
        var row_states = gdn.RowStateShadow{};
        var row_conv = glue.RowShadow{};
        if (self.row_capture) |points| {
            if (tokens > 1 and recurrent_form) {
                const slot = points.slotOf(layer.index) orelse
                    return error.LayerNotCached;
                row_states = .{
                    .base = points.region.pointer + slot.recurrent,
                    .stride_bytes = points.bytesPerRow(),
                };
                row_conv = .{
                    .base = points.region.pointer + slot.conv,
                    .stride_bytes = points.bytesPerRow(),
                };
            } else {
                assert(tokens == 1 or !recurrent_form);
            }
        } else {
            assert(row_states.base == 0 and row_conv.base == 0);
        }
        const prologue_fused = recurrent_form and combined != null and tokens == 1;
        if (prologue_fused) {
            assert(tokens == 1);
            assert(combined != null);
            try glue.launchGdnDecodePrologue(
                &self.glue_kernels,
                self.ple.stream.handle,
                .{
                    .conv_in = self.state.gdn_conv_in.pointer,
                    .conv_weight = conv_weight.pointer,
                    .conv_state = cache.conv.pointer,
                    .conv_out = self.state.gdn_conv_out.pointer,
                    .query = self.state.gdn_query.pointer,
                    .key = self.state.gdn_key.pointer,
                    .value = self.state.gdn_value.pointer,
                    // The load emits `in_proj_a` then `in_proj_b` into adjacent
                    // slots, so the combined launch's rows 0..heads-1 are `a`
                    // and the rest `b`.
                    .gate_a = self.state.gdn_stage_bf16.pointer,
                    .gate_b = self.state.gdn_stage_bf16.pointer + heads * bf16_bytes,
                    .a_log = a_log.pointer,
                    .dt_bias = dt_bias.pointer,
                    .beta = self.state.gdn_beta.pointer,
                    .decay = self.state.gdn_decay.pointer,
                },
                k_heads,
                heads,
                k_head,
                v_head,
                q_scale,
                config.rms_norm_eps,
            );
        } else if (recurrent_form and combined != null) {
            // **The same prologue over every row of a verify.** The one-token
            // form above is the decode step's; at `k + 1` rows the block took
            // the five launches the fused form replaced - two widens of the
            // gate projections, the conv, the prepare and the decay - 55
            // launches for rank 0's eleven GDN layers a forward. The rows form
            // keeps the fused launch's grid and arithmetic, looping the rows
            // inside each block because the conv's history ring is sequential
            // in the token. `hidden` is the gate rows' stride: the two gate
            // projections' accumulator row is `hidden` wide, as
            // `projectBf16Rows` wrote it.
            assert(tokens > 1);
            assert(recurrent_form);
            try glue.launchGdnDecodePrologueRows(
                &self.glue_kernels,
                self.ple.stream.handle,
                .{
                    .conv_in = self.state.gdn_conv_in.pointer,
                    .conv_weight = conv_weight.pointer,
                    .conv_state = cache.conv.pointer,
                    .conv_out = self.state.gdn_conv_out.pointer,
                    .query = self.state.gdn_query.pointer,
                    .key = self.state.gdn_key.pointer,
                    .value = self.state.gdn_value.pointer,
                    .gate_a = self.state.gdn_stage_bf16.pointer,
                    .gate_b = self.state.gdn_stage_bf16.pointer + heads * bf16_bytes,
                    .a_log = a_log.pointer,
                    .dt_bias = dt_bias.pointer,
                    .beta = self.state.gdn_beta.pointer,
                    .decay = self.state.gdn_decay.pointer,
                },
                tokens,
                hidden,
                k_heads,
                heads,
                k_head,
                v_head,
                q_scale,
                config.rms_norm_eps,
                row_conv,
            );
        } else {
            if (combined) |_| {
                // The widen the fused form does not need: the three separate
                // launches below read f32 gates.
                try self.widenStage(tokens, heads, 0, &self.state.gdn_a);
                try self.widenStage(tokens, heads, heads, &self.state.gdn_b);
            } else {
                assert(combined == null);
            }
            try gdn.launchConv(
                &self.gdn_kernels,
                self.ple.stream.handle,
                .{
                    .x = self.state.gdn_conv_in.pointer,
                    .weight = conv_weight.pointer,
                    .state = cache.conv.pointer,
                    .out = self.state.gdn_conv_out.pointer,
                },
                tokens,
                conv_dim,
            );
            try glue.launchGdnPrepare(
                &self.glue_kernels,
                self.ple.stream.handle,
                self.state.gdn_conv_out.pointer,
                self.state.gdn_query.pointer,
                self.state.gdn_key.pointer,
                self.state.gdn_value.pointer,
                tokens,
                k_heads,
                heads,
                k_head,
                v_head,
                q_scale,
                config.rms_norm_eps,
            );
            try glue.launchGdnDecay(
                &self.glue_kernels,
                self.ple.stream.handle,
                self.state.gdn_a.pointer,
                self.state.gdn_b.pointer,
                a_log.pointer,
                dt_bias.pointer,
                self.state.gdn_beta.pointer,
                self.state.gdn_decay.pointer,
                tokens,
                heads,
            );
        }
        const shape = gdn.DeltaShape{
            .tokens = tokens,
            .num_k_heads = k_heads,
            .num_v_heads = heads,
            .k_head = k_head,
            .v_head = v_head,
        };
        if (recurrent_form) {
            // One launch a row: `gdn_decode` keeps the head's state in place
            // and is a single-token kernel (`shape.tokens == 1`), so a
            // `k + 1`-row verify applies it `k + 1` times with the row views a
            // single-token step would have passed. That is what makes the
            // recurrence after the verify the recurrence after the `k + 1`
            // single-token steps, bit for bit - the identity the rollback and
            // the greedy-id gate rest on.
            try gdn.launchDecodeRows(
                &self.gdn_kernels,
                self.ple.stream.handle,
                .{
                    .query = self.state.gdn_query.pointer,
                    .key = self.state.gdn_key.pointer,
                    .value = self.state.gdn_value.pointer,
                    .beta = self.state.gdn_beta.pointer,
                    .decay = self.state.gdn_decay.pointer,
                    .state = cache.recurrent.pointer,
                    .gate = self.state.gdn_gate.pointer,
                    .norm_weight = norm_weight.pointer,
                    .out = self.state.gdn_core.pointer,
                },
                shape,
                config.rms_norm_eps,
                @intFromEnum(config.output_gate_type),
                row_states,
            );
        } else {
            try gdn.launchPrefill(
                &self.gdn_kernels,
                self.ple.stream.handle,
                .{
                    .query = self.state.gdn_query.pointer,
                    .key = self.state.gdn_key.pointer,
                    .value = self.state.gdn_value.pointer,
                    .beta = self.state.gdn_beta.pointer,
                    .decay = self.state.gdn_decay.pointer,
                    .state = cache.recurrent.pointer,
                    .out = self.state.gdn_core.pointer,
                },
                shape,
            );
            try gdn.launchGateNorm(
                &self.gdn_kernels,
                self.ple.stream.handle,
                .{
                    .values = self.state.gdn_core.pointer,
                    .gate = self.state.gdn_gate.pointer,
                    .weight = norm_weight.pointer,
                    .out = self.state.gdn_normed.pointer,
                },
                tokens * heads,
                v_head,
                config.rms_norm_eps,
                @intFromEnum(config.output_gate_type),
            );
        }
        // The normed row is BF16 already: the f32 `gdn_normed_f32` widening is
        // the fixture path's, because its out projection is the f32 matmul.
        const normed = if (recurrent_form)
            &self.state.gdn_core
        else
            &self.state.gdn_normed;
        // The out projection and the widen into the residual, over every token
        // in one launch each: the per-token form issued two launches per token
        // and re-read the 31.5 MB `out_proj` once per token. The tiled form
        // re-reads it once per `gemv.tile_tokens` tokens instead, and the
        // kernel family is the bound weight's tag.
        //
        // **A whole `out_proj` launches no widen.** The projection writes bf16
        // into `gdn_stage_bf16`, and the injection that consumes it reads that
        // bf16 row directly (`model_inject_bf16`) and leaves the f32 row
        // behind for the probes; the widen's only readers were those two.
        // A rank with a column slice of `out_proj` keeps the widen because
        // `gather_dense` completes the residual row in f32.
        try self.projectBf16Activations(
            out.matrix,
            normed,
            &self.state.gdn_stage_bf16,
            hidden,
            tokens,
            inject_record,
        );
        const block_is_bf16 = self.mixerBlockOutputIsBf16(layer.index);
        if (!block_is_bf16) {
            try moe.launchConvertF32Rows(
                &self.moe_kernels,
                &self.ple.stream,
                &self.state.gdn_stage_bf16,
                out.matrix.rows(),
                tokens,
                hidden,
                0,
                &self.state.stream_out,
                hidden,
                out.first_row,
            );
        } else {
            assert(out.matrix.rows() == hidden and out.first_row == 0);
        }
        if (self.cluster) |cluster| {
            // **A split `out_proj` is completed here.** The launch above wrote
            // this rank's `out.matrix.rows()` columns of every token's row at
            // `out.first_row`; under `DenseMode.tensor_parallel` that is a
            // quarter of the hidden stream and the residual cannot be built
            // from it. `gather_dense` copies the peers' bands in over P2P, in
            // place, and re-adds nothing: a row split's exchange is a concat,
            // so the completed row is the single-device row's own bytes.
            //
            // A whole `out_proj` (`dense_rows == hidden`, the replica and
            // expert-parallel shapes) writes every column itself and has
            // nothing to gather.
            if (cluster.dense_rows < hidden) {
                assert(!block_is_bf16);
                assert(cluster.dense_rows == out.matrix.rows());
                assert(out.first_row + out.matrix.rows() <= hidden);
                try cluster.gather_dense(
                    cluster.user,
                    &self.state.stream_out,
                    tokens,
                    hidden,
                );
            }
        }
        const lap = timer.lap();
        self.timings.attention_ns += lap;
        if (self.cost.enabled) self.cost.attention_ns[layer.index] += lap;
        assert(self.state.gdn_query.bytes > 0);
    }

    /// `weight` applied to `stream_bf16` over **every** token in one launch,
    /// the bf16 products written into `destination` `row_width` elements apart;
    /// `weight.rows` is the product width. The conv input and the gate are
    /// their own BF16 buffers; only b/a and the output projection need the one
    /// stage buffer.
    fn projectBf16Rows(
        self: *Model,
        weight: Weight,
        tokens: u32,
        destination: *const cuda_context.DeviceBuffer,
        row_width: u32,
    ) !void {
        assert(tokens > 0);
        assert(row_width > 0);
        assert(weight.cols() == self.config.hidden_size);
        assert(row_width >= weight.rows());
        assert(@as(u64, self.config.hidden_size) * bf16_bytes % 16 == 0);
        assert(@as(u64, row_width) * bf16_bytes % 16 == 0);
        assert(destination.bytes >= @as(u64, tokens) * row_width * bf16_bytes);
        weight.check();
        try self.projectBf16Activations(
            weight,
            &self.state.stream_bf16.raw,
            destination,
            row_width,
            tokens,
            null,
        );
    }

    /// `y = x @ weight^T` over `tokens` BF16 activation rows, each product
    /// written into a `row_width`-wide row of `destination`.
    ///
    /// **The kernel family is the tag's and the shape is the token count's.**
    /// A BF16 weight keeps the row-batched/tiled choice the dense path has
    /// always made (`launchBf16Rows`: tiled once the rows fill a tile); an E4M3
    /// weight makes the same choice on `gemv_fp8_rows` / `gemv_fp8_rows_tiled`,
    /// whose products are the same BF16 words.
    fn projectBf16Activations(
        self: *Model,
        weight: Weight,
        x: *const cuda_context.DeviceBuffer,
        destination: *const cuda_context.DeviceBuffer,
        row_width: u32,
        tokens: u32,
        inject_record: ?gemv.RowInjection,
    ) !void {
        assert(tokens > 0);
        assert(row_width >= weight.rows());
        assert(x.bytes >= @as(u64, tokens) * weight.cols() * bf16_bytes);
        assert(destination.bytes >= @as(u64, tokens) * row_width * bf16_bytes);
        weight.check();
        // Only the int8 row-batched kernel carries the residual-injection tail.
        if (weight != .q8) assert(inject_record == null);

        switch (weight) {
            .bf16 => |matrix| try launchBf16Rows(
                &self.gemv_kernels,
                &self.ple.stream,
                &matrix.data,
                x,
                destination,
                row_width,
                matrix.rows,
                matrix.cols,
                tokens,
            ),
            .fp8 => |matrix| {
                const shape = gemv.Shape{ .n = matrix.rows, .k = matrix.cols };
                // The tensor-core tile is the FFMA tile's product on the same
                // operands (I-133); it needs a whole number of 32-deep stages and
                // a filled 64-token tile, and anything else names the FFMA
                // launch rather than being silently rounded into one.
                const hmma = denseHmmaEnabled() and tokens >= gemv.hmma_tokens and
                    shape.k % gemv.hmma_stage_k == 0;
                if (hmma) {
                    assert(tokens >= gemv.hmma_tokens);
                    assert(shape.k % gemv.hmma_stage_k == 0);
                    try gemv.launchGemvFp8RowsHmma(
                        &self.gemv_kernels,
                        &self.ple.stream,
                        &matrix.codes,
                        &matrix.scales,
                        x,
                        null,
                        destination,
                        null,
                        row_width,
                        shape,
                        tokens,
                    );
                } else if (tokens >= gemv.tile_tokens) {
                    assert(tokens >= gemv.tile_tokens);
                    try gemv.launchGemvFp8RowsTiled(
                        &self.gemv_kernels,
                        &self.ple.stream,
                        &matrix.codes,
                        &matrix.scales,
                        x,
                        null,
                        destination,
                        null,
                        row_width,
                        shape,
                        tokens,
                    );
                } else {
                    assert(tokens < gemv.tile_tokens);
                    try gemv.launchGemvFp8Rows(
                        &self.gemv_kernels,
                        &self.ple.stream,
                        &matrix.codes,
                        &matrix.scales,
                        x,
                        null,
                        destination,
                        null,
                        row_width,
                        shape,
                        tokens,
                    );
                }
            },
            // The int8 block-scaled family makes the same row-count choice, and
            // since I-147 it has a tensor-core arm of its own
            // (`gemv_q8_rows_mma`): the same 64x64 tile over `Q8_1` activations
            // and into BF16 products, reached when `INFERNO_DENSE_INT8_MMA` is
            // on and the shape is a whole number of tiles. Below that it is the
            // FFMA tile, which is what the arm's numbers were measured on.
            .q8 => |matrix| {
                const shape = gemv.Shape{ .n = matrix.rows, .k = matrix.cols };
                // The **staged** arm first, and only where the arena's plane
                // reaches this matrix's contraction (`q8PlaneFits`). The claim is
                // sized at the deepest dense contraction, so every whitelisted
                // projection takes it; a deeper matrix keeps the inline tile
                // rather than overrunning the claim.
                if (denseInt8MmaStagedEnabled() and tokens >= gemv.q8_mma_tokens and
                    shape.n % gemv.q8_mma_rows == 0 and
                    shape.k % gemv.q8_mma_stage_k == 0 and
                    self.q8PlaneFits(shape, tokens))
                {
                    assert(inject_record == null);
                    try self.launchQ8Bf16Staged(
                        x,
                        &matrix.codes,
                        &matrix.scales,
                        destination,
                        shape,
                        tokens,
                        row_width,
                    );
                } else if (dense_int8.foldfreeEnabled()) {
                    // The per-row scale layout is the fold-free tile's alone; a
                    // shape it does not serve refuses rather than reading those
                    // scales as per-block ones.
                    std.debug.print(
                        "exec: q8 fold-free needs the staged mma tile (n {d}, " ++
                            "k {d}, tokens {d})\n",
                        .{ shape.n, shape.k, tokens },
                    );
                    return error.Q8FoldfreeNeedsTile;
                } else if (denseInt8MmaEnabled() and tokens >= gemv.q8_mma_tokens and
                    shape.n % gemv.q8_mma_rows == 0 and
                    shape.k % gemv.q8_mma_stage_k == 0)
                {
                    assert(tokens >= gemv.q8_mma_tokens);
                    assert(inject_record == null);
                    try gemv.launchGemvQ8RowsMma(
                        &self.gemv_kernels,
                        &self.ple.stream,
                        &matrix.codes,
                        &matrix.scales,
                        x,
                        null,
                        destination,
                        null,
                        row_width,
                        shape,
                        tokens,
                    );
                } else if (tokens > 1 and tokens <= gemv.shared_tokens_max and
                    self.decodeForm(tokens) and inject_record == null and
                    gemv.q8SmallTileServes(shape, tokens))
                {
                    // **The small-N int8 tile** (`INFERNO_Q8_ROWS_MMA`, default
                    // off) over the same rows the FFMA shared form below
                    // serves: one `m16n8k32` A-tile of 16 token rows and 16
                    // output rows a block, so the verify's 2..9 rows run the
                    // tensor pipe at their own shape instead of an FFMA decode.
                    // Its activation operand is `Q8_1`-quantised inside the tile,
                    // which is what the switch's KLD arm is owed for; the codes
                    // and the fold are the prefill tile's.
                    try gemv.launchGemvQ8RowsMmaSmall(
                        &self.gemv_kernels,
                        &self.ple.stream,
                        &matrix.codes,
                        &matrix.scales,
                        x,
                        destination,
                        row_width,
                        0,
                        shape,
                        tokens,
                    );
                } else if (tokens > 1 and tokens <= gemv.shared_tokens_max and
                    self.decodeForm(tokens) and inject_record == null)
                {
                    // **A `k + 1`-row verify's projections, the weight read
                    // once.** The row-batched kernel puts the row on
                    // `blockIdx.y`, so every row reads the whole weight again:
                    // the GDN block's three q8 projections (`in_proj_qkv`,
                    // `in_proj_z`, `out_proj`) are 154 MB a layer on rank 0 and
                    // measured 3.23 ms at four rows against 1.55 at one.
                    // `gemv_q8_rows_shared` stages the weight row once for the
                    // rows the verify has (`gemv_shared_tokens_max`), and a
                    // written row is the row-batched kernel's word. One row -
                    // the decode step - and every prefill window keep the
                    // launches they shipped.
                    try gemv.launchGemvQ8RowsShared(
                        &self.gemv_kernels,
                        &self.ple.stream,
                        &matrix.codes,
                        &matrix.scales,
                        x,
                        destination,
                        row_width,
                        0,
                        shape,
                        tokens,
                    );
                } else if (tokens >= gemv.tile_tokens) {
                    assert(tokens >= gemv.tile_tokens);
                    assert(inject_record == null);
                    try gemv.launchGemvQ8RowsTiled(
                        &self.gemv_kernels,
                        &self.ple.stream,
                        &matrix.codes,
                        &matrix.scales,
                        x,
                        null,
                        destination,
                        null,
                        row_width,
                        shape,
                        tokens,
                    );
                } else {
                    assert(tokens < gemv.tile_tokens);
                    try gemv.launchGemvQ8Rows(
                        &self.gemv_kernels,
                        &self.ple.stream,
                        &matrix.codes,
                        &matrix.scales,
                        x,
                        null,
                        destination,
                        null,
                        row_width,
                        shape,
                        tokens,
                        inject_record,
                    );
                }
            },
            // The hc8 format is the hyper mix matrices' alone: no bf16 row
            // product (the GDN gates, the attention projections) is bound to it.
            .hc8 => return error.WeightConverted,
        }
    }

    /// Widens `width` bf16 values of every `gdn_stage_bf16` row, starting at
    /// column `source_first`, into `target` (f32, one `width`-wide row per
    /// token) in one launch: the source rows are `hidden` wide and the target's
    /// are `width`, which is the whole reason the widen takes a stride instead of
    /// a count. `source_first` is the second gate of a concatenated pair - rows
    /// `heads..2 * heads - 1` of the one `in_proj_a`/`in_proj_b` product.
    fn widenStage(
        self: *Model,
        tokens: u32,
        width: u32,
        source_first: u32,
        target: *const cuda_context.DeviceBuffer,
    ) !void {
        assert(tokens > 0);
        assert(width > 0);
        assert(source_first + width <= self.config.hidden_size);
        assert(target.bytes >= @as(u64, tokens) * width * 4);
        try moe.launchConvertF32Rows(
            &self.moe_kernels,
            &self.ple.stream,
            &self.state.gdn_stage_bf16,
            width,
            tokens,
            self.config.hidden_size,
            source_first,
            target,
            width,
            0,
        );
    }

    /// `in_proj_qkv` and `in_proj_z` out of **one** activation plane, when both
    /// are `q8` weights the staged int8 tile serves; returns whether it did.
    ///
    /// Both projections read `stream_bf16` over the same `k = hidden` rows and
    /// the staged tile quantises the whole plane before its own reads, so
    /// `projectBf16Rows` twice quantised one buffer twice: 144 of a forward's
    /// quantiser launches - 0.109 ms a layer-slice, **-15.7 ms of Sigma**
    /// (`.agents/tasks/compute-gap.md` §3) - for no second answer.
    ///
    /// The hoist is byte-identical: the plane is the one `launchQ8Bf16Staged`
    /// would have written for either call, and both tiles read it in the order
    /// they read it before (`tools/bench/gemv_gdn_projections.cu`'s `ship` /
    /// `share` pair dump the same 77,594,624 bf16 words, md5
    /// `a5da58caee6052514aae96fb12115030` both). A pair the staged tile does not
    /// serve - a BF16 weight, or a shape at another token count - answers false
    /// and the caller runs the two projections it shipped.
    fn projectGdnQkvZ(
        self: *Model,
        qkv: Weight,
        z: Weight,
        tokens: u32,
        conv_dim: u32,
        value_dim: u32,
    ) !bool {
        assert(tokens > 0);
        assert(conv_dim > 0 and value_dim > 0);
        assert(self.config.hidden_size > 0);

        const qkv_matrix = switch (qkv) {
            .q8 => |matrix| matrix,
            .bf16, .fp8, .hc8 => return false,
        };
        const z_matrix = switch (z) {
            .q8 => |matrix| matrix,
            .bf16, .fp8, .hc8 => return false,
        };
        // One plane serves both only when both contract over the same `k`, which
        // is the whole premise: two different `k`s would be two quantisations.
        if (qkv_matrix.cols != z_matrix.cols) return false;
        if (!self.q8StagedTileServes(
            .{ .n = qkv_matrix.rows, .k = qkv_matrix.cols },
            tokens,
        ) or !self.q8StagedTileServes(
            .{ .n = z_matrix.rows, .k = z_matrix.cols },
            tokens,
        )) {
            return false;
        }
        const plane = try self.quantizeQ8PlaneBf16(
            &self.state.stream_bf16.raw,
            .{ .n = qkv_matrix.rows, .k = qkv_matrix.cols },
            tokens,
        );
        try self.projectQ8Bf16RowsPlane(
            qkv_matrix,
            plane,
            tokens,
            &self.state.gdn_conv_in,
            conv_dim,
        );
        try self.projectQ8Bf16RowsPlane(
            z_matrix,
            plane,
            tokens,
            &self.state.gdn_gate,
            value_dim,
        );
        return true;
    }

    /// `in_proj_qkv` and `in_proj_z` as **one paired decode launch**: the two
    /// Q8 matrices read the same `stream_bf16` row over the same `k` and
    /// nothing orders one against the other, so the decode step (`tokens ==
    /// 1`) runs them in one `gemv_q8_pair_rows` launch instead of two
    /// `gemv_q8_rows` launches (grids 320 and 192 blocks at the model's
    /// 10,240 and 6,144 rows).
    ///
    /// The paired launch is those two grids side by side and runs the single
    /// launch's row body on each block of its own matrix
    /// (`gemv.zig`'s `launchGemvQ8PairRows`), so every word is the word the two
    /// launches wrote. A shape that is not the q8 pair - a BF16 weight, a
    /// differing `k`, more than one token - answers false and the caller runs
    /// the two projections it shipped.
    fn projectGdnQkvZDecodePair(
        self: *Model,
        qkv: Weight,
        z: Weight,
        tokens: u32,
        conv_dim: u32,
        value_dim: u32,
    ) !bool {
        assert(tokens > 0);
        assert(conv_dim > 0 and value_dim > 0);
        assert(self.config.hidden_size > 0);

        if (tokens != 1) return false;
        const qkv_matrix = switch (qkv) {
            .q8 => |matrix| matrix,
            .bf16, .fp8, .hc8 => return false,
        };
        const z_matrix = switch (z) {
            .q8 => |matrix| matrix,
            .bf16, .fp8, .hc8 => return false,
        };
        // One activation row serves both, so the contractions are one `k`.
        if (qkv_matrix.cols != z_matrix.cols) return false;
        if (qkv_matrix.rows > conv_dim or z_matrix.rows > value_dim) return false;
        assert(qkv_matrix.cols == z_matrix.cols);
        assert(qkv_matrix.cols == self.config.hidden_size);
        try gemv.launchGemvQ8PairRows(
            &self.gemv_kernels,
            &self.ple.stream,
            &qkv_matrix.codes,
            &qkv_matrix.scales,
            &self.state.gdn_conv_in,
            &z_matrix.codes,
            &z_matrix.scales,
            &self.state.gdn_gate,
            &self.state.stream_bf16.raw,
            .{ .n = qkv_matrix.rows, .k = qkv_matrix.cols },
            .{ .n = z_matrix.rows, .k = z_matrix.cols },
        );
        return true;
    }

    /// One `q8` weight's BF16 product out of a plane the caller already
    /// quantised: `launchQ8Bf16Staged`'s tile, argument for argument, with the
    /// quantise left to the caller that shares its plane with a second tile.
    fn projectQ8Bf16RowsPlane(
        self: *Model,
        matrix: Q8Matrix,
        plane: Q8Plane,
        tokens: u32,
        destination: *const cuda_context.DeviceBuffer,
        row_width: u32,
    ) !void {
        assert(tokens >= gemv.q8_mma_tokens);
        assert(row_width >= matrix.rows);
        assert(destination.bytes >= @as(u64, tokens) * row_width * bf16_bytes);
        matrix.check();

        try gemv.launchGemvQ8RowsMmaStaged(
            &self.gemv_kernels,
            &self.ple.stream,
            &matrix.codes,
            &matrix.scales,
            &plane.codes,
            &plane.scales,
            destination,
            null,
            row_width,
            .{ .n = matrix.rows, .k = matrix.cols },
            tokens,
        );
    }

    /// The fixture's block: f32 projections through the f32 matmul.
    fn gdnBlockFixture(
        self: *Model,
        index: u32,
        tokens: u32,
        recurrent_form: bool,
    ) !void {
        assert(index < self.plan.layer_count);
        assert(tokens > 0);

        var timer = try std.time.Timer.start();
        const weights = &self.fixture().layers[index].gdn.?;
        const cache = &self.state.layers[index].gdn.?;
        const config = &self.config;
        const heads: u32 = config.linear_num_value_heads;
        const k_heads: u32 = config.linear_num_key_heads;
        const k_head: u32 = config.linear_key_head_dim;
        const v_head: u32 = config.linear_value_head_dim;
        const conv_dim: u32 = config.conv_dim();
        const value_dim: u32 = config.value_dim();

        try self.project(&self.state.stream_in.raw, weights.in_proj_qkv, &self.state.gdn_qkv, tokens);
        try self.project(&self.state.stream_in.raw, weights.in_proj_z, &self.state.gdn_z, tokens);
        try self.project(&self.state.stream_in.raw, weights.in_proj_b, &self.state.gdn_b, tokens);
        try self.project(&self.state.stream_in.raw, weights.in_proj_a, &self.state.gdn_a, tokens);
        try glue.launchCastF32Bf16(
            &self.glue_kernels,
            self.ple.stream.handle,
            self.state.gdn_qkv.pointer,
            self.state.gdn_conv_in.pointer,
            tokens * conv_dim,
        );
        try gdn.launchConv(
            &self.gdn_kernels,
            self.ple.stream.handle,
            .{
                .x = self.state.gdn_conv_in.pointer,
                .weight = weights.conv.pointer,
                .state = cache.conv.pointer,
                .out = self.state.gdn_conv_out.pointer,
            },
            tokens,
            conv_dim,
        );
        const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(k_head)));
        try glue.launchGdnPrepare(
            &self.glue_kernels,
            self.ple.stream.handle,
            self.state.gdn_conv_out.pointer,
            self.state.gdn_query.pointer,
            self.state.gdn_key.pointer,
            self.state.gdn_value.pointer,
            tokens,
            k_heads,
            heads,
            k_head,
            v_head,
            q_scale,
            config.rms_norm_eps,
        );
        try glue.launchGdnDecay(
            &self.glue_kernels,
            self.ple.stream.handle,
            self.state.gdn_a.pointer,
            self.state.gdn_b.pointer,
            weights.a_log.pointer,
            weights.dt_bias.pointer,
            self.state.gdn_beta.pointer,
            self.state.gdn_decay.pointer,
            tokens,
            heads,
        );
        try glue.launchCastF32Bf16(
            &self.glue_kernels,
            self.ple.stream.handle,
            self.state.gdn_z.pointer,
            self.state.gdn_gate.pointer,
            tokens * value_dim,
        );
        const shape = gdn.DeltaShape{
            .tokens = tokens,
            .num_k_heads = k_heads,
            .num_v_heads = heads,
            .k_head = k_head,
            .v_head = v_head,
        };
        if (recurrent_form) {
            try gdn.launchDecodeRows(
                &self.gdn_kernels,
                self.ple.stream.handle,
                .{
                    .query = self.state.gdn_query.pointer,
                    .key = self.state.gdn_key.pointer,
                    .value = self.state.gdn_value.pointer,
                    .beta = self.state.gdn_beta.pointer,
                    .decay = self.state.gdn_decay.pointer,
                    .state = cache.recurrent.pointer,
                    .gate = self.state.gdn_gate.pointer,
                    .norm_weight = weights.norm.pointer,
                    .out = self.state.gdn_core.pointer,
                },
                shape,
                config.rms_norm_eps,
                @intFromEnum(config.output_gate_type),
                .{},
            );
        } else {
            try gdn.launchPrefill(
                &self.gdn_kernels,
                self.ple.stream.handle,
                .{
                    .query = self.state.gdn_query.pointer,
                    .key = self.state.gdn_key.pointer,
                    .value = self.state.gdn_value.pointer,
                    .beta = self.state.gdn_beta.pointer,
                    .decay = self.state.gdn_decay.pointer,
                    .state = cache.recurrent.pointer,
                    .out = self.state.gdn_core.pointer,
                },
                shape,
            );
            try gdn.launchGateNorm(
                &self.gdn_kernels,
                self.ple.stream.handle,
                .{
                    .values = self.state.gdn_core.pointer,
                    .gate = self.state.gdn_gate.pointer,
                    .weight = weights.norm.pointer,
                    .out = self.state.gdn_normed.pointer,
                },
                tokens * heads,
                v_head,
                config.rms_norm_eps,
                @intFromEnum(config.output_gate_type),
            );
        }
        const normed = if (recurrent_form)
            &self.state.gdn_core
        else
            &self.state.gdn_normed;
        const source = state_module.view(
            normed,
            0,
            @as(u64, tokens) * value_dim * 2,
        );
        const target = state_module.view(
            &self.state.gdn_normed_f32,
            0,
            @as(u64, tokens) * value_dim * 4,
        );
        try moe.launchConvertF32(
            &self.moe_kernels,
            &self.ple.stream,
            &source,
            tokens * value_dim,
            &target,
        );
        // A **split** `out_proj` is the only one that gathers. `dense_rows ==
        // hidden` is the whole tensor - the replica and expert-parallel
        // deployments - and there the single-device projection below is the
        // whole answer; running it through `dense_slice` and a gather would
        // copy an activation to itself through a buffer sized for a quarter of
        // it.
        const dense_split = if (self.cluster) |cluster|
            cluster.dense_rows < config.hidden_size
        else
            false;
        if (dense_split) {
            const cluster = self.cluster.?;
            // Column parallel: this rank computes its output rows over the
            // full contraction, then the peers' rows are gathered in. The
            // gathered stream feeds the residual add, so nothing downstream
            // re-projects it and no compute is duplicated here (see
            // `Cluster`'s note on the shared expert, where one is).
            assert(cluster.dense_rows > 0);
            assert(config.hidden_size % cluster.dense_rows == 0);
            assert(cluster.dense_first + cluster.dense_rows <= config.hidden_size);
            const sliced = load.Matrix{
                .data = state_module.view(
                    &weights.out_proj.data,
                    @as(u64, cluster.dense_first) * value_dim * 4,
                    @as(u64, cluster.dense_rows) * value_dim * 4,
                ),
                .rows = cluster.dense_rows,
                .cols = value_dim,
            };
            try self.project(&target, sliced, &cluster.dense_slice, tokens);
            try cluster.gather_dense(
                cluster.user,
                &self.state.stream_out,
                tokens,
                config.hidden_size,
            );
        } else {
            try self.ple.project(.{
                .x = target.pointer,
                .weight = weights.out_proj.data.pointer,
                .out = self.state.stream_out.pointer,
                .rows = tokens,
                .in_features = value_dim,
                .out_features = config.hidden_size,
            });
        }
        const lap = timer.lap();
        self.timings.attention_ns += lap;
        if (self.cost.enabled) self.cost.attention_ns[index] += lap;
        assert(self.state.gdn_query.bytes >= @as(u64, tokens) * k_heads * k_head * 4);
    }

    /// The attention kernel's shape set, from the tiny config.
    fn attentionShapes(self: *const Model) attention.Shapes {
        assert(self.config.head_dim > 0);
        assert(self.config.indexer_head_dim > 0);

        return attention.shapesOf(self.config);
    }

    /// DIAGNOSTIC (temporary): runs three full forwards from a reset, keeping
    /// the residual stream after every phase and the logits, and prints how
    /// far consecutive runs drifted at each phase.
    pub fn diagnoseReproducibility(self: *Model, ids: []const i64) !void {
        assert(ids.len > 0);
        assert(self.plan.layer_count > 0);

        const tokens: u32 = @intCast(ids.len);
        const phases: usize = self.plan.layer_count + 2;
        const width: usize = tokens * self.config.hyper_size();
        const mixed_length: usize = tokens * self.config.hidden_size;
        const logits_length: usize = tokens * self.config.vocab_size;
        // The determinism walk reads every row of the head's output, so it is
        // one chunk inside the logits window or it is not a walk of this shape.
        assert(tokens <= forward_arena.logits_rows);
        const rounds: usize = 3;
        assert(logits_length <= width);
        const host = try self.allocator.alloc(f32, rounds * phases * width);
        defer self.allocator.free(host);

        for (0..rounds) |round| {
            try self.reset();
            try self.loadEmbedding(ids, tokens);
            try self.uploadPositions(tokens, 0);
            for (0..self.plan.layer_count) |index| {
                _ = try self.forwardLayer(
                    @intCast(index),
                    ids,
                    tokens,
                    0,
                    false,
                    false,
                );
                const sink = host[(round * phases + index) * width ..][0..width];
                try self.state.downloadF32(&self.state.hyper, sink);
            }
            try self.forwardMixer(tokens);
            const mixed = state_module.view(
                &self.state.mixed,
                0,
                @as(u64, mixed_length) * 4,
            );
            const mixed_sink = host[(round * phases + self.plan.layer_count) * width ..][0..mixed_length];
            try self.state.downloadF32(&mixed, mixed_sink);
            try self.forwardHead(tokens);
            const head_sink = host[(round * phases + phases - 1) * width ..][0..logits_length];
            try self.state.downloadF32(&self.state.logits, head_sink);
        }
        for (1..rounds) |round| {
            for (0..phases) |phase| {
                const first = host[((round - 1) * phases + phase) * width ..][0..width];
                const second = host[(round * phases + phase) * width ..][0..width];
                var max_abs: f64 = 0.0;
                var differing: usize = 0;
                for (second, first) |value, reference| {
                    const delta = @abs(@as(f64, value) - @as(f64, reference));
                    max_abs = @max(max_abs, delta);
                    if (@as(u32, @bitCast(value)) != @as(u32, @bitCast(reference))) {
                        differing += 1;
                    } else {
                        assert(@as(u32, @bitCast(value)) == @as(u32, @bitCast(reference)));
                    }
                }
                std.debug.print(
                    "DIAG round {d} phase {d}: max_abs {e:.3} differing {d}\n",
                    .{ round, phase, max_abs, differing },
                );
            }
        }
        assert(phases == self.plan.layer_count + 2);
    }
};

/// How many tokens one row's indexer selection lists.
///
/// The indexer keeps `min(blocks, block_topk)` complete blocks plus the
/// incomplete trailing block, which is the prefix of `selected` it writes; the
/// rest of the slot list stays at its -1 fill and must not be gathered.
/// Whether the router selected `expert` for one of this forward's tokens.
fn selectedExpert(selected: []const u32, expert: u32) bool {
    assert(selected.len > 0);
    assert(expert < std.math.maxInt(u32));

    for (selected) |candidate| {
        if (candidate == expert) {
            return true;
        } else {
            assert(candidate != expert);
        }
    }
    return false;
}

/// Whether `pointer` addresses storage inside `self`.
///
/// The self-containment assertion of I-032: a pointer stored in a struct to one
/// of the struct's own fields must lie inside the storage the owner was
/// initialised in. A by-value return makes it point into a dead frame.
fn inRange(self: *const Model, pointer: anytype) bool {
    assert(@intFromPtr(self) != 0);
    assert(@sizeOf(Model) > 0);

    const start = @intFromPtr(self);
    const address = @intFromPtr(pointer);
    return address >= start and address < start + @sizeOf(Model);
}

/// How many tokens one row's indexer selection lists.
pub fn selectionCount(visible: u32, ratio: u32, block_topk: u32) u32 {
    assert(visible > 0);
    assert(ratio > 0);
    assert(block_topk > 0);

    const blocks = visible / ratio;
    const tail = visible - blocks * ratio;
    assert(tail < ratio);
    const kept = @min(blocks, block_topk);
    return kept * ratio + tail;
}

/// Whether every query row of the batch whose last row sees `visible` tokens
/// selects the whole prefix it can see, so that the last row's selection list
/// contains every earlier row's and one causal-masked launch over it is exact
/// QSA for the lot.
///
/// `indexer_expand` keeps `min(complete, block_topk)` blocks and every complete
/// block's `ratio` tokens plus the tail, so the selection is the full prefix
/// exactly while the completed block count is inside `block_topk`. Past that the
/// indexer drops blocks by score, two rows of one batch select different sets,
/// and the batch needs a union gather with a per-row bitmap the engine does not
/// build (see I-081).
pub fn selectionsNest(visible: u32, ratio: u32, block_topk: u32) bool {
    assert(visible > 0);
    assert(ratio > 0);
    assert(block_topk > 0);

    return visible / ratio <= block_topk;
}

/// Whether a prefill batch past the nesting window shares the **union** of its
/// rows' selections (`attendUnion`) instead of one launch per row.
///
/// `INFERNO_PREFILL_UNION=0` leaves the per-row fallback in place — the
/// arithmetic `attend` ran before I-083 — and anything else, including unset,
/// keeps the union on. That is the only reason this switch exists: the union is
/// bit-identical to the per-row path, so the question left open is what it
/// *costs* (a host round trip per batch), and a cost has to have a control side.
/// Read once per `attend`, like the other measurement switches in this file.
pub fn unionPrefillEnabled() bool {
    const value = std.posix.getenv("INFERNO_PREFILL_UNION") orelse "1";
    if (std.mem.eql(u8, value, "0")) {
        assert(value.len == 1);
        return false;
    } else {
        assert(value.len == 0 or !std.mem.eql(u8, value, "0"));
        return true;
    }
}

/// `INFERNO_QSA_ATTN_ROWS=1` routes a decode-form step of two or more rows (a
/// `k + 1`-row verify) through the rows kernel (`attn_prefill_rows`) instead of
/// one `attn_prefill_row` launch per row. Unset is the per-row launch.
///
/// **Arithmetic change, hence a switch and not the default.** The rows kernel is
/// the prefill form: the MMA tile (fp16 P, MMA accumulation order, tiled
/// softmax) where the per-row launch streams an f32 softmax one key at a time —
/// so the two do not agree word for word, and the arm owes a paired KLD leg
/// (rule 20) before it can be the default. Read once per `attend`, like the
/// other measurement switches in this file.
pub fn qsaAttnRowsEnabled() bool {
    const value = std.posix.getenv("INFERNO_QSA_ATTN_ROWS") orelse "0";
    assert(value.len > 0);
    if (std.mem.eql(u8, value, "0")) {
        assert(value.len == 1);
        return false;
    } else {
        assert(!std.mem.eql(u8, value, "0"));
        return true;
    }
}

/// Runs the guard's walk as `forwardLayerWalk` runs it — one reduction per
/// layer in scope, into the device mask, then one readback — over `source`, and
/// returns the layer the refusal named, or null when every layer scanned finite.
///
/// `poisoned` is scanned at `poisoned_layer` instead of `source`, which is how
/// the test puts a non-finite value in *one* layer's residual: the walk has no
/// hook to poison a layer mid-flight, and the residual's shape is the only
/// thing the reduction knows about the layer that wrote it.
fn guardWalkOver(
    model: *Model,
    tokens: u32,
    source: cuda_context.DeviceBuffer,
    poisoned_layer: ?u32,
    poisoned: cuda_context.DeviceBuffer,
) !?u32 {
    assert(tokens > 0);

    model.check_layers = true;
    try model.beginFiniteness();
    const scope = model.state.scope;
    var owned: [placement.layer_count]u32 = undefined;
    for (scope.layers(&owned)) |index| {
        const scan = if (poisoned_layer) |layer|
            (if (layer == index) poisoned else source)
        else
            source;
        try model.recordLayerFiniteness(@intCast(index), tokens, scan);
    }
    model.finishFiniteness() catch |err| switch (err) {
        error.NonFiniteLayer => {},
        else => return err,
    };
    return model.firstNonFiniteLayer();
}

test "the finiteness guard refuses the walk that scanned a non-finite layer, and names it" {
    const allocator = std.testing.allocator;
    var model: Model = undefined;
    try model.init(allocator);
    defer model.deinit();
    defer model.check_layers = false;

    // 0. The real walk with the guard on: every layer in scope finite, which is
    //    the mask the callers' `0xffff...` assertions read. This is the
    //    end-to-end half — four real layers, four reductions, one readback.
    const ids = [_]i64{ 5, 9, 13, 17 };
    try model.reset();
    model.check_layers = true;
    try model.forward(ids[0..]);
    try std.testing.expectEqual(model.scopeMask(), model.layer_finite);
    try std.testing.expectEqual(@as(?u32, null), model.firstNonFiniteLayer());

    const tokens: u32 = 3;
    const width = model.config.hyper_size();
    const values: usize = @as(usize, tokens) * width;
    assert(values > 4);

    // A residual of the shape the walk scans, and a copy with one NaN in it.
    const finite = try allocator.alloc(f32, values);
    defer allocator.free(finite);
    for (finite, 0..) |*value, at| {
        value.* = @as(f32, @floatFromInt(at % 7)) / 4.0 - 0.75;
    }
    const poisoned = try allocator.dupe(f32, finite);
    defer allocator.free(poisoned);
    poisoned[values / 2] = std.math.nan(f32);

    const finite_source = try cuda_context.DeviceBuffer.allocate(
        state_module.allocationBytes(@as(u64, values) * @sizeOf(f32)),
    );
    defer finite_source.free();
    const poisoned_source = try cuda_context.DeviceBuffer.allocate(
        state_module.allocationBytes(@as(u64, values) * @sizeOf(f32)),
    );
    defer poisoned_source.free();
    try model.state.uploadF32(&finite_source, finite);
    try model.state.uploadF32(&poisoned_source, poisoned);

    const scope = model.state.scope;
    assert(scope.count() >= 3);
    var owned: [placement.layer_count]u32 = undefined;
    const walk = scope.layers(&owned);
    // A layer in the middle: the first layer would not tell "the layer that
    // scanned the poison" from "the first layer", and the last one from "the
    // last layer".
    const poisoned_layer: u32 = walk[2];

    // 1. Every layer scans a finite residual: no refusal, every bit set.
    try std.testing.expectEqual(
        @as(?u32, null),
        try guardWalkOver(&model, tokens, finite_source, null, poisoned_source),
    );
    try std.testing.expectEqual(model.scopeMask(), model.layer_finite);

    // 2. One layer scans the poisoned residual: the walk refuses, and the layer
    //    it names is that one — not the first, not the last.
    try std.testing.expectEqual(
        @as(?u32, poisoned_layer),
        try guardWalkOver(
            &model,
            tokens,
            finite_source,
            poisoned_layer,
            poisoned_source,
        ),
    );
    try std.testing.expectEqual(
        model.scopeMask() & ~(@as(u64, 1) << @intCast(poisoned_layer)),
        model.layer_finite,
    );

    // 3. Non-vacuity, in the form the issue allows — "point it at another
    //    buffer": the identical walk, with the reduction handed a finite
    //    residual instead, does not refuse. So case 2 is a statement about the
    //    buffer the reduction scanned, and it would fail if the reduction
    //    reported what it was not given (or reported nothing at all).
    try std.testing.expectEqual(
        @as(?u32, null),
        try guardWalkOver(
            &model,
            tokens,
            finite_source,
            poisoned_layer,
            finite_source,
        ),
    );
    try std.testing.expectEqual(model.scopeMask(), model.layer_finite);
}

test "route matching counts a predicted expert once per token" {
    const predicted = [_]u32{ 1, 2, 3, 4 };
    // Token 0 predicts {1,2} and the route is {1,2}: both match. Token 1
    // predicts {3,4} against {4,5}: one match. Three of four entries.
    try std.testing.expectEqual(
        @as(u32, 3),
        Model.routeMatches(&predicted, &[_]u32{ 2, 1, 4, 5 }, 2),
    );
    // Disjoint routes are a zero, not a silent pass.
    try std.testing.expectEqual(
        @as(u32, 0),
        Model.routeMatches(&predicted, &[_]u32{ 5, 6, 7, 8 }, 2),
    );
    // Every predicted entry matches when the routes are the same.
    try std.testing.expectEqual(
        @as(u32, 4),
        Model.routeMatches(&predicted, &predicted, 2),
    );
    // A repeated actual entry does not count the same predicted copy twice.
    try std.testing.expectEqual(
        @as(u32, 2),
        Model.routeMatches(&predicted, &[_]u32{ 2, 2, 4, 4 }, 2),
    );
}

test "a route bitset counts each expert once" {
    var bits: [route_experts_max / 32]u32 = @splat(0);
    setRouteBit(&bits, 5);
    setRouteBit(&bits, 5);
    setRouteBit(&bits, 511);
    try std.testing.expect(hasRouteBit(&bits, 5));
    try std.testing.expect(hasRouteBit(&bits, 511));
    try std.testing.expect(!hasRouteBit(&bits, 6));
    try std.testing.expectEqual(@as(u32, 2), countRouteBits(&bits));
}

test "a prefill batch shares one gather exactly while no block is dropped" {
    // The checkpoint's indexer: `compress_ratio` 4 and a 512-block top-k, so a
    // row selects the whole prefix up to 2051 tokens and starts dropping blocks
    // at 2052. The last row of a batch is the widest window it holds, so this
    // one predicate is the whole batch's.
    const ratio: u32 = 4;
    const block_topk: u32 = 512;
    try std.testing.expect(selectionsNest(4 * block_topk, ratio, block_topk));
    try std.testing.expect(selectionsNest(
        4 * block_topk + ratio - 1,
        ratio,
        block_topk,
    ));
    try std.testing.expect(!selectionsNest(
        4 * block_topk + ratio,
        ratio,
        block_topk,
    ));
    // Inside the window the count is the whole prefix, which is what makes the
    // last row's selection list contain every earlier row's.
    for ([_]u32{ 1, 4, 224, 2048, 4 * block_topk + ratio - 1 }) |visible| {
        try std.testing.expectEqual(
            visible,
            selectionCount(visible, ratio, block_topk),
        );
    }
    // The boundary is a real one: outside it the count saturates below
    // the prefix, so two rows of one batch select different sets.
    try std.testing.expect(
        selectionCount(4 * block_topk + ratio, ratio, block_topk) <
            4 * block_topk + ratio,
    );

    // A batch of 16 rows from token zero of a 448-token chunk nests all the way
    // to the chunk's last row, which is the measured case.
    try std.testing.expect(selectionsNest(448, ratio, block_topk));
    // The same chunk appended at 1,792 tokens crosses the window: its first 16
    // groups nest and the rest fall back to one row per launch.
    try std.testing.expect(selectionsNest(1792 + 256, ratio, block_topk));
    try std.testing.expect(!selectionsNest(1792 + 272, ratio, block_topk));

    // `unionListsFirst` names the row the selection-list download starts at.
    // A decode-form step never enters the union loop - every row is its own
    // `attendRow`, reading the list on the device - so it asks for no lists.
    // The prefill loop's boundary test alone cannot say that: at one row
    // `batch > 1` is false, so it names row 0 and the decode step paid a D2H
    // copy and synchronise per indexed layer for a list nothing read.
    try std.testing.expectEqual(
        @as(u32, 1),
        Model.unionListsFirst(1, 0, ratio, block_topk, true),
    );
    try std.testing.expectEqual(
        @as(u32, 9),
        Model.unionListsFirst(9, 4 * block_topk + 7, ratio, block_topk, true),
    );
    try std.testing.expectEqual(
        @as(u32, 0),
        Model.unionListsFirst(1, 0, ratio, block_topk, false),
    );
    // A prefill chunk whose batches all nest downloads nothing; the first
    // batch past the nesting window starts the download at its own row.
    try std.testing.expectEqual(
        @as(u32, 16),
        Model.unionListsFirst(16, 0, ratio, block_topk, false),
    );
    try std.testing.expectEqual(
        @as(u32, 0),
        Model.unionListsFirst(16, 4 * block_topk + ratio - 16, ratio, block_topk, false),
    );
}

test "the four head bands' pairs reduce to the whole row's argmax across band boundaries" {
    // The whole-head argmax of a logits row, under the same strict order
    // `ew_outranks` applies: the larger value wins, an exact tie goes to the
    // lower vocabulary index.
    const Argmax = struct {
        fn of(row: []const f32) HeadBandPair {
            var best = HeadBandPair{ .value = row[0], .index = 0 };
            for (row[1..], 1..) |value, index| {
                const candidate = HeadBandPair{
                    .value = value,
                    .index = @intCast(index),
                };
                if (bandPairOutranks(candidate, best)) best = candidate;
            }
            return best;
        }

        /// One band's argmax, as the device kernel computes it: a maximum under
        /// the same order over that band alone, standing at its **local**
        /// index.
        fn band(row: []const f32, first: u32, rows: u32) HeadBandPair {
            const slice = row[first..][0..rows];
            var best = HeadBandPair{ .value = slice[0], .index = 0 };
            for (slice[1..], 1..) |value, local| {
                const candidate = HeadBandPair{
                    .value = value,
                    .index = @intCast(local),
                };
                if (bandPairOutranks(candidate, best)) best = candidate;
            }
            best.index += first;
            return best;
        }
    };

    const rows = 8;
    const band_rows = rows / placement.rank_count;
    var row: [rows]f32 = undefined;

    // Every value distinct: the winner is the largest, whichever band holds it.
    for (0..rows) |index| row[index] = @as(f32, @floatFromInt(index)) - 3.5;
    var pairs: [placement.rank_count]HeadBandPair = undefined;
    for (0..placement.rank_count) |rank| {
        pairs[rank] = Argmax.band(&row, @intCast(rank * band_rows), band_rows);
    }
    try std.testing.expectEqual(Argmax.of(&row), reduceHeadBandPairs(&pairs));
    try std.testing.expectEqual(@as(u32, rows - 1), reduceHeadBandPairs(&pairs).index);

    // **An exact tie across a band boundary.** The same value is planted at
    // vocabularies 3 (last row of band 0) and 4 (first of band 1), with every
    // other value lower: the whole-row argmax takes 3, and a reduce that
    // compared local indices would take band 1's local 0 - the wrong token.
    row = @splat(-1.0);
    row[3] = 7.25;
    row[4] = 7.25;
    for (0..placement.rank_count) |rank| {
        pairs[rank] = Argmax.band(&row, @intCast(rank * band_rows), band_rows);
    }
    try std.testing.expectEqual(@as(u32, 3), Argmax.of(&row).index);
    try std.testing.expectEqual(Argmax.of(&row), reduceHeadBandPairs(&pairs));

    // The same tie on the other side of the boundary and on the last band: 5
    // against 6, and 6 against 7 - a tie at the low vocabulary id inside a
    // higher band's span is the case a rank-ordered reduce alone would miss.
    row = @splat(-1.0);
    row[6] = 2.5;
    row[7] = 2.5;
    for (0..placement.rank_count) |rank| {
        pairs[rank] = Argmax.band(&row, @intCast(rank * band_rows), band_rows);
    }
    try std.testing.expectEqual(@as(u32, 6), reduceHeadBandPairs(&pairs).index);

    // A tie where the **lower** band's winner is not its last row must still
    // beat the higher band's: 1 against 4.
    row = @splat(-1.0);
    row[1] = 0.5;
    row[4] = 0.5;
    row[7] = -0.0;
    for (0..placement.rank_count) |rank| {
        pairs[rank] = Argmax.band(&row, @intCast(rank * band_rows), band_rows);
    }
    try std.testing.expectEqual(Argmax.of(&row), reduceHeadBandPairs(&pairs));
    try std.testing.expectEqual(@as(u32, 1), reduceHeadBandPairs(&pairs).index);

    // The negative side of the vocabulary: a tie at -0.0 and 0.0 is **not** an
    // exact tie (they compare equal as floats and the lower index wins, which
    // is the whole-head kernel's answer too), and a tie at two equal negatives
    // behaves as above.
    row = @splat(-5.0);
    row[0] = -0.0;
    row[5] = 0.0;
    for (0..placement.rank_count) |rank| {
        pairs[rank] = Argmax.band(&row, @intCast(rank * band_rows), band_rows);
    }
    try std.testing.expectEqual(Argmax.of(&row), reduceHeadBandPairs(&pairs));
    try std.testing.expectEqual(@as(u32, 0), reduceHeadBandPairs(&pairs).index);
}
