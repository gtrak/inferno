//! CUDA graph capture, instantiate and replay: the driver surface for L1.
//!
//! The step is `71.03 ms/token` measured on this tree (median of 16 samples, a
//! 32-step burst, `--warmup 12`), of which **42.27 ms is kernels** and **2.80 ms
//! is host launch issue over 1,661 launches** (`INFERNO_KERNEL_AUDIT_HOST=1`,
//! 1,687 ns each). A graph is the only lever that touches that issue term, and
//! this file exists so the term is priced by measurement rather than by
//! arithmetic. The measurement is in `graphCaptureCost`'s test, and it says
//! three things this engine has to design around:
//!
//! * **A kernel-node graph is cheap to replay: 3 us for 1,661 nodes.** The
//!   first launch of a fresh exec pays 145 us (the driver's upload), every
//!   launch after it is three microseconds. So a graph does absorb the issue
//!   term, and the ceiling on this lever is the whole 2.80 ms.
//! * **A per-token capture costs two thirds of what it saves.** Capture is
//!   410 us and instantiation 1.04 us/node, so one capture replayed once is
//!   **1.60 ms against 2.42 ms of eager issue** — about 0.8 ms/token available
//!   *today*, and the other 2.0 ms only if one capture is replayed across many
//!   tokens.
//! * **Copy nodes are not the same population.** A graph of 1,661 host-to-device
//!   copies costs 2.57 ms at *every* launch, because a copy node's addresses are
//!   resolved per launch. A graph that carried the tier's fetch copies would
//!   therefore absorb nothing, on top of the capture refusing synchronous
//!   copies at all.
//!
//! **What a per-token capture cannot be is replayed twice.** Every kernel's
//! parameters are read at launch: `past` reaches the launch arguments of the
//! rotated-attention and GDN families (`exec.forwardLayerWalk` →
//! `attentionBlock(…, past, …)` → `ropeAndCache`/`attend`), and the router's ids
//! reach the fetch plan. A captured graph freezes those values into its nodes,
//! so a token's graph is valid for that token's `past` only. That is why the
//! 0.8 ms above is the per-token number and the 2.80 ms needs per-token state
//! moved out of kernel arguments and into device buffers.
//!
//! The other blocker is not in this file: a capture refuses any host
//! synchronise or synchronous copy inside the region, and the decode step holds
//! 48 of each — the router's ids readback and the tier's fetch both sync between
//! layers (`capture_unsupported`, mapped by name in `GraphError`).

const std = @import("std");

const cuda_context = @import("cuda_context.zig");
const kernel = @import("kernel.zig");
const cuda_driver = @import("cuda_driver.zig");
const dl = @import("dl.zig");

const assert = std.debug.assert;

/// `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`. The engine captures on one thread and
/// the fetch lanes enqueue on their own streams, so a capture must not depend
/// on — or be invalidated by — what another thread is doing; a stream that is
/// to be part of the graph has to be joined through it as a fork.
const capture_mode_thread_local: c_uint = 1;

/// No instantiate flags: `CU_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH` and the
/// upload flag change ownership or timing, and this path wants neither.
pub const instantiate_flags_none: c_ulonglong = 0;

/// `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`: the capture contains an operation
/// that cannot be recorded (a host synchronise, a synchronous copy).
const result_capture_unsupported: c_int = 900;
/// `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`: the capture was ended by an error.
const result_capture_invalidated: c_int = 901;
/// `CUDA_ERROR_STREAM_CAPTURE_MERGE`: the operation would have merged two
/// independent capture sequences.
const result_capture_merge: c_int = 902;
/// `CUDA_ERROR_STREAM_CAPTURE_UNMATCHED`: the capture was not initiated in this
/// stream.
const result_capture_unmatched: c_int = 903;
/// `CUDA_ERROR_STREAM_CAPTURE_UNJOINED`: the capture holds a fork that was not
/// joined to the primary stream (`cuda.h`, CUDA 13.2).
const result_capture_unjoined: c_int = 904;
/// `CUDA_ERROR_STREAM_CAPTURE_ISOLATION`: the operation would have created a
/// dependency crossing the capture boundary — a wait on an event recorded
/// **outside** the capture, which is what a two-stream region does when the
/// event is not recorded inside it. Named, because a probe that cannot say
/// which refusal it got is decoration (W13-DS §5.4, S0c).
const result_capture_isolation: c_int = 905;
/// `CUDA_ERROR_STREAM_CAPTURE_IMPLICIT`: a disallowed implicit dependency on a
/// current capture sequence from the legacy stream.
const result_capture_implicit: c_int = 906;

/// `CUDA_ERROR_INVALID_HANDLE`.
const result_invalid_handle: c_int = 400;
/// `CUDA_ERROR_INVALID_VALUE`.
const result_invalid_value: c_int = 1;
/// `CUDA_ERROR_OUT_OF_MEMORY`.
const result_out_of_memory: c_int = 2;
/// `CUDA_ERROR_NOT_INITIALIZED`.
const result_not_initialized: c_int = 3;

pub const GraphError = error{
    /// The region holds an operation a capture cannot record. The named
    /// refusal is the finding, not a fallback: a caller that meets this has a
    /// host branch inside the region and must remove it or capture elsewhere.
    capture_unsupported,
    /// The capture was invalidated by an error inside it.
    capture_invalidated,
    /// A capture was opened on one thread and used from another.
    capture_wrong_thread,
    /// Two independent capture sequences would have been merged.
    capture_merge,
    /// The capture was not initiated in the stream the operation named.
    capture_unmatched,
    /// A fork was left unjoined on the primary stream.
    capture_unjoined,
    /// A dependency would have crossed the capture boundary (an event recorded
    /// outside the capture).
    capture_isolation,
    /// A legacy-default-stream operation ran while the capture was open.
    capture_implicit,
    invalid_value,
    invalid_handle,
    out_of_memory,
    not_initialized,
    driver_symbol_missing,
    driver_library_missing,
    unknown_failure,
};

/// Function-pointer table for the graph entry points.
const Symbols = struct {
    stream_begin_capture: *const fn (
        cuda_driver.CuStream,
        c_uint,
    ) callconv(.c) c_int,
    stream_end_capture: *const fn (
        cuda_driver.CuStream,
        *GraphHandle,
    ) callconv(.c) c_int,
    instantiate: *const fn (
        *ExecHandle,
        GraphHandle,
        c_ulonglong,
    ) callconv(.c) c_int,
    launch: *const fn (ExecHandle, cuda_driver.CuStream) callconv(.c) c_int,
    node_count: *const fn (GraphHandle, ?[*]GraphNode, *usize) callconv(.c) c_int,
    graph_destroy: *const fn (GraphHandle) callconv(.c) c_int,
    exec_destroy: *const fn (ExecHandle) callconv(.c) c_int,

    const field_count = 7;

    /// Resolves every symbol once; see `symbols`.
    fn resolve() GraphError!Symbols {
        assert(field_count == std.meta.fields(Symbols).len);
        assert(@sizeOf(Symbols) == field_count * @sizeOf(*const anyopaque));

        const library = dl.open("libcuda.so.1") catch |open_error| {
            return switch (open_error) {
                dl.DlError.library_missing => GraphError.driver_library_missing,
                dl.DlError.symbol_missing => GraphError.driver_symbol_missing,
            };
        };
        return .{
            .stream_begin_capture = try castSymbol(
                library,
                "cuStreamBeginCapture_v2",
                @TypeOf(@as(Symbols, undefined).stream_begin_capture),
            ),
            .stream_end_capture = try castSymbol(
                library,
                "cuStreamEndCapture",
                @TypeOf(@as(Symbols, undefined).stream_end_capture),
            ),
            .instantiate = try castSymbol(
                library,
                "cuGraphInstantiateWithFlags",
                @TypeOf(@as(Symbols, undefined).instantiate),
            ),
            .launch = try castSymbol(
                library,
                "cuGraphLaunch",
                @TypeOf(@as(Symbols, undefined).launch),
            ),
            .node_count = try castSymbol(
                library,
                "cuGraphGetNodes",
                @TypeOf(@as(Symbols, undefined).node_count),
            ),
            .graph_destroy = try castSymbol(
                library,
                "cuGraphDestroy",
                @TypeOf(@as(Symbols, undefined).graph_destroy),
            ),
            .exec_destroy = try castSymbol(
                library,
                "cuGraphExecDestroy",
                @TypeOf(@as(Symbols, undefined).exec_destroy),
            ),
        };
    }
};

/// Opaque graph handles, as `cuda.h` defines them.
pub const GraphHandle = ?*anyopaque;
pub const ExecHandle = ?*anyopaque;
pub const GraphNode = ?*anyopaque;

/// Resolves one symbol and casts it to the exact C signature.
fn castSymbol(
    library: dl.Library,
    comptime name: [*:0]const u8,
    comptime PointerType: type,
) GraphError!PointerType {
    assert(name[0] != 0);
    assert(@sizeOf(PointerType) == @sizeOf(*const anyopaque));

    const address = library.symbol(name) catch |symbol_error| {
        return switch (symbol_error) {
            dl.DlError.symbol_missing => GraphError.driver_symbol_missing,
            dl.DlError.library_missing => GraphError.driver_library_missing,
        };
    };
    return @ptrCast(@alignCast(address));
}

/// Process-wide symbol table, resolved on first use. The engine is single
/// threaded at init, so a plain flag is enough and the assertion turns a
/// concurrent first use into a loud failure instead of a data race.
var symbols_cache: Symbols = undefined;
var symbols_resolved: bool = false;

fn symbols() GraphError!*const Symbols {
    assert(@intFromPtr(&symbols_cache) != 0);

    if (symbols_resolved) {
        return &symbols_cache;
    } else {
        symbols_cache = try Symbols.resolve();
        symbols_resolved = true;
        assert(symbols_resolved);
        return &symbols_cache;
    }
}

/// Maps a `CUresult` onto the closed error set, keeping the four capture codes
/// distinct. Every result is handled.
fn mapResult(result: c_int) GraphError!void {
    assert(result_capture_unsupported > result_invalid_value);

    if (result == 0) {
        return;
    } else {
        return switch (result) {
            result_capture_unsupported => GraphError.capture_unsupported,
            result_capture_invalidated => GraphError.capture_invalidated,
            result_capture_merge => GraphError.capture_merge,
            result_capture_unmatched => GraphError.capture_unmatched,
            result_capture_unjoined => GraphError.capture_unjoined,
            result_capture_isolation => GraphError.capture_isolation,
            result_capture_implicit => GraphError.capture_implicit,
            result_invalid_value => GraphError.invalid_value,
            result_invalid_handle => GraphError.invalid_handle,
            result_out_of_memory => GraphError.out_of_memory,
            result_not_initialized => GraphError.not_initialized,
            else => GraphError.unknown_failure,
        };
    }
}

/// Opens a capture on `stream`: everything enqueued on it until `endCapture`
/// is recorded into a graph instead of being executed.
pub fn beginCapture(stream: cuda_context.Stream) GraphError!void {
    assert(@intFromPtr(stream.handle) != 0);
    assert(capture_mode_thread_local > 0);

    const table = try symbols();
    try mapResult(table.stream_begin_capture(
        stream.handle,
        capture_mode_thread_local,
    ));
    assert(@intFromPtr(stream.handle) != 0);
}

/// Closes the capture and hands back the graph it recorded. The caller owns it.
pub fn endCapture(stream: cuda_context.Stream) GraphError!Graph {
    assert(@intFromPtr(stream.handle) != 0);
    assert(@sizeOf(GraphHandle) == @sizeOf(*anyopaque));

    const table = try symbols();
    var handle: GraphHandle = null;
    try mapResult(table.stream_end_capture(stream.handle, &handle));
    const recorded = handle orelse return GraphError.unknown_failure;
    assert(@intFromPtr(recorded) != 0);
    return .{ .handle = recorded, .table = table };
}

/// A recorded graph: the capture's own artifact, before it can be launched.
pub const Graph = struct {
    handle: GraphHandle,
    table: *const Symbols,

    /// Makes the graph launchable. `flags` is `CU_GRAPH_INSTANTIATE_FLAG_*`.
    pub fn instantiate(graph: *const Graph, flags: c_ulonglong) GraphError!Exec {
        assert(graph.handle != null);
        assert(flags & instantiate_flags_none == 0);

        var handle: ExecHandle = null;
        try mapResult(graph.table.instantiate(&handle, graph.handle, flags));
        const executable = handle orelse return GraphError.unknown_failure;
        assert(@intFromPtr(executable) != 0);
        return .{ .handle = executable, .table = graph.table };
    }

    /// How many nodes the capture recorded. This is the launch count the graph
    /// absorbs: one node per launch the region issued.
    pub fn nodeCount(graph: *const Graph) GraphError!u32 {
        assert(graph.handle != null);
        assert(@sizeOf(u32) < @sizeOf(usize));

        var count: usize = 0;
        try mapResult(graph.table.node_count(graph.handle, null, &count));
        assert(count <= std.math.maxInt(u32));
        return @intCast(count);
    }

    /// Releases the recorded graph. Instantiating first is not required.
    pub fn destroy(graph: *Graph) void {
        assert(graph.handle != null);

        mapResult(graph.table.graph_destroy(graph.handle)) catch |err| {
            std.log.err("cuGraphDestroy: {s}", .{@errorName(err)});
        };
        graph.handle = null;
    }
};

/// An instantiated graph: one driver call replays every node it recorded.
pub const Exec = struct {
    handle: ExecHandle,
    table: *const Symbols,

    /// Enqueues the whole graph on `stream`. Placement on the stream is the
    /// same point a single launch would occupy, so a replay is ordered against
    /// the surrounding queue exactly as the launches it replaces were.
    pub fn launch(exec: *const Exec, stream: cuda_context.Stream) GraphError!void {
        assert(exec.handle != null);
        assert(@intFromPtr(stream.handle) != 0);

        try mapResult(exec.table.launch(exec.handle, stream.handle));
        assert(@intFromPtr(stream.handle) != 0);
    }

    pub fn destroy(exec: *Exec) void {
        assert(exec.handle != null);

        mapResult(exec.table.exec_destroy(exec.handle)) catch |err| {
            std.log.err("cuGraphExecDestroy: {s}", .{@errorName(err)});
        };
        exec.handle = null;
    }
};

/// What one region costs through the graph path, in nanoseconds of host time.
pub const CaptureCost = struct {
    /// Launches the region issued, and therefore the nodes it recorded.
    nodes: u32 = 0,
    /// Host time inside `cuLaunchKernel` for the same launches, one measurement.
    eager_ns: u64 = 0,
    /// **The device time of that eager population**: the `cuStreamSynchronize`
    /// after the eager loop. `eager_ns` above is the host issue; this is the
    /// drain, and the two are different quantities (`design/copy-census.md`:
    /// what a table like this times is the drain, and a drain is the device
    /// finishing).
    eager_drain_ns: u64 = 0,
    /// `cuStreamBeginCapture` … `cuStreamEndCapture`.
    capture_ns: u64 = 0,
    /// `cuGraphInstantiateWithFlags`.
    instantiate_ns: u64 = 0,
    /// The first `cuGraphLaunch` of the whole graph, which pays whatever
    /// validation or upload the driver deferred from instantiation.
    launch_ns: u64 = 0,
    /// Its drain: the device time of the **first** launch, which includes that
    /// deferred upload.
    drain_ns: u64 = 0,
    /// A second launch of the same instantiated graph: what a replay costs once
    /// the graph has been launched at least once.
    replay_ns: u64 = 0,
    /// **The device time of that warm replay**: the drain after `replay_ns`.
    /// With `eager_drain_ns` and the two host-issue terms it is the per-node
    /// turnaround a graph removes — the number W13-DS §6.4 left unmeasured,
    /// and the difference between a persistent decode graph being worth 0.1 ms
    /// and 1.1 ms.
    replay_drain_ns: u64 = 0,

    /// Nanoseconds per node the graph path saves against eager issue over the
    /// same population, **signed**: total wall of the eager loop (host issue
    /// plus the drain after it) minus total wall of a warm replay (its launch
    /// plus the drain), divided by the nodes. The kernels' own execution time
    /// is the same on both sides and cancels; what remains is the per-launch
    /// turnaround a graph removes — or adds, and the sign is the finding.
    ///
    /// `eager_drain_ns` alone is **not** the eager population's device time
    /// when the device is the pacer: the host issues launches while the first
    /// ones execute, so part (or all) of the device time is already inside
    /// `eager_ns`. Subtracting only the drains produced the −459 ns/node
    /// W13-RELAY printed on a host-bound population; that is why this function
    /// adds the issue back and why `drainDiffNs` exists beside it only to
    /// label the wrong quantity.
    pub fn perNodeSavedNs(cost: CaptureCost) i64 {
        assert(cost.nodes > 0);

        if (cost.eager_drain_ns == 0 or cost.replay_drain_ns == 0) return 0;
        const eager: i64 = @intCast(cost.eager_ns + cost.eager_drain_ns);
        const replay: i64 = @intCast(cost.replay_ns + cost.replay_drain_ns);
        return @divTrunc(eager - replay, @as(i64, @intCast(cost.nodes)));
    }

    /// Signed per-node difference of the two **drains alone**. Not the saved
    /// time (see `perNodeSavedNs`): it is printed so the host-bound sign that
    /// the W13-RELAY probe got can be recognised rather than projected from.
    pub fn drainDiffNs(cost: CaptureCost) i64 {
        assert(cost.nodes > 0);

        if (cost.eager_drain_ns == 0 or cost.replay_drain_ns == 0) return 0;
        const eager: i64 = @intCast(cost.eager_drain_ns);
        const replay: i64 = @intCast(cost.replay_drain_ns);
        return @divTrunc(eager - replay, @as(i64, @intCast(cost.nodes)));
    }

    /// The graph path's host cost for one capture replayed once.
    pub fn onceHostNs(cost: CaptureCost) u64 {
        assert(cost.nodes > 0);
        assert(cost.capture_ns > 0);

        return cost.capture_ns + cost.instantiate_ns + cost.launch_ns;
    }

    /// The graph path's host cost for one capture replayed `replays` times:
    /// the first launch and every launch after it, beside `capture +
    /// instantiate`. A capture pays for itself once this falls below
    /// `eager_ns * replays`, which the measured terms put at one replay for a
    /// kernel-node graph and never for a copy-node graph.
    pub fn replayHostNs(cost: CaptureCost, replays: u32) u64 {
        assert(replays > 0);
        assert(cost.nodes > 0);

        return cost.capture_ns + cost.instantiate_ns + cost.launch_ns +
            cost.replay_ns * @as(u64, replays - 1);
    }
};

/// One launch, as the caller of `graphCaptureCost` issues it: the eager loop and
/// the capture loop must record the *same* operation or the two sides are not a
/// comparison.
pub const Emit = struct {
    user: *anyopaque,
    call: *const fn (user: *anyopaque) anyerror!void,

    pub fn once(emit: Emit) !void {
        assert(@intFromPtr(emit.user) != 0);

        try emit.call(emit.user);
    }
};

/// Prices the graph path against eager issue over the same `nodes` launches:
/// one capture replayed once costs `capture + instantiate + launch`, and a
/// later replay of the same exec is `replay_ns`. Both numbers are measured, so
/// the per-token capture question is an inequality and not an argument.
///
/// The launches are the caller's (`emit`), because the population decides the
/// answer: a 1,661-node kernel graph replays in 3 us, and a graph of the same
/// count of 4-byte copies takes 2.57 ms at every launch. The step's population
/// is 1,661 **kernel** launches at 1,687 ns of host issue each
/// (`INFERNO_KERNEL_AUDIT_HOST=1`, one decode step), and the test beside this
/// function prices both populations at that count.
pub fn graphCaptureCost(
    stream: cuda_context.Stream,
    nodes: u32,
    emit: Emit,
) !CaptureCost {
    assert(nodes > 0);
    assert(@intFromPtr(emit.user) != 0);

    var cost = CaptureCost{ .nodes = nodes };
    var timer = std.time.Timer.start() catch return GraphError.unknown_failure;
    var index: u32 = 0;
    while (index < nodes) : (index += 1) {
        try emit.once();
    }
    cost.eager_ns = timer.lap();
    // The eager population's **device** time. `eager_ns` is the host issue and
    // the two must not be read as one number: the drain is what a graph could
    // shorten, the issue is what it replaces on the CPU.
    try stream.synchronize();
    cost.eager_drain_ns = timer.lap();

    timer.reset();
    try beginCapture(stream);
    var recorded: u32 = 0;
    while (recorded < nodes) : (recorded += 1) {
        try emit.once();
    }
    var graph = try endCapture(stream);
    defer graph.destroy();
    cost.capture_ns = timer.lap();
    assert(graph.handle != null);

    timer.reset();
    var exec = try graph.instantiate(instantiate_flags_none);
    defer exec.destroy();
    cost.instantiate_ns = timer.lap();

    const counted = try graph.nodeCount();
    if (counted != nodes) {
        return GraphError.unknown_failure;
    } else {
        assert(counted == nodes);
    }

    timer.reset();
    try exec.launch(stream);
    cost.launch_ns = timer.lap();
    try stream.synchronize();
    cost.drain_ns = timer.lap();

    timer.reset();
    try exec.launch(stream);
    cost.replay_ns = timer.lap();
    try stream.synchronize();
    cost.replay_drain_ns = timer.lap();
    assert(cost.nodes == counted);
    assert(cost.replay_ns > 0);
    assert(cost.eager_drain_ns > 0);
    assert(cost.replay_drain_ns > 0);
    return cost;
}

/// A 4-byte host-to-device copy, the cheapest node a capture can record. It is
/// the control population: it has the same node count as the step and none of
/// its arithmetic.
const CopyEmit = struct {
    stream: cuda_context.Stream,
    device: *const cuda_context.DeviceBuffer,
    host: *const cuda_context.PinnedHostBuffer,

    fn call(user: *anyopaque) anyerror!void {
        const self: *CopyEmit = @ptrCast(@alignCast(user));
        assert(self.device.bytes >= 4);
        assert(self.host.bytes >= 4);
        try self.stream.copy_h_to_d(self.device, self.host, 4);
    }
};

test "the graph surface resolves on a machine with a driver" {
    const table = symbols() catch |err| {
        try std.testing.expect(
            err == GraphError.driver_library_missing or
                err == GraphError.driver_symbol_missing,
        );
        return;
    };
    try std.testing.expect(@intFromPtr(table.stream_begin_capture) != 0);
    try std.testing.expect(@intFromPtr(table.instantiate) != 0);
    try std.testing.expect(symbols_resolved);
}

/// One `probe_fill` launch: the population the step is made of. Its arguments
/// live in this struct so they outlive every launch the two loops issue,
/// which is what makes eager and captured nodes identical.
///
/// The grid is the knob that decides which term paces the eager loop. A
/// 1-block launch finishes on the device faster than the ~1.5 us host issue
/// call, so a loop of them is host-bound and its drain reads ~2 us; a wide
/// grid gives each node a few us of device work, so the device paces the
/// stream — the regime the decode step is in, where the exposed quantity is
/// the per-command turnaround and not the host issue that stays hidden.
const KernelEmit = struct {
    function: *const kernel.Function,
    stream: cuda_context.Stream,
    out: cuda_driver.DevicePtr,
    value: f32 = 1.0,
    /// Grid the launch runs with (block is always 32 threads: `probe_fill`
    /// writes `out[threadIdx.x]`, and the 4 KiB target covers that).
    grid: [3]u32 = .{ 1, 1, 1 },
    block: [3]u32 = .{ 32, 1, 1 },

    fn call(user: *anyopaque) anyerror!void {
        const self: *KernelEmit = @ptrCast(@alignCast(user));
        assert(self.out != 0);
        assert(self.function.handle != null);

        var address = self.out;
        var value = self.value;
        const parameters = [_]?*anyopaque{
            @ptrCast(&address),
            @ptrCast(&value),
        };
        try self.function.launch(
            self.grid,
            self.block,
            0,
            self.stream.handle,
            &parameters,
        );
    }
};

/// Prints one population's three repeats. The median of the three is what a
/// report quotes; the best of them is not.
fn pricePopulation(
    label: []const u8,
    stream: cuda_context.Stream,
    nodes: u32,
    emit: Emit,
) !void {
    assert(label.len > 0);
    assert(nodes > 0);

    var once: [3]u64 = undefined;
    var later: [3]u64 = undefined;
    var saved: [3]i64 = undefined;
    for (&once, 0..) |*entry, repeat| {
        const cost = try graphCaptureCost(stream, nodes, emit);
        entry.* = cost.onceHostNs();
        later[repeat] = cost.replay_ns;
        saved[repeat] = cost.perNodeSavedNs();
        const eager_total = cost.eager_ns + cost.eager_drain_ns;
        const graph_total = cost.replay_ns + cost.replay_drain_ns;
        std.debug.print(
            "graph {s} repeat {d}: {d} nodes, eager issue {d} us " ++
                "({d} ns/node), eager drain {d} us, eager total {d} us " ++
                "({d} ns/node); capture {d} us, instantiate {d} us, " ++
                "launch {d} us, first drain {d} us, replay {d} us, " ++
                "replay drain {d} us, graph total {d} us ({d} ns/node); " ++
                "capture+instantiate+launch = {d} us against {d} us eager; " ++
                "SAVED {d} ns/node (drain-only diff {d} ns/node)\n",
            .{
                label,
                repeat,
                cost.nodes,
                cost.eager_ns / 1000,
                cost.eager_ns / cost.nodes,
                cost.eager_drain_ns / 1000,
                eager_total / 1000,
                eager_total / cost.nodes,
                cost.capture_ns / 1000,
                cost.instantiate_ns / 1000,
                cost.launch_ns / 1000,
                cost.drain_ns / 1000,
                cost.replay_ns / 1000,
                cost.replay_drain_ns / 1000,
                graph_total / 1000,
                graph_total / cost.nodes,
                cost.onceHostNs() / 1000,
                cost.eager_ns / 1000,
                cost.perNodeSavedNs(),
                cost.drainDiffNs(),
            },
        );
        try std.testing.expect(cost.nodes == nodes);
        try std.testing.expect(cost.launch_ns > 0);
    }
    std.debug.print(
        "graph {s}: {d} nodes, one capture + one replay {d} us against " ++
            "eager issue, and {d} ns for a later replay of the same exec; " ++
            "SIGNED per-node saved (eager issue+drain vs replay launch+drain): " ++
            "{d} ns (three repeats: {d}, {d}, {d}; median {d})\n",
        .{
            label,
            nodes,
            once[1] / 1000,
            later[1],
            saved[1],
            saved[0],
            saved[1],
            saved[2],
            medianOfThree(saved),
        },
    );
}

/// A capture across **two streams**: `capture` runs one kernel on `primary`,
/// records `feed` there and makes `secondary` wait it, runs a kernel on
/// `secondary`, records `returned` there and makes `primary` wait it, then
/// closes the capture on `primary`. `eager_feed`/`eager_returned` decide
/// whether the two events are recorded **inside** the capture (the fork a
/// two-stream graph needs) or outside it (the control, which CUDA refuses:
/// a wait on an event from outside the capture is not a dependency the graph
/// can hold).
///
/// Returns the captured graph when the driver accepts it, or the driver's own
/// refusal, so the caller asserts on the outcome rather than on a bool.
const TwoStream = struct {
    primary: cuda_context.Stream,
    secondary: cuda_context.Stream,
    feed: cuda_context.Event,
    returned: cuda_context.Event,
    first: kernel.Function,
    target: cuda_driver.DevicePtr,

    fn launchOne(self: *const TwoStream, stream: cuda_context.Stream, offset: u64, value: f32) !void {
        assert(offset + @sizeOf(f32) * 32 <= 4096);
        var address = self.target + offset;
        var argument = value;
        const parameters = [_]?*anyopaque{
            @ptrCast(&address),
            @ptrCast(&argument),
        };
        try self.first.launch(
            .{ 1, 1, 1 },
            .{ 32, 1, 1 },
            0,
            stream.handle,
            &parameters,
        );
    }

    fn capture(self: *const TwoStream, events_inside: bool) GraphError!Graph {
        assert(@intFromPtr(self.primary.handle) != 0);
        assert(@intFromPtr(self.secondary.handle) != 0);

        if (!events_inside) {
            // The control: both events are recorded **before** the capture
            // opens, so the waits inside it name nodes the graph does not hold.
            self.feed.record(&self.primary) catch return GraphError.unknown_failure;
            self.returned.record(&self.secondary) catch return GraphError.unknown_failure;
        }
        try beginCapture(self.primary);
        // Every refusal after this point leaves the capture invalidated, so the
        // caller's streams have to be given back: `abandon` closes it and
        // destroys whatever handle came out, and answers the error to report.
        self.launchOne(self.primary, 0, 1.0) catch
            return abandon(self.primary, GraphError.unknown_failure);
        if (events_inside) {
            // The fork: the event is recorded *inside* the capture, which is
            // what lets the graph hold the cross-stream dependency.
            self.feed.record(&self.primary) catch
                return abandon(self.primary, GraphError.unknown_failure);
        } else {
            assert(!events_inside);
        }
        // A wait on an event recorded outside the capture is
        // `CUDA_ERROR_STREAM_CAPTURE_ISOLATION` (905) in the driver's table;
        // `cuda_context.Stream.wait_event` reports through `DriverError`, which
        // folds every capture code into `driver_unknown_failure`, so the probe
        // names the expected one itself.
        self.secondary.wait_event(&self.feed) catch
            return abandon(self.primary, GraphError.capture_isolation);
        self.launchOne(self.secondary, 128, 2.0) catch
            return abandon(self.primary, GraphError.unknown_failure);
        if (events_inside) {
            self.returned.record(&self.secondary) catch
                return abandon(self.primary, GraphError.unknown_failure);
        } else {
            assert(!events_inside);
        }
        self.primary.wait_event(&self.returned) catch
            return abandon(self.primary, GraphError.capture_isolation);
        return try endCapture(self.primary);
    }
};

/// Closes an open capture after a failed body and discards the recorded graph,
/// leaving the stream usable. A diagnostic caller uses this when a launch in
/// the region failed part-way through the capture.
pub fn abandonCapture(stream: cuda_context.Stream) void {
    assert(@intFromPtr(stream.handle) != 0);
    _ = abandon(stream, GraphError.unknown_failure);
}

/// Closes a capture that met an error and returns `reported`, so a refused
/// region cannot leave the stream capturing: `endCapture` on an invalidated
/// capture is the driver's own cleanup path and its answer is discarded.
fn abandon(stream: cuda_context.Stream, reported: GraphError) GraphError {
    assert(@intFromPtr(stream.handle) != 0);

    var handle: GraphHandle = null;
    const table = symbols() catch return reported;
    // `stream_end_capture` is the raw driver symbol: it answers a `CUresult`,
    // not an error union, so the refusal is its value and not a `catch`.
    const closed = table.stream_end_capture(stream.handle, &handle);
    if (handle) |recorded| {
        if (closed == 0) {
            var stray = Graph{ .handle = recorded, .table = table };
            stray.destroy();
        } else {
            // The driver refused to end it (an invalidated capture), so there
            // is no handle to destroy and the stream is no longer capturing.
            assert(closed != 0);
        }
    } else {
        assert(handle == null);
    }
    return reported;
}

// **S0c (W13-DS §5.4): can a capture hold the attention module's second
// stream?**
//
// The executor launches on the PLE module's queue and the indexed-attention
// module owns a second stream, fenced by `attentionFeedFromCompute` /
// `attentionReturnToCompute` (`exec.zig:13283`, `13298`): an event recorded on
// the producer and waited on by the consumer. A capture containing the same
// pair of streams is legal **only** through a fork — the event must be
// recorded inside the capture, so the graph can hold the dependency.
//
// The first half of this test is that fork, and it asserts the captured graph
// **runs both kernels** (the bytes land, value by value) rather than only that
// the driver accepted it. The second half is the control: the same region with
// its events recorded *outside* the capture, which must be refused — without
// it, a pass would also be what a driver that ignored `cuStreamWaitEvent`
// inside a capture would print.
test "a capture can span two streams through an event fork, and refuses one through an outside event" {
    var device_list: [1]cuda_driver.Device = undefined;
    const count = cuda_driver.query_devices(&device_list) catch |err| {
        try std.testing.expect(
            err == cuda_driver.DriverError.driver_library_missing or
                err == cuda_driver.DriverError.driver_no_device,
        );
        return;
    };
    if (count == 0) {
        return;
    }
    try std.testing.expect(count == 1);
    const context = try cuda_context.Context.retain(&device_list[0]);
    defer context.release();
    try context.set_current();

    var primary = try cuda_context.Stream.create();
    defer primary.destroy();
    var secondary = try cuda_context.Stream.create();
    defer secondary.destroy();
    var feed = try cuda_context.Event.create();
    defer feed.destroy();
    var returned = try cuda_context.Event.create();
    defer returned.destroy();
    var target = try cuda_context.DeviceBuffer.allocate(4096);
    defer target.free();
    var host = try cuda_context.PinnedHostBuffer.allocate(4096);
    defer host.free();
    @memset(host.slice(), 0);
    // The target starts zeroed **on the device**, because the test asserts a
    // slot neither kernel writes is still zero: an uninitialised allocation
    // would make that assertion read whatever VRAM held before.
    try primary.fill_byte(&target, 0);
    try primary.synchronize();

    const cubins = @import("generated_cubins");
    const module = try kernel.Module.load(cubinByName(&cubins.cubins, "probe"));
    defer module.unload();
    const function = try module.function("probe_fill");

    var probe = TwoStream{
        .primary = primary,
        .secondary = secondary,
        .feed = feed,
        .returned = returned,
        .first = function,
        .target = target.pointer,
    };

    // 1. The fork: both events inside the capture, so the two streams are one
    //    graph. This is the shape the executor's indexed block has.
    var graph = try probe.capture(true);
    defer graph.destroy();
    const nodes = try graph.nodeCount();
    try std.testing.expect(nodes >= 2);
    var exec = try graph.instantiate(instantiate_flags_none);
    defer exec.destroy();
    try exec.launch(primary);
    try primary.synchronize();
    try primary.copy_d_to_h(&host, &target, 4096);
    try primary.synchronize();
    const words: [*]const f32 = @ptrCast(@alignCast(host.slice().ptr));
    try std.testing.expectEqual(@as(f32, 1.0), words[0]);
    try std.testing.expectEqual(@as(f32, 1.0), words[31]);
    try std.testing.expectEqual(@as(f32, 2.0), words[32]);
    try std.testing.expectEqual(@as(f32, 2.0), words[63]);
    // The primary stream's own slot past its kernel is untouched: the second
    // kernel wrote its own range, not the first's.
    try std.testing.expectEqual(@as(f32, 0.0), words[64]);
    std.debug.print(
        "graph two-stream capture: FORK OK, {d} nodes captured and both kernels' bytes landed " ++
            "(primary {d}, secondary {d} at offset 32) - a persistent decode graph can hold " ++
            "the attention module's stream\n",
        .{ nodes, @as(u32, @intFromFloat(words[0])), @as(u32, @intFromFloat(words[32])) },
    );

    // 2. The control: the same two streams with the events recorded *outside*
    //    the capture. The driver must refuse it, or a pass above proves nothing.
    @memset(host.slice(), 0);
    const refused = probe.capture(false);
    if (refused) |bad| {
        var doomed = bad;
        doomed.destroy();
        std.debug.print(
            "graph two-stream capture: CONTROL NOT REFUSED - an event recorded outside the " ++
                "capture was accepted; the fork probe above cannot be read as evidence\n",
            .{},
        );
        return error.CaptureAcceptedOutsideEvent;
    } else |err| {
        try std.testing.expect(
            err == GraphError.capture_isolation or
                err == GraphError.capture_unsupported or
                err == GraphError.capture_invalidated or
                err == GraphError.capture_unjoined or
                err == GraphError.invalid_value or
                err == GraphError.unknown_failure,
        );
        std.debug.print(
            "graph two-stream capture: control refused with {s} (the probe can fail)\n",
            .{@errorName(err)},
        );
    }
}

/// The median of three signed readings: the middle one after sorting, which is
/// the reading a report quotes (the best of three is not).
fn medianOfThree(values: [3]i64) i64 {
    var sorted = values;
    std.mem.sort(i64, &sorted, {}, std.sort.asc(i64));
    return sorted[1];
}

test "a capture records the launches it is given, and a replay costs what a launch costs" {
    var device_list: [1]cuda_driver.Device = undefined;
    const count = cuda_driver.query_devices(&device_list) catch |err| {
        try std.testing.expect(
            err == cuda_driver.DriverError.driver_library_missing or
                err == cuda_driver.DriverError.driver_no_device,
        );
        return;
    };
    if (count == 0) {
        return;
    }
    try std.testing.expect(count == 1);
    const context = try cuda_context.Context.retain(&device_list[0]);
    defer context.release();
    try context.set_current();

    var stream = try cuda_context.Stream.create();
    defer stream.destroy();
    var target = try cuda_context.DeviceBuffer.allocate(4096);
    defer target.free();
    var source = try cuda_context.PinnedHostBuffer.allocate(4096);
    defer source.free();
    @memset(source.slice(), 0);

    const cubins = @import("generated_cubins");
    const module = try kernel.Module.load(cubinByName(&cubins.cubins, "probe"));
    defer module.unload();
    const function = try module.function("probe_fill");

    // The driver's first graph in a process pays a one-time initialisation
    // (measured: a 1,661-node capture read 10.3 ms the first time and 0.5 ms
    // afterwards), so one short capture is run and thrown away before pricing.
    var copy_emit = CopyEmit{
        .stream = stream,
        .device = &target,
        .host = &source,
    };
    const warm = try graphCaptureCost(stream, 1, .{
        .user = @ptrCast(&copy_emit),
        .call = CopyEmit.call,
    });
    try std.testing.expect(warm.nodes == 1);

    // The W13-RELAY population (1-block kernels) is kept as the host-bound
    // control: its eager drain is ~2 us because the host paces the loop. The
    // grid sweep below adds device-bound populations, where each node is a few
    // us of GPU work so the device paces the stream; only there does
    // `eager_total - graph_total` measure the per-command turnaround a graph
    // could remove from the decode step (whose kernels are 5-80 us).
    const populations = [_]struct {
        label: []const u8,
        nodes: u32,
        grid: [3]u32,
    }{
        .{ .label = "kernel 1x1 (host-bound control)", .nodes = 1661, .grid = .{ 1, 1, 1 } },
        .{ .label = "kernel 1024x1", .nodes = 1024, .grid = .{ 1024, 1, 1 } },
        .{ .label = "kernel 4096x1", .nodes = 1024, .grid = .{ 4096, 1, 1 } },
        .{ .label = "kernel 16384x1", .nodes = 1024, .grid = .{ 16384, 1, 1 } },
        .{ .label = "kernel 512x256", .nodes = 256, .grid = .{ 512, 256, 1 } },
    };
    for (populations) |population| {
        var kernel_emit = KernelEmit{
            .function = &function,
            .stream = stream,
            .out = target.pointer,
            .grid = population.grid,
        };
        try pricePopulation(population.label, stream, population.nodes, .{
            .user = @ptrCast(&kernel_emit),
            .call = KernelEmit.call,
        });
    }
    try pricePopulation("copy nodes", stream, 1661, .{
        .user = @ptrCast(&copy_emit),
        .call = CopyEmit.call,
    });
}

/// The embedded cubin with `name`, or a test failure naming it.
fn cubinByName(
    list: []const @import("generated_cubins").Cubin,
    name: []const u8,
) []const u8 {
    assert(name.len > 0);
    assert(list.len > 0);

    for (list) |entry| {
        if (std.mem.eql(u8, std.mem.span(entry.name), name)) {
            return entry.bytes[0..entry.length];
        } else {
            assert(!std.mem.eql(u8, std.mem.span(entry.name), name));
        }
    }
    std.debug.panic("cubin '{s}' is not embedded", .{name});
}
