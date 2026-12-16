//! The four-rank dense collectives: the one place a rank's part of an
//! activation becomes the whole of it.
//!
//! `mem/placement.zig` decided which tensors are tensor parallel and
//! `weights/shard.zig` already loads them as disjoint row ranges on each rank,
//! but a row split is not an answer until the four parts are put back together:
//! the GDN `out_proj` is row split under `DenseMode.tensor_parallel`, so rank
//! `r` writes `[r*hidden/4, (r+1)*hidden/4)` of every token's row and the
//! residual that reads it needs all four bands. This module is that exchange.
//!
//! **Two operations, because a slice is completed one of two ways.**
//!
//! * `allGatherBands` — the row split's inverse, **in place**: the projection
//!   already wrote this rank's band at its own column offset of `target`, so
//!   the exchange only has to carry the other three bands across. Rank `r`'s
//!   part is a *different set of output features*, so this is a concat: each
//!   band lands where it belongs and no arithmetic runs twice, which is why a
//!   gathered activation is the single-device one's bytes and needs no
//!   all-reduce tolerance.
//! * `allReduceSum` — the column split's inverse, and the primitive a
//!   head-split attention block needs (`q_proj`/`o_proj` split by head, each
//!   rank holding a partial sum over its own input band). f32 addition is
//!   commutative but not associative, so the sum runs **left to right in rank
//!   order on every rank**; a sum written `own + others` would give rank 1
//!   `(1+0)+2+3` and rank 2 `(2+0)+1+3`, two different f32 values for one
//!   activation.
//!
//! **Read in place rather than staged.** Both kernels take the four partial
//! buffers as arguments and each rank reads the three that are not its own over
//! P2P (`loaded.Model.connect` enables peer access before any of this runs).
//! Staging would cost `tokens * slice * (ranks - 1) * 4` bytes of VRAM: 126 MB
//! per layer at a 16,384-token chunk with a 640-row slice, against the ~192 MB
//! such a chunk leaves on the card at all. The link carries 3/4 of the
//! activation per rank either way, so reading costs nothing copying would have
//! saved.
//!
//! The two host rendezvous are the ones `model/loaded.zig`'s gathers already
//! use, for the same reason: the write must be complete in every rank's buffer
//! before any rank reads it, and no rank may start the next layer's write into a
//! buffer another rank is still reading.

const std = @import("std");

const api = @import("../hw/api.zig");
const cuda_context = api.cuda_context;
const cuda_driver = api.cuda_driver;
const glue = @import("glue.zig");
const placement = @import("../mem/placement.zig");

const assert = std.debug.assert;

/// Ranks the exchange spans: one per GPU, straight from the placement.
pub const rank_count: u32 = placement.rank_count;

/// The compute budget one token's communication may spend: the design's own
/// 1.5 ms/token figure (`plan.md` §4). A collective slower than this, times 48
/// layers, is not a deployment.
pub const token_bound_us: f64 = 1_500.0;

/// A host barrier for the rank threads.
///
/// Every collective must run after **all** ranks have queued their partial,
/// because the kernels read the other ranks' device memory. The wait carries a
/// timeout: a rank that failed early would otherwise deadlock the gate instead
/// of failing it, and a barrier timeout is fatal to the run either way (the
/// arrived count is not restored, so no later boundary can pass).
pub const Barrier = struct {
    mutex: std.Thread.Mutex = .{},
    condition: std.Thread.Condition = .{},
    parties: u32,
    arrived: u32 = 0,
    generation: u32 = 0,
    timeout_ns: u64 = 30 * std.time.ns_per_s,

    pub fn init(parties: u32) Barrier {
        assert(parties > 0);
        assert(parties <= rank_count);
        return .{ .parties = parties };
    }

    pub fn wait(self: *Barrier) !void {
        assert(self.parties > 0);
        assert(self.arrived < self.parties);

        self.mutex.lock();
        defer self.mutex.unlock();
        const generation = self.generation;
        self.arrived += 1;
        if (self.arrived == self.parties) {
            self.arrived = 0;
            self.generation +%= 1;
            self.condition.broadcast();
        } else {
            while (self.generation == generation) {
                self.condition.timedWait(&self.mutex, self.timeout_ns) catch |err| switch (err) {
                    error.Timeout => return error.barrier_timeout,
                };
            }
        }
        assert(self.arrived < self.parties);
    }
};

/// One **pipeline edge**'s rendezvous: a producer publishes slice `k`'s residual
/// into ring slot `k % depth`, the consumer copies that slot, and the producer
/// may not write that slot again until it has been copied.
///
/// **Why this is not the `Barrier` above.** A collective needs all four ranks at
/// one instant, because every rank reads every other. A layer split's hop is
/// point to point and its whole value is that the stages do **not** meet: rank 1
/// computing slice `k` while rank 0 computes slice `k+1` is the pipeline, and a
/// cluster-wide barrier cannot express it — it would relock the four ranks into
/// one serial chain per slice.
///
/// **Two signals, one per direction, and both are load-bearing.**
/// `publish` → `awaitPublished` orders the producer's write against the
/// consumer's copy. `markCopied` → `awaitRoom` is the other direction, and it is
/// the one that decides the pipeline's **depth**: the consumer copies out of the
/// producer's residual buffer, so the producer's next slice must not overwrite a
/// slot until that slot's previous copy has landed. At `depth = 1` that is the
/// next write itself and the producer can never be more than one slice ahead,
/// which is what the first cut shipped (1,037 t/s at 16 k against a 6,100 t/s
/// four-stage bound). At `depth = N` the producer may fill `N` slots before it
/// has to wait, so the stages overlap `N` slices deep.
///
/// **A ring, not a partition of one buffer.** Slot `k % depth` is a whole
/// `state.hyper` of its own (`DESIGN-layer-split.md` §3.2: four hidden-wide f32
/// streams per boundary), because the residual a slice leaves behind is what the
/// *next stage* reads while this stage writes the next slice — two slices cannot
/// share one buffer whatever the bookkeeping.
///
/// The counters are **monotone for the life of the process** and are never reset.
/// They are a FIFO of slices, so a rank that returns from one forward and begins
/// the next needs no second rendezvous to say so: its first slice's write waits
/// for the previous forward's last copy through the same predicate.
pub const Gate = struct {
    mutex: std.Thread.Mutex = .{},
    condition: std.Thread.Condition = .{},
    /// Slices the producer has written and synchronised its stream for.
    published: u32 = 0,
    /// Slices the consumer has finished copying out of their slot.
    copied: u32 = 0,
    /// Slots in the edge's ring, i.e. how many slices may be published and not
    /// yet copied before the producer has to wait: 1 is the single-buffer hop.
    depth: u32 = 1,
    /// A rank that failed stops the pipeline rather than hanging it: the same
    /// bargain `Barrier` makes, and a timeout is fatal to the run either way.
    timeout_ns: u64 = 30 * std.time.ns_per_s,

    pub fn init(depth: u32) Gate {
        assert(depth >= 1);
        assert(depth <= placement.hop_depth_max);

        return .{ .depth = depth };
    }

    /// Slices published and not yet copied: the ring's occupancy.
    pub fn inFlight(self: *const Gate) u32 {
        assert(self.copied <= self.published);
        assert(self.depth >= 1);

        return self.published - self.copied;
    }

    /// Whether the edge has no slice in flight: published == copied.
    pub fn quiescent(self: *const Gate) bool {
        assert(self.copied <= self.published);

        return self.copied == self.published;
    }

    /// Producer: slice `published` is written and the stream that wrote it has
    /// been synchronised, so the consumer may copy it.
    pub fn publish(self: *Gate) !void {
        assert(self.copied <= self.published);
        assert(self.published - self.copied < self.depth);

        self.mutex.lock();
        defer self.mutex.unlock();
        self.published += 1;
        self.condition.broadcast();
    }

    /// Consumer: wait for a slice this edge has not copied yet. Returns at once
    /// when one is already waiting, which is the steady state of a pipeline whose
    /// producer is ahead of this stage.
    pub fn awaitPublished(self: *Gate) !void {
        assert(self.copied <= self.published);

        self.mutex.lock();
        defer self.mutex.unlock();
        while (self.published == self.copied) {
            self.condition.timedWait(&self.mutex, self.timeout_ns) catch |err| switch (err) {
                error.Timeout => return error.stage_timeout,
            };
        }
        assert(self.published > self.copied);
    }

    /// Whether slice `slice` has been published, without waiting: the hop
    /// prefetch's question, asked between layers. Locked like every other read
    /// of the pair so it cannot see a torn count.
    pub fn isPublished(self: *Gate, slice: u32) bool {
        assert(slice < std.math.maxInt(u32));
        assert(self.depth >= 1);

        self.mutex.lock();
        defer self.mutex.unlock();
        assert(self.copied <= self.published);
        return self.published > slice;
    }

    /// Whether at least `count` slices have been copied out (retired), without
    /// waiting: the prefetch's question about its own outgoing ring slot, which
    /// is also its incoming copy's destination. Locked like `isPublished`.
    pub fn copiedAtLeast(self: *Gate, count: u32) bool {
        assert(self.depth >= 1);
        assert(count <= std.math.maxInt(u32));

        self.mutex.lock();
        defer self.mutex.unlock();
        assert(self.copied <= self.published);
        return self.copied >= count;
    }

    /// Consumer: the copy out of slot `copied % depth` has landed, so that slot
    /// may be written again.
    pub fn markCopied(self: *Gate) !void {
        assert(self.copied < self.published);
        assert(self.depth >= 1);

        self.mutex.lock();
        defer self.mutex.unlock();
        self.copied += 1;
        self.condition.broadcast();
    }

    /// Producer: wait until the ring has a free slot, i.e. until fewer than
    /// `depth` slices are in flight. Returns at once while the consumer keeps up.
    ///
    /// **This is the depth.** At `depth = 1` the wait is "every published slice
    /// has been copied", which is what bound the first cut to one slice of
    /// lookahead; at `depth = N` the producer runs `N` slices ahead and the only
    /// cost of a deeper ring is `N` residual buffers per rank.
    pub fn awaitRoom(self: *Gate) !void {
        assert(self.copied <= self.published);
        assert(self.depth >= 1);

        self.mutex.lock();
        defer self.mutex.unlock();
        while (self.published - self.copied >= self.depth) {
            self.condition.timedWait(&self.mutex, self.timeout_ns) catch |err| switch (err) {
                error.Timeout => return error.stage_timeout,
            };
        }
        assert(self.published - self.copied < self.depth);
    }
};

/// One rank's contribution: where its partial lives and which context can read
/// it.
pub const Party = struct {
    /// The context `partial` was allocated in. For the issuing rank it is its
    /// own; for a peer it is the context peer access was enabled against.
    context: *const cuda_context.Context,
    /// This rank's contribution. `allReduceSum` reads `tokens * width` f32 of
    /// it (a partial sum, row-major); `allGatherBands` reads the whole
    /// `tokens * columns` row out of it, because the band gather is in place and
    /// each party's row already holds its own band at its own offset.
    partial: cuda_context.DeviceBuffer,
};

/// The four ranks' contributions, and the streams and rendezvous the exchange
/// runs on.
pub const Collective = struct {
    /// Indexed by rank; `parties[rank]` is the issuing rank's own.
    parties: [rank_count]Party,
    rank: u32,
    /// The stream this rank's partial was written on: synchronised before the
    /// first rendezvous so a peer's read cannot land before the write.
    partial_stream: *const cuda_context.Stream,
    /// The stream the collective's single kernel runs on.
    stream: *const cuda_context.Stream,
    /// The rendezvous all four ranks meet at.
    barrier: *Barrier,

    /// Completes a **row split** in place: every rank's band of every token's
    /// row, in this rank's `target`.
    ///
    /// `target` is `[tokens][columns]` f32 and **already holds this rank's own
    /// band** at `[rank * slice, (rank + 1) * slice)`; every party's `partial`
    /// is that party's own `target` (its full `tokens * columns` row), so the
    /// three bands this rank is missing are read out of the peers' buffers at
    /// the same offset and copied in. Nothing is summed and nothing is placed
    /// twice: the gathered row is the single-device row's own bytes.
    ///
    /// In place rather than through a partial buffer because the loaded GDN
    /// block writes its `out_proj` rows straight into the residual at
    /// `out.first_row` (`exec`'s `launchConvertF32Rows`), so a partial buffer
    /// would be a second copy of an activation the device has already placed.
    pub fn allGatherBands(
        self: *const Collective,
        kernels: *const glue.Kernels,
        target: *const cuda_context.DeviceBuffer,
        tokens: u32,
        columns: u32,
    ) !void {
        assert(self.parties.len == rank_count);
        assert(self.rank < rank_count);
        assert(tokens > 0);
        assert(columns > 0);
        assert(columns % rank_count == 0);
        const slice = columns / rank_count;
        const row_bytes = @as(u64, tokens) * columns * @sizeOf(f32);
        if (target.bytes < row_bytes) {
            return error.target_too_small;
        } else {
            assert(target.bytes >= row_bytes);
        }

        try self.awaitWrites(tokens, columns);
        try glue.launchCollectiveGatherBands(
            kernels,
            self.stream.handle,
            self.bands(tokens, columns),
            self.rank,
            tokens,
            columns,
            slice,
            target.pointer,
        );
        try self.awaitReads();
    }

    /// Completes a **column split**: `target = parties[0].partial + ... +
    /// parties[3].partial`, element by element, left to right in rank order.
    ///
    /// Every party's partial is the same shape — this is a sum of four partial
    /// sums over the same output — and the whole vector is `tokens * width` f32.
    pub fn allReduceSum(
        self: *const Collective,
        kernels: *const glue.Kernels,
        target: *const cuda_context.DeviceBuffer,
        tokens: u32,
        width: u32,
    ) !void {
        assert(self.parties.len == rank_count);
        assert(self.rank < rank_count);
        assert(tokens > 0);
        assert(width > 0);
        const count = @as(u64, tokens) * width;
        assert(count <= std.math.maxInt(u32));
        if (target.bytes < count * @sizeOf(f32)) {
            return error.target_too_small;
        } else {
            assert(target.bytes >= count * @sizeOf(f32));
        }

        try self.awaitWrites(tokens, width);
        try glue.launchCollectiveSum(
            kernels,
            self.stream.handle,
            self.bands(tokens, width),
            rank_count,
            target.pointer,
            @intCast(count),
        );
        try self.awaitReads();
    }

    /// Every rank's partial as a device pointer, **in rank order**, after
    /// checking each is at least as wide as this collective reads.
    ///
    /// Rank order is the contract, not a convenience: it is what makes the sum
    /// deterministic across ranks (see the module note). A short slice is
    /// refused here rather than read past its end by a kernel.
    fn bands(
        self: *const Collective,
        tokens: u32,
        slice_columns: u32,
    ) [rank_count]cuda_driver.DevicePtr {
        assert(tokens > 0);
        assert(slice_columns > 0);

        const needed = @as(u64, tokens) * slice_columns * @sizeOf(f32);
        var pointers: [rank_count]cuda_driver.DevicePtr = undefined;
        for (self.parties, 0..) |party, index| {
            assert(party.partial.pointer != 0);
            assert(party.partial.bytes >= needed);
            assert(party.context.device_index < cuda_driver.device_count_max);
            pointers[index] = party.partial.pointer;
        }
        assert(pointers[self.rank] == self.parties[self.rank].partial.pointer);
        return pointers;
    }

    /// The write-before-read rendezvous: this rank's own partial is complete,
    /// then every rank's is.
    fn awaitWrites(
        self: *const Collective,
        tokens: u32,
        slice_columns: u32,
    ) !void {
        assert(tokens > 0);
        assert(slice_columns > 0);
        assert(self.parties[self.rank].partial.bytes >=
            @as(u64, tokens) * slice_columns * @sizeOf(f32));

        try self.partial_stream.synchronize();
        try self.barrier.wait();
    }

    /// The read-before-next-write rendezvous: this rank's kernel has finished
    /// reading its peers, so a peer may start the next layer's write.
    fn awaitReads(self: *const Collective) !void {
        assert(self.parties[self.rank].partial.pointer != 0);

        try self.stream.synchronize();
        try self.barrier.wait();
    }
};

// --- the four-rank fixture the tests run on ---------------------------------

const empty_buffer = cuda_context.DeviceBuffer{ .pointer = 0, .bytes = 0 };

/// The hidden width every shape in the tests is built from: the checkpoint's own.
pub const hidden: u32 = 2_560;

/// Repetitions per payload in the timing test: enough for a median the event
/// timer's few-microsecond quantisation cannot move.
const timing_reps: u32 = 32;

/// One rank as the test uses it: the context, its stream, the glue cubin loaded
/// in that context, and the two f32 buffers a collective reads and writes.
const TestRank = struct {
    context: cuda_context.Context,
    stream: cuda_context.Stream,
    kernels: glue.Kernels,
    partial: cuda_context.DeviceBuffer = empty_buffer,
    target: cuda_context.DeviceBuffer = empty_buffer,
};

/// The four-rank fixture: four devices, peer access enabled on every ordered
/// pair, and one shared rendezvous.
const TestFour = struct {
    devices: [cuda_driver.device_count_max]cuda_driver.Device = undefined,
    ranks: [rank_count]TestRank = undefined,
    barrier: Barrier = Barrier.init(rank_count),
    /// Bytes each of the two per-rank buffers is allocated with.
    bytes: u64 = 0,

    /// Opens every rank, or `error.SkipZigTest` when this machine has fewer than
    /// four devices or no driver — the way every device test here skips.
    fn open(bytes: u64) !TestFour {
        assert(bytes > 0);
        assert(placement.page_bytes > 0);

        var self: TestFour = .{};
        const count = cuda_driver.query_devices(self.devices[0..]) catch |err| switch (err) {
            error.driver_library_missing => return error.SkipZigTest,
            else => return err,
        };
        if (count < rank_count) {
            std.log.warn(
                "the collectives need {d} devices and the driver reports {d}",
                .{ rank_count, count },
            );
            return error.SkipZigTest;
        } else {
            assert(count >= rank_count);
        }
        self.bytes = std.mem.alignForward(u64, bytes, placement.page_bytes);
        for (0..rank_count) |index| {
            const rank: u32 = @intCast(index);
            self.ranks[rank].context = try cuda_context.Context.retain(
                &self.devices[rank],
            );
            try self.ranks[rank].context.set_current();
            self.ranks[rank].stream = try cuda_context.Stream.create();
            self.ranks[rank].kernels = try glue.Kernels.load();
            self.ranks[rank].partial = try cuda_context.DeviceBuffer.allocate(self.bytes);
            self.ranks[rank].target = try cuda_context.DeviceBuffer.allocate(self.bytes);
        }
        // Peer access is per ordered pair, and it must be on before any kernel
        // reads a peer's buffer in place.
        for (0..rank_count) |from| {
            for (0..rank_count) |to| {
                if (from == to) continue;
                try self.ranks[from].context.enable_peer_access(
                    &self.ranks[to].context,
                );
            }
        }
        return self;
    }

    fn close(self: *TestFour) void {
        assert(self.bytes > 0);
        assert(self.ranks.len == rank_count);

        for (0..rank_count) |index| {
            self.ranks[index].context.set_current() catch continue;
            if (self.ranks[index].target.pointer != 0) self.ranks[index].target.free();
            if (self.ranks[index].partial.pointer != 0) self.ranks[index].partial.free();
            self.ranks[index].kernels.deinit();
            self.ranks[index].stream.destroy();
        }
        for (0..rank_count) |index| self.ranks[index].context.release();
    }

    /// The collective as `rank` sees it.
    fn collective(self: *TestFour, rank: u32) Collective {
        assert(rank < rank_count);
        assert(self.ranks[rank].partial.pointer != 0);

        var parties: [rank_count]Party = undefined;
        for (&parties, 0..) |*party, index| {
            party.* = .{
                .context = &self.ranks[index].context,
                .partial = self.ranks[index].partial,
            };
        }
        return .{
            .parties = parties,
            .rank = rank,
            .partial_stream = &self.ranks[rank].stream,
            .stream = &self.ranks[rank].stream,
            .barrier = &self.barrier,
        };
    }
};

/// What one rank's thread is asked to do.
const Exercise = enum { sum, gather };

/// One rank's thread body.
const RankRun = struct {
    four: *TestFour,
    rank: u32,
    exercise: Exercise,
    tokens: u32,
    /// Hidden width for `sum`; the gathered row's width for `gather`.
    columns: u32,
    /// This rank's own buffer, host side: `tokens * slice` f32 for a sum (its
    /// partial sum), `tokens * columns` f32 for a band gather (its own row,
    /// with its own band already in place).
    partial: []const f32,
    /// Filled with the collected result: `tokens * columns` f32.
    collected: []f32,
    failure: ?anyerror = null,
};

fn runRank(run: *RankRun) void {
    assert(run.rank < rank_count);
    assert(run.tokens > 0);

    runOnce(run) catch |err| {
        run.failure = err;
    };
}

/// Upload the band, run the exchange, read the result back into `collected`.
fn runOnce(run: *RankRun) !void {
    assert(run.partial.len > 0);
    assert(run.collected.len > 0);

    const four = run.four;
    const rank = run.rank;
    const rank_state = &four.ranks[rank];
    try rank_state.context.set_current();
    const pinned = try cuda_context.PinnedHostBuffer.allocate(four.bytes);
    defer pinned.free();

    const upload = std.mem.sliceAsBytes(run.partial);
    @memcpy(pinned.slice()[0..upload.len], upload);
    try rank_state.stream.copy_h_to_d(&rank_state.partial, &pinned, upload.len);
    try rank_state.stream.synchronize();
    // A band gather is **in place**: the projection writes this rank's own band
    // into the target before the exchange runs, so the fixture does the same
    // rather than gathering into a buffer that holds nothing of its own.
    if (run.exercise == .gather) {
        try rank_state.stream.copy_d_to_d(
            &rank_state.target,
            &rank_state.partial,
            upload.len,
        );
        try rank_state.stream.synchronize();
    }

    const collective = four.collective(rank);
    switch (run.exercise) {
        .sum => try collective.allReduceSum(
            &rank_state.kernels,
            &rank_state.target,
            run.tokens,
            run.columns,
        ),
        .gather => try collective.allGatherBands(
            &rank_state.kernels,
            &rank_state.target,
            run.tokens,
            run.columns,
        ),
    }

    const download = std.mem.sliceAsBytes(run.collected);
    try rank_state.stream.copy_d_to_h(&pinned, &rank_state.target, download.len);
    try rank_state.stream.synchronize();
    @memcpy(download, pinned.slice()[0..download.len]);
}

/// Runs one exercise on all four ranks concurrently and joins them, naming the
/// rank that failed rather than hanging the gate.
fn runOnRanks(
    four: *TestFour,
    exercise: Exercise,
    tokens: u32,
    columns: u32,
    partials: [rank_count][]const f32,
    collected: [rank_count][]f32,
) void {
    assert(tokens > 0);
    assert(columns > 0);
    assert(partials.len == rank_count);
    assert(collected.len == rank_count);

    var runs: [rank_count]RankRun = undefined;
    var threads: [rank_count]std.Thread = undefined;
    for (&runs, 0..) |*run, index| {
        const rank: u32 = @intCast(index);
        run.* = .{
            .four = four,
            .rank = rank,
            .exercise = exercise,
            .tokens = tokens,
            .columns = columns,
            .partial = partials[rank],
            .collected = collected[rank],
        };
        threads[index] = std.Thread.spawn(.{}, runRank, .{run}) catch
            @panic("the four collective threads did not spawn");
    }
    for (threads) |thread| thread.join();
    for (runs) |run| {
        if (run.failure) |err| {
            std.debug.print(
                "collective: rank {d} failed: {s}\n",
                .{ run.rank, @errorName(err) },
            );
            @panic("a collective rank failed");
        }
    }
}

test "the four-rank all-reduce sums four known vectors exactly" {
    var four = try TestFour.open(hidden * @sizeOf(f32) * 2);
    defer four.close();

    // Four integer-valued bands, each <= 52 per element, so their sum is exact
    // in f32 whatever the association order: "exactly" here is a bit
    // comparison against the CPU sum, not a tolerance.
    var host: [rank_count][hidden]f32 = undefined;
    var collected: [rank_count][hidden]f32 = undefined;
    var expected: [hidden]f32 = undefined;
    var partials: [rank_count][]const f32 = undefined;
    var results: [rank_count][]f32 = undefined;
    for (0..rank_count) |rank| {
        for (0..hidden) |index| {
            host[rank][index] = @floatFromInt((index % 13 + 1) * (rank + 1));
        }
        partials[rank] = host[rank][0..];
        results[rank] = collected[rank][0..];
    }
    for (0..hidden) |index| {
        var total: f32 = 0.0;
        for (0..rank_count) |rank| total += host[rank][index];
        expected[index] = total;
    }
    // A sum of four different bands is not any one of them, so an exchange that
    // dropped a peer read could not land here and a passing case cannot be a
    // single rank's bytes.
    for (0..rank_count) |rank| {
        try std.testing.expect(!std.mem.eql(f32, &expected, &host[rank]));
    }

    runOnRanks(&four, .sum, 1, hidden, partials, results);
    for (0..rank_count) |rank| {
        try std.testing.expectEqualSlices(f32, &expected, &collected[rank]);
    }
    std.debug.print(
        "collective: {d} f32 ({d} B/rank) summed across {d} ranks, exact on every rank\n",
        .{ hidden, hidden * @sizeOf(f32), rank_count },
    );
}

test "the four-rank all-gather completes four known bands exactly" {
    var four = try TestFour.open(hidden * @sizeOf(f32) * 2);
    defer four.close();

    // The band gather is **in place**: rank r's own buffer already holds its own
    // band at `[r*slice, (r+1)*slice)` and every other column is poisoned, so a
    // kernel that read the wrong offset, or a band that landed in the wrong
    // place, shows up as a mismatch instead of a plausible number - and the
    // poison also proves the exchange wrote the peers' bands rather than
    // leaving what was there.
    const slice = hidden / rank_count;
    var host: [rank_count][hidden]f32 = undefined;
    var collected: [rank_count][hidden]f32 = undefined;
    var expected: [hidden]f32 = undefined;
    var partials: [rank_count][]const f32 = undefined;
    var results: [rank_count][]f32 = undefined;
    for (0..rank_count) |rank| {
        for (0..hidden) |column| {
            host[rank][column] = if (column / slice == rank)
                @floatFromInt((column % slice % 11 + 1) * (rank + 1))
            else
                -999.0;
        }
        partials[rank] = host[rank][0..];
        results[rank] = collected[rank][0..];
    }
    for (0..hidden) |column| {
        expected[column] = host[column / slice][column];
    }
    // The poison is not the answer anywhere: every column comes from a band.
    for (0..hidden) |column| {
        try std.testing.expect(expected[column] != -999.0);
    }

    runOnRanks(&four, .gather, 1, hidden, partials, results);
    for (0..rank_count) |rank| {
        try std.testing.expectEqualSlices(f32, &expected, &collected[rank]);
    }
    std.debug.print(
        "collective: {d} bands of {d} f32 completed in place into a {d}-wide row, " ++
            "exact on every rank\n",
        .{ rank_count, slice, hidden },
    );
}

test "the collectives' per-layer cost is measured at the hidden-2,560 payload" {
    var four = try TestFour.open(hidden * @sizeOf(f32) * 2);
    defer four.close();

    // The payloads one layer's dense collective moves: the hidden activation in
    // f32 at one token (10,240 B/rank) and at two (20,480 B/rank). A row split
    // moves a quarter of that per rank, which is what the gather's column below
    // shows; a column split moves three quarters, which is what the sum's does.
    const reps: u32 = timing_reps;
    const payloads = [_]u32{ 1, 2 };
    var sums: [payloads.len]f64 = undefined;
    var gathers: [payloads.len]f64 = undefined;
    for (payloads, 0..) |tokens, index| {
        const timings = try timeCollectives(&four, tokens, hidden, reps);
        sums[index] = timings.sum_us;
        gathers[index] = timings.gather_us;
        std.debug.print(
            "collective: {d} B/rank: sum {d:.3} us, gather {d:.3} us " ++
                "(slowest rank's median over {d})\n",
            .{
                @as(u64, tokens) * hidden * @sizeOf(f32),
                timings.sum_us,
                timings.gather_us,
                reps,
            },
        );
    }

    // The design's own budget: one token's communication may not cost more than
    // 1.5 ms across the model. A collective that misses it cannot be the TP4
    // plan's primitive, so this is a gate and not a print.
    //
    // The sum runs on every decoder layer (a column split would be per layer);
    // the band gather runs only on the GDN layers, because a full-attention
    // layer's `o_proj` is replicated whole.
    const sum_layers = @as(f64, @floatFromInt(placement.layer_count));
    const gather_layers = @as(f64, @floatFromInt(placement.gdn_layers));
    const sum_per_token = sums[0] * sum_layers;
    const gather_per_token = gathers[0] * gather_layers;
    std.debug.print(
        "collective: {d:.3} us/token for a sum on {d} layers and {d:.3} us/token " ++
            "for a band gather on {d} (bound {d:.1} us, 10 KB payload)\n",
        .{
            sum_per_token,
            placement.layer_count,
            gather_per_token,
            placement.gdn_layers,
            token_bound_us,
        },
    );
    try std.testing.expect(sum_per_token <= token_bound_us);
    try std.testing.expect(gather_per_token <= token_bound_us);
    // Both payloads were measured: a zero would mean the clock or the exchange
    // did not run.
    try std.testing.expect(sums[1] > 0.0);
    try std.testing.expect(gathers[1] > 0.0);
}

/// One payload's two medians: the sum and the gather, each the slowest rank's,
/// because a four-rank collective is as slow as its slowest member.
const Timings = struct {
    sum_us: f64,
    gather_us: f64,
};

/// Runs `reps` sums and `reps` gathers at `tokens x width` on all four ranks.
fn timeCollectives(
    four: *TestFour,
    tokens: u32,
    width: u32,
    reps: u32,
) !Timings {
    assert(four.bytes > 0);
    assert(tokens > 0);
    assert(width > 0);
    assert(reps > 0);

    var host: [rank_count][2 * hidden]f32 = undefined;
    var sums: [rank_count][timing_reps]f64 = undefined;
    var gathers: [rank_count][timing_reps]f64 = undefined;
    var failures: [rank_count]?anyerror = [_]?anyerror{null} ** rank_count;
    var threads: [rank_count]std.Thread = undefined;
    for (0..rank_count) |index| {
        const rank: u32 = @intCast(index);
        for (0..@as(usize, tokens) * width) |element| {
            host[rank][element] = @floatFromInt((element % 7 + 1) * (rank + 1));
        }
        threads[index] = try std.Thread.spawn(.{}, timeRank, .{
            four,                                        rank,             tokens,              width,            reps,
            host[rank][0 .. @as(usize, tokens) * width], sums[index][0..], gathers[index][0..], &failures[index],
        });
    }
    for (threads) |thread| thread.join();
    for (failures) |failure| {
        if (failure) |err| return err;
    }
    var slowest_sum: f64 = 0.0;
    var slowest_gather: f64 = 0.0;
    for (0..rank_count) |rank| {
        slowest_sum = @max(slowest_sum, medianUs(sums[rank][0..]));
        slowest_gather = @max(slowest_gather, medianUs(gathers[rank][0..]));
    }
    assert(slowest_sum > 0.0);
    assert(slowest_gather > 0.0);
    return .{ .sum_us = slowest_sum, .gather_us = slowest_gather };
}

/// One rank's timing loop: the exchange is what is timed, so the upload happens
/// once, before the clock.
fn timeRank(
    four: *TestFour,
    rank: u32,
    tokens: u32,
    width: u32,
    reps: u32,
    partial: []const f32,
    sums_us: []f64,
    gathers_us: []f64,
    failure: *?anyerror,
) void {
    assert(rank < rank_count);
    assert(reps > 0);
    assert(sums_us.len == reps);
    assert(gathers_us.len == reps);

    timeRankInner(four, rank, tokens, width, reps, partial, sums_us, gathers_us) catch |err| {
        failure.* = err;
    };
}

fn timeRankInner(
    four: *TestFour,
    rank: u32,
    tokens: u32,
    width: u32,
    reps: u32,
    partial: []const f32,
    sums_us: []f64,
    gathers_us: []f64,
) !void {
    assert(partial.len == @as(usize, tokens) * width);
    assert(four.ranks[rank].partial.bytes >= @as(u64, tokens) * width * 4);

    const rank_state = &four.ranks[rank];
    try rank_state.context.set_current();
    const pinned = try cuda_context.PinnedHostBuffer.allocate(four.bytes);
    defer pinned.free();
    const bytes = std.mem.sliceAsBytes(partial);
    @memcpy(pinned.slice()[0..bytes.len], bytes);
    try rank_state.stream.copy_h_to_d(&rank_state.partial, &pinned, bytes.len);
    // The band gather completes a target that already holds this rank's own
    // band, so the timed run starts from the same state the layer does.
    try rank_state.stream.copy_d_to_d(&rank_state.target, &rank_state.partial, bytes.len);
    try rank_state.stream.synchronize();

    const collective = four.collective(rank);
    for (0..reps) |rep| {
        var clock = try std.time.Timer.start();
        try collective.allReduceSum(
            &rank_state.kernels,
            &rank_state.target,
            tokens,
            width,
        );
        sums_us[rep] = nsToUs(clock.lap());
        clock = try std.time.Timer.start();
        try collective.allGatherBands(
            &rank_state.kernels,
            &rank_state.target,
            tokens,
            width,
        );
        gathers_us[rep] = nsToUs(clock.lap());
    }
}

test "the edge's depth is how many slices the producer may run ahead" {
    // **The number this lane exists for.** A `Gate` is host state, so its depth
    // can be checked without a device: a deep ring must let the producer publish
    // `depth` slices before it waits at all, and a single-slot ring must not let
    // it publish a second one until the first has been copied. Both are asserted
    // through the counters, because the counters are what the producer's wait
    // reads.
    inline for ([_]u32{ 1, 2, 4 }) |depth| {
        var gate = Gate.init(depth);
        try std.testing.expect(gate.quiescent());
        try std.testing.expectEqual(@as(u32, 0), gate.inFlight());

        // The producer's first `depth` slices need no room from the consumer.
        for (0..depth) |slice| {
            try std.testing.expect(!gate.isPublished(@intCast(slice)));
            try std.testing.expect(!gate.copiedAtLeast(@intCast(slice + 1)));
            try gate.awaitRoom();
            try gate.publish();
            try std.testing.expect(gate.isPublished(@intCast(slice)));
            try std.testing.expect(!gate.isPublished(@intCast(slice + 1)));
            try std.testing.expect(!gate.copiedAtLeast(@intCast(slice + 1)));
            try std.testing.expectEqual(@as(u32, @intCast(slice + 1)), gate.inFlight());
        }
        try std.testing.expectEqual(depth, gate.inFlight());

        // The next one blocks: `awaitRoom` is the wait, so ask the consumer to
        // copy exactly one slice and then room must be granted again.
        const blocked = struct {
            fn entered(g: *Gate) bool {
                return g.inFlight() == g.depth;
            }
        };
        try std.testing.expect(blocked.entered(&gate));
        try gate.markCopied();
        try std.testing.expect(gate.copiedAtLeast(1));
        try std.testing.expect(!gate.copiedAtLeast(2));
        try std.testing.expectEqual(depth - 1, gate.inFlight());
        try gate.awaitRoom();
        try gate.publish();

        // Drain: the consumer copies every slice still in flight, and the edge
        // returns to quiescent having published `depth + 1` slices and copied
        // every one of them.
        while (!gate.quiescent()) {
            try gate.awaitPublished();
            try gate.markCopied();
        }
        try std.testing.expectEqual(depth + 1, gate.copied);
        try std.testing.expectEqual(depth + 1, gate.published);
    }
    // A depth above the ring the placement sizes is refused rather than
    // silently clamped: the slot index is `slice % depth` on both sides of the
    // edge, so two ranks disagreeing about `depth` would read each other's
    // slices.
    try std.testing.expectEqual(@as(u32, 4), placement.hop_depth_max);
}

fn nsToUs(nanos: u64) f64 {
    assert(std.time.ns_per_us > 0);

    return @as(f64, @floatFromInt(nanos)) / std.time.ns_per_us;
}

/// The median of `samples`, sorted in place.
fn medianUs(samples: []f64) f64 {
    assert(samples.len > 0);

    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    const median = samples[samples.len / 2];
    assert(median >= samples[0]);
    return median;
}
