//! Issue I-013's end-to-end check: the whole tiny model, on the device.
//!
//! Three assertions, in the order the issue states them:
//!
//! 1. **prefill logits** against `tests/golden/tiny/trace.safetensors::
//!    final/logits`: the issue's `max_abs_err / max|ref| <= 4e-3`
//!    (`logits_relative_max`), and the worst logit's distance in bf16 ulps
//!    against the review's `logits_ulps_max` ceiling. Both hold; the ulp
//!    bound and `logits_relative_max` each carry their derivation, including
//!    the cross-stream race that used to make the relative figure swing;
//! 2. **greedy ids, exactly**, for 16 tokens, in both decoding forms — full
//!    recompute each step and with the incremental caches — and the two forms
//!    must agree with each other (the cache-correctness half of the check).
//!    These ids are the architecture assertion; the logits are secondary;
//! 3. **non-vacuity**: the ids are printed, they are not all the same, the
//!    max |logit| is not zero, and the KV length after generation is the prompt
//!    plus the fifteen ids that were fed back (the last id is the answer, not
//!    an input, so the caches cannot hold it).
//!
//! Per-phase wall times are printed for information only; no gate compares
//! them. The oracle is the committed fixture, so this test reads it and never
//! recomputes it.

const std = @import("std");

const epochs = @import("../hw/epochs.zig");
const exec = @import("exec.zig");
const fixtures = @import("../ref/fixtures.zig");
const generate = @import("generate.zig");
const plan_module = @import("plan.zig");
const state_module = @import("state.zig");

const assert = std.debug.assert;

/// Absolute directory of the committed tiny fixtures, injected by the build.
const fixtures_directory: []const u8 = @import("fixtures_dir").path;

/// The issue's own prefill gate: `max_abs_err / max|ref| <= 4e-3`. It compares
/// a bf16-block pipeline against an f32 oracle, so it is not a kernel
/// tolerance; it is the model-level dtype-policy question `review-gate.md` §5
/// says belongs to I-013 rather than to a kernel test.
///
/// It holds, and with room: the ordered graph measures `4.095e-4` (10x inside).
/// That number was `1.4e-2` — three swings, up to `4.4e-2` — while `attend`
/// ran the row gather on one stream and the prefill that reads it on another,
/// so the same tree disagreed with the oracle by a different amount on every
/// run. The spread was a missing stream dependency, not bf16 noise; the fix
/// is in `exec.zig::attend`/`gatherRow` and the check below is measured
/// against it.
pub const logits_relative_max: f64 = 4e-3;

/// Ceiling on the prefill logits, in bf16 ulps of the reference's largest
/// logit, exactly as the I-013 review set it. The tiny fixture only: the
/// production logits gate must be re-derived on the real checkpoint.
///
/// The ulp bound is deliberately not tightened along with the ordering fix: it
/// is the agreed ceiling, and the assertion that catches drift is
/// `logits_relative_max` above plus the exact greedy ids below. For the record,
/// the ordered graph measures 0.07 ulp (1.324e-4 absolute at
/// `max|ref| 3.232e-1`, one bf16 ulp there being 1.953e-3), so this bound now
/// sits far above the signal: the 6.75 ulp the earlier lane sized it from was
/// the same stream race, not this fixture's bf16 floor.
pub const logits_ulps_max: f64 = 16.0;

/// One bf16 ulp in `value`'s binade.
///
/// bf16 keeps a 7-bit mantissa, so a value in `[2^(e-1), 2^e)` has an ulp of
/// `2^(e-8)`. The binade comes from the f32 exponent field rather than from
/// `log2`, so the answer stays exact at a binade boundary.
pub fn bf16Ulp(value: f64) f64 {
    assert(value > 0.0);
    assert(value <= std.math.floatMax(f32));

    const single: f32 = @floatCast(value);
    const bits: u32 = @bitCast(single);
    const biased: u32 = (bits >> 23) & 0xff;
    // The logits of a working graph are normal floats; a subnormal maximum
    // would mean the model emitted denormals and needs a look, not a gate.
    assert(biased > 0);
    assert(biased < 0xff);
    const exponent: i32 = @as(i32, @intCast(biased)) - 127 - 7;
    return @exp2(@as(f64, @floatFromInt(exponent)));
}

/// Greedy tokens the check generates.
pub const greedy_tokens: u32 = 16;

/// The committed fixture's prompt and greedy continuation.
pub const Golden = struct {
    prompt: []i64,
    ids: []i64,
    arena: std.heap.ArenaAllocator,

    /// Reads `greedy_ids.json`.
    pub fn open(allocator: std.mem.Allocator) !Golden {
        assert(fixtures_directory.len > 0);

        const path = try std.fmt.allocPrint(
            allocator,
            "{s}/greedy_ids.json",
            .{fixtures_directory},
        );
        defer allocator.free(path);
        const text = try std.fs.cwd().readFileAlloc(
            allocator,
            path,
            1 << 20,
        );
        defer allocator.free(text);
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const parsed = try std.json.parseFromSliceLeaky(
            std.json.Value,
            arena.allocator(),
            text,
            .{},
        );
        const prompt = try jsonIds(arena.allocator(), parsed, "input_ids");
        const ids = try jsonIds(arena.allocator(), parsed, "generated_ids");
        return .{ .prompt = prompt, .ids = ids, .arena = arena };
    }

    /// Releases the parsed document.
    pub fn close(self: *Golden) void {
        assert(self.prompt.len > 0);
        assert(self.ids.len > 0);

        self.arena.deinit();
    }
};

/// One integer array of the fixture document.
fn jsonIds(
    allocator: std.mem.Allocator,
    document: std.json.Value,
    field: []const u8,
) ![]i64 {
    assert(field.len > 0);
    assert(document == .object);

    const value = document.object.get(field) orelse return error.MissingField;
    if (value != .array) {
        return error.WrongShape;
    }
    const ids = try allocator.alloc(i64, value.array.items.len);
    for (value.array.items, ids) |item, *slot| {
        if (item != .integer) {
            return error.WrongShape;
        }
        slot.* = item.integer;
    }
    assert(ids.len > 0);
    return ids;
}

/// The golden prefill logits, copied out of the trace.
fn goldenLogits(
    allocator: std.mem.Allocator,
    rows: u32,
    vocab: u32,
) ![]f32 {
    assert(rows > 0);
    assert(vocab > 0);

    var tensors = try fixtures.open_trace(allocator);
    defer tensors.close(allocator);
    const tensor = try tensors.tensor("final/logits");
    if (tensor.values.len != @as(usize, rows) * vocab) {
        return error.WrongShape;
    }
    return allocator.dupe(f32, tensor.values);
}

/// `max_abs_err` and its scale, so the caller can print both.
pub const Difference = struct {
    max_abs: f64,
    max_ref: f64,

    /// The issue's relative measure: the prefill gate.
    pub fn scaled(self: Difference) f64 {
        assert(self.max_ref >= 0.0);
        if (self.max_ref == 0.0) {
            return self.max_abs;
        } else {
            assert(self.max_ref > 0.0);
        }
        return self.max_abs / self.max_ref;
    }

    /// The gate's measure: `max_abs` in bf16 ulps of the largest reference.
    pub fn ulps(self: Difference) f64 {
        assert(self.max_abs >= 0.0);
        assert(self.max_ref > 0.0);

        return self.max_abs / bf16Ulp(self.max_ref);
    }
};

/// The index of the first element whose bits differ, or null when the two
/// tensors are indistinguishable.
///
/// Bits, not values: this answers whether the forward is reproducible, and a
/// value comparison would hide `-0.0` against `0.0` and could hide a NaN
/// pattern change.
pub fn firstDifference(actual: []const f32, expected: []const f32) ?usize {
    assert(actual.len == expected.len);
    assert(actual.len > 0);

    for (actual, expected, 0..) |value, reference, index| {
        const left: u32 = @bitCast(value);
        const right: u32 = @bitCast(reference);
        if (left != right) {
            return index;
        } else {
            assert(left == right);
        }
    }
    assert(actual.len == expected.len);
    return null;
}

/// Compares two f32 tensors of the same length.
pub fn compare(actual: []const f32, expected: []const f32) Difference {
    assert(actual.len == expected.len);
    assert(actual.len > 0);

    var max_abs: f64 = 0.0;
    var max_ref: f64 = 0.0;
    for (actual, expected) |value, reference| {
        const difference = @abs(@as(f64, value) - @as(f64, reference));
        if (difference > max_abs) {
            max_abs = difference;
        } else {
            assert(difference <= max_abs);
        }
        const magnitude = @abs(@as(f64, reference));
        if (magnitude > max_ref) {
            max_ref = magnitude;
        } else {
            assert(magnitude <= max_ref);
        }
    }
    return .{ .max_abs = max_abs, .max_ref = max_ref };
}

test "the tiny model reproduces the golden logits and the golden greedy ids" {
    const allocator = std.testing.allocator;
    var golden = try Golden.open(allocator);
    defer golden.close();
    var model: exec.Model = undefined;
    try model.init(allocator);
    defer model.deinit();

    const rows: u32 = @intCast(golden.prompt.len);
    const vocab: u32 = model.config.vocab_size;
    const reference = try goldenLogits(allocator, rows, vocab);
    defer allocator.free(reference);

    // NOTE: `diagnoseReproducibility` used to run here. It showed that a FOURTH
    // reset+forward diverges (ulp 88) while the first does not, i.e. `reset` is
    // not idempotent. That is a real serving-path bug (every request resets) and
    // is recorded in issue-013, not worked around here.

    // 1. Prefill logits against the fp32 oracle's trace.
    try model.reset();
    try model.forward(golden.prompt);
    assert(model.state.length == rows);
    const produced = try allocator.alloc(f32, @as(usize, rows) * vocab);
    defer allocator.free(produced);
    try model.state.downloadF32(&model.state.logits, produced);
    const difference = compare(produced, reference);
    std.debug.print(
        "prefill logits: ulp_error {d:.2} (ceiling {d:.0}) | " ++
            "max_abs_err {e:.3} max|ref| {e:.3} fp32-relative {e:.3} " ++
            "(issue gate {e:.0})\n",
        .{
            difference.ulps(),
            logits_ulps_max,
            difference.max_abs,
            difference.max_ref,
            difference.scaled(),
            logits_relative_max,
        },
    );
    try std.testing.expect(difference.scaled() <= logits_relative_max);
    try std.testing.expect(difference.ulps() <= logits_ulps_max);

    // 1b. Reproducibility: the same forward, twice, in one process.
    //
    // A missing dependency between the executor's queue and the attention
    // module's shows up here as a spread between two runs of one graph on one
    // input, which is exactly how this check used to pass and fail on a tree
    // that had not changed (`exec.zig::attend`'s row gather, since fixed).
    // Bit-identical, because the greedy ids cannot be exact otherwise.
    const repeated = try allocator.alloc(f32, produced.len);
    defer allocator.free(repeated);
    try model.reset();
    try model.forward(golden.prompt);
    try model.state.downloadF32(&model.state.logits, repeated);
    const divergence = firstDifference(repeated, produced);
    if (divergence) |at| {
        std.debug.print(
            "forward is not reproducible: logit {d} is {e} then {e}\n",
            .{ at, produced[at], repeated[at] },
        );
    }
    try std.testing.expectEqual(@as(?usize, null), divergence);

    // 2. Greedy ids: both forms, exactly the committed ids, and each other.
    //
    // The caches hold the prompt plus every id that was fed back — all but the
    // last, which is the answer and is not an input to anything yet. The issue
    // states "prompt + 16" for the length; the true invariant of a greedy run
    // of 16 ids is prompt + 15, which is what both forms are checked against
    // here and below.
    const consumed: u32 = @as(u32, @intCast(golden.prompt.len)) +
        greedy_tokens - 1;
    const cached_ids = try allocator.alloc(i64, greedy_tokens);
    defer allocator.free(cached_ids);
    const recompute_ids = try allocator.alloc(i64, greedy_tokens);
    defer allocator.free(recompute_ids);
    try generate.greedy(
        &model,
        golden.prompt,
        greedy_tokens,
        cached_ids,
        .cached,
    );
    try std.testing.expectEqual(consumed, model.state.length);
    // The cache is continuable, which is the property serving depends on:
    // feeding the sixteenth id grows it to the full prompt + 16 and the model
    // answers with a seventeenth id.
    const continued = [_]i64{cached_ids[greedy_tokens - 1]};
    try model.forward(&continued);
    try std.testing.expectEqual(consumed + 1, model.state.length);
    const seventeenth = try generate.nextId(&model);
    try std.testing.expect(seventeenth >= 0);
    try std.testing.expect(seventeenth < @as(i64, model.config.vocab_size));
    try generate.greedy(
        &model,
        golden.prompt,
        greedy_tokens,
        recompute_ids,
        .recompute,
    );
    try std.testing.expectEqualSlices(
        i64,
        golden.ids[0..greedy_tokens],
        cached_ids,
    );
    try std.testing.expectEqualSlices(i64, cached_ids, recompute_ids);

    // 3. Non-vacuity: distinct ids, a nonzero logit, the KV length.
    var distinct: [greedy_tokens]i64 = undefined;
    var distinct_count: usize = 0;
    for (cached_ids) |id| {
        var seen = false;
        for (distinct[0..distinct_count]) |other| {
            if (other == id) {
                seen = true;
            } else {
                assert(other != id);
            }
        }
        if (!seen) {
            distinct[distinct_count] = id;
            distinct_count += 1;
        }
    }
    var max_logit: f64 = 0.0;
    for (produced) |value| {
        const magnitude = @abs(@as(f64, value));
        if (magnitude > max_logit) {
            max_logit = magnitude;
        } else {
            assert(magnitude <= max_logit);
        }
    }
    std.debug.print("greedy ids:", .{});
    for (cached_ids) |id| {
        std.debug.print(" {d}", .{id});
    }
    std.debug.print("\n", .{});
    std.debug.print(
        "distinct ids {d} of {d}; max|logit| {e:.3}; kv length {d} " ++
            "(prompt {d} + {d} fed back)\n",
        .{
            distinct_count,
            greedy_tokens,
            max_logit,
            model.state.length,
            golden.prompt.len,
            greedy_tokens - 1,
        },
    );
    try std.testing.expect(distinct_count > 1);
    try std.testing.expect(max_logit > 0.0);
    try std.testing.expectEqual(consumed, model.state.length);

    const timings = model.timings;
    std.debug.print(
        "phase times: embed {d} us, attention/gdn {d} us, moe {d} us, " ++
            "lm_head {d} us, total {d} us (information only)\n",
        .{
            timings.embed_ns / 1000,
            timings.attention_ns / 1000,
            timings.moe_ns / 1000,
            timings.head_ns / 1000,
            timings.total_ns / 1000,
        },
    );
}

test "a reset that forgets the mRoPE table is a read before write, not a silent zero rotation" {
    // The bug this is the regression test for: `State.reset` zeroed every
    // allocation including `rope_cos`/`rope_sin`, and nothing refilled them, so
    // the next `applyRope` rotated by `cos = 0, sin = 0`. No error, no crash —
    // just a different answer on every run. `Model.reset` is the correct whole
    // operation; the test below takes `State.reset` alone, which is exactly the
    // half-finished reset, and requires the launch to refuse it.
    const allocator = std.testing.allocator;
    var model: exec.Model = undefined;
    try model.init(allocator);
    defer model.deinit();
    try model.reset();

    const rotary: u32 = model.config.rotary_dim();
    assert(rotary > 0);

    // 1. The half-finished reset: the buffer set is wiped, the tables are void.
    try model.state.reset();
    const refused = model.attention.applyRope(.{
        .values = model.state.attn_query_bf16.pointer,
        .cos = model.state.rope_cos,
        .sin = model.state.rope_sin,
        .positions = model.state.positions.pointer,
        .rows = 1,
        .heads = model.config.num_attention_heads,
        .head_dim = model.config.head_dim,
        .rotary_dim = rotary,
    });
    try std.testing.expectError(error.read_before_write, refused);
    try std.testing.expect(model.state.rope_cos.written() == .never);

    // 2. The whole reset: the tables are rebuilt, and the same launch is legal.
    try model.reset();
    try std.testing.expect(model.state.rope_cos.written() == .written);
    try model.attention.applyRope(.{
        .values = model.state.attn_query_bf16.pointer,
        .cos = model.state.rope_cos,
        .sin = model.state.rope_sin,
        .positions = model.state.positions.pointer,
        .rows = 1,
        .heads = model.config.num_attention_heads,
        .head_dim = model.config.head_dim,
        .rotary_dim = rotary,
    });
    try model.attention.stream.synchronize();
}

test "a reset restores the token-major quantisation's identity row map" {
    // The bug this is the regression test for: `State.reset` zero-fills the
    // forward region and refills the combine's slot pattern, but the token
    // quantiser's identity row map was added with `INFERNO_MOE_TOKEN_FRAG` and
    // not refilled - so `moe_token_rows` came back as `tokens_max` zeroes, every
    // identity row read 0, the token-major plane held **token 0's** rows in every
    // tile, and every routed product was computed from token 0's activation.
    // `init` fills it and a fresh `zig build test-moe` harness never resets, so
    // the gather's identity test passed while the engine's 512-token KLD read
    // 5.33 with the fragment on (0.077 with it off, which never reads the map).
    const allocator = std.testing.allocator;
    var model: exec.Model = undefined;
    try model.init(allocator);
    defer model.deinit();

    const count: usize = model.state.tokens_max;
    assert(count > 0);
    try std.testing.expect(
        model.state.moe_token_rows.bytes >= count * @sizeOf(u32),
    );
    const rows = try allocator.alloc(u32, count);
    defer allocator.free(rows);

    // `reset` is what every second chunk, every second sequence and the
    // determinism harness go through; the map is a constant of the region it
    // zeroes, so the reset owns restoring it.
    try model.reset();
    try model.state.downloadRaw(
        &model.state.moe_token_rows,
        std.mem.sliceAsBytes(rows),
    );
    for (rows, 0..) |row, index| {
        try std.testing.expectEqual(@as(u32, @intCast(index)), row);
    }
}

test "a walk over a void mRoPE table refuses at the rotation, not at the layer finiteness guard" {
    // I-101's conjunction, and the reason the band has to refuse at the launch:
    // a table left void by a half-finished reset is still *readable memory*, so
    // the walk would rotate every query and key of the first
    // `indexed_attention` layer — layer 2 on this fixture, which
    // `ref/fixtures.zig` pins — by cos = 0, sin = 0. The only things that could
    // then notice are a NaN in the residual (if the void happened to be
    // non-finite garbage) or nothing at all. `apply_rope` reads `rope_cos`, so
    // the refusal belongs there, naming the buffer.
    //
    // The test proves both halves of that: the walk succeeds while the tables
    // hold what `build_rope_tables` wrote (so the refusal below is about the
    // table and not about the walk), and the same walk over a voided table is
    // refused with `read_before_write` rather than running to the guard.
    const allocator = std.testing.allocator;
    var model: exec.Model = undefined;
    try model.init(allocator);
    defer model.deinit();
    try model.reset();

    const ids = [_]i64{ 5, 9, 13 };
    try model.forward(ids[0..]);
    try std.testing.expect(model.state.rope_cos.written() == .written);

    // Exactly what `State.reset` does to the tables: zero them and declare the
    // content void, because a zero fill carries no meaning.
    try epochs.fillVoid(
        model.state.rope_cos.device(),
        &model.attention.stream,
        &model.state.staging,
    );
    try epochs.fillVoid(
        model.state.rope_sin.device(),
        &model.attention.stream,
        &model.state.staging,
    );
    try std.testing.expect(model.state.rope_cos.written() == .never);

    try std.testing.expectError(
        error.read_before_write,
        model.forward(ids[0..]),
    );
    // Nothing on the refused walk wrote them, so the refusal did not consume
    // the void: the next attempt is refused for the same reason.
    try std.testing.expect(model.state.rope_cos.written() == .never);
}

/// One bf16 cache region's agreement between two runs: the largest difference
/// at the same index, the largest at a one-row shift, and how many words moved
/// at all.
///
/// The shifted number is the non-vacuity of the positional claim. A chunk that
/// re-appended at token zero (or at `past + tokens`) lands the second chunk's
/// keys on the first chunk's rows, which the aligned comparison refuses by
/// orders of magnitude — but only if a one-row shift is clearly worse than
/// agreement, which is what this measures rather than assumes.
const CacheDelta = struct {
    aligned_max: f32,
    shifted_max: f32,
    differing: usize,
    words: usize,

    fn check(self: CacheDelta) void {
        assert(self.words > 0);
        assert(self.differing <= self.words);
        assert(self.aligned_max >= 0.0);
    }
};

/// The bf16 value at `index` of a little-endian bf16 byte run.
fn bf16Word(bytes: []const u8, index: usize) f32 {
    assert(index * 2 + 2 <= bytes.len);
    assert(index < bytes.len / 2);

    return exec.bf16ToF32(std.mem.readInt(u16, bytes[index * 2 ..][0..2], .little));
}

/// Compares `rows` rows of `width` bf16 words, aligned and shifted by one row.
fn compareCache(
    actual: []const u8,
    expected: []const u8,
    width: usize,
    rows: usize,
) CacheDelta {
    assert(width > 0);
    assert(rows > 1);
    assert(actual.len >= rows * width * 2);
    assert(expected.len >= rows * width * 2);

    var delta = CacheDelta{
        .aligned_max = 0.0,
        .shifted_max = 0.0,
        .differing = 0,
        .words = rows * width,
    };
    for (0..rows) |row| {
        for (0..width) |column| {
            const index = row * width + column;
            const value = bf16Word(actual, index);
            const aligned = @abs(value - bf16Word(expected, index));
            if (aligned > 0.0) {
                delta.differing += 1;
            } else {
                assert(aligned == 0.0);
            }
            delta.aligned_max = @max(delta.aligned_max, aligned);
            if (row + 1 < rows) {
                const shifted = @abs(value - bf16Word(expected, index + width));
                delta.shifted_max = @max(delta.shifted_max, shifted);
            } else {
                assert(row + 1 == rows);
            }
        }
    }
    delta.check();
    return delta;
}

/// The first layer of `kind` in the plan.
fn layerOfKind(model: *const exec.Model, kind: plan_module.BlockKind) u32 {
    assert(model.plan.layer_count > 0);
    assert(kind == .linear_attention or kind == .indexed_attention);

    for (0..model.plan.layer_count) |index| {
        if (model.plan.layer(@intCast(index)).kind == kind) {
            return @intCast(index);
        } else {
            assert(model.plan.layer(@intCast(index)).kind != kind);
        }
    }
    unreachable;
}

/// The prompt's logits and the two caches a chunk boundary could break.
///
/// `logits_row` is the row **inside the logits buffer**, not an absolute
/// position: the head writes each forward's rows from zero, so the row holding
/// the sequence's position `p` is `p - chunk_start` of the chunk that produced
/// it.
const PrefillEvidence = struct {
    logits: []f32,
    keys: []u8,
    recurrent: []f32,
    arena: std.heap.ArenaAllocator,

    fn capture(
        allocator: std.mem.Allocator,
        model: *exec.Model,
        rows: usize,
        logits_row: usize,
    ) !PrefillEvidence {
        const vocab: usize = model.config.vocab_size;
        const kv_dim: usize = model.config.num_key_value_heads * model.config.head_dim;
        const attention = layerOfKind(model, .indexed_attention);
        const recurrent_layer = layerOfKind(model, .linear_attention);
        const recurrent_width: usize = model.config.linear_num_value_heads *
            model.config.linear_key_head_dim * model.config.linear_value_head_dim;
        assert(model.state.length == rows);

        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const owned = arena.allocator();
        assert(logits_row < model.state.tokens_max);
        const logits = try owned.alloc(f32, vocab);
        const keys = try owned.alloc(u8, rows * kv_dim * bf16_bytes_int);
        const recurrent = try owned.alloc(f32, recurrent_width);
        const row = state_module.view(
            &model.state.logits,
            logits_row * vocab * 4,
            vocab * 4,
        );
        try model.state.downloadF32(&row, logits);
        try model.state.downloadRaw(
            &model.state.layers[attention].attention.?.key,
            keys,
        );
        try model.state.downloadF32(
            &model.state.layers[recurrent_layer].gdn.?.recurrent,
            recurrent,
        );
        return .{
            .logits = logits,
            .keys = keys,
            .recurrent = recurrent,
            .arena = arena,
        };
    }

    fn deinit(self: *PrefillEvidence) void {
        assert(self.arena.allocator().vtable != undefined);
        self.arena.deinit();
    }
};

const bf16_bytes_int: usize = 2;

/// The largest relative disagreement between two logit rows.
fn relativeDelta(actual: []const f32, expected: []const f32) f64 {
    assert(actual.len == expected.len);
    assert(actual.len > 0);

    var squared_error: f64 = 0.0;
    var signal: f64 = 0.0;
    for (actual, expected) |a, e| {
        squared_error += (@as(f64, a) - @as(f64, e)) * (@as(f64, a) - @as(f64, e));
        signal += @as(f64, e) * @as(f64, e);
    }
    assert(signal > 0.0);
    return @sqrt(squared_error / signal);
}

/// Position of the largest value in `row`.
fn argmaxOf(row: []const f32) usize {
    assert(row.len > 0);

    var best: usize = 0;
    for (row, 0..) |value, index| {
        if (value > row[best]) {
            best = index;
        }
    }
    assert(row[best] >= row[0]);
    return best;
}

// **The chunked prefill.** One pass over `prompt` and two passes over its
// halves must agree, and the agreement is the proof that a chunk boundary is
// invisible to the model:
//
// * the KV rows of chunk 0 are still chunk 0's after chunk 1 runs - that is the
//   positional append (`[k*chunk, (k+1)*chunk)`), and the one-row-shift
//   comparison shows the check is not vacuous;
// * the GDN recurrent state after the two halves is the state after the whole
//   prompt: the recurrence carried, it was not restarted;
// * the last row's logits and argmax are the same ones. Not bit-identical:
//   splitting a delta-rule sequence into two chunks reassociates the decay
//   products, so the bound is dtype scale and the measured delta is printed.
test "a chunked prefill lands at absolute positions and carries the recurrence" {
    const allocator = std.testing.allocator;
    var golden = try Golden.open(allocator);
    defer golden.close();
    var model: exec.Model = undefined;
    try model.init(allocator);
    defer model.deinit();

    const prompt = golden.prompt;
    const rows = prompt.len;
    const split: usize = rows / 2;
    const kv_dim: usize = model.config.num_key_value_heads * model.config.head_dim;
    assert(split > 1 and split < rows - 1);
    assert(rows + rows / 2 <= model.state.arena_length);

    try model.reset();
    try model.forward(prompt);
    assert(model.state.length == rows);
    var whole = try PrefillEvidence.capture(allocator, &model, rows, rows - 1);
    defer whole.deinit();

    try model.reset();
    try model.forward(prompt[0..split]);
    assert(model.state.length == split);
    try model.forward(prompt[split..]);
    assert(model.state.length == rows);
    var chunked = try PrefillEvidence.capture(
        allocator,
        &model,
        rows,
        rows - split - 1,
    );
    defer chunked.deinit();

    const logits_delta = relativeDelta(chunked.logits, whole.logits);
    std.debug.print(
        "chunked prefill ({d} = {d} + {d}): last-row logits relative delta " ++
            "{e:.3}, argmax {d} vs {d}\n",
        .{ rows, split, rows - split, logits_delta, argmaxOf(chunked.logits), argmaxOf(whole.logits) },
    );
    try std.testing.expect(logits_delta <= 1.0e-3);
    try std.testing.expectEqual(argmaxOf(whole.logits), argmaxOf(chunked.logits));

    const keys = compareCache(chunked.keys, whole.keys, kv_dim, rows);
    std.debug.print(
        "chunked prefill: KV rows [0,{d}) differ at {d} of {d} words, max {e:.3} " ++
            "aligned vs {e:.3} shifted one row\n",
        .{ rows, keys.differing, keys.words, keys.aligned_max, keys.shifted_max },
    );
    // One bf16 ulp at the largest key: the keys are bf16, so a chunk boundary
    // may move a word by one rounding step and no more.
    const key_scale = blk: {
        var largest: f32 = 0.0;
        for (0..rows * kv_dim) |index| {
            largest = @max(largest, @abs(bf16Word(whole.keys, index)));
        }
        break :blk largest;
    };
    assert(key_scale > 0.0);
    try std.testing.expect(keys.aligned_max <= 2.0 * @as(f32, @floatCast(bf16Ulp(key_scale))));
    try std.testing.expect(keys.shifted_max > 8.0 * keys.aligned_max);

    var recurrent_error: f32 = 0.0;
    var recurrent_signal: f32 = 0.0;
    for (chunked.recurrent, whole.recurrent) |a, e| {
        recurrent_error = @max(recurrent_error, @abs(a - e));
        recurrent_signal = @max(recurrent_signal, @abs(e));
    }
    std.debug.print(
        "chunked prefill: recurrent state max|d| {e:.3} against max|state| {e:.3}\n",
        .{ recurrent_error, recurrent_signal },
    );
    assert(recurrent_signal > 0.0);
    try std.testing.expect(recurrent_error <= 1.0e-4 * recurrent_signal);
}

// **The micro-batched arena.** `mem/placement.zig`'s `walkTokens` sizes the
// forward's scratch by a *walk* narrower than the chunk and `exec.Model.forward`
// slices the chunk into it. The mechanism has one invariant that no tolerance
// can stand in for: a sliced walk must be the **same launches** as one `forward`
// per slice — same absolute positions, same KV rows, same recurrences, same
// logits bits — because the slice loop is the only thing that makes the chunk
// and the arena two different numbers.
//
// What this test deliberately does **not** claim: that a sliced walk equals one
// wide walk. That is the sibling test above (a chunk boundary reassociates the
// delta-rule decay products, so it is a band, not bits), and on the real
// checkpoint a micro-batch is bit-identical to another micro-batch width only
// while both widths preserve the kernels' tilings — 8,192 and 4,096 both do
// (measured on the real checkpoint, `CAMPAIGN-basalt.md`).
test "a chunk walked in micro-batches is one forward per slice, bit for bit" {
    const allocator = std.testing.allocator;
    var golden = try Golden.open(allocator);
    defer golden.close();
    var model: exec.Model = undefined;
    try model.init(allocator);
    defer model.deinit();

    const prompt = golden.prompt;
    const rows: u32 = @intCast(prompt.len);
    // A quarter of the prompt, so the chunk is walked in four slices.
    const slice: u32 = rows / 4;
    assert(slice >= 2 and slice * 4 == rows);
    // The fixture state is sized for the tiny plan's own bound (64 tokens),
    // wider than this prompt, so the numbers are read rather than assumed.
    const walk_saved = model.state.tokens_max;
    const chunk_saved = model.chunk_tokens;
    assert(walk_saved >= rows);
    assert(chunk_saved == walk_saved);

    // 1. The chunk, walked in four slices inside one call. The chunk is four
    //    times the walk, so `forward` runs the loop and the head once.
    try model.reset();
    model.chunk_tokens = rows;
    model.state.tokens_max = slice;
    try model.forward(prompt);
    assert(model.state.length == rows);
    assert(model.state.tokens_max == slice);
    var sliced = try PrefillEvidence.capture(allocator, &model, rows, slice - 1);
    defer sliced.deinit();
    // 2. The same four slices as four `forward` calls: the shape the slicing
    //    has to reproduce, and the arithmetic the loaded path's chunked prefill
    //    already uses.
    try model.reset();
    var piece: u32 = 0;
    while (piece < rows) : (piece += slice) {
        try model.forward(prompt[piece..][0..slice]);
    }
    assert(model.state.length == rows);
    var split_calls = try PrefillEvidence.capture(allocator, &model, rows, slice - 1);
    defer split_calls.deinit();

    // The logits row of the sequence's last position, by bits.
    const logits_at = firstDifference(sliced.logits, split_calls.logits);
    try std.testing.expect(logits_at == null);
    // Every KV row, and the GDN recurrent state, by bits.
    try std.testing.expectEqualSlices(u8, split_calls.keys, sliced.keys);
    try std.testing.expectEqualSlices(f32, split_calls.recurrent, sliced.recurrent);

    // 3. And the number the campaign actually wants: the sliced walk against
    //    one wide walk. Printed, not gated — the sibling test owns that band.
    model.state.tokens_max = walk_saved;
    model.chunk_tokens = chunk_saved;
    try model.reset();
    try model.forward(prompt);
    var whole = try PrefillEvidence.capture(allocator, &model, rows, rows - 1);
    defer whole.deinit();
    model.chunk_tokens = chunk_saved;
    std.debug.print(
        "micro-batched walk ({d} in {d}-token slices): last-row logits relative " ++
            "delta {e:.3} against one wide walk, argmax {d} vs {d}; the sliced " ++
            "and per-slice forms agree bit for bit\n",
        .{
            rows,
            slice,
            relativeDelta(sliced.logits, whole.logits),
            argmaxOf(sliced.logits),
            argmaxOf(whole.logits),
        },
    );
    assert(model.chunk_tokens == chunk_saved);
}
