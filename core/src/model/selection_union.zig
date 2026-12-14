//! The union gather a prefill batch needs once its rows stop selecting the
//! whole prefix they see (I-083).
//!
//! While `selectionsNest` holds — `visible <= block_topk * ratio + ratio - 1`,
//! 2051 tokens on the checkpoint — every row of a batch selects the whole
//! prefix it can see, so the last row's list already *is* the batch's union and
//! the kernel's own causal mask is exactly each row's QSA selection
//! (`exec.attendBatch`). Past that ceiling the indexer drops blocks by score and
//! two rows of one batch select different sets, so a shared gather needs two
//! things the last row's list cannot supply:
//!
//! * the **union** of the rows' selected token positions. Its width is not
//!   `slots` plus one run per row: the rows are a few tokens apart, so their
//!   top-k block sets differ by however many blocks reorder near the k-th place,
//!   and the measured cost of that is why the engine sizes the gather by
//!   `prefill_mma_rows * slots` — every row of a full batch keeping its own
//!   `slots`, which is the structural maximum, so a batch can never overflow it.
//!   (I-083's own arithmetic, `slots + (rows - 1) * ratio`, fits only the first
//!   few batches of a chunk past 2,051: measured, 4 of 28. I-083 sized the
//!   buffers by `min(prefill_mma_rows * slots, arena_length)` instead, which made
//!   them grow with the context while the plan's term was constant; I-084 caps
//!   them at the structural maximum, which is a constant.)
//! * a **per-row bitmap** over that union, bit `slot` set when the row selected
//!   the union's `slot`-th token. `attn_prefill_mma` and `attn_prefill` both
//!   take it (`selection_mask`) and score a cleared bit as `-inf`, so the
//!   union gather itself is never modified by a row's selection.
//!
//! The union is emitted in **ascending token order**. That is not required for
//! correctness — the mask is what keeps a row's arithmetic identical — but it
//! makes the gather walk the KV arena forwards instead of in the indexer's score
//! order, and it makes the mask a set of ascending runs, which is what the
//! tests compare against.
//!
//! The builder is host-side. The alternative, a device kernel, keeps the async
//! chain intact but needs *both* a block bitmap in shared memory and the union
//! count back on the host before `attn_prefill_mma` can be launched (its
//! `count` is a launch argument), so it returns to the host either way. The
//! host cost is one download of the batch's `rows * slots` selection words,
//! one upload of the union index and its mask, and the merge below. Both are
//! measured against the per-row path in `exec.attendUnion`.

const std = @import("std");

const assert = std.debug.assert;

/// A built union: the ascending token positions, and the per-row bitmap over
/// them.
pub const Union = struct {
    /// How many entries of `index` the union really has. The rest of the buffer
    /// is untouched.
    count: u32,
    /// `[count]` ascending absolute token positions.
    index: []const i32,
    /// `rows * stride` bits, row-major: bit `slot` of row `r` is set when row
    /// `r` selected `index[slot]`.
    mask: []u32,
    /// Words per row in `mask`: `ceil(count / 32)`, which is the stride
    /// `attn_prefill_mma` computes from its own `count` argument.
    stride: u32,
};

/// Why a union could not be built.
pub const Error = error{
    /// The rows' selections do not fit the capacity the caller reserved. The
    /// caller falls back to one launch per row, which is the arithmetic the
    /// engine ran before the batch shared a gather.
    UnionOverflow,
    /// A row listed a position outside the `seen` bitmap, which is a selection
    /// the indexer must never produce.
    PositionOutOfRange,
    /// A row's count exceeds the per-row slot bound.
    CountOutOfRange,
};

/// Words of `[rows, ceil(slots / 32)]` the bitmap occupies.
pub fn maskWords(slots: u32) u32 {
    assert(slots > 0);

    return (slots + 31) / 32;
}

/// Builds the union of `rows` selection lists and their per-row bitmaps.
///
/// `lists` is `rows * slots` i32 words, row-major, each row's first `counts[r]`
/// entries a selected absolute token position (the indexer pads the rest with
/// `-1`). `seen` is a bitmap of at least every position any row lists, `slot_of`
/// one i32 per bit of `seen`, `index_out` `capacity` words and `mask_out`
/// `rows * maskWords(index_out.len)`. Nothing is allocated: the engine allocates all
/// five once, at init.
pub fn build(
    lists: []const i32,
    counts: []const u32,
    rows: u32,
    slots: u32,
    seen: []u32,
    slot_of: []i32,
    index_out: []i32,
    mask_out: []u32,
) Error!Union {
    assert(rows > 0);
    assert(slots > 0);
    assert(lists.len >= @as(usize, rows) * slots);
    assert(counts.len >= rows);
    assert(seen.len > 0);
    assert(slot_of.len > 0);
    assert(slot_of.len <= @as(usize, @intCast(@as(u32, @intCast(seen.len)) * 32)));

    const cap: u32 = @intCast(index_out.len);
    assert(cap > 0);
    assert(index_out.len >= slots);
    assert(mask_out.len >= @as(usize, rows) * maskWords(cap));

    const highest = try mark(lists, counts, rows, slots, seen, slot_of.len);
    const count = try scatter(seen, highest, slot_of, index_out, cap);
    const stride = maskWords(count);
    assert(stride <= maskWords(@intCast(index_out.len)));
    const mask = mask_out[0 .. @as(usize, rows) * stride];
    @memset(mask, 0);
    for (0..rows) |row| {
        const row_mask = mask[row * stride ..][0..stride];
        for (0..counts[row]) |item| {
            const position = lists[row * slots + item];
            assert(position >= 0);
            const slot = slot_of[@intCast(position)];
            assert(slot >= 0);
            assert(slot < count);
            setBit(row_mask, @intCast(slot));
        }
    }
    assert(count <= index_out.len);
    assert(stride * 32 >= count);
    return .{
        .count = count,
        .index = index_out[0..count],
        .mask = mask,
        .stride = stride,
    };
}

/// Sets the bit of every position the `rows` lists select, and returns the
/// highest position plus one.
///
/// `limit` bounds a listed position: the bitmap's bits and the `slot_of` map's
/// entries are both indexed by position, so a list that names one past either is
/// refused rather than read.
fn mark(
    lists: []const i32,
    counts: []const u32,
    rows: u32,
    slots: u32,
    seen: []u32,
    limit: usize,
) Error!u32 {
    assert(rows > 0);
    assert(slots > 0);
    assert(seen.len > 0);
    assert(limit > 0);

    @memset(seen, 0);
    var highest: u32 = 0;
    for (0..rows) |row| {
        const count = counts[row];
        if (count > slots) {
            return Error.CountOutOfRange;
        }
        for (0..count) |item| {
            const position = lists[row * slots + item];
            if (position < 0) {
                return Error.PositionOutOfRange;
            }
            const at: u32 = @intCast(position);
            if (at >= @as(u32, @intCast(seen.len * 32)) or at >= limit) {
                return Error.PositionOutOfRange;
            }
            setBit(seen, at);
            highest = @max(highest, at + 1);
        }
    }
    return highest;
}

/// How many slots `groupSlots` would emit for the same mask rows, without
/// emitting them.
///
/// A caller that must place several lists at one stride has to know the widest
/// of them - and whether all of them fit - before it can place any, so the choice
/// between the list layout and the shared order is made on this arithmetic
/// rather than on a buffer it has already written into.
pub fn groupWidth(mask: []const u32, rows: u32, stride: u32, count: u32) u32 {
    assert(rows > 0);
    assert(stride > 0);
    assert(count > 0);
    assert(mask.len >= @as(usize, rows) * stride);
    assert(stride * 32 >= count);

    var total: u32 = 0;
    var word: u32 = 0;
    while (word < stride) : (word += 1) {
        var bits: u32 = 0;
        var row: u32 = 0;
        while (row < rows) : (row += 1) {
            bits |= mask[@as(usize, row) * stride + word];
        }
        // The last word can carry padding bits past `count`, and those are not
        // slots: `groupSlots` stops there, so this must too.
        const remaining: u32 = count - word * 32;
        total += if (remaining >= 32) @popCount(bits) else @popCount(bits & maskLow(remaining));
    }
    return total;
}

/// The low `bits` bits of a word, `bits` in `1..31`.
fn maskLow(bits: u32) u32 {
    assert(bits > 0);
    assert(bits < 32);

    return (@as(u32, 1) << @intCast(bits)) - 1;
}

/// Writes the slots **any** of `rows` masks has set, ascending, into `out`, and
/// returns how many there are.
///
/// A mask is one row's bits over a union (`build`'s `Union.mask`), so this is the
/// union of a *group* of rows within a union the whole batch already gathered -
/// the engine's per-m-tile key list. Sixteen rows of a thirty-two-row batch
/// select about 6,275 of its 7,846 keys (measured, `INFERNO_UNION_PROBE`), and
/// those 1,571 others are exact zeros in the group's softmax: `exp(-inf) = 0` for
/// all sixteen, so dropping them from the *iteration* changes only which 64-key
/// tile each survivor lands in, i.e. the PV product's fp32 grouping.
pub fn groupSlots(
    mask: []const u32,
    rows: u32,
    stride: u32,
    count: u32,
    out: []i32,
) u32 {
    assert(rows > 0);
    assert(stride > 0);
    assert(count > 0);
    assert(mask.len >= @as(usize, rows) * stride);
    assert(stride * 32 >= count);
    // Sized for **this group's** width, not for the union: a caller that lays
    // several groups out back to back knows the total only from `groupWidth`, so
    // `out` is the region this group may fill and the assert below is the check
    // that the two agree rather than a bound the caller has to over-reserve.
    assert(out.len > 0);

    var written: u32 = 0;
    var word: u32 = 0;
    while (word < stride) : (word += 1) {
        var bits: u32 = 0;
        var row: u32 = 0;
        while (row < rows) : (row += 1) {
            bits |= mask[@as(usize, row) * stride + word];
        }
        while (bits != 0) {
            const at = word * 32 + @ctz(bits);
            if (at >= count) {
                break;
            }
            assert(written < out.len);
            out[written] = @intCast(at);
            written += 1;
            bits &= bits - 1;
        }
    }
    assert(written <= count);
    return written;
}

/// Writes every set position of `seen[0..highest]` ascending into `index_out`,
/// recording its slot in `slot_of`, and returns the count.
fn scatter(
    seen: []const u32,
    highest: u32,
    slot_of: []i32,
    index_out: []i32,
    cap: u32,
) Error!u32 {
    assert(seen.len > 0);
    assert(highest <= @as(u32, @intCast(seen.len * 32)));
    assert(slot_of.len >= highest);
    assert(cap > 0);

    var count: u32 = 0;
    var position: u32 = 0;
    while (position < highest) {
        const word = seen[position / 32];
        if (word == 0) {
            // Nothing set in this whole word: skip it in one test.
            position = (position / 32 + 1) * 32;
            continue;
        }
        if ((word >> @intCast(position % 32)) & 1 != 0) {
            if (count >= cap or count >= @as(u32, @intCast(index_out.len))) {
                return Error.UnionOverflow;
            }
            index_out[count] = @intCast(position);
            slot_of[position] = @intCast(count);
            count += 1;
        }
        position += 1;
    }
    assert(count <= cap);
    return count;
}

/// Sets bit `at` of a bitmap.
fn setBit(bits: []u32, at: u32) void {
    assert(bits.len > 0);
    assert(at < bits.len * 32);

    bits[at / 32] |= @as(u32, 1) << @intCast(at % 32);
}

/// Whether bit `at` of a bitmap is set.
fn hasBit(bits: []const u32, at: u32) bool {
    assert(bits.len > 0);
    assert(at < bits.len * 32);

    return (bits[at / 32] >> @intCast(at % 32)) & 1 != 0;
}

test "a row group's slots are the union of its bits, and no other row's" {
    // Two tiles of two rows over a six-entry union. Row 0 marks {0, 2}, row 1
    // {0, 3, 5}, row 2 {1}, row 3 nothing: tile 0's list is {0, 2, 3, 5} and tile
    // 1's is {1}, which is exactly what each group's softmax can see.
    const mask = [_]u32{ 0b000101, 0b100101, 0b000010, 0b000000 };
    var out: [6]i32 = undefined;
    const first = groupSlots(&mask, 2, 1, 6, &out);
    try std.testing.expectEqual(@as(u32, 4), first);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 0, 2, 3, 5 }, out[0..first]);
    const second = groupSlots(mask[2..], 2, 1, 6, &out);
    try std.testing.expectEqual(@as(u32, 1), second);
    try std.testing.expectEqualSlices(i32, &[_]i32{1}, out[0..second]);
}

test "a union of nested rows is the last row's list, in ascending order" {
    // Inside `visible <= 2051` the rows nest: row 1's selection contains row
    // 0's, so the union is row 1's list and every row's mask marks a prefix of
    // it. This is the case the fast path handles without a mask; the builder
    // must agree with it so the two paths cannot disagree about what a row sees.
    const slots: u32 = 8;
    const lists = [_]i32{ 4, 5, 6, 7, 0, 0, 0, 0, 0, 1, 2, 4, 5, 6, 7, 0 };
    const counts = [_]u32{ 4, 7 };
    var seen: [1]u32 = undefined;
    var slot_of: [32]i32 = undefined;
    var index: [12]i32 = undefined;
    var mask: [2]u32 = undefined;
    const gathered = try build(
        &lists,
        &counts,
        2,
        slots,
        &seen,
        &slot_of,
        &index,
        &mask,
    );
    try std.testing.expectEqual(@as(u32, 7), gathered.count);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 0, 1, 2, 4, 5, 6, 7 }, gathered.index);
    try std.testing.expectEqual(@as(u32, 1), gathered.stride);
    // Row 0 selected {4,5,6,7}: bits 3..6 of the union. Row 1, everything.
    try std.testing.expectEqual(@as(u32, 0b1111000), gathered.mask[0]);
    try std.testing.expectEqual(@as(u32, 0b1111111), gathered.mask[1]);
}

test "a union of diverging rows carries every row's keys and none it did not select" {
    // Past 2051 the rows drop different blocks. Two rows that share the newest
    // tokens and disagree about the old ones is the shape that needs a bitmap:
    // neither row's list contains the other's, and the union has entries from
    // both.
    const slots: u32 = 6;
    const lists = [_]i32{ 0, 1, 5, 6, 7, 8, 2, 3, 5, 6, 7, 8 };
    const counts = [_]u32{ 6, 6 };
    var seen: [1]u32 = undefined;
    var slot_of: [32]i32 = undefined;
    var index: [10]i32 = undefined;
    var mask: [2]u32 = undefined;
    const gathered = try build(
        &lists,
        &counts,
        2,
        slots,
        &seen,
        &slot_of,
        &index,
        &mask,
    );
    try std.testing.expectEqual(@as(u32, 8), gathered.count);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 0, 1, 2, 3, 5, 6, 7, 8 }, gathered.index);
    // Row 0: {0,1,5,6,7,8}; row 1: {2,3,5,6,7,8}. Neither is a subset.
    try std.testing.expectEqual(@as(u32, 0b11110011), gathered.mask[0]);
    try std.testing.expectEqual(@as(u32, 0b11111100), gathered.mask[1]);
    // The claim the kernel's masking rests on: the keys a row attends to are
    // exactly the keys it selected — no union entry leaks into a row that did
    // not select it, and no selected key is missing from the union.
    for (0..2) |row| {
        var kept: u32 = 0;
        for (0..gathered.count) |slot| {
            const position = gathered.index[slot];
            var selected = false;
            for (0..counts[row]) |item| {
                if (lists[row * slots + item] == position) {
                    selected = true;
                }
            }
            const marked = hasBit(
                gathered.mask[row * gathered.stride ..],
                @intCast(slot),
            );
            try std.testing.expectEqual(selected, marked);
            if (selected) {
                kept += 1;
            }
        }
        try std.testing.expectEqual(counts[row], kept);
    }
}

test "a union past its capacity is refused, not truncated" {
    // Four rows whose selections are disjoint: 4 * 4 = 16 entries against a
    // capacity of the caller's index buffer (16 here). One entry past it and the
    // builder must refuse, because a truncated union would silently drop keys a
    // row selected.
    const slots: u32 = 4;
    const lists = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    const counts = [_]u32{ 4, 4, 4, 4 };
    var seen: [1]u32 = undefined;
    var slot_of: [32]i32 = undefined;
    var index: [16]i32 = undefined;
    var mask: [5]u32 = undefined;
    const gathered = try build(
        &lists,
        &counts,
        4,
        slots,
        &seen,
        &slot_of,
        &index,
        &mask,
    );
    try std.testing.expectEqual(@as(u32, 16), gathered.count);

    // Five rows whose selections are disjoint need 25 entries against the 16 the
    // caller reserved: the refusal, not a truncated union.
    var wide: [5 * 5]i32 = undefined;
    for (0..5) |row| {
        for (0..5) |item| {
            wide[row * 5 + item] = @intCast(row * 5 + item);
        }
    }
    const wide_counts = [_]u32{ 5, 5, 5, 5, 5 };
    try std.testing.expectError(
        Error.UnionOverflow,
        build(
            &wide,
            &wide_counts,
            5,
            5,
            &seen,
            &slot_of,
            &index,
            &mask,
        ),
    );
}

test "a position outside the caller's bitmap is refused" {
    const slots: u32 = 4;
    const lists = [_]i32{ 0, 1, 2, 40, 0, 0, 0, 0 };
    const counts = [_]u32{ 4, 0 };
    var seen: [1]u32 = undefined;
    var slot_of: [32]i32 = undefined;
    var index: [8]i32 = undefined;
    var mask: [2]u32 = undefined;
    try std.testing.expectError(
        Error.PositionOutOfRange,
        build(&lists, &counts, 2, slots, &seen, &slot_of, &index, &mask),
    );
}
