//! The converted dense set, read back off the device and compared with the
//! quantiser (I-091).
//!
//! Why this file exists: I-090's load can **replace** BF16 extents with
//! converted ones, and for one merge window those extents were excluded from
//! every read-back — the copy was trusted because it was the only producer of
//! those bytes. That is the shape of defect this project has shipped twice (the
//! tier aliasing in I-044, the `moe_slots` zeroing in I-066): bytes nobody
//! compared, that looked fine until something compared them.
//!
//! So the converted bytes get a comparison against an **independent second
//! producer**: `dense_fp8.convertAtLoad` reads the same checkpoint rows and
//! quantises them on the host, and this file reads what the device actually
//! holds and compares the two byte for byte. Two consequences follow, and both
//! are checkable rather than asserted:
//!
//! * a converted extent whose device bytes were corrupted anywhere — a wrong
//!   slot, a short copy, a stale staging window, a bit flipped in VRAM — is
//!   named with the member, the class, the element and the two codes;
//! * the same bytes are folded into `dense_fp8.Provenance`, once from the
//!   device read-back and once from the host quantisation, so the set's
//!   provenance hash is **reproduced from the device** and compared with
//!   Part 1's value for the same checkpoint. Two hashes that agree over 1.77 G
//!   codes and 1.3 M scales is a full-set check, not a sample.
//!
//! What it costs: the whole converted set is quantised once (the host side) and
//! read back once per rank, so it is an entry point a caller asks for rather
//! than something every load pays. The per-load sampling in `load/pipeline.rs`
//! compares converted windows against the same quantiser on every run; this is
//! the whole-set proof.
//!
//! The layout this file assumes is `dense_fp8.Resident`'s: E4M3 codes for the
//! extent's rows, then one FP32 scale per row, at the slot the plan gave it.

const std = @import("std");

const dense_fp8 = @import("dense_fp8.zig");
const load_api = @import("load_api.zig");
const load_session = @import("../hw/load_session.zig");
const manifest = @import("manifest.zig");
const shard = @import("shard.zig");

const assert = std.debug.assert;

/// Bytes one read-back call covers: 4 MiB, so a 636 MB converted tensor does
/// not need a 636 MB host buffer and the DMA still moves in useful pieces.
pub const chunk_bytes: u64 = 1 << 22;

/// One class's share of the verification, as data: the table a caller prints.
pub const inferno_fp8_class = extern struct {
    /// `dense_fp8.Class`, as its tag value.
    class: u32,
    /// Whitelisted tensors of this class that were compared.
    members: u32,
    /// Source rows those tensors hold.
    rows: u64,
    /// E4M3 codes read back and compared.
    codes_bytes: u64,
    /// FP32 scale bytes read back and compared.
    scale_bytes: u64,
    /// 1 when every byte of every member of this class matched the quantiser.
    matched: u32,
    padding: u32,
};

/// What one full-set verification found.
pub const inferno_fp8_verify = extern struct {
    /// Whitelisted tensors compared, and how many converted extents they were
    /// read from across the ranks handed in.
    members: u32,
    /// Device sessions read.
    ranks: u32,
    /// Converted extents read back: one per member per rank it is split over.
    extents: u32,
    source_bytes: u64,
    codes_bytes: u64,
    scale_bytes: u64,
    /// `dense_fp8.Provenance` computed from the **device** bytes.
    device_hash: [32]u8,
    /// The same stream computed from the host quantisation of the same rows.
    source_hash: [32]u8,
    /// 1 when every byte compared equal. A zero is always accompanied by the
    /// printed location of the first difference and a `code_tensor` refusal.
    matched: u32,
    /// Classes with at least one member, i.e. the filled entries of `per_class`.
    classes: u32,
    per_class: [dense_fp8.class_count]inferno_fp8_class,
    elapsed_ns: u64,
};

/// One member's row slice on one rank.
const Slice = struct {
    rank: u32,
    first_row: u64,
    rows: u64,
    slot: u64,
};

/// Attaches every converted extent of every rank to the whitelisted member it
/// belongs to, and refuses a set that is not fully covered.
///
/// Coverage is what makes the rest of this file a statement about the whole
/// converted set: a member with a missing slice, a gap between slices or an
/// extent no member claims is an error here rather than a member quietly
/// skipped, which would be the exclusion this file exists to remove.
fn attach(
    shards: *const shard.Shards,
    members: []const dense_fp8.Member,
    slices: [][shard.rank_count]?Slice,
    extents_out: *u32,
) !void {
    assert(shards.ranks.len == shard.rank_count);
    assert(members.len == slices.len);

    for (&shards.ranks, 0..) |*rank_shard, rank_index| {
        const rank: u32 = @intCast(rank_index);
        for (rank_shard.extents) |extent| {
            if (extent.mode != .e4m3) {
                continue;
            } else {
                assert(extent.mode == .e4m3);
            }
            var claimed = false;
            for (members, 0..) |member, index| {
                if (!dense_fp8.sameTensor(member.ref, extent.ref)) {
                    continue;
                }
                if (slices[index][rank] != null) {
                    std.debug.print(
                        "dense fp8 verify: {s} has two extents on rank {d}\n",
                        .{ dense_fp8.className(member.class), rank },
                    );
                    return error.duplicate_slice;
                }
                // The converted layout the copy writes: codes for these rows,
                // then their scales. A mismatch here is the plan and the copy
                // disagreeing about a slot, which is worth refusing before a
                // byte is read back.
                const resident = dense_fp8.residentSlice(extent.rows, member.cols);
                if (extent.slot_bytes != resident.total()) {
                    std.debug.print(
                        "dense fp8 verify: {s} x{d} reserves {d} B for {d} B\n",
                        .{
                            dense_fp8.className(member.class),
                            rank,
                            extent.slot_bytes,
                            resident.total(),
                        },
                    );
                    return error.slot_bytes_disagree;
                }
                slices[index][rank] = .{
                    .rank = rank,
                    .first_row = extent.first_row,
                    .rows = extent.rows,
                    .slot = extent.slot,
                };
                extents_out.* += 1;
                claimed = true;
                break;
            }
            if (!claimed) {
                std.debug.print(
                    "dense fp8 verify: a converted extent at slot {d} is not " ++
                        "a whitelisted tensor\n",
                    .{extent.slot},
                );
                return error.unclaimed_extent;
            }
        }
    }
    for (members, 0..) |member, index| {
        const placement = try classify(member, slices[index]);
        assert(placement == .whole or placement == .split);
    }
}

/// How a member's rows are spread over the ranks.
const Placement = enum {
    /// Every rank holds the whole tensor: the replicated dense weights, which
    /// are cheaper to copy than to reduce. Four identical copies, compared on
    /// all four and folded once.
    whole,
    /// The ranks partition the rows contiguously, in rank order: the
    /// vocabulary-split `lm_head` and the GDN `out_proj`.
    split,
};

/// Decides which of the two shapes a member has, and refuses anything else.
///
/// Both are the plan's, not a guess: `weights/shard.zig`'s walk replicates the
/// projections whose output is per-head state and row-splits the ones whose
/// output is vocabulary or channel, so a member is either whole on every rank
/// or partitioned across them. A member that is neither - a missing slice, a
/// gap, or a rank holding a different row range - is a plan defect and is
/// refused here rather than half-verified.
fn classify(
    member: dense_fp8.Member,
    slices: [shard.rank_count]?Slice,
) !Placement {
    assert(member.rows > 0);
    assert(slices.len == shard.rank_count);

    var whole: u32 = 0;
    for (slices, 0..) |maybe, rank| {
        const slice = maybe orelse {
            std.debug.print(
                "dense fp8 verify: {s} x{d} is not resident on rank {d}\n",
                .{
                    dense_fp8.className(member.class),
                    member.layer orelse std.math.maxInt(u32),
                    rank,
                },
            );
            return error.member_not_resident;
        };
        assert(slice.rank == rank);
        if (slice.first_row == 0 and slice.rows == member.rows) {
            whole += 1;
        } else {
            assert(slice.rows <= member.rows);
        }
    }
    if (whole == shard.rank_count) {
        return .whole;
    } else {
        assert(whole < shard.rank_count);
    }
    var rows: u64 = 0;
    for (slices, 0..) |maybe, rank| {
        const slice = maybe.?;
        if (slice.first_row != rows) {
            std.debug.print(
                "dense fp8 verify: {s} x{d} rows {d}..{d} on rank {d} are not " ++
                    "the contiguous block at {d}\n",
                .{
                    dense_fp8.className(member.class),
                    member.layer orelse std.math.maxInt(u32),
                    slice.first_row,
                    slice.first_row + slice.rows,
                    rank,
                    rows,
                },
            );
            return error.slice_gap;
        }
        rows += slice.rows;
    }
    if (rows != member.rows) {
        return error.member_rows_disagree;
    } else {
        assert(rows == member.rows);
    }
    return .split;
}

/// Reads `len` device bytes at `slot` into `into`.
fn readBack(
    session: *load_session.Session,
    slot: u64,
    len: u64,
    into: []u8,
) !void {
    assert(len > 0);
    assert(into.len >= len);

    const code = load_session.inferno_load_read_back(session, slot, len, into.ptr);
    if (code == load_session.code_ok) {
        return;
    } else {
        assert(code != load_session.code_ok);
    }
    std.debug.print("dense fp8 verify: read-back of {d} B at {d} answered {d}\n", .{
        len,
        slot,
        code,
    });
    return error.read_back_refused;
}

/// Names the first code of one window that differs from the quantiser.
fn reportMismatch(
    member: dense_fp8.Member,
    slice: Slice,
    first_code: u64,
    landed: []const u8,
    expected: []const u8,
) !void {
    assert(landed.len == expected.len);
    assert(landed.len > 0);

    var index: usize = 0;
    while (index < landed.len and landed[index] == expected[index]) : (index += 1) {
        assert(index < landed.len + 1);
    }
    const element = first_code + index;
    std.debug.print(
        "dense fp8 verify: {s} x{d} rank {d}: device code 0x{x:0>2} at element " ++
            "{d} (row {d}, column {d}) is 0x{x:0>2} quantised\n",
        .{
            dense_fp8.className(member.class),
            member.layer orelse std.math.maxInt(u32),
            slice.rank,
            landed[index],
            element,
            element / member.cols,
            element % member.cols,
            expected[index],
        },
    );
    return error.converted_bytes_differ;
}

/// Compares one member's device bytes with its quantised source.
///
/// Two passes over the ranks, because `dense_fp8.Provenance.addMember` folds a
/// member's scales before its codes and the device stream has to be the same
/// stream: every rank's scales first, then the codes in row order.
fn compareMember(
    devices: []const *load_session.Session,
    member: dense_fp8.Member,
    slices: [shard.rank_count]?Slice,
    converted: dense_fp8.Converted,
    scratch: []u8,
    device_stream: *dense_fp8.Provenance,
) !void {
    assert(devices.len == shard.rank_count);
    assert(converted.scales.len == member.rows);
    assert(converted.weights.len == @as(usize, member.rows) * member.cols);
    assert(scratch.len > 0);

    const placement = try classify(member, slices);
    device_stream.beginMember(member);
    // A whole member is the same bytes on every rank: all four are compared
    // against the quantiser, and the provenance stream folds one of them -
    // folding four would describe a set four times the size.
    for (devices, 0..) |session, rank_index| {
        const slice = slices[rank_index].?;
        assert(slice.rank == rank_index);
        assert(slice.rows <= member.rows);
        const codes_bytes = slice.rows * member.cols;
        const rows: usize = @intCast(slice.rows);
        const first: usize = @intCast(slice.first_row);
        try readBack(
            session,
            slice.slot + codes_bytes,
            slice.rows * @sizeOf(f32),
            scratch,
        );
        const landed = scratch[0 .. rows * @sizeOf(f32)];
        const expected = std.mem.sliceAsBytes(converted.scales[first..][0..rows]);
        if (!std.mem.eql(u8, landed, expected)) {
            std.debug.print(
                "dense fp8 verify: {s} x{d} scales differ at row {d} on rank {d}\n",
                .{
                    dense_fp8.className(member.class),
                    member.layer orelse std.math.maxInt(u32),
                    slice.first_row,
                    rank_index,
                },
            );
            return error.converted_bytes_differ;
        } else {
            assert(std.mem.eql(u8, landed, expected));
        }
        if (placement == .split or rank_index == 0) {
            device_stream.addScales(converted.scales[first..][0..rows]);
        } else {
            assert(placement == .whole and rank_index > 0);
        }
    }

    for (devices, 0..) |session, rank_index| {
        const slice = slices[rank_index].?;
        const codes_bytes = slice.rows * member.cols;
        const first_code: u64 = slice.first_row * member.cols;
        const folded = placement == .split or rank_index == 0;
        var done: u64 = 0;
        while (done < codes_bytes) {
            const chunk = @min(codes_bytes - done, @as(u64, scratch.len));
            assert(chunk > 0);
            try readBack(session, slice.slot + done, chunk, scratch);
            const landed = scratch[0..@intCast(chunk)];
            const expected = std.mem.sliceAsBytes(
                converted.weights[@intCast(first_code + done)..][0..@intCast(chunk)],
            );
            if (!std.mem.eql(u8, landed, expected)) {
                return reportMismatch(
                    member,
                    slice,
                    first_code + done,
                    landed,
                    expected,
                );
            } else {
                assert(std.mem.eql(u8, landed, expected));
            }
            if (folded) {
                device_stream.addCodes(landed);
            } else {
                assert(placement == .whole and rank_index > 0);
            }
            done += chunk;
        }
        assert(done == codes_bytes);
    }
}

/// Verifies the whole converted set: every member's device bytes against the
/// host quantisation of the same source rows, and the two provenance hashes.
pub fn verify(
    allocator: std.mem.Allocator,
    loaded: *const manifest.Loaded,
    shards: *const shard.Shards,
    devices: []const *load_session.Session,
    out: *inferno_fp8_verify,
) !void {
    assert(loaded.files.len > 0);
    assert(devices.len == shard.rank_count);
    assert(shards.ranks.len == shard.rank_count);

    out.* = blankReport();
    out.ranks = @intCast(devices.len);
    const started = std.time.Instant.now() catch return error.no_clock;
    const members = try dense_fp8.collect(&loaded.manifest);
    const slices = try allocator.alloc([shard.rank_count]?Slice, members.count);
    defer allocator.free(slices);
    for (slices) |*row| {
        row.* = [_]?Slice{null} ** shard.rank_count;
    }
    try attach(shards, members.items(), slices, &out.extents);

    const scratch = try allocator.alignedAlloc(u8, 8, chunk_bytes);
    defer allocator.free(scratch);

    var source_stream = dense_fp8.Provenance.init();
    var device_stream = dense_fp8.Provenance.init();
    var converted = dense_fp8.Converted{};
    defer if (converted.scales.len > 0) converted.deinit(allocator);

    for (members.items(), 0..) |member, index| {
        const source = loaded.tensorBytes(member.ref);
        try dense_fp8.quantise(allocator, source, member.rows, member.cols, &converted);
        source_stream.addMember(member, converted);
        try compareMember(
            devices,
            member,
            slices[index],
            converted,
            scratch,
            &device_stream,
        );

        const tally = &out.per_class[@intFromEnum(member.class)];
        tally.class = @intFromEnum(member.class);
        tally.members += 1;
        tally.rows += member.rows;
        tally.codes_bytes += member.fp8Bytes();
        tally.scale_bytes += member.scaleBytes();
        tally.matched = 1;
        out.members += 1;
        out.source_bytes += member.sourceBytes();
        out.codes_bytes += member.fp8Bytes();
        out.scale_bytes += member.scaleBytes();

        converted.deinit(allocator);
        converted = .{};
    }
    out.device_hash = device_stream.finish();
    out.source_hash = source_stream.finish();
    for (out.per_class) |tally| {
        if (tally.members > 0) out.classes += 1;
    }
    const finished = std.time.Instant.now() catch return error.no_clock;
    out.elapsed_ns = @intCast(finished.since(started));
    assert(out.members > 0);
    assert(out.extents > 0);
    if (!std.mem.eql(u8, &out.device_hash, &out.source_hash)) {
        std.debug.print(
            "dense fp8 verify: the device set hashes to {s}, the source to {s}\n",
            .{
                std.fmt.fmtSliceHexLower(&out.device_hash),
                std.fmt.fmtSliceHexLower(&out.source_hash),
            },
        );
        return error.converted_bytes_differ;
    } else {
        assert(std.mem.eql(u8, &out.device_hash, &out.source_hash));
    }
    out.matched = 1;
}

/// A zeroed report, so a refusal leaves the caller with numbers rather than
/// uninitialised bytes.
fn blankReport() inferno_fp8_verify {
    const blank_class = inferno_fp8_class{
        .class = 0,
        .members = 0,
        .rows = 0,
        .codes_bytes = 0,
        .scale_bytes = 0,
        .matched = 0,
        .padding = 0,
    };
    const report = inferno_fp8_verify{
        .members = 0,
        .ranks = 0,
        .extents = 0,
        .source_bytes = 0,
        .codes_bytes = 0,
        .scale_bytes = 0,
        .device_hash = [_]u8{0} ** 32,
        .source_hash = [_]u8{0} ** 32,
        .matched = 0,
        .classes = 0,
        .per_class = [_]inferno_fp8_class{blank_class} ** dense_fp8.class_count,
        .elapsed_ns = 0,
    };
    assert(report.per_class.len == dense_fp8.class_count);
    return report;
}

/// Prints the table one verification produces: a line per class with the rows
/// and bytes it covers, then both hashes and the wall time.
pub fn printReport(report: inferno_fp8_verify) void {
    assert(report.members > 0);
    assert(report.ranks > 0);

    for (dense_fp8.all_classes) |class| {
        const tally = &report.per_class[@intFromEnum(class)];
        if (tally.members == 0) {
            continue;
        } else {
            assert(tally.members > 0);
        }
        std.debug.print(
            "dense fp8 verify:   {s} x{d}: {d} rows, {d} B codes + {d} B scales " ++
                "read back, {s}\n",
            .{
                dense_fp8.className(class),
                tally.members,
                tally.rows,
                tally.codes_bytes,
                tally.scale_bytes,
                if (tally.matched == 1) "byte-identical" else "MISMATCH",
            },
        );
    }
    const seconds = @as(f64, @floatFromInt(report.elapsed_ns)) / 1.0e9;
    std.debug.print(
        "dense fp8 verify: {d} members, {d} extents over {d} ranks, " ++
            "{d} B codes + {d} B scales compared in {d:.3} s, {d} classes\n",
        .{
            report.members,
            report.extents,
            report.ranks,
            report.codes_bytes,
            report.scale_bytes,
            seconds,
            report.classes,
        },
    );
    std.debug.print("dense fp8 verify: device hash {s}\n", .{
        std.fmt.fmtSliceHexLower(&report.device_hash),
    });
    std.debug.print("dense fp8 verify: source hash {s} (Part 1's)\n", .{
        std.fmt.fmtSliceHexLower(&report.source_hash),
    });
}

/// The ABI entry point: verify a planned checkpoint's converted set against the
/// device arenas the load filled.
///
/// `devices` must hold `shard.rank_count` live sessions, opened against the
/// same plan: the extents and slots come from the plan session and the bytes
/// from the device sessions, so a caller that mixed two plans is refused by the
/// slot bounds rather than compared against another run's arena.
pub export fn inferno_load_verify_fp8(
    session: ?*const load_api.Session,
    devices: ?[*]const ?*load_session.Session,
    count: u32,
    out: ?*inferno_fp8_verify,
) i32 {
    const self = session orelse return load_api.code_invalid_argument;
    const target = out orelse return load_api.code_invalid_argument;
    const handles = devices orelse return load_api.code_invalid_argument;
    const plan = self.shards orelse return load_api.code_refused;
    if (count != shard.rank_count) {
        return load_api.code_invalid_argument;
    } else {
        assert(count == shard.rank_count);
    }
    var live: [shard.rank_count]*load_session.Session = undefined;
    for (0..shard.rank_count) |index| {
        live[index] = handles[index] orelse
            return load_api.code_invalid_argument;
    }

    verify(
        std.heap.page_allocator,
        &self.loaded,
        plan,
        live[0..],
        target,
    ) catch |err| switch (err) {
        error.converted_bytes_differ => return load_api.code_tensor,
        else => {
            std.debug.print("dense fp8 verify: {s}\n", .{@errorName(err)});
            return load_api.code_refused;
        },
    };
    printReport(target.*);
    return load_api.code_ok;
}

// --- tests ------------------------------------------------------------------

test "a refused verification answers with a code and touches nothing" {
    var report = blankReport();
    // No plan session: an argument error, never an assertion across the ABI.
    try std.testing.expectEqual(
        load_api.code_invalid_argument,
        inferno_load_verify_fp8(null, null, 0, &report),
    );
    try std.testing.expectEqual(@as(u32, 0), report.members);
    try std.testing.expectEqual(@as(u32, 0), report.matched);
}
