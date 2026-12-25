//! Load-time int8 block-scaled quantisation of the hyper-connection mix
//! matrices, i.e. **`hc8`** — the format basalt's served pack ships
//! (`/home/gary/opt/basalt/git/docs/precision/qwen38-flash-next.md`: "int8
//! hyper-connection copies, one fp16 scale per 32 inputs", priced **lossless**
//! in their own paired arm, KLD −0.0002 [−0.0014, +0.0011]).
//!
//! **Why these two tensors and not the whole block.** The hyper-connection
//! block reads `input_mix_weight_down` [hc_lowrank, hyper] and
//! `input_mix_weight_up` [hyper, hc_lowrank] once per block per token, and at
//! the production shape that is 2 × 6.55 MB of bf16 × 96 blocks = **1,258 MB a
//! token window**, the third largest read in the decode step
//! (`.agents/tasks/w10-base-gap-2026-12-18.md` §2: 1.965 + 1.760 ms of the
//! 20.10 ms step on the audit's recorded device time). The per-stream norm
//! weight and the injection weight are 20 KB each and stay bf16: quantising a
//! 20 KB vector buys nothing and its read is not the family.
//!
//! **What this format is.** One signed byte per weight, plus one **fp16** scale
//! per 32 contracted elements:
//!
//! ```text
//! codes[row][column]           i8,  |code| <= 127
//! scales[row][column / 32]     fp16, = widest of the block / 127, rounded to fp16
//! weight = code * scale
//! ```
//!
//! The int8 grid inside one block is uniform at `scale`, so an element is within
//! **`scale / 2`** of where it was. `scale` is `dense_int8`'s Q8_0 grid
//! (`blockScale = widest / 127`) with **the scale stored in fp16** instead of
//! f32, which is the whole of the byte difference: 1 + 2/32 = **1.0625 B/param**
//! against bf16's 2 B, so the two matrices of one block are 6,963,200 B against
//! 13,107,200 B — 53.1 % of the bf16 bytes, −590 MB a token window.
//!
//! **Quantised from the checkpoint's BF16, never from another format's codes.**
//! The mapping's own bf16 words are the source, exactly as `dense_int8` reads
//! them, so a weight carries one rounding instead of two. `quant.bf16_to_f32`
//! is the widening, so the arithmetic here is bit-reproducible from the bytes.
//!
//! **The fp16 scale is the quantiser's scale, not an estimate of it.** The codes
//! are rounded against the *stored* (fp16) scale:
//!
//! * `scale_bits = fp16(widest / 127)` rounded to **cover** the block: nearest,
//!   stepped up one fp16 ulp while `127 * scale < widest`, and clamped below at
//!   the smallest positive subnormal when the division underflows fp16;
//! * `code = round_ties_away(value / fp16(scale_bits))`.
//!
//! Rounding the scale to nearest is not enough on its own: a scale that rounds
//! *down* leaves `widest / scale > 127`, and in the subnormal fp16 range the
//! rounding is coarse enough (one step is 1/32 of the scale there) that the
//! block's widest element would land past the top of the grid and clip there,
//! breaking the `scale / 2` bound by more than a step. Stepping the scale up
//! until the grid covers the block makes `widest <= 127 * scale` an invariant,
//! so no element can saturate and **`|code * scale - value| <= scale / 2` holds
//! on every element of every block** — the only slack left is the f32 product
//! in the kernel. The cost is at most one fp16 ulp of the scale, i.e. `2^-11`
//! of it, against an int8 grid whose step is `1/127`.
//!
//! `INFERNO_HYPER_HC8` is the switch and its default is **`down`** — the 97
//! `mix_down` matrices of the 48 layers' two blocks and the final mixer, plus
//! the draft module's three, which is the arm W21-RAWHYPER measured:
//!
//! * **KLD 0.05522** at T=66 100 chunks, 0.00046 inside the 0.05568 bar and
//!   0.00059 *below* the then-default B-RN 0.05581, with the paired chunk-cluster
//!   bootstrap CI [−0.00067, +0.00144] including 0, and the rows byte-identical
//!   to the W19-OPTSET arm of the same name (`.agents/tasks/w21-rawhyper-2026-12-24.md`);
//! * **raw decode 17.8441 → 17.4616 ms/token** (−0.3825 ms/token, −2.14 %) paired
//!   over a 64-step burst, and −0.862 / −0.537 ms/token on the fixture `off/raw`
//!   conv / prose cells;
//! * the `up` half is *not* claimed: alone it is as fast in wall (−0.3968
//!   ms/token) but its delta sits outside the bar on the old tree (+0.00039 at
//!   the old control) and `both` reads 0.05622, 0.00054 outside the bar.
//!
//! `INFERNO_HYPER_HC8=off` is the rollback: the shipped path is then the
//! checkpoint's BF16, byte for byte. An unset variable is the `down` arm above,
//! and the mode is an arithmetic change that owes its KLD number (rule 20).
//!
//! **Where the format is read.** The decode form's two phases
//! (`ew_hyper_down_hc8`, `ew_hyper_up_hc8` and their row-batched `_rows`
//! spellings) read the codes and scales where they lie. The prefill forms keep
//! their bf16 kernels and read a per-rank bf16 mirror of the dequantised values
//! (`ew_hyper_hc8_dequant_bf16`), which is where the format's only double
//! rounding lives: prefill's operands are the hc8 values rounded once more to
//! bf16.

const std = @import("std");

const manifest = @import("manifest.zig");
const quant = @import("quant.zig");

const assert = std.debug.assert;

/// Environment variable that selects this format for the hyper mix matrices.
pub const enable_variable = "INFERNO_HYPER_HC8";

/// Environment variable that decides whether the **draft (MTP) module's**
/// three mixers join the mode's claim: absent or `1`/`on`/`true` claims them
/// beside the model's own, and `0`/`off`/`false` restores W19-HC8FLIP's arm —
/// the model's mixers converted and the draft's left BF16.
pub const draft_variable = "INFERNO_HYPER_HC8_DRAFT";

/// Contracted elements sharing one int8 block scale: the format's own
/// granularity, and the number `hyper_hc8_block` in the kernels.
pub const block_elements: u32 = 32;

/// Largest magnitude the code grid holds, in both directions.
pub const max_magnitude: f32 = 127.0;

/// Bytes of one code, i.e. one signed byte.
const code_bytes: u32 = 1;

/// Bytes of one block scale: **fp16**, which is what distinguishes this layout
/// from `dense_int8`'s Q8_0 (one f32 per block).
pub const scale_bytes: u32 = 2;

/// The smallest positive fp16 subnormal, as raw bits: `2^-24`. A block whose
/// `widest / 127` rounds to zero is stored on this scale, which still covers
/// every element below `127 * 2^-24` = 7.57e-6.
pub const smallest_scale_bits: u16 = 0x0001;

/// The largest finite fp16, as raw bits: 65,504. A block whose scale would need
/// more than this has weights past 8.3e6, which no checkpoint of this family
/// carries; `blockScale` stops here and the grid clips rather than store an
/// infinity.
pub const largest_scale_bits: u16 = 0x7bff;

/// Slack on `scale / 2`, as a fraction of it, and it is arithmetic rather than
/// grid: the block's scale is chosen to cover `widest` (`blockScale`), so the
/// only error past the half step is `value * (1 / scale)` landing an ulp past a
/// midpoint and the `code * scale` product rounding. `dense_int8.bound_slack`'s
/// figure for the same reason, 6.5x above the 1.5e-5 those ulps can reach and
/// four orders of magnitude below the 1.0 a truncating control reaches.
pub const bound_slack: f32 = 1.0e-4;

/// Test override; `null` means "follow `enable_variable`".
var override_mode: ?Mode = null;

/// Test override for `draftMixers`; `null` means "follow `draft_variable`".
var draft_override: ?bool = null;

/// **Which** of a block's two mix matrices the switch converts.
///
/// The two matrices are the same shape and the same byte count and they are
/// not the same lever: the measured T=66 arms put **76 % of the cost in the
/// `down` matrix and 24 % in the `up`** (down-only hc8 reads KLD 0.05604 =
/// +0.00122 against the 0.05482 control; the full 194 matrices read 0.05643 =
/// +0.00161), which is the *inverse* of the two halves' quantisation error
/// energy — the `up` pair holds 75.5 % of that (`mlp_up` 49.1, `attn_up` 26.4
/// against `attn_down` 13.4, `mlp_down` 11.1). The energy is not the
/// sensitivity, so the cheap half is selected on the measurement, not the
/// arithmetic.
pub const Mode = enum {
    /// The switch is off: all 194 matrices stay the checkpoint's BF16. The
    /// rollback (`INFERNO_HYPER_HC8=off`).
    off,
    /// The `down` matrix `[hc_lowrank, hyper]` of both blocks of every layer,
    /// plus the final mixer's: 97 of 194. **The default.** Measured at T=66 on
    /// the shipped dense default: **0.05522**, 0.00046 inside the 0.05568 bar
    /// and below the BF16 path's own 0.05581 (W21-RAWHYPER / W19-OPTSET);
    /// −0.3825 ms/token raw decode.
    down,
    /// The `up` matrix `[hyper, hc_lowrank]` of both blocks of every layer, plus
    /// the final mixer's: 97 of 194, the same 297,984,000 B a token window.
    /// Priced by subtraction at +0.00039.
    up,
    /// All 194 mix matrices: measured +0.00161 at T=66 (0.05643).
    both,
};

/// `INFERNO_HYPER_HC8`'s value as a mode. **`down` by default** (W21-RAWHYPER:
/// KLD 0.05522 inside the bar, −0.3825 ms/token raw decode); an explicit empty
/// value, `0` or `off` is the BF16 rollback, `down` and `up` select one matrix
/// of each block, and `1` / `all` / `both` select all 194. **Any other value is
/// a refusal** — a switch that fell back to a default on a typo would be an arm
/// that measured something else and read as a null result.
///
/// The arm changes the arithmetic of the model's residual mix, so it is a KLD
/// arm (rule 20), not a build option.
pub fn mode() error{HyperHc8ModeInvalid}!Mode {
    assert(enable_variable.len > 0);
    assert(block_elements > 0);

    if (override_mode) |value| {
        return value;
    } else {
        assert(override_mode == null);
    }
    return switchMode(std.posix.getenv(enable_variable));
}

/// Whether any hc8 hyper mix copies are asked for.
pub fn enabled() error{HyperHc8ModeInvalid}!bool {
    assert(enable_variable.len > 0);
    assert(block_elements > 0);

    return (try mode()) != .off;
}

/// Whether the draft (MTP) module's three mixers join the mode's claim.
///
/// **ON by default**, and it exists because W19-HC8FLIP measured the model's
/// own `down` conversion alone: the target's residual stream then moves while
/// the draft stays BF16, and the served MTP acceptance fell (prompt A adaptive
/// 0.867 -> 0.667, 88.75 -> 68.28 t/s; structured adaptive 0.680 -> 0.652).
/// Claiming the draft's `down` matrices too moves the drafter's weights with
/// the target's arithmetic. The draft's arithmetic never changes an emitted
/// token — every row it drafts is verified by the target — so this costs no
/// KLD margin; what it buys or costs is acceptance and wall.
///
/// `0`, `off` and `false` are the target-only arm the flip was priced on.
pub fn draftMixers() bool {
    assert(draft_variable.len > 0);
    assert(enable_variable.len > 0);

    if (draft_override) |value| {
        return value;
    } else {
        assert(draft_override == null);
    }
    const value = std.posix.getenv(draft_variable) orelse return true;
    return !(std.mem.eql(u8, value, "0") or
        std.mem.eql(u8, value, "off") or
        std.mem.eql(u8, value, "false"));
}

/// Overrides `draftMixers` for tests; pass `null` to follow the environment.
pub fn setDraftMixersForTest(value: ?bool) void {
    assert(draft_variable.len > 0);
    assert(@sizeOf(?bool) == 2);

    draft_override = value;
}

/// Whether the whitelist claims each half of a block's mix matrices.
pub fn claimsDown(which: Mode) bool {
    assert(@intFromEnum(which) <= @intFromEnum(Mode.both));
    return which == .down or which == .both;
}

/// Whether the whitelist claims the `up` matrix of each block.
pub fn claimsUp(which: Mode) bool {
    assert(@intFromEnum(which) <= @intFromEnum(Mode.both));
    return which == .up or which == .both;
}

/// How many mix matrices one block can have converted, i.e. how many the exec's
/// prefill mirror must hold: `both` is the only mode that converts two.
pub fn mirrorMatrices(which: Mode) u32 {
    assert(@intFromEnum(which) <= @intFromEnum(Mode.both));
    return if (which == .both) 2 else if (which == .off) 0 else 1;
}

/// Overrides `enabled` for tests; pass `null` to follow the environment. `true`
/// is the whole whitelist (`Mode.both`), which is what that name meant before
/// the switch grew a mode.
pub fn setEnabledForTest(value: ?bool) void {
    assert(enable_variable.len > 0);
    assert(@sizeOf(?bool) == 2);

    override_mode = if (value) |flag| (if (flag) .both else .off) else null;
}
/// The classes the whitelist is made of. One tag per tensor slot, so the
/// report is per slot and the arithmetic cannot claim the norm or the injection
/// weight by accident: those two are named nowhere below.
///
/// The `draft_*` tags are the draft (MTP) module's three mixers — its one
/// layer's two hyper-connection blocks and its own final mixer — which are the
/// same shapes as the model's and are a different module's bytes
/// (`draftMixers`).
pub const Class = enum {
    attn_mix_down,
    attn_mix_up,
    mlp_mix_down,
    mlp_mix_up,
    mixer_mix_down,
    mixer_mix_up,
    draft_attn_mix_down,
    draft_attn_mix_up,
    draft_mlp_mix_down,
    draft_mlp_mix_up,
    draft_mixer_mix_down,
    draft_mixer_mix_up,
};

/// Every class, in declaration order.
pub const all_classes = [_]Class{
    .attn_mix_down,
    .attn_mix_up,
    .mlp_mix_down,
    .mlp_mix_up,
    .mixer_mix_down,
    .mixer_mix_up,
    .draft_attn_mix_down,
    .draft_attn_mix_up,
    .draft_mlp_mix_down,
    .draft_mlp_mix_up,
    .draft_mixer_mix_down,
    .draft_mixer_mix_up,
};

comptime {
    assert(all_classes.len == std.meta.fields(Class).len);
}

/// Class count, i.e. the length of a per-class tally.
pub const class_count = all_classes.len;

/// The tensor path a class covers, as the checkpoint spells it.
pub fn className(class: Class) []const u8 {
    assert(all_classes.len == class_count);
    assert(@intFromEnum(class) < class_count);

    const label = switch (class) {
        .attn_mix_down,
        .mlp_mix_down,
        .mixer_mix_down,
        .draft_attn_mix_down,
        .draft_mlp_mix_down,
        .draft_mixer_mix_down,
        => "input_mix_weight_down",
        .attn_mix_up,
        .mlp_mix_up,
        .mixer_mix_up,
        .draft_attn_mix_up,
        .draft_mlp_mix_up,
        .draft_mixer_mix_up,
        => "input_mix_weight_up",
    };
    assert(label.len > 0);
    return label;
}

/// One whitelisted tensor: where its bytes live and what shape they have.
pub const Member = struct {
    class: Class,
    /// Layer the tensor belongs to, or `null` for a final mixer and for the
    /// draft module's three mixers (`class` says which).
    layer: ?u32,
    ref: manifest.TensorRef,
    /// Output rows, one scale per `block_elements` of `cols`.
    rows: u32,
    cols: u32,

    /// BF16 bytes the mapping already holds.
    pub fn sourceBytes(self: Member) u64 {
        self.check();
        const bytes = @as(u64, self.rows) * @as(u64, self.cols) * 2;
        assert(bytes == self.ref.byte_len);
        assert(bytes == self.ref.byte_len);
        return bytes;
    }

    /// The member's own claim: a BF16 matrix whose contraction is a whole
    /// number of 32-blocks, and whose source bytes are exactly its shape.
    pub fn check(self: Member) void {
        assert(self.ref.dtype == .bf16);
        assert(self.ref.dims.rank == 2);
        assert(self.rows > 0 and self.cols > 0);
        assert(self.cols % block_elements == 0);
        assert(self.ref.dims.values[0] == self.rows);
        assert(self.ref.dims.values[1] == self.cols);
        assert(self.ref.byte_len == @as(u64, self.rows) * self.cols * 2);
    }
};

/// The whitelist of the shipped text graph **as one mode claims it**: 48 layers
/// × 2 blocks plus the final mixer per half, so 97 for `down` or `up` and 194
/// for `both` — before the draft module's three mixers join the claim.
pub const half_member_count = 48 * 2 + 1;

/// Every mix matrix the checkpoint's text graph has: 48 layers × 2 blocks × 2
/// matrices plus the final mixer's two.
pub const shipped_member_count = 2 * half_member_count;

/// The draft (MTP) module's mixers: its one layer's attention and MLP
/// hyper-connection blocks plus the module's own final mixer, so three per
/// half — four matrices of the model's own every layer would be five times
/// this.
pub const draft_member_count = 3;

/// One half's claim with the draft module in it: `half_member_count` plus the
/// draft's three (`down` or `up`), so 100 for `down` or `up` and 200 for
/// `both`.
pub const draft_half_member_count = half_member_count + draft_member_count;

/// Buffer one `collect` call fills; `2 * draft_half_member_count` for the
/// shipped config, and the extra room is headroom for a config with more
/// layers.
pub const member_capacity: u32 = 256;

/// A whitelist, filled in manifest walk order.
pub const MemberList = struct {
    entries: [member_capacity]Member = undefined,
    count: u32 = 0,

    /// The filled prefix.
    pub fn items(self: *const MemberList) []const Member {
        assert(self.count <= member_capacity);
        assert(self.count > 0);

        return self.entries[0..self.count];
    }

    fn add(
        self: *MemberList,
        class: Class,
        layer: ?u32,
        ref: manifest.TensorRef,
    ) !void {
        assert(class_count == all_classes.len);
        assert(!ref.isEmpty());

        if (self.count == member_capacity) {
            std.debug.print("hyper hc8: whitelist exceeds {d} tensors\n", .{
                member_capacity,
            });
            return error.member_capacity;
        } else {
            assert(self.count < member_capacity);
        }
        if (ref.dtype != .bf16) {
            std.debug.print("hyper hc8: {s} is not BF16\n", .{
                className(class),
            });
            return error.unexpected_dtype;
        } else {
            assert(ref.dtype == .bf16);
        }
        if (ref.dims.rank != 2) {
            std.debug.print("hyper hc8: {s} is not a matrix\n", .{
                className(class),
            });
            return error.unexpected_rank;
        } else {
            assert(ref.dims.rank == 2);
        }
        var entry = Member{
            .class = class,
            .layer = layer,
            .ref = ref,
            .rows = ref.dims.values[0],
            .cols = ref.dims.values[1],
        };
        assert(entry.rows > 0 and entry.cols > 0);
        if (entry.cols % block_elements != 0) {
            std.debug.print("hyper hc8: {s} contracts {d} elements, not a " ++
                "whole number of {d}-blocks\n", .{
                className(class),
                entry.cols,
                block_elements,
            });
            return error.unexpected_shape;
        } else {
            assert(entry.cols % block_elements == 0);
        }
        entry.check();
        self.entries[self.count] = entry;
        self.count += 1;
    }
};

/// Collects the whitelist from the typed checkpoint: the **`down`** mix matrix
/// of both hyper-connection blocks of every decoder layer, plus the final
/// mixer's `down`.
///
/// **The `up` matrices are deliberately not claimed.** They are the same shape
/// and the same byte count as the `down` matrices (6,553,600 B bf16 a matrix),
/// but they carry **75.5 % of the hyper matrices' quantisation error energy**
/// against the `down` pair's 24.5 % — measured on the real checkpoint weights,
/// per kind: `mlp_up` 49.1 %, `attn_up` 26.4 %, `attn_down` 13.4 %,
/// `mlp_down` 11.1 % (`.agents/tasks/w12-buyback-2026-12-18.md` §2). Both the
/// bytes and the error energy are additive over the matrices, so the byte per
/// unit of KLD is best on the `down` half: converting the 97 `down` matrices is
/// **−297,984,000 B a token window for +0.00039 KLD predicted** (T=66), where
/// the full 194 is −595,968,000 B for +0.00161 — which is outside the 0.05568
/// bar (W11-HC8's measured 0.05643).
///
/// The **draft (MTP) module's** three mixers are claimed beside the model's
/// when `draftMixers` is on (the default): its one layer's attention and MLP
/// hyper-connection blocks and the module's own final mixer, the same two
/// shapes and the same 6,553,600 B a matrix (`shard.walkMtp` tags them
/// `.mtp`). W19-HC8FLIP measured the model's own conversion alone and the
/// served MTP acceptance fell — the target's residual stream moved while the
/// draft's weights did not — so the drafter's `down` matrices move with the
/// target's arithmetic here. The draft's arithmetic never changes an emitted
/// token (the target verifies every draft row), so the question these three
/// matrices answer is acceptance and wall, not KLD.
///
/// A slot the config says must exist and is empty is an error, not a skip: a
/// whitelist that silently shrinks is how a conversion ships applied to half
/// the model.
pub fn collect(m: *const manifest.Manifest) !MemberList {
    assert(m.layers.len > 0);
    assert(m.text.config.num_hidden_layers == m.layers.len);

    const which = try mode();
    var list = MemberList{};
    for (m.layers) |*layer| {
        if (claimsDown(which)) {
            try list.add(
                .attn_mix_down,
                layer.index,
                layer.attn_hyper_connection.mix_down,
            );
            try list.add(
                .mlp_mix_down,
                layer.index,
                layer.mlp_hyper_connection.mix_down,
            );
        }
        if (claimsUp(which)) {
            try list.add(
                .attn_mix_up,
                layer.index,
                layer.attn_hyper_connection.mix_up,
            );
            try list.add(
                .mlp_mix_up,
                layer.index,
                layer.mlp_hyper_connection.mix_up,
            );
        }
    }
    if (claimsDown(which)) {
        try list.add(.mixer_mix_down, null, m.final_mixer.mix_down);
    }
    if (claimsUp(which)) {
        try list.add(.mixer_mix_up, null, m.final_mixer.mix_up);
    }
    // The draft module is typed from the checkpoint's `mtp.*` tensors and is
    // null only on a checkpoint that declares no module; a checkpoint that
    // declares one and whose walk is off (`INFERNO_MTP_K` = 0) simply has no
    // draft slot emitted to convert, so the claim costs nothing there.
    if (draftMixers()) {
        if (m.mtp) |*draft| {
            if (claimsDown(which)) {
                try list.add(
                    .draft_attn_mix_down,
                    null,
                    draft.layer.attn_hyper_connection.mix_down,
                );
                try list.add(
                    .draft_mlp_mix_down,
                    null,
                    draft.layer.mlp_hyper_connection.mix_down,
                );
                try list.add(.draft_mixer_mix_down, null, draft.mixer.mix_down);
            }
            if (claimsUp(which)) {
                try list.add(
                    .draft_attn_mix_up,
                    null,
                    draft.layer.attn_hyper_connection.mix_up,
                );
                try list.add(
                    .draft_mlp_mix_up,
                    null,
                    draft.layer.mlp_hyper_connection.mix_up,
                );
                try list.add(.draft_mixer_mix_up, null, draft.mixer.mix_up);
            }
        } else {
            assert(m.mtp == null);
        }
    }
    if (list.count == 0) {
        std.debug.print("hyper hc8: mode {s} claims no tensor\n", .{
            @tagName(which),
        });
        return error.EmptyWhitelist;
    } else {
        assert(list.count > 0);
    }
    return list;
}

/// Device bytes a converted matrix occupies: one code per element, then one
/// fp16 scale per `block_elements` contracted elements of each output row,
/// adjacent with no padding. This is the number the arena is sized from, so it
/// is what makes the hc8 bytes **replace** the BF16 ones rather than accompany
/// them.
pub const Resident = struct {
    /// int8 codes, one per element.
    codes: u64,
    /// fp16 scales, `cols / 32` per output row.
    scales: u64,

    /// Both regions, in the order the load writes them.
    pub fn total(self: Resident) u64 {
        assert(self.codes > 0);
        assert(self.scales > 0);

        return self.codes + self.scales;
    }
};

/// Block scales one row of `cols` elements carries.
pub fn blocksPerRow(cols: u32) u32 {
    assert(cols > 0);
    assert(cols % block_elements == 0);

    const blocks = cols / block_elements;
    assert(blocks > 0);
    return blocks;
}

/// The resident bytes of one converted row slice.
pub fn residentSlice(rows: u64, cols: u32) Resident {
    assert(rows > 0);
    assert(cols > 0);

    const blocks: u64 = blocksPerRow(cols);
    return .{
        .codes = rows * cols * code_bytes,
        .scales = rows * blocks * scale_bytes,
    };
}

/// The resident bytes of the row slice `rows` of `ref`, or null when the tensor
/// is not one of the hyper mix matrices.
pub fn residentFor(
    members: []const Member,
    ref: manifest.TensorRef,
    rows: u64,
) ?Resident {
    assert(members.len > 0);
    assert(rows > 0);

    for (members) |member| {
        if (!sameTensor(member.ref, ref)) continue;
        if (rows > member.rows) return null;
        return residentSlice(rows, member.cols);
    }
    return null;
}

/// Whether two tensor refs name the same checkpoint bytes: one file, one offset,
/// one length. `dense_fp8.sameTensor`'s rule, spelled here so the whitelist
/// needs no import of the dense format's module.
pub fn sameTensor(a: manifest.TensorRef, b: manifest.TensorRef) bool {
    assert(a.dims.rank <= 8 and b.dims.rank <= 8);

    if (a.byte_len == 0 or b.byte_len == 0) return false;
    return a.file_index == b.file_index and
        a.file_offset == b.file_offset and
        a.byte_len == b.byte_len;
}

/// The fp16 block scale of a block whose widest magnitude is `widest`:
/// `widest / 127` rounded to fp16 and then **stepped up until the grid covers
/// the block** (`127 * scale >= widest`), clamped at the smallest positive fp16
/// subnormal below and the largest finite fp16 above.
///
/// The step-up is what makes the `scale / 2` bound unconditional: in the
/// subnormal fp16 range one step of the scale is 1/32 of it, so a scale that
/// rounded down would put `widest` past `127 * scale` and the widest element
/// would clip at the top of the grid. With the invariant, no element saturates
/// and the widest element is inside half a step like every other one.
pub fn blockScale(widest: f32) u16 {
    assert(widest >= 0.0);
    assert(std.math.isFinite(widest));
    assert(max_magnitude > 0.0);

    if (!(widest > 0.0)) {
        // An all-zero block: any positive scale represents it exactly, and one
        // keeps the dequantised block at +0 rather than at 0 * 0.
        return quant.f32_to_fp16(1.0);
    } else {
        assert(widest > 0.0);
    }
    var bits = quant.f32_to_fp16(widest / max_magnitude);
    if (bits == 0) {
        // `widest / 127` underflows fp16: the format has no smaller scale than
        // the smallest subnormal, which covers up to `127 * 2^-24` = 7.57e-6.
        bits = smallest_scale_bits;
    } else {
        assert(bits != 0);
    }
    // Positive fp16 patterns are ordered and `+1` is the next representable
    // value, across the subnormal/normal boundary too.
    while (quant.fp16_to_f32(bits) * max_magnitude < widest) {
        if (bits == largest_scale_bits) break;
        bits += 1;
    }
    assert(bits != 0);
    assert(bits <= largest_scale_bits);
    assert(quant.fp16_to_f32(bits) > 0.0);
    assert(std.math.isFinite(quant.fp16_to_f32(bits)));
    assert(quant.fp16_to_f32(bits) * max_magnitude >= widest or
        bits == largest_scale_bits);
    return bits;
}

/// The absolute error one element of a block is allowed, from that block's
/// stored scale: the int8 grid is uniform at `scale`, so nearest rounding moves
/// a value by at most half a step.
pub fn elementBound(scale_bits: u16) f32 {
    assert(scale_bits != 0);
    assert(scale_bits < 0x7c00);

    const scale = quant.fp16_to_f32(scale_bits);
    assert(scale > 0.0);
    assert(std.math.isFinite(scale));
    const bound = scale / 2.0;
    assert(bound > 0.0);
    return bound;
}

/// One int8 code for a value already divided by its block's scale: nearest,
/// ties away from zero, saturating at `+-127`. `dense_int8.encodeQuotient`'s
/// rule, so the two int8 formats cannot disagree about a tie.
pub fn encodeQuotient(quotient: f32) i8 {
    assert(std.math.isFinite(quotient));
    assert(@abs(quotient) < 1.0e30);

    const rounded = @round(quotient);
    const saturated = @max(-max_magnitude, @min(max_magnitude, rounded));
    const code: i8 = @intFromFloat(saturated);
    assert(code >= -127 and code <= 127);
    return code;
}

/// One int8 code for one value on a block whose stored scale is `scale_bits`.
pub fn encodeValue(value: f32, scale_bits: u16) i8 {
    assert(scale_bits != 0);
    assert(std.math.isFinite(value));

    const scale = quant.fp16_to_f32(scale_bits);
    assert(scale > 0.0);
    return encodeQuotient(value / scale);
}

/// The f32 value one code stores on its block's grid: the arithmetic the
/// kernels perform, `float(code) * float(scale)`.
pub fn decodeValue(code: i8, scale_bits: u16) f32 {
    assert(scale_bits != 0);
    assert(code >= -127 and code <= 127);

    return @as(f32, @floatFromInt(code)) * quant.fp16_to_f32(scale_bits);
}

/// Reads one BF16 weight from the mapping, by element index.
fn bf16At(row_bytes: []const u8, index: usize) f32 {
    assert(row_bytes.len >= 2);
    assert(index * 2 + 2 <= row_bytes.len);

    const raw = std.mem.readInt(u16, row_bytes[index * 2 ..][0..2], .little);
    return quant.bf16_to_f32(raw);
}

/// Quantises one BF16 row into `codes` and its fp16 block scales, in one pass.
///
/// A non-finite weight is a checkpoint defect and is refused rather than
/// clamped, for the reason `dense_int8` refuses one: mapping a NaN onto 127
/// turns a broken row into a plausible one.
pub fn quantiseRow(
    codes: []i8,
    scales: []u16,
    source_row: []const u8,
    cols: u32,
) !void {
    assert(cols > 0);
    assert(codes.len == cols);
    assert(scales.len == blocksPerRow(cols));
    assert(source_row.len == @as(usize, cols) * 2);

    var start: u32 = 0;
    while (start < cols) : (start += block_elements) {
        var widest: f32 = 0.0;
        for (start..start + block_elements) |column| {
            const value = bf16At(source_row, column);
            if (!std.math.isFinite(value)) return error.not_finite;
            widest = @max(widest, @abs(value));
        }
        const bits = blockScale(widest);
        scales[start / block_elements] = bits;
        // The codes are rounded against the **stored** scale: the kernels
        // dequantise with the fp16 value, and a code rounded against the f32
        // quotient would put the widest element of a down-rounded block past
        // the top of the grid.
        const scale = quant.fp16_to_f32(bits);
        assert(scale > 0.0);
        const inverse = 1.0 / scale;
        for (start..start + block_elements) |column| {
            codes[column] = encodeQuotient(bf16At(source_row, column) * inverse);
        }
    }
    assert(scales.len == blocksPerRow(cols));
}

/// Quantises `rows` BF16 rows: the serial body every other form here reduces to.
pub fn quantiseRows(
    codes: []i8,
    scales: []u16,
    source: []const u8,
    cols: u32,
    rows: u32,
) !void {
    assert(rows > 0);
    assert(cols > 0);
    assert(codes.len == @as(usize, rows) * cols);
    assert(scales.len == @as(usize, rows) * blocksPerRow(cols));
    assert(source.len == @as(usize, rows) * cols * 2);

    const row_bytes: usize = @as(usize, cols) * 2;
    const blocks: usize = blocksPerRow(cols);
    for (0..rows) |row| {
        try quantiseRow(
            codes[row * cols ..][0..cols],
            scales[row * blocks ..][0..blocks],
            source[row * row_bytes ..][0..row_bytes],
            cols,
        );
    }
    assert(scales.len == @as(usize, rows) * blocksPerRow(cols));
}

/// Rows per worker below which a split is not worth a thread: one thread's share
/// is then under a millisecond of work, and the spawn would cost more than it
/// saves. The same threshold `dense_int8` uses, for the same reason.
const rows_per_worker: u64 = 1_024;

/// Largest number of workers one quantisation starts (the copy's DMA is on the
/// calling thread, so the box keeps a core for it).
pub const worker_count_max: u32 = 12;

/// The row-parallel form of `quantiseRows`: same arithmetic, same bytes out.
///
/// Every worker owns a contiguous row range and calls `quantiseRows` on exactly
/// the input bytes it would have had serially, so the output is bit-identical
/// whatever the thread count — which is what lets the load's device comparison
/// keep meaning the same thing.
pub fn quantiseRowsParallel(
    codes: []i8,
    scales: []u16,
    source: []const u8,
    cols: u32,
    rows: u32,
) !void {
    assert(rows > 0);
    assert(cols > 0);
    assert(codes.len == @as(usize, rows) * cols);
    assert(scales.len == @as(usize, rows) * blocksPerRow(cols));
    assert(source.len == @as(usize, rows) * cols * 2);

    const cores = std.Thread.getCpuCount() catch 1;
    const by_rows: u64 = @max(@as(u64, 1), @as(u64, rows) / rows_per_worker);
    const workers: u32 = @intCast(@min(
        @min(@as(u64, cores), @as(u64, worker_count_max)),
        @min(by_rows, @as(u64, rows)),
    ));
    assert(workers > 0);
    if (workers == 1) {
        return quantiseRows(codes, scales, source, cols, rows);
    }

    const row_bytes: u64 = @as(u64, cols) * 2;
    const blocks: u64 = blocksPerRow(cols);
    var threads: [worker_count_max]std.Thread = undefined;
    var spawned: u32 = 0;
    var failure = std.atomic.Value(bool).init(false);
    var index: u32 = 0;
    while (index < workers) : (index += 1) {
        const first: u64 = @as(u64, rows) * index / workers;
        const count: u64 = @as(u64, rows) * (index + 1) / workers - first;
        if (count == 0) {
            continue;
        } else {
            assert(count > 0);
        }
        const work = RowBatch{
            .codes = codes[@intCast(first * cols)..][0..@intCast(count * cols)],
            .scales = scales[@intCast(first * blocks)..][0..@intCast(count * blocks)],
            .source = source[@intCast(first * row_bytes)..][0..@intCast(count * row_bytes)],
            .cols = cols,
            .failed = &failure,
        };
        threads[spawned] = std.Thread.spawn(.{}, RowBatch.run, .{work}) catch {
            // A machine that will not give a thread still gets the bytes: the
            // range runs here, and the output is the same bytes either way.
            work.run();
            continue;
        };
        spawned += 1;
    }
    for (threads[0..spawned]) |thread| {
        thread.join();
    }
    if (failure.load(.monotonic)) {
        return error.not_finite;
    } else {
        assert(!failure.load(.monotonic));
    }
    assert(scales.len == @as(usize, rows) * blocksPerRow(cols));
}

/// One worker's contiguous row range.
const RowBatch = struct {
    codes: []i8,
    scales: []u16,
    source: []const u8,
    cols: u32,
    failed: *std.atomic.Value(bool),

    fn run(self: RowBatch) void {
        assert(self.cols > 0);
        assert(self.scales.len > 0);

        quantiseRows(
            self.codes,
            self.scales,
            self.source,
            self.cols,
            @intCast(self.codes.len / self.cols),
        ) catch {
            self.failed.store(true, .monotonic);
        };
    }
};

/// A converted matrix: int8 codes in row-major order plus its fp16 block
/// scales, which is the pair of buffers the host-side tests read back.
pub const Converted = struct {
    weights: []i8 = &.{},
    scales: []u16 = &.{},
    /// Block scales per row, so the scales slice's row stride is self-describing.
    blocks: u32 = 0,

    /// Bytes the converted matrix occupies, codes plus scales.
    pub fn bytes(self: Converted) u64 {
        assert(self.scales.len > 0);
        assert(self.weights.len >= self.scales.len);

        return @as(u64, self.weights.len) * code_bytes +
            @as(u64, self.scales.len) * scale_bytes;
    }

    /// Releases both buffers; `allocator` must be the one that made them.
    pub fn deinit(self: *Converted, allocator: std.mem.Allocator) void {
        assert(self.scales.len > 0);
        assert(self.weights.len >= self.scales.len);

        allocator.free(self.weights);
        allocator.free(self.scales);
        self.weights = &.{};
        self.scales = &.{};
        self.blocks = 0;
    }
};

/// Quantises one BF16 matrix out of the mapping into codes plus fp16 block
/// scales.
pub fn quantise(
    allocator: std.mem.Allocator,
    source: []const u8,
    rows: u32,
    cols: u32,
    out: *Converted,
) !void {
    assert(rows > 0);
    assert(cols > 0);
    assert(source.len == @as(usize, rows) * cols * 2);

    const blocks = blocksPerRow(cols);
    const weights = try allocator.alloc(i8, @as(usize, rows) * cols);
    errdefer allocator.free(weights);
    const scales = try allocator.alloc(u16, @as(usize, rows) * blocks);
    errdefer allocator.free(scales);

    try quantiseRows(weights, scales, source, cols, rows);
    out.* = .{ .weights = weights, .scales = scales, .blocks = blocks };
    assert(out.weights.len == @as(usize, rows) * cols);
}

/// Dequantises a converted matrix back to f32: `code * fp16(scale)`, the
/// kernels' own expression.
pub fn dequantise(converted: Converted, rows: u32, cols: u32, out: []f32) void {
    assert(rows > 0);
    assert(cols > 0);
    assert(out.len == @as(usize, rows) * cols);
    assert(converted.blocks == blocksPerRow(cols));

    const blocks: usize = converted.blocks;
    for (0..rows) |row| {
        for (0..cols) |column| {
            const index = row * cols + column;
            const bits = converted.scales[row * blocks + column / block_elements];
            out[index] = decodeValue(converted.weights[index], bits);
        }
    }
    assert(out.len == @as(usize, rows) * cols);
}

test "the switch reads as a mode, is down unless asked away, and refuses a typo" {
    setEnabledForTest(null);
    defer setEnabledForTest(null);

    // Unset is the shipped arm (`down`, W21-RAWHYPER). An explicit empty value,
    // `0` or `off` is the BF16 rollback: a silent flip of that default fails
    // here rather than in a checkpoint run. `down` and `up` select one matrix of
    // each block, `1` / `all` / `both` the whole set, and anything else is a
    // refusal — never a fallback to the default.
    try std.testing.expectEqual(Mode.down, try switchMode(null));
    try std.testing.expectEqual(Mode.off, try switchMode(""));
    try std.testing.expectEqual(Mode.off, try switchMode("0"));
    try std.testing.expectEqual(Mode.off, try switchMode("off"));
    try std.testing.expectEqual(Mode.down, try switchMode("down"));
    try std.testing.expectEqual(Mode.up, try switchMode("up"));
    try std.testing.expectEqual(Mode.both, try switchMode("1"));
    try std.testing.expectEqual(Mode.both, try switchMode("all"));
    try std.testing.expectEqual(Mode.both, try switchMode("both"));
    try std.testing.expectError(error.HyperHc8ModeInvalid, switchMode("dn"));
    try std.testing.expectError(error.HyperHc8ModeInvalid, switchMode("yes"));
    try std.testing.expectEqual(true, try enabled());

    // The whitelist halves follow the mode, and only `both` needs the mirror to
    // hold two matrices.
    try std.testing.expect(claimsDown(.down) and !claimsUp(.down));
    try std.testing.expect(claimsUp(.up) and !claimsDown(.up));
    try std.testing.expect(claimsDown(.both) and claimsUp(.both));
    try std.testing.expect(!claimsDown(.off) and !claimsUp(.off));
    try std.testing.expectEqual(@as(u32, 0), mirrorMatrices(.off));
    try std.testing.expectEqual(@as(u32, 1), mirrorMatrices(.down));
    try std.testing.expectEqual(@as(u32, 1), mirrorMatrices(.up));
    try std.testing.expectEqual(@as(u32, 2), mirrorMatrices(.both));

    // The draft module's three mixers join the claim unless asked away: the
    // default is on, and the arm that leaves them BF16 is the switch's word.
    setDraftMixersForTest(null);
    defer setDraftMixersForTest(null);
    try std.testing.expect(draftMixers());
    setDraftMixersForTest(false);
    try std.testing.expect(!draftMixers());
    setDraftMixersForTest(true);
    try std.testing.expect(draftMixers());
}

/// The switch's own reading, factored out so `mode` and its test spell the
/// cases in one place.
fn switchMode(text: ?[]const u8) error{HyperHc8ModeInvalid}!Mode {
    assert(enable_variable.len > 0);
    assert(block_elements > 0);

    const value = text orelse return .down;
    if (value.len == 0) return .off;
    if (std.mem.eql(u8, value, "0") or std.mem.eql(u8, value, "off")) return .off;
    if (std.mem.eql(u8, value, "down")) return .down;
    if (std.mem.eql(u8, value, "up")) return .up;
    if (std.mem.eql(u8, value, "1") or
        std.mem.eql(u8, value, "all") or
        std.mem.eql(u8, value, "both")) return .both;
    return error.HyperHc8ModeInvalid;
}

test "the resident bytes are the codes plus one fp16 scale per 32 elements" {
    // The two production shapes, which are transposes of each other, and what
    // the arena is sized from: `mix_down` [320, 10240] and `mix_up` [10240, 320].
    const cases = [_]struct { rows: u64, cols: u32 }{
        .{ .rows = 320, .cols = 10_240 },
        .{ .rows = 10_240, .cols = 320 },
    };
    for (cases) |case| {
        const resident = residentSlice(case.rows, case.cols);
        const blocks: u64 = case.cols / block_elements;
        try std.testing.expectEqual(case.rows * case.cols, resident.codes);
        try std.testing.expectEqual(
            case.rows * blocks * scale_bytes,
            resident.scales,
        );
        try std.testing.expectEqual(
            case.rows * case.cols + case.rows * blocks * scale_bytes,
            resident.total(),
        );
        // 1.0625 B/param against bf16's 2 B: 53.1 %, which is the −590 MB the
        // decode audit priced at −1.55 ms/token across the 96 blocks.
        const bf16: u64 = case.rows * case.cols * 2;
        try std.testing.expect(resident.total() * 1000 < bf16 * 532);
        try std.testing.expect(resident.total() * 1000 > bf16 * 531);
    }
}

test "a block's grid holds its widest element and stays inside scale/2" {
    const allocator = std.testing.allocator;
    // The adversarial block: a maximum, an E4M3-typical interior value, a small
    // one, a sign flip and a zero.
    const row = [_]f32{ 0.75, -0.5, 0.25, 1.0e-3, -0.75, 0.0, 0.125 };
    const cols: u32 = block_elements;
    const source = try allocator.alloc(u8, cols * 2);
    defer allocator.free(source);
    const bits = std.mem.bytesAsSlice(u16, source);
    for (bits, 0..) |*word, index| {
        const value = if (index < row.len) row[index] else row[index % row.len];
        word.* = quant.f32_to_bf16(value);
    }

    const codes = try allocator.alloc(i8, cols);
    defer allocator.free(codes);
    const scales = try allocator.alloc(u16, blocksPerRow(cols));
    defer allocator.free(scales);
    try quantiseRow(codes, scales, source, cols);

    assert(scales.len == 1);
    const scale_bits = scales[0];
    const bound = elementBound(scale_bits);
    var widest_ratio: f32 = 0.0;
    for (0..cols) |column| {
        const restored = decodeValue(codes[column], scale_bits);
        const original = bf16At(source, column);
        const error_absolute = @abs(restored - original);
        if (error_absolute == 0.0) {
            assert(codes[column] == 0 or restored == original);
            continue;
        } else {
            assert(error_absolute > 0.0);
        }
        widest_ratio = @max(widest_ratio, error_absolute / bound);
    }
    try std.testing.expect(widest_ratio <= 1.0 + bound_slack);
    try std.testing.expect(widest_ratio > 0.0);
    // A control: truncation towards zero is a different quantiser, and on this
    // block's `-0.5` element it lands past the half-step bound, so the check
    // above is not passing on a bound no quantiser could miss.
    const scale = quant.fp16_to_f32(scale_bits);
    const quotient: f32 = -0.5 / scale;
    const truncated: i8 = @intFromFloat(@trunc(quotient));
    const truncated_error = @abs(decodeValue(truncated, scale_bits) - -0.5);
    try std.testing.expect(truncated_error > bound);
}

test "the fp16 scale never puts a block's widest element past the grid" {
    // The property the fp16 scale has to have: rounding the scale down makes
    // `widest / scale` larger than 127, and the code has to stay on the grid.
    // Sweep magnitudes across the whole normal fp16 range of scales.
    var exponent: u32 = 0;
    while (exponent < 60) : (exponent += 1) {
        const widest: f32 = @as(f32, @floatFromInt(1 + (exponent % 97))) *
            std.math.pow(f32, 2.0, @as(f32, @floatFromInt(exponent)) / 4.0 - 12.0);
        const bits = blockScale(widest);
        const scale = quant.fp16_to_f32(bits);
        try std.testing.expect(scale > 0.0);
        const code = encodeValue(widest, bits);
        // Saturation would show up as `127` with a quotient past 127.5.
        const quotient = widest / scale;
        try std.testing.expect(quotient <= 127.5);
        const restored = decodeValue(code, bits);
        const bound = elementBound(bits);
        try std.testing.expect(@abs(restored - widest) <= bound * (1.0 + bound_slack));
    }
}

test "a block under the smallest fp16 scale stays inside the bound" {
    // `widest / 127` underflows fp16 below 127 * 2^-25 = 3.79e-6: the format has
    // no smaller scale than 2^-24, so the block sits on the smallest subnormal,
    // whose grid is coarse but still covers `widest` and still holds the bound.
    const allocator = std.testing.allocator;
    const cols: u32 = block_elements;
    const source = try allocator.alloc(u8, cols * 2);
    defer allocator.free(source);
    const words = std.mem.bytesAsSlice(u16, source);
    // `2^-25` is a bf16 value (7 mantissa bits reach it exactly).
    const tiny: f32 = 1.0 / 33_554_432.0;
    for (words) |*word| word.* = quant.f32_to_bf16(tiny);

    const codes = try allocator.alloc(i8, cols);
    defer allocator.free(codes);
    const scales = try allocator.alloc(u16, blocksPerRow(cols));
    defer allocator.free(scales);
    try quantiseRow(codes, scales, source, cols);
    try std.testing.expectEqual(smallest_scale_bits, scales[0]);
    const bound = elementBound(scales[0]);
    for (0..cols) |column| {
        // The grid is `2^-24` wide, so `2^-25` rounds to one step, not to zero -
        // and is inside the bound either way.
        try std.testing.expect(@abs(codes[column]) <= 1);
        try std.testing.expect(
            @abs(decodeValue(codes[column], scales[0]) - tiny) <=
                bound * (1.0 + bound_slack),
        );
    }
}

test "the quantiser is exact on a block whose values sit on its grid" {
    const allocator = std.testing.allocator;
    // A bf16-scale-safe block on the fp16 grid: one step is `2^-10`, and bf16's
    // 7 mantissa bits hold every multiple of it up to `127 * 2^-10` exactly.
    const step: f32 = std.math.pow(f32, 2.0, -10.0);
    const widest = max_magnitude * step;
    const cols: u32 = block_elements;
    const source = try allocator.alloc(u8, cols * 2);
    defer allocator.free(source);
    const bits = std.mem.bytesAsSlice(u16, source);
    for (bits, 0..) |*word, index| {
        const units: f32 = @floatFromInt(index * 4);
        const value = if (index % 2 == 0) units * step else -units * step;
        assert(@abs(value) <= widest);
        word.* = quant.f32_to_bf16(value);
    }
    bits[0] = quant.f32_to_bf16(widest);

    const codes = try allocator.alloc(i8, cols);
    defer allocator.free(codes);
    const scales = try allocator.alloc(u16, blocksPerRow(cols));
    defer allocator.free(scales);
    try quantiseRow(codes, scales, source, cols);

    // `widest / 127 = step` exactly, and `2^-10` is an fp16 normal, so the
    // stored scale is the exact one and every code round-trips bit for bit.
    try std.testing.expectEqual(quant.f32_to_fp16(step), scales[0]);
    for (0..cols) |column| {
        const restored = decodeValue(codes[column], scales[0]);
        try std.testing.expectEqual(bf16At(source, column), restored);
    }
}

test "a converted matrix round-trips inside scale/2 on every element" {
    const allocator = std.testing.allocator;
    // Two rows of 64 elements: four blocks with different magnitudes, so the
    // per-block scales are not one shared number.
    const rows: u32 = 2;
    const cols: u32 = 64;
    const source = try allocator.alloc(u8, @as(usize, rows) * cols * 2);
    defer allocator.free(source);
    const words = std.mem.bytesAsSlice(u16, source);
    for (0..rows) |row| {
        for (0..cols) |column| {
            const block: usize = (row * cols + column) / block_elements;
            const magnitude = std.math.pow(f32, 2.0, @as(f32, @floatFromInt(block % 4)) - 3.0);
            const sign: f32 = if ((row + column) % 3 == 0) -1.0 else 1.0;
            const value = sign * magnitude * (@as(f32, @floatFromInt(column % 32)) / 32.0);
            words[row * cols + column] = quant.f32_to_bf16(value);
        }
    }

    var converted = Converted{};
    try quantise(allocator, source, rows, cols, &converted);
    defer converted.deinit(allocator);
    try std.testing.expectEqual(blocksPerRow(cols), converted.blocks);
    try std.testing.expectEqual(
        @as(usize, rows) * blocksPerRow(cols),
        converted.scales.len,
    );

    const restored = try allocator.alloc(f32, @as(usize, rows) * cols);
    defer allocator.free(restored);
    dequantise(converted, rows, cols, restored);
    for (0..rows) |row| {
        for (0..cols) |column| {
            const index = row * cols + column;
            const bits = converted.scales[
                row * blocksPerRow(cols) +
                    column / block_elements
            ];
            const bound = elementBound(bits);
            try std.testing.expect(
                @abs(restored[index] - bf16At(source, index)) <=
                    bound * (1.0 + bound_slack),
            );
        }
    }
}

test "the row-parallel quantiser is bit-identical to the serial one" {
    const allocator = std.testing.allocator;
    // More rows than `rows_per_worker`, so the parallel path really splits.
    const rows: u32 = 3_000;
    const cols: u32 = 64;
    const source = try allocator.alloc(u8, @as(usize, rows) * cols * 2);
    defer allocator.free(source);
    const words = std.mem.bytesAsSlice(u16, source);
    for (words, 0..) |*word, index| {
        const value = @as(f32, @floatFromInt(index % 251)) / 128.0 - 1.0;
        word.* = quant.f32_to_bf16(value);
    }

    const serial_codes = try allocator.alloc(i8, @as(usize, rows) * cols);
    defer allocator.free(serial_codes);
    const serial_scales = try allocator.alloc(u16, @as(usize, rows) * blocksPerRow(cols));
    defer allocator.free(serial_scales);
    try quantiseRows(serial_codes, serial_scales, source, cols, rows);

    const parallel_codes = try allocator.alloc(i8, @as(usize, rows) * cols);
    defer allocator.free(parallel_codes);
    const parallel_scales = try allocator.alloc(u16, @as(usize, rows) * blocksPerRow(cols));
    defer allocator.free(parallel_scales);
    try quantiseRowsParallel(parallel_codes, parallel_scales, source, cols, rows);

    try std.testing.expectEqualSlices(i8, serial_codes, parallel_codes);
    try std.testing.expectEqualSlices(u16, serial_scales, parallel_scales);
}

test "residentFor claims a mix matrix and nothing beside it" {
    // Membership is by identity, not by shape: two `[320, 10240]` tensors from
    // different offsets are different tensors, and a row slice sizes to the
    // rows it covers.
    const down = manifest.TensorRef{
        .dtype = .bf16,
        .dims = .{ .rank = 2, .values = .{ 320, 10_240, 0, 0, 0 } },
        .file_index = 3,
        .file_offset = 4_096,
        .byte_len = 320 * 10_240 * 2,
    };
    const other = manifest.TensorRef{
        .dtype = .bf16,
        .dims = .{ .rank = 2, .values = .{ 320, 10_240, 0, 0, 0 } },
        .file_index = 3,
        .file_offset = 4_096 + 320 * 10_240 * 2,
        .byte_len = 320 * 10_240 * 2,
    };
    const members = [_]Member{.{
        .class = .attn_mix_down,
        .layer = 0,
        .ref = down,
        .rows = 320,
        .cols = 10_240,
    }};

    try std.testing.expect(sameTensor(down, down));
    try std.testing.expect(!sameTensor(down, other));
    const resident = residentFor(members[0..], down, 320).?;
    try std.testing.expectEqual(residentSlice(320, 10_240).total(), resident.total());
    // A 12-layer stage's slice of one matrix: the rows it covers, not the whole.
    const slice = residentFor(members[0..], down, 80).?;
    try std.testing.expectEqual(@as(u64, 80), slice.codes / 10_240);
    try std.testing.expect(residentFor(members[0..], other, 320) == null);
    // More rows than the member has is not a slice of it.
    try std.testing.expect(residentFor(members[0..], down, 321) == null);
}

test "the whitelist claims the mode's half of the mix matrices" {
    // The real manifest when it is there, for each mode the switch accepts: 100
    // tensors for `down` or `up`, 200 for `both` — the model's 97 (48 layers x
    // 2 blocks plus the final mixer) and the draft module's three — each a
    // whole number of 32-blocks, and the byte arithmetic each is priced on
    // (3,072,000 B saved a matrix). The last case is W19-HC8FLIP's arm: the
    // same mode with `INFERNO_HYPER_HC8_DRAFT=0`, the draft left BF16.
    const allocator = std.testing.allocator;
    const directory = std.posix.getenv("INFERNO_MODEL_DIR") orelse {
        std.debug.print("SKIP: set INFERNO_MODEL_DIR for the hc8 whitelist\n", .{});
        return error.SkipZigTest;
    };
    assert(directory.len > 0);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const scratch = arena.allocator();
    var loaded = try manifest.build(scratch, directory);
    defer manifest.unload(&loaded);

    const cases = [_]struct {
        which: Mode,
        draft: bool,
        members: usize,
        down: u64,
        up: u64,
        source: u64,
        resident: u64,
    }{
        .{ .which = .down, .draft = true, .members = draft_half_member_count, .down = 100, .up = 0, .source = 655_360_000, .resident = 348_160_000 },
        .{ .which = .up, .draft = true, .members = draft_half_member_count, .down = 0, .up = 100, .source = 655_360_000, .resident = 348_160_000 },
        .{ .which = .both, .draft = true, .members = 2 * draft_half_member_count, .down = 100, .up = 100, .source = 1_310_720_000, .resident = 696_320_000 },
        .{ .which = .down, .draft = false, .members = half_member_count, .down = 97, .up = 0, .source = 635_699_200, .resident = 337_715_200 },
    };
    for (cases) |case| {
        override_mode = case.which;
        draft_override = case.draft;
        defer override_mode = null;
        defer draft_override = null;
        try std.testing.expectEqual(case.which, try mode());

        const list = try collect(&loaded.manifest);
        const items = list.items();
        try std.testing.expectEqual(case.members, items.len);

        var source_bytes: u64 = 0;
        var resident_bytes: u64 = 0;
        var down_seen: u64 = 0;
        var up_seen: u64 = 0;
        var draft_seen: u64 = 0;
        for (items) |member| {
            member.check();
            source_bytes += member.sourceBytes();
            resident_bytes += residentSlice(
                member.rows,
                member.cols,
            ).total();
            switch (member.class) {
                .attn_mix_down, .mlp_mix_down, .mixer_mix_down => {
                    try std.testing.expectEqual(@as(u32, 320), member.rows);
                    try std.testing.expectEqual(@as(u32, 10_240), member.cols);
                    try std.testing.expect(member.layer != null or member.class == .mixer_mix_down);
                    down_seen += 1;
                },
                .attn_mix_up, .mlp_mix_up, .mixer_mix_up => {
                    try std.testing.expectEqual(@as(u32, 10_240), member.rows);
                    try std.testing.expectEqual(@as(u32, 320), member.cols);
                    try std.testing.expect(member.layer != null or member.class == .mixer_mix_up);
                    up_seen += 1;
                },
                // The draft's three: the same two shapes as the model's own,
                // never a decoder layer's index (`layer` is null for all of
                // them).
                .draft_attn_mix_down, .draft_mlp_mix_down, .draft_mixer_mix_down => {
                    try std.testing.expectEqual(@as(u32, 320), member.rows);
                    try std.testing.expectEqual(@as(u32, 10_240), member.cols);
                    try std.testing.expect(member.layer == null);
                    down_seen += 1;
                    draft_seen += 1;
                },
                .draft_attn_mix_up, .draft_mlp_mix_up, .draft_mixer_mix_up => {
                    try std.testing.expectEqual(@as(u32, 10_240), member.rows);
                    try std.testing.expectEqual(@as(u32, 320), member.cols);
                    try std.testing.expect(member.layer == null);
                    up_seen += 1;
                    draft_seen += 1;
                },
            }
            // The mode is the whole of which half is claimed: a member of the
            // `down` half is there because the mode claims `down`, and an `up`
            // member because it claims `up`.
            const is_down = switch (member.class) {
                .attn_mix_down, .mlp_mix_down, .mixer_mix_down, .draft_attn_mix_down, .draft_mlp_mix_down, .draft_mixer_mix_down => true,
                else => false,
            };
            try std.testing.expect(if (is_down) claimsDown(case.which) else claimsUp(case.which));
        }
        try std.testing.expectEqual(case.down, down_seen);
        try std.testing.expectEqual(case.up, up_seen);
        try std.testing.expectEqual(
            if (case.draft)
                @as(u64, draft_member_count) * (if (case.which == .both) @as(u64, 2) else 1)
            else
                0,
            draft_seen,
        );
        try std.testing.expectEqual(case.source, source_bytes);
        try std.testing.expectEqual(case.resident, resident_bytes);
        try std.testing.expectEqual(case.source - case.resident, 3_072_000 * case.members);
        std.debug.print(
            "hc8 whitelist ({s}, draft={}): {d} tensors, {d} B bf16 -> {d} B hc8 " ++
                "({d} B saved a token window)\n",
            .{
                @tagName(case.which),
                case.draft,
                items.len,
                source_bytes,
                resident_bytes,
                source_bytes - resident_bytes,
            },
        );
    }
    try std.testing.expectEqual(@as(u64, 3_072_000), 6_553_600 - 3_481_600);
}

test "the whitelist names the mix matrices and nothing else" {
    // A shape check on the walk's own rule, without a checkpoint: a hyper block
    // is `mix_down [lowrank, hyper]` and `mix_up [hyper, lowrank]`, and the
    // norm and injection weights are `[streams, hyper]`, whose rows are not a
    // contraction width this format can claim.
    try std.testing.expectEqual(@as(u32, 194), shipped_member_count);
    try std.testing.expectEqual(@as(u32, 97), half_member_count);
    try std.testing.expectEqual(@as(u32, 12), class_count);
    try std.testing.expectEqual(@as(u32, 100), draft_half_member_count);
    for (all_classes) |class| {
        try std.testing.expect(className(class).len > 0);
    }
    // The two production contraction widths are whole numbers of 32-blocks.
    try std.testing.expectEqual(@as(u32, 320), blocksPerRow(10_240));
    try std.testing.expectEqual(@as(u32, 10), blocksPerRow(320));
}
