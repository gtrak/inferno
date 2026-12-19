//! Load-time int8 block-scaled quantisation of the dense BF16 weights, i.e.
//! **Q8_0 for the dense path** (lane DR).
//!
//! `weights/dense_fp8.zig` converts the same 301-tensor whitelist to E4M3 with
//! one FP32 scale per output row. That grid carries 3 mantissa bits, so an
//! element is within `2^-4` of where the checkpoint had it, and the bar this
//! project is measured against prices exactly that:
//! `/home/gary/opt/basalt/models/PACK-COMPARISON.md` has a Q8_0-dense pack at
//! **KLD 0.05568** and the same engine's NVFP4-dense pack at **0.08825**, so the
//! dense half's precision is worth 0.033 of KLD by itself. Our shipped E4M3
//! dense measures 0.06815, which is where a 3-bit mantissa belongs.
//!
//! **What this format is.** One signed byte per weight, plus one FP32 scale per
//! **32** contracted elements:
//!
//! ```text
//! codes[row][column]           i8,  |code| <= 127
//! scales[row][column / 32]     f32, = block max magnitude / 127
//! weight = code * scales[row][column / 32]
//! ```
//!
//! The int8 grid inside one block is uniform at `scale`, so an element is within
//! **`scale / 2`** of where it was, and `scale = block_max / 127` puts the
//! block's largest magnitude on the top of the grid. That is at most
//! `row_max / 254` absolute, against E4M3-per-row's `|value| / 16 <= row_max / 16`
//! — **15.9x finer at the top of the row**, which is the whole of the trade.
//!
//! **What the requant does *not* do: round twice.** The shipped path quantises
//! from the checkpoint's BF16, exactly as `dense_fp8` does, so the model's dense
//! weights carry one rounding instead of two. Requantising the E4M3 codes into
//! int8 is possible and `requantFromE4m3` does it for the proof below, but it
//! keeps the 3-bit error and adds a second grid on top — the opposite of the
//! lever (`requant.md` §2 states the same rule for the experts: quantise from
//! the dequantised float, never from the previous format's codes).
//!
//! **The proof, and what it is a specification for.** Two claims, and they are
//! not the same claim:
//!
//! * **The int8 grid does not resolve every E4M3 value bit for bit.** A block's
//!   grid is `127` uniform steps over `[0, block_max]`, and an E4M3 value is not
//!   on it: the step is `block_max / 127` and 127 is prime. So the round trip is
//!   **toleranced, not exact**, and the bound is the one above:
//!   `|dequantised - source| <= scale / 2`, i.e. `block_max / 254`. `requantFromE4m3`'s
//!   test walks the whole E4M3 magnitude grid and asserts that bound with a
//!   truncating control that violates it, so the bound is not vacuous.
//! * **Within that bound the int8 grid is finer than the E4M3 one it replaces**,
//!   which is the measurement the test reports: for values within 2x of their
//!   block's maximum — most of a weight row — the requant moves a value 8x less
//!   than the E4M3 grid already had. That is the arithmetic behind the KLD arm.
//!
//! `INFERNO_DENSE_INT8` is the switch, and it is **on unless set to `0`** since
//! 2026-12-06: `INFERNO_DENSE_FP8` claims the same tensors, and this is the
//! layout that is inside basalt's quality bar — see `enabled` for the two
//! numbers that chose it and the wall it costs. The A/B is now
//! `INFERNO_DENSE_INT8=0` against the default.

const std = @import("std");

const dense_fp8 = @import("dense_fp8.zig");
const manifest = @import("manifest.zig");
const quant = @import("quant.zig");

const assert = std.debug.assert;

/// Environment variable that selects this format for the dense whitelist.
pub const enable_variable = "INFERNO_DENSE_INT8";

/// Contracted elements sharing one int8 block scale: Q8_0's granularity, and
/// the width one `mma`-shaped k-step must respect if this ever grows a
/// tensor-core path.
pub const block_elements: u32 = 32;

/// Environment variable that selects the **fold-free** layout: one int8 scale
/// per output row instead of one per `block_elements` contracted elements, so a
/// kernel can accumulate one int32 over the whole contraction and fold once.
///
/// **Off by default, and it is a quality arm, not a speed switch.** The codes
/// the per-row grid produces are not the per-block grid's, so this changes the
/// dense weights' arithmetic and owes a KLD number (`.agents/tasks/gdn-
/// family-term-2026-12-16.md` §2: the per-32-block fold is 57.3 % of
/// `gemv_q8_rows_mma32_batched`'s instruction stream and owns 64 of its 72
/// registers, which is the occupancy cap the fold-free kernel removes).
pub const foldfree_variable = "INFERNO_DENSE_INT8_FOLDFREE";

/// Environment variable that selects **f16 block scales**: the same Q8_0 codes,
/// the same per-32-element grid, with each block's scale stored as a 2-byte
/// IEEE half instead of a 4-byte f32 (`.agents/tasks/w11-q8-scales-2026-12-18.md`).
///
/// **Off by default, and it is an arithmetic arm, not a speed switch.** A block
/// scale moves from 36 bytes a block to 34, i.e. 1.125 -> 1.0625 byte a
/// parameter, so the dense family loses **191.8 MB of the 3,452.3 MB it reads a
/// 1-row token** (5.56 %) and the scale's own relative rounding is at most
/// `2^-11 = 0.049 %` against the int8 grid's step of `1/254 = 0.39 %` at a
/// block's widest element - the width llama.cpp's Q8_0 uses, which is the pack
/// this project's 0.05568 KLD bar was measured on.
///
/// The **codes are the f32 layout's, byte for byte**: the quantiser still forms
/// `scale = widest / 127` in f32 and encodes against it, and only the stored
/// scale is narrowed - so this arm re-quantises nothing and its weight error is
/// the grid's `scale / 2` plus `|code| * scale * 2^-11`, the second term two
/// thousandths of the first.
pub const scales_f16_variable = "INFERNO_Q8_SCALES_F16";

/// Test override for the f16-scale layout; `null` follows `scales_f16_variable`.
var override_scales_f16: ?bool = null;

/// Largest magnitude the code grid holds, in both directions.
pub const max_magnitude: f32 = 127.0;

/// Bytes of one code, i.e. one signed byte.
const code_bytes: u32 = 1;

/// Bytes of one block scale.
const f32_bytes: u32 = 4;

/// Bytes of one block scale in the f16 layout.
const f16_bytes: u32 = 2;

/// Slack on `scale / 2`, as a fraction of it, and it is arithmetic rather than
/// grid. Three roundings sit inside the measurement and none of them is the
/// quantiser's choice: `scale = widest / 127` is one f32 division, so `127 *
/// scale` misses `widest` by up to half an ulp; `code * scale` is one f32
/// product, and the quantiser's own `value * (1 / scale)` can land one ulp past
/// a midpoint. The largest of those, relative to `widest / 254`, is `254 * 2^-24
/// = 1.5e-5`. `1e-4` is 6.5x that and four orders of magnitude below the 1.33
/// the truncation control reaches, so it cannot hide a wrong quantiser - and it
/// is not a number chosen to make an arm pass.
pub const bound_slack: f32 = 1.0e-4;

/// Test override; `null` means "follow `enable_variable`".
var override_enabled: ?bool = null;

/// Test override for the fold-free layout; `null` follows `foldfree_variable`.
var override_foldfree: ?bool = null;

/// Whether the int8 dense set is asked for.
///
/// **ON by default since 2026-12-06, with `INFERNO_DENSE_INT8=0` as the
/// opt-out**, which is the reading `INFERNO_DENSE_FP8` already uses. The default
/// is the quality bar's: Q8_0 dense measures **KLD 0.05457 against basalt's
/// 0.05568**, where the E4M3 dense default measures **0.06815 — 22 % outside
/// it** (`qualitygate`, 100 chunks of basalt's base, 25,500 rows; reproduced by
/// basalt's own `ppl_gate.py`).
///
/// **The price is measured and it is not nothing**: at a pinned 4,096-token
/// chunk this arm is **46,357.701 ms against the E4M3 default's 43,085.280**,
/// i.e. **11.318 against 10.519 ms/token, 88.35 against 95.06 t/s (+7.59 %)**, on
/// one card, warm tier, canonical ids `925e9008f57ca325`, `--warmup 12
/// --samples 6`. The whole of that delta is inside the MoE lap, on the shared
/// expert's three dense projections — the only dense-whitelisted tensors that
/// lap contains — and it is a kernel gap rather than a property of the format:
/// `issue-147-int8-dense-kernel.md` has the arm pair, the call sites and the one
/// audit that names the kernel.
pub fn enabled() bool {
    if (override_enabled) |value| {
        return value;
    } else {
        assert(override_enabled == null);
    }
    return switchTextDefaultOn(std.posix.getenv(enable_variable));
}

/// The switch's own reading, factored out so `enabled` and its test spell the
/// four cases in one place: absent or empty is **on** (an empty value is how a
/// shell passes a switch through without giving it a meaning), an explicit `0` is
/// off, and any other value is on.
fn switchTextDefaultOn(text: ?[]const u8) bool {
    assert(enable_variable.len > 0);
    assert(@sizeOf(?[]const u8) == 2 * @sizeOf(usize));

    const value = text orelse return true;
    if (value.len == 0) return true;
    return !std.mem.eql(u8, value, "0");
}

/// Overrides `enabled` for tests; pass `null` to return to the environment.
pub fn setEnabledForTest(value: ?bool) void {
    override_enabled = value;
}

/// Whether the fold-free layout is asked for: one FP32 scale per output row,
/// per row of an activation plane, instead of one per 32-element block.
///
/// Absent, empty or `0` is off - the shipped layout - and any other value is on,
/// which is the reading `dense_fp8`'s switch uses. It is read per call for the
/// same reason `enabled` is: the flag is the arm, not a build option.
pub fn foldfreeEnabled() bool {
    assert(foldfree_variable.len > 0);

    if (override_foldfree) |value| {
        return value;
    } else {
        assert(override_foldfree == null);
    }
    const value = std.posix.getenv(foldfree_variable) orelse return false;
    return value.len > 0 and !std.mem.eql(u8, value, "0");
}

/// Overrides `foldfreeEnabled` for tests; pass `null` to follow the environment.
pub fn setFoldfreeForTest(value: ?bool) void {
    assert(@sizeOf(?bool) == 2);
    override_foldfree = value;
}

/// Whether the f16 block-scale layout is asked for.
///
/// Absent, empty or `0` is **off** - the shipped f32 layout, so a process that
/// never sets the variable reads exactly the bytes and kernels it read before -
/// and any other value is on, which is `foldfreeEnabled`'s reading. Read per
/// call for the same reason: the flag is the arm, not a build option.
pub fn scalesF16Enabled() bool {
    assert(scales_f16_variable.len > 0);

    if (override_scales_f16) |value| {
        return value;
    } else {
        assert(override_scales_f16 == null);
    }
    const value = std.posix.getenv(scales_f16_variable) orelse return false;
    return value.len > 0 and !std.mem.eql(u8, value, "0");
}

/// Overrides `scalesF16Enabled` for tests; pass `null` to follow the environment.
pub fn setScalesF16ForTest(value: ?bool) void {
    assert(@sizeOf(?bool) == 2);
    override_scales_f16 = value;
}

/// **Test-only placebo switches** (lane W13-PLACEBO, 2026-12-19). Neither is a
/// product switch: both are absent on the shipped path, and `quantiseRow`
/// produces the same bytes it always did when the variables are unset.
///
/// `INFERNO_Q8_SCALE_MANTISSA=<bits>` - the larger-E arm. Every block's
/// **stored** scale is rounded round-to-nearest-even to `bits` mantissa bits
/// while the codes stay on the shipped f32 grid: the W11-Q8S arm's
/// coherent-scale perturbation (codes untouched, only the stored scale moves)
/// on a coarser grid. The f16 arm is this rule at 10 mantissa bits; 7 bits is
/// 8x its relative amplitude, 64x its weight energy.
pub const scale_mantissa_variable = "INFERNO_Q8_SCALE_MANTISSA";
/// `INFERNO_Q8_PLACEBO_ULP=<n>` with `INFERNO_Q8_PLACEBO_SIG=<32 hex chars>`
/// - the near-zero-E arm. The single block 0 whose source row starts with the
/// 16-byte signature has its stored scale moved by `+n` f16 ulps, codes
/// untouched: one block of one tensor, E ~ 1e-9, everything else the control.
pub const placebo_ulp_variable = "INFERNO_Q8_PLACEBO_ULP";
pub const placebo_sig_variable = "INFERNO_Q8_PLACEBO_SIG";

/// Test override for the coarse-scale placebo: `null` follows the environment,
/// `0` forces the shipped scale, `1..=22` forces that mantissa width.
var override_scale_mantissa: ?u8 = null;

/// Test override for the single-block placebo: `null` follows the environment.
var override_placebo_ulps: ?u8 = null;
var override_placebo_sig: ?[16]u8 = null;

/// One-time announcements so an arm's log records that the switch fired.
var mantissa_announced = std.atomic.Value(bool).init(false);

fn announceOnce(flag: *std.atomic.Value(bool)) bool {
    return !flag.swap(true, .monotonic);
}

/// Overrides the coarse-scale placebo for tests; `null` follows the environment.
pub fn setScaleMantissaForTest(value: ?u8) void {
    override_scale_mantissa = value;
}

/// Overrides the single-block placebo for tests; `null` follows the environment.
pub fn setPlaceboForTest(ulps: ?u8, signature: ?[16]u8) void {
    override_placebo_ulps = ulps;
    override_placebo_sig = signature;
}

/// The mantissa width the stored block scale is rounded to, or `null` for the
/// shipped f32 `widest / 127`. Absent, empty or `0` is off; a bad value panics
/// rather than silently running an arm that did nothing.
pub fn scaleMantissa() ?u8 {
    if (override_scale_mantissa) |value| {
        if (value == 0) return null;
        assert(value >= 1 and value <= 22);
        return value;
    }
    const text = std.posix.getenv(scale_mantissa_variable) orelse return null;
    return parseMantissaText(text);
}

/// The reading `scaleMantissa` gives the variable's text: absent, empty or `0`
/// is off, a decimal `1..=22` is a width, and anything else panics so a typo
/// cannot run an arm that silently did nothing.
pub fn parseMantissaText(text: []const u8) ?u8 {
    if (text.len == 0 or std.mem.eql(u8, text, "0")) return null;
    var value: u32 = 0;
    for (text) |character| {
        if (character < '0' or character > '9') {
            @panic("INFERNO_Q8_SCALE_MANTISSA must be a decimal 1..=22");
        }
        value = value * 10 + (character - '0');
        if (value > 22) @panic("INFERNO_Q8_SCALE_MANTISSA must be a decimal 1..=22");
    }
    if (value < 1) @panic("INFERNO_Q8_SCALE_MANTISSA must be a decimal 1..=22");
    return @intCast(value);
}

/// How many f16 ulps the single-block placebo shifts by: 0 is off.
pub fn placeboUlps() u8 {
    if (override_placebo_ulps) |value| return value;
    const text = std.posix.getenv(placebo_ulp_variable) orelse return 0;
    return parsePlaceboUlpText(text);
}

/// The reading `placeboUlps` gives the variable's text.
pub fn parsePlaceboUlpText(text: []const u8) u8 {
    if (text.len == 0 or std.mem.eql(u8, text, "0")) return 0;
    var value: u32 = 0;
    for (text) |character| {
        if (character < '0' or character > '9') {
            @panic("INFERNO_Q8_PLACEBO_ULP must be a decimal 1..=8");
        }
        value = value * 10 + (character - '0');
        if (value > 8) @panic("INFERNO_Q8_PLACEBO_ULP must be a decimal 1..=8");
    }
    if (value < 1) @panic("INFERNO_Q8_PLACEBO_ULP must be a decimal 1..=8");
    return @intCast(value);
}

fn hexNibble(character: u8) u8 {
    if (character >= '0' and character <= '9') return character - '0';
    if (character >= 'a' and character <= 'f') return character - 'a' + 10;
    if (character >= 'A' and character <= 'F') return character - 'A' + 10;
    @panic("INFERNO_Q8_PLACEBO_SIG must be 32 hexadecimal characters");
}

/// Decodes the 32 hex characters of `INFERNO_Q8_PLACEBO_SIG` to the 16 bytes
/// they name.
pub fn parseSignature(text: []const u8) [16]u8 {
    if (text.len != 32) @panic("INFERNO_Q8_PLACEBO_SIG must be 32 hexadecimal characters");
    var out: [16]u8 = undefined;
    for (0..16) |index| {
        out[index] = (hexNibble(text[2 * index]) << 4) | hexNibble(text[2 * index + 1]);
    }
    return out;
}

/// The 16-byte row-start signature the single-block placebo matches.
fn placeboSignature() [16]u8 {
    if (override_placebo_sig) |signature| return signature;
    const text = std.posix.getenv(placebo_sig_variable) orelse
        @panic("INFERNO_Q8_PLACEBO_SIG must name the 16 source bytes the arm perturbs");
    return parseSignature(text);
}

fn rowMatchesPlaceboSig(source_row: []const u8, signature: [16]u8) bool {
    assert(source_row.len >= 16);
    return std.mem.eql(u8, source_row[0..16], &signature);
}

/// Rounds a positive finite f32 to the nearest value keeping `bits` mantissa
/// bits, ties to even. The exponent is implicit in the bit pattern, so a
/// mantissa carry propagates into it.
pub fn roundScaleMantissa(scale: f32, bits: u8) f32 {
    assert(scale > 0.0);
    assert(std.math.isFinite(scale));
    assert(bits >= 1 and bits <= 22);
    const shift: u5 = @intCast(23 - @as(u32, bits));
    const raw: u32 = @bitCast(scale);
    const low_mask: u32 = (@as(u32, 1) << shift) - 1;
    const half: u32 = @as(u32, 1) << (shift - 1);
    const low: u32 = raw & low_mask;
    var base: u32 = raw & ~low_mask;
    if (low > half or (low == half and ((raw >> shift) & 1) == 1)) {
        base += @as(u32, 1) << shift;
    }
    const rounded: f32 = @bitCast(base);
    assert(rounded > 0.0);
    assert(std.math.isFinite(rounded));
    return rounded;
}

/// Moves `scale` by `ulps` f16 ulps: its round-to-nearest-even f16 bit pattern
/// plus `ulps`, widened back to the f32 the f32 layout stores and the kernels
/// read.
pub fn shiftScaleF16Ulps(scale: f32, ulps: u8) f32 {
    assert(scale > 0.0);
    assert(std.math.isFinite(scale));
    assert(ulps > 0);
    var bits: u16 = quant.f32_to_fp16(scale);
    assert(bits < 0x7c00);
    if (bits == 0) bits = 1;
    const max_finite: u16 = 0x7bff;
    if (bits >= max_finite) return quant.fp16_to_f32(max_finite);
    bits += ulps;
    if (bits > max_finite) bits = max_finite;
    const shifted = quant.fp16_to_f32(bits);
    assert(shifted > 0.0);
    assert(std.math.isFinite(shifted));
    assert(shifted != scale);
    return shifted;
}

/// Bytes one block scale occupies **in the layout this process is running**:
/// 2 when `scalesF16Enabled`, 4 otherwise.
///
/// Every sizing, write and read of a q8 matrix's scales asks here, so the arena
/// cannot be sized in one width and filled in the other - the same contract
/// `blocksPerRow` carries for the scale's *count*.
pub fn scaleBytes() u32 {
    if (scalesF16Enabled()) {
        assert(f16_bytes == 2);
        return f16_bytes;
    } else {
        assert(f32_bytes == 4);
        return f32_bytes;
    }
}

/// FP32 scales one row of `cols` elements carries **in the layout this process
/// is running**: one per `block_elements` block, or one for the whole row when
/// `foldfreeEnabled`.
///
/// Every sizing, fill and read of a q8 matrix or `Q8_1` plane asks here, so the
/// arena cannot be sized from one granularity and filled in the other.
pub fn blocksPerRow(cols: u32) u32 {
    assert(cols > 0);
    assert(cols % block_elements == 0);

    if (foldfreeEnabled()) {
        assert(cols >= block_elements);
        return 1;
    } else {
        assert(blockCount(cols) * block_elements == cols);
        return blockCount(cols);
    }
}

/// Contracted elements one scale of this layout covers: `cols` when fold-free,
/// `block_elements` otherwise. The width one quantiser pass measures its amax
/// over.
pub fn groupElements(cols: u32) u32 {
    assert(cols > 0);
    assert(cols % block_elements == 0);

    const group = cols / blocksPerRow(cols);
    assert(group * blocksPerRow(cols) == cols);
    assert(group >= block_elements);
    return group;
}

/// Block scales one row of `cols` elements carries.
pub fn blockCount(cols: u32) u32 {
    assert(cols > 0);
    assert(cols % block_elements == 0);

    const blocks = cols / block_elements;
    assert(blocks > 0);
    return blocks;
}

/// Device bytes a converted matrix occupies: one code per element, then
/// `cols / 32` FP32 scales per output row, adjacent with no padding. This is the
/// number the arena is sized from, so it is what makes the int8 bytes **replace**
/// the BF16 ones rather than accompany them.
pub const Resident = struct {
    /// int8 codes, one per element.
    codes: u64,
    /// Block scales, `cols / 32` per output row, `scaleBytes()` wide each.
    scales: u64,

    /// Both regions, in the order the load writes them.
    pub fn total(self: Resident) u64 {
        assert(self.codes > 0);
        assert(self.scales > 0);

        return self.codes + self.scales;
    }
};

/// The resident bytes of one converted row slice.
pub fn residentSlice(rows: u64, cols: u32) Resident {
    assert(rows > 0);
    assert(cols > 0);

    const blocks: u64 = blocksPerRow(cols);
    return .{
        .codes = rows * cols * code_bytes,
        .scales = rows * blocks * scaleBytes(),
    };
}

/// The resident bytes of the row slice `rows` of `ref`, or null when the tensor
/// is not in the dense whitelist. Membership is `dense_fp8`'s list — one
/// whitelist, one spelling of it — so the two formats claim exactly the same
/// tensors and a whitelist change moves both.
pub fn residentFor(
    members: []const dense_fp8.Member,
    ref: manifest.TensorRef,
    rows: u64,
) ?Resident {
    assert(members.len > 0);
    assert(rows > 0);

    for (members) |member| {
        if (!dense_fp8.sameTensor(member.ref, ref)) continue;
        if (rows > member.rows) return null;
        return residentSlice(rows, member.cols);
    }
    return null;
}

/// Per-block scale: the block's largest magnitude divided by the grid's largest
/// magnitude, so its widest element lands on the top of the grid.
pub fn blockScale(widest: f32) f32 {
    assert(widest >= 0.0);
    assert(std.math.isFinite(widest));

    if (!(widest > 0.0)) {
        // An all-zero block: any positive scale represents it exactly, and one
        // keeps the dequantised block at +0 rather than at 0 * 0.
        return 1.0;
    } else {
        assert(widest > 0.0);
    }
    const scale = widest / max_magnitude;
    assert(scale > 0.0);
    assert(std.math.isFinite(scale));
    return scale;
}

/// The absolute error one element of a block is allowed, from that block's
/// scale: the int8 grid is uniform at `scale`, so nearest rounding moves a value
/// by at most half a step.
pub fn elementBound(scale: f32) f32 {
    assert(scale > 0.0);
    assert(std.math.isFinite(scale));

    const bound = scale / 2.0;
    assert(bound > 0.0);
    return bound;
}

/// One int8 code for a value already divided by its block's scale: nearest,
/// ties away from zero, saturating at `+-127`.
///
/// No hardware conversion consumes these codes — the kernels dequantise them —
/// so there is no external tie rule to match, and half-away is `@round`'s own.
pub fn encodeQuotient(quotient: f32) i8 {
    assert(std.math.isFinite(quotient));
    assert(@abs(quotient) < 1.0e30);

    const rounded = @round(quotient);
    const saturated = @max(-max_magnitude, @min(max_magnitude, rounded));
    const code: i8 = @intFromFloat(saturated);
    assert(code >= -127 and code <= 127);
    return code;
}

/// One int8 code for one value on a block whose scale is `scale`.
pub fn encodeValue(value: f32, scale: f32) i8 {
    assert(scale > 0.0);
    assert(std.math.isFinite(value));

    return encodeQuotient(value / scale);
}

/// The f32 value one code stores on its block's grid.
pub fn decodeValue(code: i8, scale: f32) f32 {
    assert(scale > 0.0);
    assert(code >= -127 and code <= 127);

    return @as(f32, @floatFromInt(code)) * scale;
}

/// Narrows `count` f32 block scales to the f16 the `scalesF16Enabled` layout
/// stores, round to nearest even - `@floatCast`'s rule, and the one the device's
/// `__half2float` inverts exactly.
///
/// **The codes are not touched**: the quantiser formed them against the f32
/// scale, and this is the one rounding the f16 layout adds. `destination` may
/// alias `source`'s own bytes at a lower address (the load narrows the window it
/// just filled), which is why the loop runs upwards with the f16 write never
/// reaching a later f32 read.
///
/// **The bound is the format's, not `2^-11` everywhere.** An f16 scale is
/// round-to-nearest to a 10-bit mantissa, so the error is at most half a step:
/// `scale / 2048` while the scale is normal (`scale >= 2^-14`), and `2^-25`
/// once it is subnormal - a block whose amax is below `127 * 2^-14 = 7.75e-3`
/// narrows there, and its *relative* error can exceed `2^-11` while its
/// contribution to any product stays bounded by `127 * 2^-25 = 3.8e-6` of a
/// block whose own maximum is below `7.75e-3`.
pub fn narrowScales(destination: []f16, source: []const f32) void {
    assert(destination.len == source.len);
    assert(destination.len > 0);

    for (source, 0..) |scale, index| {
        assert(std.math.isFinite(scale));
        assert(scale >= 0.0);
        const narrow: f16 = @floatCast(scale);
        const restored: f32 = @floatCast(narrow);
        const step: f32 = @max(scale / 2048.0, 1.0 / @as(f32, 33554432.0));
        assert(@abs(restored - scale) <= step);
        destination[index] = narrow;
    }
}

/// Reads one BF16 weight from the mapping, by element index.
fn bf16At(row_bytes: []const u8, index: usize) f32 {
    assert(row_bytes.len >= 2);
    assert(index * 2 + 2 <= row_bytes.len);

    const raw = std.mem.readInt(u16, row_bytes[index * 2 ..][0..2], .little);
    return quant.bf16_to_f32(raw);
}

/// Quantises one BF16 row into `codes` and its block scales, in one pass.
///
/// A non-finite weight is a checkpoint defect and is refused rather than
/// clamped, for the reason `dense_fp8` refuses one: mapping a NaN onto 127 turns
/// a broken row into a plausible one.
pub fn quantiseRow(
    codes: []i8,
    scales: []f32,
    source_row: []const u8,
    cols: u32,
) !void {
    assert(cols > 0);
    assert(codes.len == cols);
    assert(scales.len == blocksPerRow(cols));
    assert(source_row.len == @as(usize, cols) * 2);
    assert(source_row.len >= 16);

    // Both test-only placebos are off unless their variables are set: a
    // default process reads `null`/0 here and the bytes below are the shipped
    // ones. `mantissa` rounds the stored scale (the codes still use the f32
    // grid's scale); `placebo_hit` moves one matching row's block 0 scale by a
    // few f16 ulps.
    const mantissa = scaleMantissa();
    if (mantissa) |bits| {
        if (announceOnce(&mantissa_announced)) {
            std.debug.print(
                "dense_int8 placebo: stored block scales rounded to {d} mantissa bits (codes on the shipped f32 grid)\n",
                .{bits},
            );
        }
    }
    const ulps = placeboUlps();
    const placebo_hit = if (ulps > 0)
        rowMatchesPlaceboSig(source_row, placeboSignature())
    else
        false;

    // One scale per group: a 32-element block in the shipped layout, the whole
    // row in the fold-free one. The quantiser below is the same arithmetic
    // either way, at the width the layout's scale covers.
    const group = groupElements(cols);
    var start: u32 = 0;
    while (start < cols) : (start += group) {
        var widest: f32 = 0.0;
        for (start..start + group) |column| {
            const value = bf16At(source_row, column);
            if (!std.math.isFinite(value)) return error.not_finite;
            widest = @max(widest, @abs(value));
        }
        const scale = blockScale(widest);
        // One reciprocal per group instead of a division per element; a tie is
        // half a step from both neighbours, so the extra ulp this can add at an
        // exact tie stays inside `bound_slack`.
        const inverse = 1.0 / scale;
        scales[start / group] = if (mantissa) |bits| roundScaleMantissa(scale, bits) else scale;
        for (start..start + group) |column| {
            codes[column] = encodeQuotient(bf16At(source_row, column) * inverse);
        }
    }
    if (placebo_hit) {
        scales[0] = shiftScaleF16Ulps(scales[0], ulps);
        std.debug.print(
            "dense_int8 placebo: matching row block 0 scale -> {d} (+{d} f16 ulp)\n",
            .{ scales[0], ulps },
        );
    }
    assert(scales.len == blocksPerRow(cols));
}

/// Quantises `rows` BF16 rows: the serial body every other form here reduces to.
pub fn quantiseRows(
    codes: []i8,
    scales: []f32,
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
/// saves. The same threshold `dense_fp8` uses, for the same reason.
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
    scales: []f32,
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
    scales: []f32,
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

/// A converted matrix: int8 codes in row-major order plus its block scales.
pub const Converted = struct {
    weights: []i8 = &.{},
    scales: []f32 = &.{},
    /// Block scales per row, so the scales slice's row stride is self-describing.
    blocks: u32 = 0,

    /// Bytes the converted matrix occupies, codes plus scales.
    pub fn bytes(self: Converted) u64 {
        assert(self.scales.len > 0);
        assert(self.weights.len >= self.scales.len);

        return @as(u64, self.weights.len) * code_bytes +
            @as(u64, self.scales.len) * f32_bytes;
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

/// Quantises one BF16 matrix out of the mapping into codes plus block scales.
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
    const scales = try allocator.alloc(f32, @as(usize, rows) * blocks);
    errdefer allocator.free(scales);

    try quantiseRows(weights, scales, source, cols, rows);
    out.* = .{ .weights = weights, .scales = scales, .blocks = blocks };
    assert(out.weights.len == @as(usize, rows) * cols);
}

/// Dequantises a converted matrix back to f32: `code * block scale`.
pub fn dequantise(converted: Converted, rows: u32, cols: u32, out: []f32) void {
    assert(rows > 0);
    assert(cols > 0);
    assert(out.len == @as(usize, rows) * cols);
    assert(converted.blocks == blocksPerRow(cols));

    const group: usize = groupElements(cols);
    const blocks: usize = converted.blocks;
    for (0..rows) |row| {
        for (0..cols) |column| {
            const index = row * cols + column;
            const scale = converted.scales[row * blocks + column / group];
            out[index] = decodeValue(converted.weights[index], scale);
        }
    }
    assert(out.len == @as(usize, rows) * cols);
}

/// Requantises one **E4M3** value onto an int8 block grid: the chained form,
/// spelled out because the arm's premise is a question about it.
///
/// `widest` is the block's largest E4M3 magnitude laid out in f32 terms, i.e.
/// what `blockScale` divides. The answer is `encodeValue`'s: there is no second
/// rule here, and the E4M3 value enters as the f32 it dequantises to.
pub fn requantFromE4m3(value: f32, widest: f32) struct { code: i8, scale: f32 } {
    assert(std.math.isFinite(value));
    assert(widest >= 0.0);

    const scale = blockScale(widest);
    return .{ .code = encodeValue(value, scale), .scale = scale };
}

test "a block's grid holds its widest element and stays inside scale/2" {
    const allocator = std.testing.allocator;
    // The adversarial block: a maximum, an E4M3-typical interior value, a small
    // one, a sign flip and a zero, so the block covers both ends of the grid.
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
    const scales = try allocator.alloc(f32, blockCount(cols));
    defer allocator.free(scales);
    try quantiseRow(codes, scales, source, cols);

    const blocks: usize = blockCount(cols);
    assert(blocks == 1);
    const scale = scales[0];
    const bound = elementBound(scale);
    var widest_ratio: f32 = 0.0;
    for (0..cols) |column| {
        const restored = decodeValue(codes[column], scale);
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
    // The widest element lands on the top of the grid, so its own error is the
    // one-ulp slack and nothing more.
    try std.testing.expect(widest_ratio <= 1.0 + bound_slack);
    try std.testing.expect(widest_ratio > 0.0);
    // A control: truncation towards zero is a different quantiser, and on this
    // block's `-0.5` element it lands 0.67 of a step from the value - past the
    // half-step bound - so the check above is not passing on a bound no
    // quantiser could miss.
    const quotient: f32 = -0.5 / scale;
    const truncated: i8 = @intFromFloat(@trunc(quotient));
    const truncated_error = @abs(decodeValue(truncated, scale) - -0.5);
    try std.testing.expect(truncated_error > elementBound(scale));
}

/// Every finite E4M3 magnitude, ascending: codes `0x00..0x7e`, which is the whole
/// positive grid (the sign bit is the only thing the negative half adds).
fn e4m3Magnitudes(out: []f32) []const f32 {
    assert(out.len >= 127);

    var count: usize = 0;
    for (0..0x7f) |code| {
        const magnitude = quant.f8_e4m3_to_f32(@enumFromInt(code));
        assert(std.math.isFinite(magnitude));
        if (magnitude == 0.0) continue;
        out[count] = magnitude;
        count += 1;
    }
    assert(count > 0);
    return out[0..count];
}

test "the int8 requant of an E4M3 value is toleranced, and its grid is finer" {
    // The chained requant the lane's premise asks about: every finite E4M3
    // magnitude, laid out block by block against every E4M3 magnitude that could
    // be that block's maximum. This is what the load path deliberately does
    // *not* do, because it keeps the 3-bit error and adds a second grid.
    var storage: [127]f32 = undefined;
    const magnitudes = e4m3Magnitudes(&storage);
    assert(magnitudes.len > 100);

    var exact: u64 = 0;
    var total: u64 = 0;
    var worst_chain_ratio: f32 = 0.0;
    var worst_chain_error: f32 = 0.0;
    var worst_e4m3_bound: f32 = 0.0;
    var near_max_int8_error: f32 = 0.0;
    var near_max_e4m3_bound: f32 = 0.0;
    for (magnitudes) |widest| {
        for (magnitudes) |value| {
            if (value > widest) continue;
            const requant = requantFromE4m3(value, widest);
            const restored = decodeValue(requant.code, requant.scale);
            const error_absolute = @abs(restored - value);
            total += 1;
            if (error_absolute == 0.0) exact += 1;
            worst_chain_ratio = @max(
                worst_chain_ratio,
                error_absolute / elementBound(requant.scale),
            );
            worst_chain_error = @max(worst_chain_error, error_absolute);
            // The bound the E4M3 grid itself pays for a value of this magnitude:
            // half a step, `2^-3` of the value is the step, so `2^-4` is the half.
            const e4m3_bound = dense_fp8.rounding_relative * value;
            worst_e4m3_bound = @max(worst_e4m3_bound, e4m3_bound);
            if (value >= widest / 2.0) {
                near_max_int8_error = @max(near_max_int8_error, error_absolute);
                near_max_e4m3_bound = @max(near_max_e4m3_bound, e4m3_bound);
            }
        }
    }
    try std.testing.expect(total > 0);
    // **Not exact, and that is the claim the brief asks to be stated.** The int8
    // grid is `widest / 127` steps, and 127 is prime, so an E4M3 value lands on
    // it only by coincidence: `scale / 2` is a tolerance, not an identity.
    try std.testing.expect(exact < total);
    try std.testing.expect(total - exact > total / 2);
    try std.testing.expect(worst_chain_ratio <= 1.0 + bound_slack);
    try std.testing.expect(worst_chain_error > 0.0);
    // The lever, as arithmetic: for a value within 2x of its block's maximum, the
    // int8 grid resolves it at least 4x more finely than the E4M3 grid it would
    // replace - which is why the arm is worth measuring at all.
    try std.testing.expect(near_max_e4m3_bound > near_max_int8_error * 4.0);
    try std.testing.expect(worst_e4m3_bound > 0.0);
}

test "the quantiser is exact on a block whose values sit on its grid" {
    const allocator = std.testing.allocator;
    // `widest = 127 * 2^-7 = 0.9921875`, so one int8 step is exactly `2^-7` and
    // every multiple below is on the grid by construction: the round trip must
    // be bit-identical, which is the property a tolerance would hide.
    const scale: f32 = std.math.pow(f32, 2.0, -7.0);
    const widest = max_magnitude * scale;
    const cols: u32 = block_elements;
    const source = try allocator.alloc(u8, cols * 2);
    defer allocator.free(source);
    const bits = std.mem.bytesAsSlice(u16, source);
    for (bits, 0..) |*word, index| {
        const steps: f32 = @floatFromInt(@as(u32, @intCast(index)) * 4);
        const value = if (index % 2 == 0) steps * scale else -steps * scale;
        assert(@abs(value) <= widest);
        word.* = quant.f32_to_bf16(value);
    }
    bits[0] = quant.f32_to_bf16(widest);

    const codes = try allocator.alloc(i8, cols);
    defer allocator.free(codes);
    const scales = try allocator.alloc(f32, blockCount(cols));
    defer allocator.free(scales);
    try quantiseRow(codes, scales, source, cols);

    assert(scales[0] == scale);
    for (0..cols) |column| {
        const restored = decodeValue(codes[column], scales[0]);
        try std.testing.expectEqual(bf16At(source, column), restored);
    }
}

test "the resident bytes are the codes plus one scale per 32 elements" {
    // The shipped GDN `in_proj_qkv` shape and the head's own slice: the two
    // numbers the arena is sized from, against the E4M3 layout's.
    setFoldfreeForTest(false);
    defer setFoldfreeForTest(null);

    const cases = [_]struct { rows: u64, cols: u32 }{
        .{ .rows = 10_240, .cols = 2_560 },
        .{ .rows = 95_000, .cols = 2_560 },
    };
    for (cases) |case| {
        const int8 = residentSlice(case.rows, case.cols);
        const fp8 = dense_fp8.residentSlice(case.rows, case.cols);
        const blocks: u64 = case.cols / block_elements;
        try std.testing.expectEqual(case.rows * case.cols, int8.codes);
        try std.testing.expectEqual(case.rows * blocks * f32_bytes, int8.scales);
        try std.testing.expectEqual(
            case.rows * case.cols + case.rows * blocks * f32_bytes,
            int8.total(),
        );
        // The int8 grid costs 1.125 B/element against E4M3's 1 B plus one scale
        // per row: 12.5 % more, and that fraction is the whole VRAM price.
        try std.testing.expect(int8.total() > fp8.total());
        const ratio: f64 = @as(f64, @floatFromInt(int8.total())) /
            @as(f64, @floatFromInt(fp8.total()));
        try std.testing.expect(ratio > 1.0 and ratio < 1.13);
    }
}

test "the switch is on unless the variable says zero" {
    setEnabledForTest(null);
    defer setEnabledForTest(null);

    // The environment is the reading `enabled()` implements; the override is the
    // test's. `null` is the absent variable, which is the default, so a silent
    // flip of the default fails here rather than in a checkpoint run.
    try std.testing.expectEqual(true, switchTextDefaultOn(null));
    try std.testing.expectEqual(true, switchTextDefaultOn(""));
    try std.testing.expectEqual(false, switchTextDefaultOn("0"));
    try std.testing.expectEqual(true, switchTextDefaultOn("1"));
    try std.testing.expectEqual(true, switchTextDefaultOn("yes"));
}

test "the fold-free layout is one scale a row and its grid still bounds the row" {
    const allocator = std.testing.allocator;
    setFoldfreeForTest(null);
    defer setFoldfreeForTest(null);
    // Absent is off: the shipped layout is the per-32-block one, so a silent
    // flip of this default fails here rather than in a KLD arm.
    try std.testing.expectEqual(false, foldfreeEnabled());

    setFoldfreeForTest(true);
    const cols: u32 = 256;
    try std.testing.expectEqual(@as(u32, 1), blocksPerRow(cols));
    try std.testing.expectEqual(cols, groupElements(cols));
    // The arena is sized from the same answer the fill writes: one f32 a row.
    const resident = residentSlice(4, cols);
    try std.testing.expectEqual(@as(u64, 4) * f32_bytes, resident.scales);
    try std.testing.expectEqual(
        @as(u64, 4) * cols + @as(u64, 4) * f32_bytes,
        resident.total(),
    );

    // A row whose blocks differ in magnitude by 100x: on the per-row grid every
    // element of the row is inside `row_max / 254`, which is the bound that
    // makes this a KLD arm rather than a free change - the shipped per-32 grid
    // bounds each block by its own maximum instead.
    const rows: u32 = 3;
    const source = try allocator.alloc(u8, @as(usize, rows) * cols * 2);
    defer allocator.free(source);
    const bits = std.mem.bytesAsSlice(u16, source);
    for (0..rows) |row| {
        for (0..cols) |column| {
            const magnitude: f32 = if (column < cols / 2) 1.0 else 0.01;
            const sign: f32 = if ((row + column) % 2 == 0) 1.0 else -1.0;
            bits[row * cols + column] = quant.f32_to_bf16(sign * magnitude);
        }
    }

    var converted = Converted{};
    try quantise(allocator, source, rows, cols, &converted);
    defer converted.deinit(allocator);
    try std.testing.expectEqual(@as(u32, 1), converted.blocks);
    try std.testing.expectEqual(@as(usize, rows), converted.scales.len);

    const restored = try allocator.alloc(f32, @as(usize, rows) * cols);
    defer allocator.free(restored);
    dequantise(converted, rows, cols, restored);
    for (0..rows) |row| {
        const bound = elementBound(converted.scales[row]);
        for (0..cols) |column| {
            const index = row * cols + column;
            const original = bf16At(source, index);
            try std.testing.expect(@abs(restored[index] - original) <= bound);
        }
    }
}

test "the f16 scale layout halves the scale bytes and is off unless asked" {
    setFoldfreeForTest(false);
    defer setFoldfreeForTest(null);
    setScalesF16ForTest(null);
    defer setScalesF16ForTest(null);
    // Absent is off: the shipped layout is the f32 one, so a silent flip of this
    // default fails here rather than in a KLD arm.
    try std.testing.expectEqual(false, scalesF16Enabled());

    // `in_proj_qkv` [10240, 2560]: the same shape the shipped figure is quoted at.
    const rows: u64 = 10_240;
    const cols: u32 = 2_560;
    const blocks: u64 = cols / block_elements;
    const f32_layout = residentSlice(rows, cols);
    try std.testing.expectEqual(rows * cols, f32_layout.codes);
    try std.testing.expectEqual(rows * blocks * f32_bytes, f32_layout.scales);

    setScalesF16ForTest(true);
    const f16_layout = residentSlice(rows, cols);
    try std.testing.expectEqual(f32_layout.codes, f16_layout.codes);
    try std.testing.expectEqual(rows * blocks * f16_bytes, f16_layout.scales);
    // 36 B a block against 34: exactly the scale's own half, and 5.56 % of the
    // whole matrix - the figure the arm is priced at.
    try std.testing.expectEqual(f32_layout.total() - f16_layout.total(), f32_layout.scales / 2);
    const share: f64 = @as(f64, @floatFromInt(f32_layout.total() - f16_layout.total())) /
        @as(f64, @floatFromInt(f32_layout.total()));
    try std.testing.expect(share > 0.055 and share < 0.056);
}

test "narrowing a block scale moves the grid by at most 2^-11 and keeps the codes" {
    const allocator = std.testing.allocator;
    const cols: u32 = 256;
    const rows: u32 = 4;
    const source = try allocator.alloc(u8, @as(usize, rows) * cols * 2);
    defer allocator.free(source);
    const bits = std.mem.bytesAsSlice(u16, source);
    // A row whose blocks span 4x in magnitude, so the scales are a spread of f16
    // exponents rather than one value - and all of them normal (`>= 6.1e-5`),
    // which is where the 2^-11 relative bound lives. The checkpoint's own block
    // scales sit just above this floor: the minimum over 21.2 M blocks of
    // `in_proj_qkv` and `lm_head` is 3.94e-5 (`in_proj_qkv` 23 blocks and
    // `lm_head` 163 of 20.7 M are subnormal, none rounding to zero), so the
    // subnormal case is a real one and gets the absolute bound below.
    for (0..rows) |row| {
        for (0..cols) |column| {
            const block: f32 = @floatFromInt(1 + (column / block_elements) % 4);
            // Interior values as well as the block's maximum, so the grid error
            // is exercised rather than a row of exact top-of-grid codes.
            const within: f32 = @as(f32, @floatFromInt(1 + (column % 5))) / 5.0;
            const magnitude: f32 = 0.04 * block * within;
            const sign: f32 = if ((row + column) % 2 == 0) 1.0 else -1.0;
            bits[row * cols + column] = quant.f32_to_bf16(sign * magnitude);
        }
    }

    var converted = Converted{};
    try quantise(allocator, source, rows, cols, &converted);
    defer converted.deinit(allocator);
    try std.testing.expectEqual(@as(usize, @as(usize, rows) * blockCount(cols)), converted.scales.len);

    const narrow = try allocator.alloc(f16, converted.scales.len);
    defer allocator.free(narrow);
    narrowScales(narrow, converted.scales);

    // Every narrowed scale is the f32 grid's value to 2^-11 relative (half an
    // f16 step of a normal scale), and the dequantised weight stays inside the
    // grid's own half step plus that term.
    for (narrow, converted.scales) |short, wide| {
        const restored: f32 = @floatCast(short);
        const relative = @abs(restored - wide) / wide;
        try std.testing.expect(relative <= 1.0 / 2048.0);
        try std.testing.expect(restored > 0.0);
    }
    // The subnormal case, where the relative bound does not hold and the
    // absolute one does: a block whose amax is below `127 * 2^-14`, so its scale
    // lands under f16's smallest normal and keeps `2^-24` resolution.
    {
        // 1.0e-6 is 17 subnormal steps, so the absolute resolution is still
        // `2^-24 = 5.96e-8` while the relative one is 6 % - the case the
        // checkpoint's smallest block scales (3.94e-5, 661 steps) sit near and
        // which no relative bound covers.
        const tiny: f32 = 1.0e-6;
        const short: f16 = @floatCast(tiny);
        const restored: f32 = @floatCast(short);
        try std.testing.expect(restored > 0.0);
        try std.testing.expect(@abs(restored - tiny) <= 1.0 / 33554432.0);
        try std.testing.expect(@abs(restored - tiny) / tiny > 1.0 / 2048.0);
    }
    const group: usize = groupElements(cols);
    const blocks: usize = converted.blocks;
    var worst: f32 = 0.0;
    for (0..rows) |row| {
        for (0..cols) |column| {
            const index = row * cols + column;
            const scale: f32 = @floatCast(narrow[row * blocks + column / group]);
            const grid = elementBound(scale);
            const restored = decodeValue(converted.weights[index], scale);
            const original = bf16At(source, index);
            const error_absolute = @abs(restored - original);
            worst = @max(worst, error_absolute / grid);
        }
    }
    try std.testing.expect(worst > 0.0);
    // The bound is the f32 layout's half step **plus the narrowed scale's own
    // rounding**, because the codes are the f32 layout's: an element's error is
    // `|code| * |scale_f16 - scale_f32| + grid_error`, and the first term is at
    // most `127 * scale / 2048` = `0.062 * scale` = 12.4 % of the second's
    // `scale / 2`. Both together are what the KLD arm is measuring.
    const narrowed_factor = 1.0 + max_magnitude * 2.0 / 2048.0;
    std.debug.print(
        "    f16 scales: worst element error {d:.4} of the grid's half step, bound {d:.4}\n",
        .{ worst, narrowed_factor },
    );
    try std.testing.expect(worst <= narrowed_factor + bound_slack);
    try std.testing.expect(worst > 0.5);
}

/// A synthetic two-row, two-block-row source whose rows differ in their first
/// 16 bytes: the shape the placebo tests need to tell one row from another.
fn placeboTestSource(allocator: std.mem.Allocator, rows: u32, cols: u32) ![]u8 {
    const source = try allocator.alloc(u8, @as(usize, rows) * cols * 2);
    const bits = std.mem.bytesAsSlice(u16, source);
    for (0..rows) |row| {
        for (0..cols) |column| {
            const magnitude: f32 = if (row == 0) 0.04 else 0.09;
            const within: f32 = @as(f32, @floatFromInt(1 + (column % 5))) / 5.0;
            const sign: f32 = if ((row + column) % 2 == 0) 1.0 else -1.0;
            // A row-dependent offset keeps the two rows' leading bytes apart.
            bits[row * cols + column] = quant.f32_to_bf16(sign * magnitude * within + @as(f32, @floatFromInt(row)) * 1.0e-3);
        }
    }
    return source;
}

test "the coarse-mantissa placebo rounds the stored scale only and is off by default" {
    const allocator = std.testing.allocator;
    const cols: u32 = 64;
    const rows: u32 = 2;
    setFoldfreeForTest(false);
    defer setFoldfreeForTest(null);
    setScalesF16ForTest(null);
    defer setScalesF16ForTest(null);
    setScaleMantissaForTest(null);
    defer setScaleMantissaForTest(null);
    setPlaceboForTest(null, null);
    defer setPlaceboForTest(null, null);

    // Absent/empty/zero is off; a decimal is a width.
    try std.testing.expectEqual(@as(?u8, null), parseMantissaText(""));
    try std.testing.expectEqual(@as(?u8, null), parseMantissaText("0"));
    try std.testing.expectEqual(@as(?u8, 7), parseMantissaText("7"));
    try std.testing.expectEqual(@as(u8, 0), parsePlaceboUlpText("0"));
    try std.testing.expectEqual(@as(u8, 1), parsePlaceboUlpText("1"));
    try std.testing.expectEqual(@as(?u8, null), scaleMantissa());
    try std.testing.expectEqual(@as(u8, 0), placeboUlps());

    // roundScaleMantissa keeps the top N mantissa bits, ties to even, and a
    // mantissa carry propagates into the exponent.
    try std.testing.expectEqual(
        @as(u32, 0x3f80_0000),
        @as(u32, @bitCast(roundScaleMantissa(@bitCast(@as(u32, 0x3f80_8000)), 7))),
    );
    try std.testing.expectEqual(
        @as(u32, 0x3f82_0000),
        @as(u32, @bitCast(roundScaleMantissa(@bitCast(@as(u32, 0x3f81_8000)), 7))),
    );
    try std.testing.expectEqual(@as(f32, 2.0), roundScaleMantissa(@bitCast(@as(u32, 0x3fff_ffff)), 7));

    const source = try placeboTestSource(allocator, rows, cols);
    defer allocator.free(source);
    const blocks: usize = blockCount(cols);
    const codes_default = try allocator.alloc(i8, @as(usize, rows) * cols);
    defer allocator.free(codes_default);
    const scales_default = try allocator.alloc(f32, @as(usize, rows) * blocks);
    defer allocator.free(scales_default);
    try quantiseRows(codes_default, scales_default, source, cols, rows);

    setScaleMantissaForTest(7);
    const codes_arm = try allocator.alloc(i8, @as(usize, rows) * cols);
    defer allocator.free(codes_arm);
    const scales_arm = try allocator.alloc(f32, @as(usize, rows) * blocks);
    defer allocator.free(scales_arm);
    try quantiseRows(codes_arm, scales_arm, source, cols, rows);

    // Codes are the shipped f32 grid's: the arm moves the stored scale only.
    try std.testing.expectEqualSlices(i8, codes_default, codes_arm);
    var changed: usize = 0;
    for (scales_default, scales_arm) |shipped, arm| {
        try std.testing.expectEqual(roundScaleMantissa(shipped, 7), arm);
        // The kept width is 7 mantissa bits: the low 16 bits are zero.
        try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(arm)) & 0xffff);
        try std.testing.expect(@abs(arm - shipped) <= shipped * (1.0 / 128.0));
        if (arm != shipped) changed += 1;
    }
    // Not vacuous: the synthetic scales are not already on the 7-bit grid.
    try std.testing.expect(changed > 0);
    setScaleMantissaForTest(0);
    const codes_off = try allocator.alloc(i8, @as(usize, rows) * cols);
    defer allocator.free(codes_off);
    const scales_off = try allocator.alloc(f32, @as(usize, rows) * blocks);
    defer allocator.free(scales_off);
    try quantiseRows(codes_off, scales_off, source, cols, rows);
    try std.testing.expectEqualSlices(i8, codes_default, codes_off);
    try std.testing.expectEqualSlices(f32, scales_default, scales_off);
}

test "the single-block 1-ulp placebo shifts one matching row's block 0 and nothing else" {
    const allocator = std.testing.allocator;
    const cols: u32 = 64;
    const rows: u32 = 2;
    setFoldfreeForTest(false);
    defer setFoldfreeForTest(null);
    setScalesF16ForTest(null);
    defer setScalesF16ForTest(null);
    setScaleMantissaForTest(null);
    defer setScaleMantissaForTest(null);
    setPlaceboForTest(null, null);
    defer setPlaceboForTest(null, null);

    const source = try placeboTestSource(allocator, rows, cols);
    defer allocator.free(source);
    const blocks: usize = blockCount(cols);
    const codes_default = try allocator.alloc(i8, @as(usize, rows) * cols);
    defer allocator.free(codes_default);
    const scales_default = try allocator.alloc(f32, @as(usize, rows) * blocks);
    defer allocator.free(scales_default);
    try quantiseRows(codes_default, scales_default, source, cols, rows);

    // The signature is the first 16 source bytes of row 0: matching it fires
    // the shift on row 0's block 0 only, with the codes untouched.
    var signature: [16]u8 = undefined;
    @memcpy(&signature, source[0..16]);
    setPlaceboForTest(1, signature);
    const codes_arm = try allocator.alloc(i8, @as(usize, rows) * cols);
    defer allocator.free(codes_arm);
    const scales_arm = try allocator.alloc(f32, @as(usize, rows) * blocks);
    defer allocator.free(scales_arm);
    try quantiseRows(codes_arm, scales_arm, source, cols, rows);
    try std.testing.expectEqualSlices(i8, codes_default, codes_arm);
    const shipped = scales_default[0];
    const shifted = scales_arm[0];
    try std.testing.expectEqual(shiftScaleF16Ulps(shipped, 1), shifted);
    try std.testing.expect(shifted > shipped);
    try std.testing.expectEqual(
        quant.f32_to_fp16(shipped) + 1,
        quant.f32_to_fp16(shifted),
    );
    // Row 0's block 1 and the whole of row 1 are the shipped bytes.
    for (1..scales_default.len) |index| {
        try std.testing.expectEqual(scales_default[index], scales_arm[index]);
    }
    // A signature that matches nothing leaves every byte as the shipped one.
    var other = signature;
    other[0] ^= 0x80;
    setPlaceboForTest(1, other);
    const codes_miss = try allocator.alloc(i8, @as(usize, rows) * cols);
    defer allocator.free(codes_miss);
    const scales_miss = try allocator.alloc(f32, @as(usize, rows) * blocks);
    defer allocator.free(scales_miss);
    try quantiseRows(codes_miss, scales_miss, source, cols, rows);
    try std.testing.expectEqualSlices(i8, codes_default, codes_miss);
    try std.testing.expectEqualSlices(f32, scales_default, scales_miss);
    // The signature's hex spelling decodes to the same 16 bytes.
    const hex = "8dba353c00bdef3be33b093c0ebcbe3c";
    const decoded = parseSignature(hex);
    try std.testing.expectEqual(@as(u8, 0x8d), decoded[0]);
    try std.testing.expectEqual(@as(u8, 0x3c), decoded[15]);
}
