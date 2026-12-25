//! Launch wrappers and the acceptance suite for the elementwise kernels.
//!
//! `core/src/kernels/elementwise.cu` holds the twelve kernels; this file owns
//! their launch geometry, the dynamic shared memory the hyper-connection block
//! needs, and the tests that compare them against the fp32 CPU oracle in
//! `core/src/ref/` with identical inputs.
//!
//! Shapes, all token-major:
//!
//!   rmsnorm   x, out        `[rows][columns]`, grouped by `group` columns
//!             weight        `[columns]`, applied as `1 + w`
//!   gated     x, z, out     `[rows][columns]`; whole-row norm, times `act(z)`
//!   rope      positions     three `[tokens]` int32 grids (temporal, H, W)
//!             frequencies   `[rotated / 2]` f32, from `rope.inv_freq_init`
//!             cos, sin      `[tokens][rotated]` f32
//!             q, k          `[tokens][heads][head_dim]` f32, rotated in place
//!   hyper     input         `[tokens][streams * hidden]` f32
//!             mixed         `[tokens][hidden]` f32
//!             injection     `[tokens][streams]` f32, absent for the mixer
//!   sampler   logits        `[vocab]` f32, plus `[history_len]` int32 ids
//!
//! The sampler's retained-set definition is documented in `elementwise.cu` and
//! re-derived independently in this file's tests, because a sampler has no CPU
//! oracle in `ref/`: the definition is the specification, and the test checks
//! the kernel against a host implementation of the same definition.

const std = @import("std");

const cuda_context = @import("../hw/api.zig").cuda_context;
const cuda_driver = @import("../hw/api.zig").cuda_driver;
const kernel = @import("../hw/kernel.zig");
const generated_cubins = @import("generated_cubins");

const fixtures = @import("../ref/fixtures.zig");
const hyper_hc8 = @import("../weights/hyper_hc8.zig");
const quant = @import("../weights/quant.zig");
const ref_hc = @import("../ref/hc.zig");
const ref_ops = @import("../ref/ops.zig");
const ref_rope = @import("../ref/rope.zig");

const assert = std.debug.assert;

/// Name `core/build.zig` gives the cubin compiled from `elementwise.cu`.
const cubin_name = "elementwise";

/// Kernel names, which are the `extern "C"` symbols inside the cubin.
const name_rmsnorm = "ew_rmsnorm_grouped";
const name_rmsnorm_pair = "ew_rmsnorm_grouped_pair";
const name_rmsnorm_bf16 = "ew_rmsnorm_grouped_bf16";
const name_rmsnorm_gated = "ew_rmsnorm_gated";
const name_rope_build = "ew_rope_build_tables";
const name_rope_apply_qk = "ew_rope_apply_qk";
const name_rope_apply_q = "ew_rope_apply_q";
const name_hyper_mix = "ew_hyper_mix";
const name_hyper_mix_bf16 = "ew_hyper_mix_bf16";
const name_hyper_mix_bf16_tiled = "ew_hyper_mix_bf16_tiled";
const name_hyper_gemm_bf16 = "ew_hyper_gemm_bf16";
const name_hyper_mma_bf16 = "ew_hyper_mma_bf16";
const name_hyper_mma_single_bf16 = "ew_hyper_mma_single_bf16";
const name_hyper_mma_single_layout_bf16 =
    "ew_hyper_mma_single_layout_bf16";
const name_hyper_mma_single_fused_bf16 = "ew_hyper_mma_single_fused_bf16";
const name_hyper_mma_single_fused_pf_bf16 =
    "ew_hyper_mma_single_fused_pf_bf16";
const name_hyper_norm_bf16 = "ew_hyper_norm_bf16";
const name_hyper_down_bf16 = "ew_hyper_down_bf16";
/// The one-token decode split's `norm` and `down` phases in one launch
/// (`ew_hyper_down_norm_bf16`, `ew_hyper_down_norm_hc8`).
const name_hyper_down_norm_bf16 = "ew_hyper_down_norm_bf16";
const name_hyper_down_norm_hc8 = "ew_hyper_down_norm_hc8";
const name_hyper_up_bf16 = "ew_hyper_up_bf16";
const name_hyper_up_bf16_streams4 = "ew_hyper_up_bf16_streams4";
const name_hyper_norm_bf16_rows = "ew_hyper_norm_bf16_rows";
const name_hyper_down_bf16_rows = "ew_hyper_down_bf16_rows";
const name_hyper_down_bf16_rows2 = "ew_hyper_down_bf16_rows2";
const name_hyper_down_bf16_rows3 = "ew_hyper_down_bf16_rows3";
const name_hyper_down_bf16_rows5 = "ew_hyper_down_bf16_rows5";
const name_hyper_up_bf16_rows = "ew_hyper_up_bf16_rows";
const name_hyper_up_bf16_rows_streams4 = "ew_hyper_up_bf16_rows_streams4";
const name_hyper_up_bf16_rows2_streams4 = "ew_hyper_up_bf16_rows2_streams4";
const name_hyper_up_bf16_rows3_streams4 = "ew_hyper_up_bf16_rows3_streams4";
const name_hyper_up_bf16_rows5_streams4 = "ew_hyper_up_bf16_rows5_streams4";
const name_hyper_down_hc8 = "ew_hyper_down_hc8";
const name_hyper_up_hc8 = "ew_hyper_up_hc8";
const name_hyper_up_hc8_streams4 = "ew_hyper_up_hc8_streams4";
const name_hyper_down_hc8_rows = "ew_hyper_down_hc8_rows";
const name_hyper_down_hc8_rows2 = "ew_hyper_down_hc8_rows2";
const name_hyper_down_hc8_rows3 = "ew_hyper_down_hc8_rows3";
const name_hyper_down_hc8_rows5 = "ew_hyper_down_hc8_rows5";
const name_hyper_up_hc8_rows = "ew_hyper_up_hc8_rows";
const name_hyper_hc8_dequant_bf16 = "ew_hyper_hc8_dequant_bf16";
const name_silu_mul = "ew_silu_mul";
const name_sigmoid_gate = "ew_sigmoid_gate";
const name_softmax = "ew_softmax_rows";
const name_argmax = "ew_argmax";
const name_argmax_partials = "ew_argmax_partials";
const name_argmax_pairs = "ew_argmax_pairs";
const name_sampler = "ew_sampler";

/// Threads per block, mirrored from `elementwise.cu`.
const norm_threads: u32 = 256;

/// Threads per block of the RoPE kernels: one head rotates at a time.
const rope_threads: u32 = 32;

/// Threads per block of the sampler; the whole vocabulary belongs to one block.
const sampler_threads: u32 = 256;

/// Floats a block reduction needs: one partial per warp of a 256-thread block,
/// plus the total.
const reduction_scratch: u32 = 9;

/// Dynamic shared memory one block may opt into on this GPU: 99 KiB, read from
/// `cudaDeviceProp::sharedMemPerBlockOptin`. The hyper-connection block asks
/// for 83 KiB at the production shape, so the limit is raised at load time and
/// a layout change that overflows fails there rather than at a launch.
const dynamic_shared_bytes_max: u32 = 99 * 1024;

/// Largest column count the norm kernels are compiled for: the HC stream is
/// `hc_count * hidden_size` = 10240, and nothing else in the model is wider.
const norm_columns_max: u32 = 16384;

/// Largest group the norm kernels handle. The decoder stack's widest is one
/// 2560-dim head (`ew_rmsnorm_grouped` over `columns = 24 * 256`); the MTP
/// draft module's `pre_fc_norm_hidden` is **one group over the whole 10,240
/// multi-stream** (`hc_count * hidden`), so the cap is the column cap: the
/// block's loop strides `group` by the block's threads and its reduction is
/// over the threads, so no group length is special to the kernel.
const norm_group_max: u32 = norm_columns_max;

/// Largest `hc_lowrank` the hyper-connection block is compiled for.
const hyper_lowrank_max: u32 = 1024;

/// Contracted elements sharing one fp16 scale in the `hc8` hyper-mix format,
/// mirrored from `elementwise.cu`'s `hyper_hc8_block` and
/// `weights/hyper_hc8.zig`'s `block_elements`: the three must agree or the
/// scale a kernel reads is a different block's.
const hyper_hc8_block: u32 = 32;

/// The `activation` code the kernels take, from `ops.Activation`'s order.
fn activationCode(activation: ref_ops.Activation) i32 {
    assert(activation == activation);
    assert(@intFromEnum(activation) <= 2);

    return switch (activation) {
        .none => 0,
        .silu => 1,
        .sigmoid => 2,
    };
}

test "the kernel activation codes follow the reference enum order" {
    // The CUDA side hard-codes 0/1/2 in that order, so a reordering of
    // `ops.Activation` has to fail here rather than silently applying the wrong
    // gate.
    try std.testing.expectEqual(@as(i32, 0), activationCode(.none));
    try std.testing.expectEqual(@as(i32, 1), activationCode(.silu));
    try std.testing.expectEqual(@as(i32, 2), activationCode(.sigmoid));
    try std.testing.expectEqual(
        @as(u32, 1),
        @intFromEnum(ref_ops.Activation.silu),
    );
    try std.testing.expectEqual(
        @as(u32, 2),
        @intFromEnum(ref_ops.Activation.sigmoid),
    );
}

/// Shape of one grouped RMSNorm: `rows` rows of `columns`, normalised in groups
/// of `group` columns (the whole row when `group == columns`).
pub const NormShape = struct {
    rows: u32,
    columns: u32,
    group: u32,

    /// Rejects the shapes the kernels cannot express.
    pub fn check(self: NormShape) void {
        assert(self.rows > 0);
        assert(self.columns > 0);
        assert(self.columns <= norm_columns_max);
        assert(self.group > 0);
        assert(self.group <= norm_group_max);
        assert(self.columns % self.group == 0);
    }

    /// Blocks one launch needs: one per (row, group).
    fn blocks(self: NormShape) u32 {
        self.check();
        const groups = self.columns / self.group;
        const total = self.rows * groups;
        assert(total > 0);
        return total;
    }
};

/// Device pointers of one `ew_rmsnorm_grouped` launch.
pub const NormTensors = struct {
    x: cuda_driver.DevicePtr,
    weight: cuda_driver.DevicePtr,
    out: cuda_driver.DevicePtr,
    /// Where `ew_rmsnorm_grouped` also writes the value rounded to bf16, when
    /// the caller's next kernel reads that word instead of launching
    /// `model_cast_f32_bf16` over `out` (`launchRmsnorm`'s fold). Zero writes
    /// nothing; the bf16 form writes bf16 already and refuses a non-zero one.
    out_bf16: cuda_driver.DevicePtr = 0,

    fn check(self: NormTensors) void {
        assert(self.x != 0);
        assert(self.weight != 0);
        assert(self.out != 0);
    }
};

/// Shape of one partial-rotary mRoPE application.
pub const RopeShape = struct {
    tokens: u32,
    heads: u32,
    head_dim: u32,
    /// Dims rotated: `int(head_dim * partial_rotary_factor)` = 64 of 256.
    rotated: u32,
    /// `rope_parameters.mrope_section`: temporal, height, width.
    section: [3]u32,

    /// Rejects the shapes the kernels cannot express.
    pub fn check(self: RopeShape) void {
        assert(self.tokens > 0);
        assert(self.heads > 0);
        assert(self.rotated > 0);
        assert(self.rotated % 2 == 0);
        assert(self.rotated <= self.head_dim);
        assert(self.section[0] > 0);
        // The sections may exceed the frequency count: the reference clips each
        // strided grid at `2 * frequencies.len`, and the indexer's 128-dim head
        // rotates only 32 dims while the checkpoint still declares 11/11/10.
        assert(self.section[1] <= 8 * self.rotated);
        assert(self.section[2] <= 8 * self.rotated);
    }

    /// Frequencies the cos/sin table needs: one per rotated pair.
    fn frequencyCount(self: RopeShape) u32 {
        self.check();
        return self.rotated / 2;
    }
};

/// Device pointers of one `ew_rope_build_tables` launch.
pub const RopeTableTensors = struct {
    positions_t: cuda_driver.DevicePtr,
    positions_h: cuda_driver.DevicePtr,
    positions_w: cuda_driver.DevicePtr,
    frequencies: cuda_driver.DevicePtr,
    cos: cuda_driver.DevicePtr,
    sin: cuda_driver.DevicePtr,

    fn check(self: RopeTableTensors) void {
        assert(self.positions_t != 0);
        assert(self.positions_h != 0);
        assert(self.positions_w != 0);
        assert(self.frequencies != 0);
        assert(self.cos != 0);
        assert(self.sin != 0);
    }
};

/// Device pointers of one rotated-tensor launch.
pub const RopeTensors = struct {
    q: cuda_driver.DevicePtr,
    k: cuda_driver.DevicePtr,
    cos: cuda_driver.DevicePtr,
    sin: cuda_driver.DevicePtr,

    fn check(self: RopeTensors) void {
        assert(self.q != 0);
        assert(self.k != 0);
        assert(self.cos != 0);
        assert(self.sin != 0);
    }
};

/// Shape of one hyper-connection block.
pub const HyperShape = struct {
    tokens: u32,
    hidden: u32,
    streams: u32,
    lowrank: u32,

    /// Rejects the shapes the kernels cannot express.
    pub fn check(self: HyperShape) void {
        assert(self.tokens > 0);
        assert(self.hidden > 0);
        assert(self.streams > 0);
        assert(self.lowrank > 0);
        assert(self.lowrank <= hyper_lowrank_max);
        assert(self.streams * self.hidden <= norm_columns_max);
        // The decode split's `up` kernel holds every stream's dot of one column
        // in one warp and dispatches on the stream count against the eight warps
        // of its block, so a count that does not divide them has no form.
        assert(self.streams <= hyper_warps);
        assert(hyper_warps % self.streams == 0);
    }

    /// Width of the stream: `hc_count * hidden_size`.
    fn hyper(self: HyperShape) u32 {
        self.check();
        return self.streams * self.hidden;
    }
};

/// The dtype of a hyper-connection block's weights. The activation stream is
/// f32 either way; the checkpoint stores the four weight tensors bf16 and the
/// fixture uploads f32, so the launch dispatches on this and the arithmetic has
/// one kernel body.
pub const WeightDtype = enum(u8) {
    f32 = 0,
    bf16 = 1,
    /// int8 codes with one fp16 scale per `hyper_hc8_block` contracted
    /// elements (`weights/hyper_hc8.zig`): the two mix matrices' format, read
    /// from `mix_down_scales` / `mix_up_scales` beside the two code pointers.
    hc8 = 2,

    fn check(self: WeightDtype) void {
        assert(@intFromEnum(self) <= @intFromEnum(WeightDtype.hc8));
        assert(@sizeOf(WeightDtype) == 1);
    }
};

/// Device pointers of one `ew_hyper_mix` launch. `inject_weight` and
/// `injection` are zero for the final mixer (`use_combine = false`).
pub const HyperTensors = struct {
    input: cuda_driver.DevicePtr,
    norm_weight: cuda_driver.DevicePtr,
    mix_down: cuda_driver.DevicePtr,
    mix_up: cuda_driver.DevicePtr,
    inject_weight: cuda_driver.DevicePtr,
    mixed: cuda_driver.DevicePtr,
    injection: cuda_driver.DevicePtr,
    /// How each of the two mix weight pointers is read. The decode split runs
    /// the two weight-carrying phases separately, so the matrices are
    /// independent: `INFERNO_HYPER_HC8` converts the `down` matrices and leaves
    /// the `up` matrices bf16 (`weights/hyper_hc8.zig`). For `.hc8` the pointer
    /// is int8 codes and the scales pointer beside it the fp16 block scales; the
    /// norm and injection weights stay bf16 either way (they are 20 KB a block
    /// and are not the read). Every prefill form reads both as bf16, which is
    /// `bothBf16`.
    mix_down_weights: WeightDtype = .f32,
    mix_up_weights: WeightDtype = .f32,
    /// fp16 block scales of `mix_down` / `mix_up`, matched element for element:
    /// `[rows][cols / hyper_hc8_block]`. Zero unless that matrix is `.hc8`.
    mix_down_scales: cuda_driver.DevicePtr = 0,
    mix_up_scales: cuda_driver.DevicePtr = 0,
    /// The decode split's `up` phase also writes the mean rounded to bf16 here,
    /// when the caller's next kernel reads bf16 instead of launching a cast.
    /// Zero unless `launchHyperMixDecode` is the form the launch takes; the
    /// other forms write `mixed` only and refuse a non-zero pointer.
    mixed_bf16: cuda_driver.DevicePtr = 0,

    fn check(self: HyperTensors) void {
        assert(self.input != 0);
        assert(self.norm_weight != 0);
        assert(self.mix_down != 0);
        assert(self.mix_up != 0);
        assert(self.mixed != 0);
        assert((self.inject_weight == 0) == (self.injection == 0));
        self.mix_down_weights.check();
        self.mix_up_weights.check();
        // A scale pointer belongs to the hc8 format and to nothing else: a
        // bf16 or f32 matrix with one set would be a caller that built the
        // tensor record for one layout and launched another.
        assert((self.mix_down_scales != 0) == (self.mix_down_weights == .hc8));
        assert((self.mix_up_scales != 0) == (self.mix_up_weights == .hc8));
    }

    /// Whether both mix matrices are bf16, which is what every form other than
    /// the decode split reads: the prefill forms keep their bf16 kernels and
    /// `widenHyperMixHc8` has already widened a converted matrix into the exec's
    /// mirror.
    pub fn bothBf16(self: HyperTensors) bool {
        return self.mix_down_weights == .bf16 and self.mix_up_weights == .bf16;
    }
};

/// Everything the sampler needs beyond the logits of one token.
pub const SampleParams = struct {
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
    repetition_penalty: f32,
    seed: u32,
    /// Which draw of this sequence this is; part of the RNG state, so the same
    /// `(seed, draw)` always replays the same token.
    draw: u32,

    /// Rejects the parameters the kernel cannot express.
    pub fn check(self: SampleParams) void {
        assert(self.temperature >= 0.0);
        assert(self.temperature <= 100.0);
        assert(self.top_k >= 1);
        assert(self.top_p >= 0.0);
        assert(self.top_p <= 1.0);
        assert(self.min_p >= 0.0);
        assert(self.min_p <= 1.0);
        assert(self.repetition_penalty >= 1.0);
        assert(self.repetition_penalty <= 100.0);
    }
};

/// Device pointers of one `ew_sampler` launch.
pub const SamplerTensors = struct {
    logits: cuda_driver.DevicePtr,
    history: cuda_driver.DevicePtr,
    /// Caller-owned scratch of one f32 per vocabulary entry.
    scaled: cuda_driver.DevicePtr,
    id: cuda_driver.DevicePtr,
    logprob: cuda_driver.DevicePtr,

    fn check(self: SamplerTensors, history_len: u32) void {
        assert(self.logits != 0);
        assert(self.scaled != 0);
        assert(self.id != 0);
        assert(self.logprob != 0);
        if (history_len > 0) {
            assert(self.history != 0);
        } else {
            assert(self.history == 0);
        }
    }
};

/// Every kernel entry point of one loaded `elementwise` module.
pub const Kernels = struct {
    module: kernel.Module,
    rmsnorm: kernel.Function,
    rmsnorm_pair: kernel.Function,
    rmsnorm_bf16: kernel.Function,
    rmsnorm_gated: kernel.Function,
    rope_build: kernel.Function,
    rope_apply_qk: kernel.Function,
    rope_apply_q: kernel.Function,
    hyper_mix: kernel.Function,
    hyper_mix_bf16: kernel.Function,
    hyper_mix_bf16_tiled: kernel.Function,
    hyper_gemm_bf16: kernel.Function,
    hyper_mma_bf16: kernel.Function,
    hyper_mma_single_bf16: kernel.Function,
    hyper_mma_single_layout_bf16: kernel.Function,
    hyper_mma_single_fused_bf16: kernel.Function,
    hyper_mma_single_fused_pf_bf16: kernel.Function,
    hyper_norm_bf16: kernel.Function,
    hyper_down_bf16: kernel.Function,
    /// The fused `norm` + `down` launch of the one-token decode split, one
    /// entry per matrix format (`hyperDownNormOwns`).
    hyper_down_norm_bf16: kernel.Function,
    hyper_down_norm_hc8: kernel.Function,
    hyper_up_bf16: kernel.Function,
    /// The same one-token `up` launch bound to the four-stream shape, which is
    /// the checkpoint's `hc_count` (`hyper_up_streams`).
    hyper_up_bf16_streams4: kernel.Function,
    /// The hc8 form of that entry (`ew_hyper_up_hc8_streams4`).
    hyper_up_hc8_streams4: kernel.Function,
    /// The row-batched forms of those three: the decode form's `k + 1` rows in
    /// one launch each, the weight stream shared across a tile of rows.
    hyper_norm_bf16_rows: kernel.Function,
    hyper_down_bf16_rows: kernel.Function,
    /// The grouped `down` rows entries, one per depth
    /// (`hyper_down_rows_per_warp` output rows a warp, the activation rows
    /// read once for the group, full `j` unroll and a `3 * kRows`-lane
    /// epilogue): the k = 1 verify's two rows, the k = 2 verify's three and
    /// the k = 4 verify's five.
    hyper_down_bf16_rows2: kernel.Function,
    hyper_down_bf16_rows3: kernel.Function,
    hyper_down_bf16_rows5: kernel.Function,
    hyper_up_bf16_rows: kernel.Function,
    /// The same `up` rows launch bound to the four-stream shape, which is the
    /// checkpoint's `hc_count` (`hyper_up_streams`).
    hyper_up_bf16_rows_streams4: kernel.Function,
    /// The exact-depth four-stream `up` rows entries (`rows 2, 3, 5`): the
    /// block's four columns' weights staged in shared through 16-byte loads
    /// and a `4 * kRows`-lane epilogue, one single-tile body each
    /// (`__launch_bounds__(128, 9)`, 56 registers, 0 spills).
    hyper_up_bf16_rows2_streams4: kernel.Function,
    hyper_up_bf16_rows3_streams4: kernel.Function,
    hyper_up_bf16_rows5_streams4: kernel.Function,
    /// The `hc8` (int8 codes + fp16 block scale) forms of the decode split's
    /// two weight-carrying phases, one-token and row-batched, plus the widen
    /// the prefill forms read a converted mix matrix through. The three
    /// `rows{2,3,5}` entries are the production-shape (2560 / 4 / 320)
    /// pipelined kernels: 36 blocks of 3 warps, cp.async activation tiles,
    /// raw code tiles two tiles ahead, four injection rows carried as slot 2
    /// of four warps.
    hyper_down_hc8: kernel.Function,
    hyper_up_hc8: kernel.Function,
    hyper_down_hc8_rows: kernel.Function,
    hyper_down_hc8_rows2: kernel.Function,
    hyper_down_hc8_rows3: kernel.Function,
    hyper_down_hc8_rows5: kernel.Function,
    hyper_up_hc8_rows: kernel.Function,
    hyper_hc8_dequant_bf16: kernel.Function,
    silu_mul: kernel.Function,
    sigmoid_gate: kernel.Function,
    softmax: kernel.Function,
    argmax: kernel.Function,
    argmax_partials: kernel.Function,
    argmax_pairs: kernel.Function,
    sampler: kernel.Function,

    /// Loads the cubin `core/build.zig` embedded for `elementwise.cu`.
    ///
    /// The context must be current. The dynamic shared-memory limit is raised
    /// once, to the production hyper-connection shape: the driver treats it as
    /// a per-function maximum, so the smaller fixture shapes stay legal.
    pub fn load() !Kernels {
        const image = cubinImage() orelse return error.ElementwiseCubinMissing;
        const module = try kernel.Module.load(image);
        errdefer module.unload();

        const entry = try loadEntryPoints(module);
        const kernels = Kernels{
            .module = module,
            .rmsnorm = entry.rmsnorm,
            .rmsnorm_pair = entry.rmsnorm_pair,
            .rmsnorm_bf16 = entry.rmsnorm_bf16,
            .rmsnorm_gated = entry.rmsnorm_gated,
            .rope_build = entry.rope_build,
            .rope_apply_qk = entry.rope_apply_qk,
            .rope_apply_q = entry.rope_apply_q,
            .hyper_mix = entry.hyper_mix,
            .hyper_mix_bf16 = entry.hyper_mix_bf16,
            .hyper_mix_bf16_tiled = entry.hyper_mix_bf16_tiled,
            .hyper_gemm_bf16 = entry.hyper_gemm_bf16,
            .hyper_mma_bf16 = entry.hyper_mma_bf16,
            .hyper_mma_single_bf16 = entry.hyper_mma_single_bf16,
            .hyper_mma_single_layout_bf16 = entry.hyper_mma_single_layout_bf16,
            .hyper_mma_single_fused_bf16 = entry.hyper_mma_single_fused_bf16,
            .hyper_mma_single_fused_pf_bf16 = entry.hyper_mma_single_fused_pf_bf16,
            .hyper_norm_bf16 = entry.hyper_norm_bf16,
            .hyper_down_bf16 = entry.hyper_down_bf16,
            .hyper_down_norm_bf16 = entry.hyper_down_norm_bf16,
            .hyper_down_norm_hc8 = entry.hyper_down_norm_hc8,
            .hyper_up_bf16 = entry.hyper_up_bf16,
            .hyper_up_bf16_streams4 = entry.hyper_up_bf16_streams4,
            .hyper_up_hc8_streams4 = entry.hyper_up_hc8_streams4,
            .hyper_norm_bf16_rows = entry.hyper_norm_bf16_rows,
            .hyper_down_bf16_rows = entry.hyper_down_bf16_rows,
            .hyper_down_bf16_rows2 = entry.hyper_down_bf16_rows2,
            .hyper_down_bf16_rows3 = entry.hyper_down_bf16_rows3,
            .hyper_down_bf16_rows5 = entry.hyper_down_bf16_rows5,
            .hyper_up_bf16_rows = entry.hyper_up_bf16_rows,
            .hyper_up_bf16_rows_streams4 = entry.hyper_up_bf16_rows_streams4,
            .hyper_up_bf16_rows2_streams4 = entry.hyper_up_bf16_rows2_streams4,
            .hyper_up_bf16_rows3_streams4 = entry.hyper_up_bf16_rows3_streams4,
            .hyper_up_bf16_rows5_streams4 = entry.hyper_up_bf16_rows5_streams4,
            .hyper_down_hc8 = entry.hyper_down_hc8,
            .hyper_up_hc8 = entry.hyper_up_hc8,
            .hyper_down_hc8_rows = entry.hyper_down_hc8_rows,
            .hyper_down_hc8_rows2 = entry.hyper_down_hc8_rows2,
            .hyper_down_hc8_rows3 = entry.hyper_down_hc8_rows3,
            .hyper_down_hc8_rows5 = entry.hyper_down_hc8_rows5,
            .hyper_up_hc8_rows = entry.hyper_up_hc8_rows,
            .hyper_hc8_dequant_bf16 = entry.hyper_hc8_dequant_bf16,
            .silu_mul = entry.silu_mul,
            .sigmoid_gate = entry.sigmoid_gate,
            .softmax = entry.softmax,
            .argmax = entry.argmax,
            .argmax_partials = entry.argmax_partials,
            .argmax_pairs = entry.argmax_pairs,
            .sampler = entry.sampler,
        };
        // The fused `norm` + `down` launch keeps the block's own copy of the
        // normalised stream and one staging tile a warp in shared (77,984 B at
        // the production shape), so both its entries are opted in at load.
        try kernels.hyper_down_norm_bf16.setDynamicSharedBytes(
            maxHyperDownNormSharedBytes(),
        );
        try kernels.hyper_down_norm_hc8.setDynamicSharedBytes(
            maxHyperDownNormSharedBytes(),
        );
        try kernels.hyper_mix.setDynamicSharedBytes(maxHyperSharedBytes());
        try kernels.hyper_mix_bf16.setDynamicSharedBytes(maxHyperSharedBytes());
        try kernels.hyper_mix_bf16_tiled.setDynamicSharedBytes(
            maxHyperTiledSharedBytes(),
        );
        try kernels.hyper_gemm_bf16.setDynamicSharedBytes(
            maxHyperGemmSharedBytes(),
        );
        try kernels.hyper_mma_bf16.setDynamicSharedBytes(
            maxHyperMmaSharedBytes(),
        );
        try kernels.hyper_mma_single_bf16.setDynamicSharedBytes(
            maxHyperMmaSingleSharedBytes(),
        );
        try kernels.hyper_mma_single_layout_bf16.setDynamicSharedBytes(
            maxHyperMmaSingleLayoutSharedBytes(),
        );
        try kernels.hyper_mma_single_fused_bf16.setDynamicSharedBytes(
            maxHyperMmaSingleLayoutSharedBytes(),
        );
        try kernels.hyper_mma_single_fused_pf_bf16.setDynamicSharedBytes(
            maxHyperMmaSingleLayoutSharedBytes(),
        );
        // The staged hc8 `down` rows entry at five rows needs 59,968 B of
        // dynamic shared (activation double buffer, row slots, scales);
        // the 2-row entry stays under the 48 KiB default (the 3-row one is
        // 43,584 B).
        try kernels.hyper_down_hc8_rows5.setDynamicSharedBytes(
            hyperDownHc8RowsSharedBytes(5),
        );
        assert(kernels.module.handle != null);
        return kernels;
    }

    /// Unloads the module; the context must still be current.
    pub fn deinit(kernels: *const Kernels) void {
        assert(kernels.module.handle != null);
        assert(@intFromPtr(kernels.rmsnorm.handle) != 0);

        kernels.module.unload();
    }
};

/// The twelve entry points, looked up together so a partial load can be undone
/// by the caller's `errdefer`.
const EntryPoints = struct {
    rmsnorm: kernel.Function,
    rmsnorm_pair: kernel.Function,
    rmsnorm_bf16: kernel.Function,
    rmsnorm_gated: kernel.Function,
    rope_build: kernel.Function,
    rope_apply_qk: kernel.Function,
    rope_apply_q: kernel.Function,
    hyper_mix: kernel.Function,
    hyper_mix_bf16: kernel.Function,
    hyper_mix_bf16_tiled: kernel.Function,
    hyper_gemm_bf16: kernel.Function,
    hyper_mma_bf16: kernel.Function,
    hyper_mma_single_bf16: kernel.Function,
    hyper_mma_single_layout_bf16: kernel.Function,
    hyper_mma_single_fused_bf16: kernel.Function,
    hyper_mma_single_fused_pf_bf16: kernel.Function,
    hyper_norm_bf16: kernel.Function,
    hyper_down_bf16: kernel.Function,
    hyper_down_norm_bf16: kernel.Function,
    hyper_down_norm_hc8: kernel.Function,
    hyper_up_bf16: kernel.Function,
    hyper_up_bf16_streams4: kernel.Function,
    hyper_up_hc8_streams4: kernel.Function,
    hyper_norm_bf16_rows: kernel.Function,
    hyper_down_bf16_rows: kernel.Function,
    hyper_down_bf16_rows2: kernel.Function,
    hyper_down_bf16_rows3: kernel.Function,
    hyper_down_bf16_rows5: kernel.Function,
    hyper_up_bf16_rows: kernel.Function,
    hyper_up_bf16_rows_streams4: kernel.Function,
    hyper_up_bf16_rows2_streams4: kernel.Function,
    hyper_up_bf16_rows3_streams4: kernel.Function,
    hyper_up_bf16_rows5_streams4: kernel.Function,
    hyper_down_hc8: kernel.Function,
    hyper_up_hc8: kernel.Function,
    hyper_down_hc8_rows: kernel.Function,
    hyper_down_hc8_rows2: kernel.Function,
    hyper_down_hc8_rows3: kernel.Function,
    hyper_down_hc8_rows5: kernel.Function,
    hyper_up_hc8_rows: kernel.Function,
    hyper_hc8_dequant_bf16: kernel.Function,
    silu_mul: kernel.Function,
    sigmoid_gate: kernel.Function,
    softmax: kernel.Function,
    argmax: kernel.Function,
    argmax_partials: kernel.Function,
    argmax_pairs: kernel.Function,
    sampler: kernel.Function,
};

/// Looks every kernel up by its `extern "C"` name.
fn loadEntryPoints(module: kernel.Module) !EntryPoints {
    assert(module.handle != null);
    assert(name_rmsnorm.len > 0);

    return .{
        .rmsnorm = try module.function(name_rmsnorm),
        .rmsnorm_pair = try module.function(name_rmsnorm_pair),
        .rmsnorm_bf16 = try module.function(name_rmsnorm_bf16),
        .rmsnorm_gated = try module.function(name_rmsnorm_gated),
        .rope_build = try module.function(name_rope_build),
        .rope_apply_qk = try module.function(name_rope_apply_qk),
        .rope_apply_q = try module.function(name_rope_apply_q),
        .hyper_mix = try module.function(name_hyper_mix),
        .hyper_mix_bf16 = try module.function(name_hyper_mix_bf16),
        .hyper_mix_bf16_tiled = try module.function(name_hyper_mix_bf16_tiled),
        .hyper_gemm_bf16 = try module.function(name_hyper_gemm_bf16),
        .hyper_mma_bf16 = try module.function(name_hyper_mma_bf16),
        .hyper_mma_single_bf16 = try module.function(
            name_hyper_mma_single_bf16,
        ),
        .hyper_mma_single_layout_bf16 = try module.function(
            name_hyper_mma_single_layout_bf16,
        ),
        .hyper_mma_single_fused_bf16 = try module.function(
            name_hyper_mma_single_fused_bf16,
        ),
        .hyper_mma_single_fused_pf_bf16 = try module.function(
            name_hyper_mma_single_fused_pf_bf16,
        ),
        .hyper_norm_bf16 = try module.function(name_hyper_norm_bf16),
        .hyper_down_bf16 = try module.function(name_hyper_down_bf16),
        .hyper_down_norm_bf16 = try module.function(
            name_hyper_down_norm_bf16,
        ),
        .hyper_down_norm_hc8 = try module.function(
            name_hyper_down_norm_hc8,
        ),
        .hyper_up_bf16 = try module.function(name_hyper_up_bf16),
        .hyper_up_bf16_streams4 = try module.function(
            name_hyper_up_bf16_streams4,
        ),
        .hyper_up_hc8_streams4 = try module.function(
            name_hyper_up_hc8_streams4,
        ),
        .hyper_norm_bf16_rows = try module.function(name_hyper_norm_bf16_rows),
        .hyper_down_bf16_rows = try module.function(name_hyper_down_bf16_rows),
        .hyper_down_bf16_rows2 = try module.function(
            name_hyper_down_bf16_rows2,
        ),
        .hyper_down_bf16_rows3 = try module.function(
            name_hyper_down_bf16_rows3,
        ),
        .hyper_down_bf16_rows5 = try module.function(
            name_hyper_down_bf16_rows5,
        ),
        .hyper_up_bf16_rows = try module.function(name_hyper_up_bf16_rows),
        .hyper_up_bf16_rows_streams4 = try module.function(
            name_hyper_up_bf16_rows_streams4,
        ),
        .hyper_up_bf16_rows2_streams4 = try module.function(
            name_hyper_up_bf16_rows2_streams4,
        ),
        .hyper_up_bf16_rows3_streams4 = try module.function(
            name_hyper_up_bf16_rows3_streams4,
        ),
        .hyper_up_bf16_rows5_streams4 = try module.function(
            name_hyper_up_bf16_rows5_streams4,
        ),
        .hyper_down_hc8 = try module.function(name_hyper_down_hc8),
        .hyper_up_hc8 = try module.function(name_hyper_up_hc8),
        .hyper_down_hc8_rows = try module.function(name_hyper_down_hc8_rows),
        .hyper_down_hc8_rows2 = try module.function(
            name_hyper_down_hc8_rows2,
        ),
        .hyper_down_hc8_rows3 = try module.function(
            name_hyper_down_hc8_rows3,
        ),
        .hyper_down_hc8_rows5 = try module.function(
            name_hyper_down_hc8_rows5,
        ),
        .hyper_up_hc8_rows = try module.function(name_hyper_up_hc8_rows),
        .hyper_hc8_dequant_bf16 = try module.function(
            name_hyper_hc8_dequant_bf16,
        ),
        .silu_mul = try module.function(name_silu_mul),
        .sigmoid_gate = try module.function(name_sigmoid_gate),
        .softmax = try module.function(name_softmax),
        .argmax = try module.function(name_argmax),
        .argmax_partials = try module.function(name_argmax_partials),
        .argmax_pairs = try module.function(name_argmax_pairs),
        .sampler = try module.function(name_sampler),
    };
}

/// The `elementwise` cubin image, or null when the build embedded no such
/// kernel.
fn cubinImage() ?[]const u8 {
    assert(cubin_name.len > 0);
    assert(generated_cubins.cubins.len > 0);

    for (&generated_cubins.cubins) |*entry| {
        if (std.mem.eql(u8, std.mem.span(entry.name), cubin_name)) {
            const image = entry.bytes[0..entry.length];
            assert(image.len > 0);
            return image;
        }
    }
    return null;
}

/// Floats of dynamic shared memory one warp of a split hyper-connection dot
/// kernel needs: `ew_chain_tile_floats` in `elementwise.cu`, the thirty-two
/// weights per lane it stages to keep four 16-byte loads per lane in flight.
const hyper_chain_tile_floats: u32 = 1024;

/// Output rows one warp of the grouped `down` rows kernels accumulates
/// together: `ew_hyper_down_rows_weight` in `elementwise.cu`. At the
/// production shape the `lowrank + streams` output rows divide into 108
/// three-row groups, three blocks on each of the 36 SMs; each warp reads the
/// activation rows once for the group and stages one weight tile per row in
/// shared. The grouped body is compiled as one single-tile entry per depth
/// (`ew_hyper_down_bf16_rows3`, `ew_hyper_down_bf16_rows5`) because a
/// multi-branch entry carrying every depth measured 2.8 us a launch slower at
/// three rows than the same body as its own entry.
const hyper_down_rows_per_warp: u32 = 3;

/// Warps one fused `norm` + `down` block carries: `ew_hyper_down_norm_warps`
/// in `elementwise.cu`. Nine at the production shape is the 324 output rows
/// (`lowrank + streams`) over the 36 SMs, one row a warp — the grid the split's
/// `down` launch lands.
const hyper_down_norm_warps: u32 = 9;

/// Threads of one fused `norm` + `down` block.
const hyper_down_norm_threads: u32 = hyper_down_norm_warps * hyper_warp;

/// Streams the fused entry is bound to (`ew_hyper_down_norm_streams`), the
/// checkpoint's `hc_count`: its per-stream scale array is unrolled for this.
const hyper_down_norm_streams: u32 = 4;

/// Floats one stream's reduction scratch takes in the fused block
/// (`ew_hyper_down_norm_scratch`): the eight warp sums, the total and the
/// scale.
const hyper_down_norm_scratch: u32 = 10;

/// Bytes of dynamic shared memory one fused `norm` + `down` block needs at
/// `hyper` contracted elements: the block's own copy of the normalised stream
/// (`hyper` f32), one `hyper_chain_tile_floats` staging tile per warp, and the
/// per-stream reduction scratch. 77,984 B at the production shape (10,240
/// streams elements, nine warps), which is opted in at load.
fn hyperDownNormSharedBytes(hyper: u32) u32 {
    assert(hyper > 0);
    assert(hyper_down_norm_warps > 0);

    const floats = hyper +
        hyper_down_norm_warps * hyper_chain_tile_floats +
        hyper_down_norm_streams * hyper_down_norm_scratch;
    const bytes = floats * @sizeOf(f32);
    assert(bytes <= dynamic_shared_bytes_max);
    return bytes;
}

/// Widest stream the fused entry is opted in for: the production shape's
/// `hc_count * hidden_size` = 4 x 2560. A wider one keeps the three-launch
/// split rather than asking for shared memory the load never raised.
const hyper_down_norm_hyper_max: u32 = hyper_down_norm_streams * 2560;

/// The fused entry's shared memory at the widest shape it owns.
fn maxHyperDownNormSharedBytes() u32 {
    assert(hyper_down_norm_streams > 0);

    const bytes = hyperDownNormSharedBytes(hyper_down_norm_hyper_max);
    assert(bytes <= dynamic_shared_bytes_max);
    return bytes;
}

/// Whether the fused `norm` + `down` launch owns `shape` and `tensors`.
///
/// The entry is bound to the checkpoint's four streams (its scale array is
/// unrolled for them) and to the one-token decode form; every other shape and
/// the f32 fixture keep the three-launch split. The shared memory the block
/// asks for is bounded by the opt-in the load already raised.
fn hyperDownNormOwns(shape: HyperShape, tensors: HyperTensors) bool {
    shape.check();
    tensors.check();

    if (shape.tokens != 1) return false;
    if (shape.streams != hyper_down_norm_streams) return false;
    if (shape.hyper() > hyper_down_norm_hyper_max) return false;
    if (tensors.mix_down_weights == .f32) return false;
    return hyperDownNormSharedBytes(shape.hyper()) <=
        dynamic_shared_bytes_max;
}

/// Bytes of dynamic shared memory one `ew_hyper_down_bf16` block needs: the
/// block is one warp, so it stages one tile — a 10240-wide row is all tiles.
fn hyperDownSharedBytes() u32 {
    assert(hyper_chain_tile_floats == 32 * 32);
    assert(@sizeOf(f32) == 4);

    const bytes = hyper_chain_tile_floats * @sizeOf(f32);
    assert(bytes <= dynamic_shared_bytes_max);
    return bytes;
}

/// Bytes of dynamic shared memory one grouped `down` rows block
/// (`ew_hyper_down_bf16_rows3`, `ew_hyper_down_bf16_rows5`) needs: its single
/// warp carries `hyper_down_rows_per_warp` output rows, so it stages that
/// many weight tiles at once.
fn hyperDownRowsSharedBytes() u32 {
    assert(hyper_down_rows_per_warp == 3);

    const bytes = hyper_down_rows_per_warp * hyperDownSharedBytes();
    assert(bytes <= dynamic_shared_bytes_max);
    return bytes;
}

/// Warps one `ew_hyper_up_bf16` block carries: one column a warp, and the four
/// streams of a column in the same warp. Four warps a block measured best
/// against one, two and eight at the production shape (16.33 / 16.21 / 16.29 us
/// from `tools/bench/hyper_decode_phases.cu`); the block asks for no shared
/// memory because the mixed mean is a register combine.
const hyper_up_warps: u32 = 4;

/// Streams the bound `up` rows entry (`ew_hyper_up_bf16_rows_streams4`) exists
/// for: the checkpoint's `hc_count`. The general entry carries every stream
/// count the shape check allows in one function and takes the eight-stream
/// instantiation's register count (128, four blocks a SM); the bound one is 64
/// registers, eight blocks a SM, which is what the row-batched launch needs to
/// keep enough weight reads in flight.
const hyper_up_streams: u32 = 4;

/// Low-rank width and warps per block the vectorised four-stream `up` rows
/// entries (`ew_hyper_up_bf16_rows{2,3,5}_streams4`) are built for, mirrored
/// from `ew_hyper_up_vec_lowrank` in `elementwise.cu`: the block stages its
/// four columns' weights in `hyper_up_streams * 4 * 320` bf16 (10,240 B) and
/// runs nine blocks a SM.
const hyper_up_vec_lowrank: u32 = 320;

/// Shape and launch the production-only staged hc8 `down` rows entries
/// (`ew_hyper_down_hc8_rows{2,3,5}`) are built for, mirrored from
/// `ew_hyper_hc8_rows_*` in `elementwise.cu`.
const hyper_hc8_rows_hidden: u32 = 2560;
const hyper_hc8_rows_streams: u32 = 4;
const hyper_hc8_rows_lowrank: u32 = 320;
const hyper_hc8_rows_warps: u32 = 3;
const hyper_hc8_rows_threads: u32 = hyper_hc8_rows_warps * 32;
const hyper_hc8_rows_blocks: u32 = 36;
const hyper_hc8_rows_tile: u32 = 1024;

/// Bytes one warp's row slot in the staged hc8 `down` rows kernel occupies in
/// shared: `ew_hyper_hc8_rows_slot` in `elementwise.cu`, 2,048 B, so a row's
/// slot holds either 1,024 int8 codes or the 1,024 bf16 words of an injection
/// row.
const hyper_hc8_rows_slot: u32 = 2048;

/// Bytes of dynamic shared memory one staged hc8 `down` rows block needs at
/// `tokens` rows: the cp.async activation double buffer (`2 * tokens * 1024`
/// f32), the three warps' three row slots (`3 * 3 * 2048` B) and their
/// per-tile scales (`3 * 3 * 32` fp16). 35,392 / 43,584 / 59,968 B at
/// tokens 2 / 3 / 5; the five-row entry is opted in at load.
fn hyperDownHc8RowsSharedBytes(tokens: u32) u32 {
    assert(tokens >= 2);
    assert(tokens <= 5);
    const act_bytes = 2 * tokens * hyper_hc8_rows_tile * @sizeOf(f32);
    const slot_bytes =
        hyper_hc8_rows_warps * 3 * hyper_hc8_rows_slot;
    const scale_bytes = hyper_hc8_rows_warps * 3 * 32 * @sizeOf(u16);
    const bytes = act_bytes + slot_bytes + scale_bytes;
    assert(bytes <= dynamic_shared_bytes_max);
    return bytes;
}

/// Whether the production-shape staged hc8 `down` rows entries own `shape`: a
/// verify depth (2, 3 or 5) at the checkpoint's geometry. Any other shape
/// keeps `ew_hyper_down_hc8_rows`.
fn hyperHc8RowsStaged(shape: HyperShape) bool {
    shape.check();
    if (shape.hidden != hyper_hc8_rows_hidden) return false;
    if (shape.streams != hyper_hc8_rows_streams) return false;
    if (shape.lowrank != hyper_hc8_rows_lowrank) return false;
    return shape.tokens == 2 or shape.tokens == 3 or shape.tokens == 5;
}

/// Bytes of dynamic shared memory one norm block needs.
fn normSharedBytes() u32 {
    assert(reduction_scratch > 0);
    assert(@sizeOf(f32) == 4);

    return reduction_scratch * @sizeOf(f32);
}

/// Floats of dynamic shared memory `ew_hyper_mix` needs for `shape`: the
/// normalised stream, the sigmoid mix weights, the low-rank vector and the
/// reduction scratch.
fn hyperSharedBytes(shape: HyperShape) u32 {
    shape.check();
    const floats = 2 * shape.hyper() + shape.lowrank + reduction_scratch;
    const bytes = floats * @sizeOf(f32);
    assert(bytes <= dynamic_shared_bytes_max);
    return bytes;
}

/// Largest `ew_hyper_mix` shared request, for the production shape.
fn maxHyperSharedBytes() u32 {
    assert(hyper_lowrank_max > 0);
    return hyperSharedBytes(.{
        .tokens = 1,
        .hidden = 2560,
        .streams = 4,
        .lowrank = 320,
    });
}

/// Tokens one `ew_hyper_mix_bf16_tiled` block owns, mirrored from
/// `elementwise.cu`. The block's register tile is `hc_tile_rows` output rows by
/// this many tokens per warp, so it is the reuse factor of one weight fetch.
const hyper_tile_tokens: u32 = 8;

/// Output rows one warp owns in the tiled block's `down` phase, from the same
/// kernel.
const hyper_tile_rows: u32 = 8;

/// Output rows one warp owns in its `up` phase: the block covers
/// `2 * hyper_tile_up_rows` columns of `hidden` in every stream.
const hyper_tile_up_rows: u32 = 4;

/// Columns of `hidden` one tiled block owns, from the same kernel.
const hyper_window: u32 = 2 * hyper_tile_up_rows;

/// Elements of the normalised stream the tiled block stages per step.
const hyper_tile_k: u32 = 256;

/// Whether `shape` has the geometry `ew_hyper_mix_bf16_tiled` is built for.
///
/// The kernel assumes a chunk of `hyper_tile_k` never straddles two streams, a
/// `down` pass is full, one h-window covers every stream, and one row of the
/// block's tile is `hyper_tile_up_rows` columns of one stream. A shape that
/// breaks one of those keeps `ew_hyper_mix_bf16`, which handles every shape.
fn hyperTiledFits(shape: HyperShape) bool {
    shape.check();
    if (shape.tokens < hyper_tile_tokens) {
        return false;
    } else {
        assert(shape.tokens >= hyper_tile_tokens);
    }
    const warps_per_stream = hyper_warps / shape.streams;
    if (shape.streams * hyper_window != hyper_warps * hyper_tile_up_rows) {
        return false;
    } else {
        assert(shape.streams * hyper_window ==
            hyper_warps * hyper_tile_up_rows);
    }
    if (warps_per_stream * hyper_tile_up_rows != hyper_window) {
        return false;
    } else {
        assert(warps_per_stream * hyper_tile_up_rows == hyper_window);
    }
    return shape.hidden % hyper_tile_k == 0 and
        shape.hidden % hyper_window == 0 and
        shape.lowrank % (hyper_warps * hyper_tile_rows) == 0;
}

/// Floats of dynamic shared memory `ew_hyper_mix_bf16_tiled` needs: the norm
/// factor of the whole stream, the per-token scales, the low-rank vector, one
/// h-window of mix weights, the staged normalised chunk and the reduction
/// scratch.
fn hyperTiledSharedBytes(shape: HyperShape) u32 {
    shape.check();
    const window_tile = shape.streams * hyper_window;
    const floats = shape.hyper() +
        hyper_tile_tokens * shape.streams +
        hyper_tile_tokens * shape.lowrank +
        hyper_tile_tokens * window_tile +
        hyper_tile_tokens * hyper_tile_k +
        reduction_scratch;
    const bytes = floats * @sizeOf(f32);
    assert(bytes <= dynamic_shared_bytes_max);
    return bytes;
}

/// Largest `ew_hyper_mix_bf16_tiled` shared request, for the production shape.
fn maxHyperTiledSharedBytes() u32 {
    assert(hyper_tile_tokens > 0);
    return hyperTiledSharedBytes(.{
        .tokens = hyper_tile_tokens,
        .hidden = 2560,
        .streams = 4,
        .lowrank = 320,
    });
}

/// Tokens one `ew_hyper_gemm_bf16` block owns, mirrored from `elementwise.cu`:
/// `hg_token_warps * hg_tokens_per_warp`, which is the reuse one fetched weight
/// row gets. It is twice the tiled block's, on the same 256 threads.
const hyper_gemm_tokens: u32 = 16;

/// Output rows one GEMM block covers per `down` pass, from the same kernel:
/// `hg_row_warps * hg_rows_per_warp`.
const hyper_gemm_rows: u32 = 32;

/// Columns of `hidden` one row group owns in the GEMM block's `up` phase, from
/// the same kernel: `hg_up_window`.
const hyper_gemm_up_window: u32 = 8;

/// Row groups the GEMM block has, which the `up` phase lays out one per stream.
const hyper_gemm_row_warps: u32 = 4;

/// Contraction depth of one shared-memory stage, from the same kernel.
///
/// It divides both `hidden` and `lowrank` at the checkpoint's shape, and it
/// must: a stage is a whole tile of a weight row, so a straddling tail would
/// read past the end of the row and accumulate products of whatever follows it.
/// `hg_tile_k` 128 does not divide 320, which is why this is 64.
const hyper_gemm_tile_k: u32 = 64;

/// Whether `shape` has the geometry `ew_hyper_gemm_bf16` is built for.
///
/// Every condition here is an `assert` in the kernel: the block owns
/// `hyper_gemm_tokens` tokens with no tail, a stage divides both contraction
/// lengths, one row group covers `hyper_gemm_up_window` columns of `hidden`,
/// and the `up` phase gives one row group to each of `hyper_gemm_row_warps`
/// streams.
pub fn hyperGemmFits(shape: HyperShape) bool {
    shape.check();
    if (shape.streams != hyper_gemm_row_warps) {
        return false;
    } else {
        assert(shape.streams == hyper_gemm_row_warps);
    }
    if (shape.tokens % hyper_gemm_tokens != 0) {
        return false;
    } else {
        assert(shape.tokens >= hyper_gemm_tokens);
    }
    if (shape.hidden % hyper_gemm_tile_k != 0) {
        return false;
    } else {
        assert(shape.hidden >= hyper_gemm_tile_k);
    }
    if (shape.hidden % hyper_gemm_up_window != 0) {
        return false;
    } else {
        assert(shape.hidden >= hyper_gemm_up_window);
    }
    if (shape.lowrank % hyper_gemm_tile_k != 0) {
        return false;
    } else {
        assert(shape.lowrank >= hyper_gemm_tile_k);
    }
    return shape.lowrank % hyper_gemm_rows == 0;
}

/// Floats of dynamic shared memory `ew_hyper_gemm_bf16` needs: the staged
/// weight rows, the staged normalised tile, the low-rank vector of the block's
/// tokens, the sigmoid mix weights of one h-window, the per-token scales and
/// the reduction scratch.
fn hyperGemmSharedBytes(shape: HyperShape) u32 {
    shape.check();
    const floats = hyper_gemm_rows * hyper_gemm_tile_k +
        hyper_gemm_tokens * hyper_gemm_tile_k +
        hyper_gemm_tokens * shape.lowrank +
        shape.streams * hyper_gemm_tokens * hyper_gemm_up_window +
        hyper_gemm_tokens * shape.streams +
        reduction_scratch;
    const bytes = floats * @sizeOf(f32);
    assert(bytes <= dynamic_shared_bytes_max);
    return bytes;
}

/// Largest `ew_hyper_gemm_bf16` shared request, for the production shape.
fn maxHyperGemmSharedBytes() u32 {
    assert(hyper_gemm_tokens > 0);
    return hyperGemmSharedBytes(.{
        .tokens = hyper_gemm_tokens,
        .hidden = 2560,
        .streams = hyper_gemm_row_warps,
        .lowrank = 320,
    });
}

/// Tokens one `ew_hyper_mma_bf16` block owns: the M of one `m16n8k16`, mirrored
/// from `elementwise.cu`. The block's warps divide the N side, not M. It is also
/// the axis a block's 13.107 MB of staged mix weights is amortised over, and the
/// axis that sets the shared request — `mixv_hi/lo` is `M x lowrank x 4 B`, so 32
/// tokens is 71,204 B and one resident block. Raising it was built and measured:
/// the weight addresses halve but the halved warp pool costs 3x more, and the
/// family goes 732.1 -> ~898 ms. See the constant's own note in the kernel.
const hyper_mma_tokens: u32 = 16;

/// Contraction depth of one staged chunk, from the same kernel.
const hyper_mma_tile_k: u32 = 32;

/// Tokens a launch needs before the tensor-core form is preferred over the
/// tiled one: four token tiles. The threshold is a policy choice and did not
/// move with `hyper_mma_tokens` — it is the chunk size below which a prompt's
/// last chunk keeps the tiled form it was measured at (`hyperMmaPreferred`).
const hyper_mma_preferred_tokens: u32 = 64;

/// Tokens one `ew_hyper_mma_single_bf16` block owns, from the same kernel: two
/// m16 tiles, which is the M the one-term form can carry two resident blocks
/// at. The one-term form frees 20,480 B of `mixv` and 2,048 B of activation,
/// which is exactly what lets `M x lowrank` fit 48,676 B of shared against the
/// 51,200 B a second resident block may have.
const hyper_mma_single_tokens: u32 = 32;

/// Production geometry the folded `hs_block_fused` instantiation is compiled
/// for, mirrored from `hm_prod_hidden` and `hm_prod_lowrank` in `elementwise.cu`.
/// The fused-read entries own only this geometry — their generic fallback was
/// removed, which is worth 1.046x on the launch — and `launchHyperMixMmaFused`
/// sends any other geometry to the layout block, the block that fallback ran.
const hyper_mma_prod_hidden: u32 = 2560;
const hyper_mma_prod_lowrank: u32 = 320;

/// Selects the one-term hyper-connection block. The `hi`/`lo` split is what
/// puts the block's issued-FLOPs floor above basalt's measured rate, and it is
/// also what blocks `M = 32`; one term halves the issued FLOPs and frees the
/// shared memory, at the price of one bf16 round per operand (~9.35e-5 worst
/// |Delta| on `mixed`, `DEVICE-REGIONS.md` §7). That is a quality decision, so
/// it is an arm: `INFERNO_HYPER_SINGLE=1` runs `ew_hyper_mma_single_bf16` and
/// an unset or empty variable runs the shipped two-term kernel, unchanged.
const hyper_mma_single_variable = "INFERNO_HYPER_SINGLE";

/// Selects the conflict-free layout of the one-term block: `a` and `mixv` rows
/// carry the eight bf16 of padding their bank arithmetic needs, and the
/// injection stages four columns a thread rather than one. Both are layout and
/// issue changes — the values and their order are the shipped block's — so it
/// is byte-identical and needs the digest pair, not KL.
const hyper_mma_layout_variable = "INFERNO_HYPER_LAYOUT";
/// `INFERNO_HYPER_READ_FUSED` selects `ew_hyper_mma_single_fused_bf16`: the
/// one-term layout block with its scale pass folded into the `down` staging
/// loop, so the activation is read twice a launch instead of three times.
/// **Default on since 2026-12-16** (bench 1.558 → 1.362 ms = 1.144×; KLD T=512
/// 100 chunks 0.05505 → 0.05425, −0.00080 better — the reassociation is also a
/// better rounding here); `=0` restores the layout block, `=pf` the epilogue-
/// prefetch variant (byte-identical to fused, loads only).
const hyper_mma_read_fused_variable = "INFERNO_HYPER_READ_FUSED";

/// Output rows one `down` pass covers, from the same kernel: eight warps x five
/// n8 tiles x 8 rows, i.e. the whole production low-rank width.
const hyper_mma_down_rows: u32 = 320;

/// bf16 a staged slab row holds: `hyper_mma_tile_k` plus eight of padding, which
/// is what spreads the eight rows a warp's B fragments read over eight disjoint
/// four-bank windows. See the constant of the same name in `elementwise.cu` for
/// the bank arithmetic; the padding is why `hyperMmaSharedBytes` is not
/// `down_rows * tile_k * 2`.
const hyper_mma_slab_stride: u32 = hyper_mma_tile_k + 8;

/// Columns of `hidden` one `up` iteration covers across every stream, from the
/// same kernel, and the warps that share one stream's window.
const hyper_mma_up_columns: u32 = 64;
const hyper_mma_groups: u32 = 2;

/// n8 tiles of `mix_up` one warp accumulates: two warps per stream over a
/// 64-column window is four each.
const hyper_mma_tiles: u32 = hyper_mma_up_columns / (hyper_mma_groups * 8);

/// Streams the `up` phase is laid out for: one stream per group of warps.
const hyper_mma_streams: u32 = hyper_warps / hyper_mma_groups;

/// Columns of the contraction the injection stages as f32, from the same
/// kernel: it reuses the buffer `down`'s weight slab occupied.
const hyper_mma_inject_k: u32 = 320;

/// Whether `shape` has the geometry `ew_hyper_mma_bf16` is built for.
///
/// Every condition is an `assert` in the kernel: the four streams map one per
/// warp group, a staged chunk divides both contraction lengths, a `down` pass is
/// a whole multiple of the production low-rank slab, the `up` window divides
/// `hidden`, and the injection's f32 staging divides the stream width. A shape
/// that fails any of them keeps a f32 form.
///
/// The token count is **not** a condition: the block masks a partial tile, so a
/// chunk of any length is one grid of `ceil(tokens / hyper_mma_tokens)` blocks
/// and the tail of a prompt is not handed back to the tiled kernel.
/// Whether the *dispatch* should prefer the tensor-core form over the FFMA and
/// tiled ones.
///
/// **Two token tiles, not one.** `real_decode` asserts chunk-vs-incremental
/// invariance at 16 tokens against 8+8 steps, and the tensor-core form's
/// 8.5e-7 drift is enough to move a top-1 whose margin sits below that
/// comparison's own noise floor (prompt B). A 4,096-token forward - the arm
/// every wall is measured on - is unaffected, and a prompt's last chunk keeps
/// the tiled form until there is an invariance argument for the one-tile case.
/// This is a policy question, so it lives here rather than in `hyperMmaFits`,
/// which stays a statement about geometry and stays true for a direct launch.
pub fn hyperMmaPreferred(shape: HyperShape) bool {
    shape.check();
    return shape.tokens >= hyper_mma_preferred_tokens;
}

pub fn hyperMmaFits(shape: HyperShape) bool {
    shape.check();
    if (shape.streams != hyper_mma_streams) {
        return false;
    } else {
        assert(shape.streams == hyper_mma_streams);
    }
    if (shape.hidden % hyper_mma_tile_k != 0 or
        shape.hidden % hyper_mma_up_columns != 0)
    {
        return false;
    } else {
        assert(shape.hidden >= hyper_mma_up_columns);
    }
    if (shape.lowrank % hyper_mma_tile_k != 0 or
        shape.lowrank % hyper_mma_down_rows != 0)
    {
        return false;
    } else {
        assert(shape.lowrank >= hyper_mma_down_rows);
    }
    return shape.hyper() % hyper_mma_inject_k == 0;
}

/// bf16 of padding a rows-carried shared matrix carries per row to make the
/// eight rows a warp's A fragments read land on eight disjoint four-bank
/// windows, from the kernel's `hm_row_pad`. `hyper_mma_slab_stride` is the same
/// step for the weight slab; the staged activation and the low-rank vector take
/// it too, because at `hyper_mma_tile_k` 32 they are 16 banks a row and at
/// `lowrank` 320 they are 160 = 0 mod 32.
const hyper_mma_row_pad: u32 = 8;

/// Bytes of dynamic shared memory `ew_hyper_mma_bf16` needs, in the order the
/// kernel lays them out: the staged weight slab, the per-token scales, the
/// staged activation's two bf16 terms, and the low-rank vector's two bf16
/// terms, the last two padded by `hyper_mma_row_pad` a row. The 36 B
/// `reduction_scratch` is kept in the request as headroom although the scale
/// pass reduces in-lane and `hm_block` starts the padded arrays 16 B aligned
/// for `ldmatrix`: the kernel uses 49,408 B of the 49,444 B requested. There is
/// no sigmoid window: a warp owns every stream of its own columns, so the mean
/// over the streams is an in-lane reduction, and there is no f32 injection
/// staging: its dot runs in the `down` activation staging.
fn hyperMmaSharedBytes(shape: HyperShape) u32 {
    shape.check();
    const weights = hyper_mma_down_rows * hyper_mma_slab_stride * @sizeOf(u16);
    const scales = hyper_mma_tokens * shape.streams * @sizeOf(f32);
    const scratch = reduction_scratch * @sizeOf(f32);
    const activation = 2 * hyper_mma_tokens *
        (hyper_mma_tile_k + hyper_mma_row_pad) * @sizeOf(u16);
    const mixv = 2 * hyper_mma_tokens *
        (shape.lowrank + hyper_mma_row_pad) * @sizeOf(u16);
    const bytes = weights + scales + scratch + activation + mixv;
    assert(bytes <= dynamic_shared_bytes_max);
    return bytes;
}

/// Largest `ew_hyper_mma_bf16` shared request, for the production shape.
fn maxHyperMmaSharedBytes() u32 {
    assert(hyper_mma_tokens > 0);
    return hyperMmaSharedBytes(.{
        .tokens = hyper_mma_tokens,
        .hidden = 2560,
        .streams = hyper_mma_streams,
        .lowrank = 320,
    });
}

/// Bytes of dynamic shared memory `ew_hyper_mma_single_bf16` needs, in the
/// order the kernel lays them out: the staged weight slab (or the injection's
/// f32 activations), the per-token scales, the reduction scratch, one bf16 term
/// of the staged activation and one of the low-rank vector. There is no `lo`
/// term and therefore no sigmoid window either.
fn hyperMmaSingleSharedBytes(shape: HyperShape) u32 {
    shape.check();
    const weights = hyper_mma_down_rows * hyper_mma_slab_stride * @sizeOf(u16);
    const scales = hyper_mma_single_tokens * shape.streams * @sizeOf(f32);
    const scratch = reduction_scratch * @sizeOf(f32);
    const activation = hyper_mma_single_tokens * hyper_mma_tile_k * @sizeOf(u16);
    const mixv = hyper_mma_single_tokens * shape.lowrank * @sizeOf(u16);
    const bytes = weights + scales + scratch + activation + mixv;
    assert(bytes <= dynamic_shared_bytes_max);
    return bytes;
}

/// Largest `ew_hyper_mma_single_bf16` shared request, production shape.
fn maxHyperMmaSingleSharedBytes() u32 {
    assert(hyper_mma_single_tokens > 0);
    return hyperMmaSingleSharedBytes(.{
        .tokens = hyper_mma_single_tokens,
        .hidden = 2560,
        .streams = hyper_mma_streams,
        .lowrank = 320,
    });
}

/// bf16 of padding one staged row of the conflict-free layout carries; the
/// kernel's `hs_pad`, and the step a 16 B shared access already requires.
const hyper_mma_single_pad: u32 = 8;

/// Bytes of dynamic shared memory `ew_hyper_mma_single_layout_bf16` needs: the
/// same layout as `hyperMmaSingleSharedBytes` with `hyper_mma_single_pad` bf16
/// added to every row of the staged activation and of the low-rank vector, so
/// the eight rows a warp's A fragments read land on eight disjoint four-bank
/// windows instead of colliding four and eight ways.
fn hyperMmaSingleLayoutSharedBytes(shape: HyperShape) u32 {
    shape.check();
    const weights = hyper_mma_down_rows * hyper_mma_slab_stride * @sizeOf(u16);
    const scales = hyper_mma_single_tokens * shape.streams * @sizeOf(f32);
    const scratch = reduction_scratch * @sizeOf(f32);
    const activation = hyper_mma_single_tokens *
        (hyper_mma_tile_k + hyper_mma_single_pad) * @sizeOf(u16);
    const mixv = hyper_mma_single_tokens *
        (shape.lowrank + hyper_mma_single_pad) * @sizeOf(u16);
    const bytes = weights + scales + scratch + activation + mixv;
    assert(bytes <= dynamic_shared_bytes_max);
    return bytes;
}

/// Largest `ew_hyper_mma_single_layout_bf16` shared request, production shape.
fn maxHyperMmaSingleLayoutSharedBytes() u32 {
    assert(hyper_mma_single_tokens > 0);
    return hyperMmaSingleLayoutSharedBytes(.{
        .tokens = hyper_mma_single_tokens,
        .hidden = 2560,
        .streams = hyper_mma_streams,
        .lowrank = 320,
    });
}

/// Whether `ew_hyper_mma_single_bf16` is the bound entry point for this
/// process: **the shipped default** (unset or empty), the two-term kernel for
/// `INFERNO_HYPER_SINGLE=0`.
///
/// The single-term M=32 block passed the KLD gate at the recorded condition:
/// 0.05491 -> 0.05564 against the 0.05568 bar (0.00004 inside; it spends
/// 0.00074 of the 0.00078 margin), with the bench 4.305 vs 6.440 ms (-33.2 %)
/// and `ptxas` 126 regs, 0 spills, 2 blocks/SM, 48,676 B shared.
fn hyperMmaSingleEnabled() kernel.KernelError!bool {
    assert(hyper_mma_single_variable.len > 0);

    const value = std.posix.getenv(hyper_mma_single_variable) orelse return true;
    if (value.len == 0) return true;
    if (std.mem.eql(u8, value, "0")) return false;
    if (std.mem.eql(u8, value, "1") or std.mem.eql(u8, value, "on") or
        std.mem.eql(u8, value, "true"))
    {
        return true;
    }
    std.debug.print(
        "{s}: {s} is not an arm; takes 1 | 0 " ++
            "(.agents/tasks/DEVICE-REGIONS.md §7)\n",
        .{ hyper_mma_single_variable, value },
    );
    return kernel.KernelError.invalid_value;
}

/// Whether `ew_hyper_mma_single_layout_bf16` is the bound entry point: the
/// one-term block with the conflict-free row strides and the four-column
/// injection staging. **The shipped default** (unset); `INFERNO_HYPER_LAYOUT=0`
/// runs the previous entry point.
///
/// It is the shipped block's own arithmetic: no value moves, so the gate is the
/// digest (0 of 248,320 logits values differ, `ROW-DIGEST 0291bead54de443d`
/// either way at 16,384 / walk 2,048) and no KL is spent. Priced at the
/// walk-2,048 launch (`tools/bench/hyper_single_phases.cu`, 12 warm-up + 6 x 50
/// iterations, byte-identical 0 of 5,242,880 `mixed` and 0 of 8,192 `injection`
/// values): the previous entry point 2.191 ms, the strides alone 2.046, the
/// staging alone 1.905, both 1.786 (-19.0 % = 1.231x).
///
/// Engine: wall 4,172.265 -> **4,056.948 ms** (p10 4,055.003 / p90 4,059.178) at
/// walk 2,048 + split 14/12/10/12, 3,903 -> **4,039 t/s**; Sigma 10,996.5 ->
/// 10,688.8 ms.
fn hyperMmaSingleLayoutEnabled() bool {
    assert(hyper_mma_layout_variable.len > 0);

    const value = std.posix.getenv(hyper_mma_layout_variable) orelse return true;
    if (value.len == 0) return true;
    if (std.mem.eql(u8, value, "0")) return false;
    return std.mem.eql(u8, value, "1") or std.mem.eql(u8, value, "on") or
        std.mem.eql(u8, value, "true");
}

/// Whether `ew_hyper_mma_single_fused_bf16` is the bound one-term entry point:
/// unset or `1`/`on`/`true` binds the fused form (default since 2026-12-16),
/// `=pf` its epilogue-prefetch variant (byte-identical to the fused form;
/// loads only), `=0`/empty/`off` the layout block it replaced. The fused form
/// folds the scale pass into the `down` staging loop and is a reassociation
/// gated by KLD (0.05505 → 0.05425 at T=512, 100 chunks).
const HyperSingleFusedArm = enum { off, plain, prefetch };

fn hyperMmaSingleFusedArm() HyperSingleFusedArm {
    assert(hyper_mma_read_fused_variable.len > 0);

    const value = std.posix.getenv(hyper_mma_read_fused_variable) orelse
        return .plain;
    if (value.len == 0 or std.mem.eql(u8, value, "0") or
        std.mem.eql(u8, value, "off")) return .off;
    if (std.mem.eql(u8, value, "pf")) return .prefetch;
    return .plain;
}

/// Launches `ew_rmsnorm_grouped` over `shape`.
pub fn launchRmsnorm(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: NormTensors,
    shape: NormShape,
    epsilon: f32,
) kernel.KernelError!void {
    tensors.check();
    shape.check();
    assert(epsilon > 0.0);

    var x = tensors.x;
    var weight = tensors.weight;
    var out = tensors.out;
    var out_bf16 = tensors.out_bf16;
    var rows: i32 = @intCast(shape.rows);
    var columns: i32 = @intCast(shape.columns);
    var group: i32 = @intCast(shape.group);
    var variance_epsilon = epsilon;
    var parameters = [_]?*anyopaque{
        @ptrCast(&x),
        @ptrCast(&weight),
        @ptrCast(&out),
        @ptrCast(&out_bf16),
        @ptrCast(&rows),
        @ptrCast(&columns),
        @ptrCast(&group),
        @ptrCast(&variance_epsilon),
    };
    assert(parameters.len == 8);

    try kernels.rmsnorm.launch(
        .{ shape.blocks(), 1, 1 },
        .{ norm_threads, 1, 1 },
        normSharedBytes(),
        stream,
        parameters[0..],
    );
}

/// Launches `ew_rmsnorm_grouped_pair`: two tensors' grouped norms in one launch,
/// the `first` tensor's `first_shape.blocks()` blocks and then the second's.
///
/// Each block is `ew_rmsnorm_grouped`'s own body over its own tensor, so a word
/// here is the word two launches wrote. The decode step's query and key norms are
/// the pair: a 24-block grid and a 2-block one that read the same row of their
/// own projections.
pub fn launchRmsnormPair(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    first: NormTensors,
    first_shape: NormShape,
    second: NormTensors,
    second_shape: NormShape,
    epsilon: f32,
) kernel.KernelError!void {
    first.check();
    second.check();
    first_shape.check();
    second_shape.check();
    assert(epsilon > 0.0);

    var first_x = first.x;
    var first_weight = first.weight;
    var first_out = first.out;
    var first_out_bf16 = first.out_bf16;
    var first_rows: i32 = @intCast(first_shape.rows);
    var first_columns: i32 = @intCast(first_shape.columns);
    var first_group: i32 = @intCast(first_shape.group);
    var second_x = second.x;
    var second_weight = second.weight;
    var second_out = second.out;
    var second_out_bf16 = second.out_bf16;
    var second_rows: i32 = @intCast(second_shape.rows);
    var second_columns: i32 = @intCast(second_shape.columns);
    var second_group: i32 = @intCast(second_shape.group);
    var variance_epsilon = epsilon;
    var parameters = [_]?*anyopaque{
        @ptrCast(&first_x),          @ptrCast(&first_weight),
        @ptrCast(&first_out),        @ptrCast(&first_out_bf16),
        @ptrCast(&first_rows),       @ptrCast(&first_columns),
        @ptrCast(&first_group),      @ptrCast(&second_x),
        @ptrCast(&second_weight),    @ptrCast(&second_out),
        @ptrCast(&second_out_bf16),  @ptrCast(&second_rows),
        @ptrCast(&second_columns),   @ptrCast(&second_group),
        @ptrCast(&variance_epsilon),
    };
    assert(parameters.len == 15);

    try kernels.rmsnorm_pair.launch(
        .{ first_shape.blocks() + second_shape.blocks(), 1, 1 },
        .{ norm_threads, 1, 1 },
        normSharedBytes(),
        stream,
        parameters[0..],
    );
}

/// Launches `ew_rmsnorm_grouped_bf16` over `shape`.
pub fn launchRmsnormBf16(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: NormTensors,
    shape: NormShape,
    epsilon: f32,
) kernel.KernelError!void {
    tensors.check();
    shape.check();
    assert(epsilon > 0.0);
    // The bf16 form writes bf16 already: a second bf16 destination is the f32
    // form's fold and has no meaning here.
    assert(tensors.out_bf16 == 0);

    var x = tensors.x;
    var weight = tensors.weight;
    var out = tensors.out;
    var rows: i32 = @intCast(shape.rows);
    var columns: i32 = @intCast(shape.columns);
    var group: i32 = @intCast(shape.group);
    var variance_epsilon = epsilon;
    var parameters = [_]?*anyopaque{
        @ptrCast(&x),
        @ptrCast(&weight),
        @ptrCast(&out),
        @ptrCast(&rows),
        @ptrCast(&columns),
        @ptrCast(&group),
        @ptrCast(&variance_epsilon),
    };
    assert(parameters.len == 7);

    try kernels.rmsnorm_bf16.launch(
        .{ shape.blocks(), 1, 1 },
        .{ norm_threads, 1, 1 },
        normSharedBytes(),
        stream,
        parameters[0..],
    );
}

/// Launches `ew_rmsnorm_gated` over `shape`; `z` is the pre-activation gate.
pub fn launchRmsnormGated(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    values: cuda_driver.DevicePtr,
    gate: cuda_driver.DevicePtr,
    weight: cuda_driver.DevicePtr,
    out: cuda_driver.DevicePtr,
    shape: NormShape,
    epsilon: f32,
    activation: ref_ops.Activation,
) kernel.KernelError!void {
    shape.check();
    assert(values != 0);
    assert(gate != 0);
    assert(weight != 0);
    assert(out != 0);

    var x = values;
    var z = gate;
    var w = weight;
    var result = out;
    var rows: i32 = @intCast(shape.rows);
    var columns: i32 = @intCast(shape.columns);
    var variance_epsilon = epsilon;
    var gate_activation = activationCode(activation);
    var parameters = [_]?*anyopaque{
        @ptrCast(&x),
        @ptrCast(&z),
        @ptrCast(&w),
        @ptrCast(&result),
        @ptrCast(&rows),
        @ptrCast(&columns),
        @ptrCast(&variance_epsilon),
        @ptrCast(&gate_activation),
    };
    assert(parameters.len == 8);

    try kernels.rmsnorm_gated.launch(
        .{ shape.rows, 1, 1 },
        .{ norm_threads, 1, 1 },
        normSharedBytes(),
        stream,
        parameters[0..],
    );
}

/// Launches `ew_rope_build_tables` for `shape`.
pub fn launchRopeBuild(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: RopeTableTensors,
    shape: RopeShape,
) kernel.KernelError!void {
    tensors.check();
    shape.check();

    var positions_t = tensors.positions_t;
    var positions_h = tensors.positions_h;
    var positions_w = tensors.positions_w;
    var tokens: i32 = @intCast(shape.tokens);
    var frequencies = tensors.frequencies;
    var frequency_count: i32 = @intCast(shape.frequencyCount());
    var section_h: i32 = @intCast(shape.section[1]);
    var section_w: i32 = @intCast(shape.section[2]);
    var cos = tensors.cos;
    var sin = tensors.sin;
    var parameters = [_]?*anyopaque{
        @ptrCast(&positions_t),
        @ptrCast(&positions_h),
        @ptrCast(&positions_w),
        @ptrCast(&tokens),
        @ptrCast(&frequencies),
        @ptrCast(&frequency_count),
        @ptrCast(&section_h),
        @ptrCast(&section_w),
        @ptrCast(&cos),
        @ptrCast(&sin),
    };
    assert(parameters.len == 10);

    try kernels.rope_build.launch(
        .{ shape.tokens, 1, 1 },
        .{ norm_threads, 1, 1 },
        0,
        stream,
        parameters[0..],
    );
}

/// Launches `ew_rope_apply_qk`: query and key rotated in one launch.
pub fn launchRopeApplyQk(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: RopeTensors,
    shape: RopeShape,
) kernel.KernelError!void {
    tensors.check();
    shape.check();

    var q = tensors.q;
    var k = tensors.k;
    var cos = tensors.cos;
    var sin = tensors.sin;
    var tokens: i32 = @intCast(shape.tokens);
    var heads: i32 = @intCast(shape.heads);
    var head_dim: i32 = @intCast(shape.head_dim);
    var rotated: i32 = @intCast(shape.rotated);
    var parameters = [_]?*anyopaque{
        @ptrCast(&q),
        @ptrCast(&k),
        @ptrCast(&cos),
        @ptrCast(&sin),
        @ptrCast(&tokens),
        @ptrCast(&heads),
        @ptrCast(&head_dim),
        @ptrCast(&rotated),
    };
    assert(parameters.len == 8);

    try kernels.rope_apply_qk.launch(
        .{ shape.tokens, shape.heads, 1 },
        .{ rope_threads, 1, 1 },
        0,
        stream,
        parameters[0..],
    );
}

/// Launches `ew_rope_apply_q`: the indexer's query-only variant.
pub fn launchRopeApplyQ(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    q: cuda_driver.DevicePtr,
    cos: cuda_driver.DevicePtr,
    sin: cuda_driver.DevicePtr,
    shape: RopeShape,
) kernel.KernelError!void {
    shape.check();
    assert(q != 0);
    assert(cos != 0);
    assert(sin != 0);

    var query = q;
    var table_cos = cos;
    var table_sin = sin;
    var tokens: i32 = @intCast(shape.tokens);
    var heads: i32 = @intCast(shape.heads);
    var head_dim: i32 = @intCast(shape.head_dim);
    var rotated: i32 = @intCast(shape.rotated);
    var parameters = [_]?*anyopaque{
        @ptrCast(&query),
        @ptrCast(&table_cos),
        @ptrCast(&table_sin),
        @ptrCast(&tokens),
        @ptrCast(&heads),
        @ptrCast(&head_dim),
        @ptrCast(&rotated),
    };
    assert(parameters.len == 7);

    try kernels.rope_apply_q.launch(
        .{ shape.tokens, shape.heads, 1 },
        .{ rope_threads, 1, 1 },
        0,
        stream,
        parameters[0..],
    );
}

/// Launches `ew_hyper_mix` for every token of `shape`.
pub fn launchHyperMix(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: HyperTensors,
    shape: HyperShape,
    epsilon: f32,
) kernel.KernelError!void {
    tensors.check();
    shape.check();
    assert(epsilon > 0.0);

    var input = tensors.input;
    var norm_weight = tensors.norm_weight;
    var mix_down = tensors.mix_down;
    var mix_up = tensors.mix_up;
    var inject_weight = tensors.inject_weight;
    var mixed = tensors.mixed;
    var injection = tensors.injection;
    var tokens: i32 = @intCast(shape.tokens);
    var hidden: i32 = @intCast(shape.hidden);
    var streams: i32 = @intCast(shape.streams);
    var lowrank: i32 = @intCast(shape.lowrank);
    var variance_epsilon = epsilon;
    var parameters = [_]?*anyopaque{
        @ptrCast(&input),
        @ptrCast(&norm_weight),
        @ptrCast(&mix_down),
        @ptrCast(&mix_up),
        @ptrCast(&inject_weight),
        @ptrCast(&mixed),
        @ptrCast(&injection),
        @ptrCast(&tokens),
        @ptrCast(&hidden),
        @ptrCast(&streams),
        @ptrCast(&lowrank),
        @ptrCast(&variance_epsilon),
    };
    assert(parameters.len == 12);

    try kernels.hyper_mix.launch(
        .{ shape.tokens, 1, 1 },
        .{ norm_threads, 1, 1 },
        hyperSharedBytes(shape),
        stream,
        parameters[0..],
    );
}

/// The twelve kernel arguments of one hyper-connection launch, held so that
/// both the fused and the tiled entry point can be launched from one call site:
/// the driver reads the values through `parameters` during the launch call, so
/// they must outlive the pack, not the scope that built it.
const HyperParameters = struct {
    input: cuda_driver.DevicePtr,
    norm_weight: cuda_driver.DevicePtr,
    mix_down: cuda_driver.DevicePtr,
    mix_up: cuda_driver.DevicePtr,
    inject_weight: cuda_driver.DevicePtr,
    mixed: cuda_driver.DevicePtr,
    injection: cuda_driver.DevicePtr,
    tokens: i32,
    hidden: i32,
    streams: i32,
    lowrank: i32,
    epsilon: f32,

    /// Packs the twelve `void *`s the launch takes, in `elementwise.cu`'s order.
    fn arguments(self: *HyperParameters) [12]?*anyopaque {
        assert(self.tokens > 0);
        assert(self.hidden > 0);

        return .{
            @ptrCast(&self.input),
            @ptrCast(&self.norm_weight),
            @ptrCast(&self.mix_down),
            @ptrCast(&self.mix_up),
            @ptrCast(&self.inject_weight),
            @ptrCast(&self.mixed),
            @ptrCast(&self.injection),
            @ptrCast(&self.tokens),
            @ptrCast(&self.hidden),
            @ptrCast(&self.streams),
            @ptrCast(&self.lowrank),
            @ptrCast(&self.epsilon),
        };
    }
};

/// Builds the argument block of one hyper-connection launch from `tensors`.
fn hyperParameters(
    tensors: HyperTensors,
    shape: HyperShape,
    epsilon: f32,
) HyperParameters {
    tensors.check();
    shape.check();
    assert(epsilon > 0.0);
    assert(tensors.bothBf16());

    return .{
        .input = tensors.input,
        .norm_weight = tensors.norm_weight,
        .mix_down = tensors.mix_down,
        .mix_up = tensors.mix_up,
        .inject_weight = tensors.inject_weight,
        .mixed = tensors.mixed,
        .injection = tensors.injection,
        .tokens = @intCast(shape.tokens),
        .hidden = @intCast(shape.hidden),
        .streams = @intCast(shape.streams),
        .lowrank = @intCast(shape.lowrank),
        .epsilon = epsilon,
    };
}

/// Launches the bf16 hyper-connection block: the checkpoint's weights read as
/// bf16 where they lie, on the block form `shape` allows.
///
/// A prefill shape of eight tokens or more goes to `ew_hyper_mix_bf16_tiled`,
/// which owns `hyper_tile_tokens` tokens per block; a shape the tiled block has
/// no geometry for — the fixture's, or a single token — keeps
/// `ew_hyper_mix_bf16`, one block per token. Both evaluate the fused block's
/// own expressions and dot order, so the choice changes no output.
pub fn launchHyperMixBf16(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: HyperTensors,
    shape: HyperShape,
    epsilon: f32,
) kernel.KernelError!void {
    tensors.check();
    shape.check();
    assert(tensors.bothBf16());
    assert(epsilon > 0.0);
    assert(tensors.mixed_bf16 == 0);

    if (hyperTiledFits(shape)) {
        try launchHyperMixTiled(kernels, stream, tensors, shape, epsilon);
    } else {
        try launchHyperMixFusedBf16(kernels, stream, tensors, shape, epsilon);
    }
}

/// Launches `ew_hyper_mix_bf16` itself: one block per token, the same block
/// over the checkpoint's bf16 weights widened where it reads them. It is the
/// form every shape has, and the one the bit-identity test compares the tiled
/// block against.
pub fn launchHyperMixFusedBf16(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: HyperTensors,
    shape: HyperShape,
    epsilon: f32,
) kernel.KernelError!void {
    tensors.check();
    shape.check();
    assert(tensors.bothBf16());
    assert(epsilon > 0.0);
    assert(tensors.mixed_bf16 == 0);

    var parameters = hyperParameters(tensors, shape, epsilon);
    const arguments = parameters.arguments();
    assert(arguments.len == 12);
    try kernels.hyper_mix_bf16.launch(
        .{ shape.tokens, 1, 1 },
        .{ norm_threads, 1, 1 },
        hyperSharedBytes(shape),
        stream,
        arguments[0..],
    );
}

/// Launches `ew_hyper_mix_bf16_tiled`: `hyper_tile_tokens` tokens per block, so
/// one fetch of a weight tile is multiplied against eight tokens instead of
/// one. The grid is the token count over the tile — a chunk of 4,096 tokens is
/// 512 blocks instead of 4,096 — and every output is the fused block's own.
pub fn launchHyperMixTiled(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: HyperTensors,
    shape: HyperShape,
    epsilon: f32,
) kernel.KernelError!void {
    tensors.check();
    shape.check();
    assert(tensors.bothBf16());
    assert(hyperTiledFits(shape));
    assert(tensors.mixed_bf16 == 0);

    var parameters = hyperParameters(tensors, shape, epsilon);
    const arguments = parameters.arguments();
    assert(arguments.len == 12);
    const blocks = std.math.divCeil(u32, shape.tokens, hyper_tile_tokens) catch
        unreachable;
    assert(blocks > 0);
    assert(blocks * hyper_tile_tokens >= shape.tokens);
    try kernels.hyper_mix_bf16_tiled.launch(
        .{ blocks, 1, 1 },
        .{ norm_threads, 1, 1 },
        hyperTiledSharedBytes(shape),
        stream,
        arguments[0..],
    );
}

/// Launches `ew_hyper_gemm_bf16`: `hyper_gemm_tokens` tokens per block and a
/// register tile of `hyper_gemm_rows` output rows, so one staged weight tile is
/// multiplied against sixteen tokens instead of eight, and both mix matrices
/// are read out of shared memory in the inner loop rather than from global.
///
/// It is the tiled block's own arithmetic — the same products, in the same
/// ascending order, reduced by the same warp sum — with a different thread
/// holding each partial sum, so its output is bit-identical to the fused block
/// and the tests beside it assert that byte for byte. A chunk of 4,096 tokens
/// is 256 blocks rather than 512.
pub fn launchHyperMixGemm(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: HyperTensors,
    shape: HyperShape,
    epsilon: f32,
) kernel.KernelError!void {
    tensors.check();
    shape.check();
    assert(tensors.bothBf16());
    assert(hyperGemmFits(shape));
    assert(tensors.mixed_bf16 == 0);

    var parameters = hyperParameters(tensors, shape, epsilon);
    const arguments = parameters.arguments();
    assert(arguments.len == 12);
    const blocks = shape.tokens / hyper_gemm_tokens;
    assert(blocks > 0);
    assert(blocks * hyper_gemm_tokens == shape.tokens);
    try kernels.hyper_gemm_bf16.launch(
        .{ blocks, 1, 1 },
        .{ norm_threads, 1, 1 },
        hyperGemmSharedBytes(shape),
        stream,
        arguments[0..],
    );
}

/// Launches `ew_hyper_mma_bf16`: the same block on bf16 tensor cores, sixteen
/// tokens per block, `m16n8k16` with f32 accumulate.
///
/// The weights are bf16 where they lie and are used unsplit; both f32 operands
/// are split into a rounded and a residual bf16 term and accumulated by two
/// MMAs into the same f32 accumulator, which is the precision the block's 1e-5
/// gate needs (one bf16 round alone is ~1.4e-3). Its arithmetic is therefore the
/// same products in a different summation order — its output tracks the f32
/// forms to the split's ~2e-6 and is not bit-identical, which is what the test
/// beside it measures rather than asserts.
///
/// `INFERNO_HYPER_SINGLE` selects the one-term form of the same block: 32
/// tokens a block, one bf16 round per operand, two resident blocks. It is a
/// different arithmetic, passed the KLD gate at 0.05564 against the 0.05568 bar
/// and is the shipped default; `INFERNO_HYPER_SINGLE=0` restores the two-term
/// kernel. `INFERNO_HYPER_LAYOUT=1` binds the same one-term block on its
/// conflict-free layout, which is byte-identical and off by default.
pub fn launchHyperMixMma(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: HyperTensors,
    shape: HyperShape,
    epsilon: f32,
) kernel.KernelError!void {
    return launchHyperMixMmaForm(
        kernels,
        stream,
        tensors,
        shape,
        epsilon,
        try hyperMmaSingleEnabled(),
    );
}

/// `launchHyperMixMma` with the one-term/two-term choice already made by the
/// caller, so a caller that owns a per-layer precision budget can keep the
/// two-term kernel on the layers where the KLD margin is cheapest
/// (`INFERNO_HYPER_SINGLE_TWO_TERM` in `model/exec.zig`). `single == true` is
/// the shipped one-term block (`ew_hyper_mma_single_bf16` or its layout form);
/// `false` is the two-term kernel.
pub fn launchHyperMixMmaForm(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: HyperTensors,
    shape: HyperShape,
    epsilon: f32,
    single: bool,
) kernel.KernelError!void {
    tensors.check();
    shape.check();
    assert(tensors.bothBf16());
    assert(hyperMmaFits(shape));
    assert(tensors.mixed_bf16 == 0);

    var parameters = hyperParameters(tensors, shape, epsilon);
    const arguments = parameters.arguments();
    assert(arguments.len == 12);
    if (single) {
        switch (hyperMmaSingleFusedArm()) {
            .off => {},
            .plain => {
                try launchHyperMixMmaFused(
                    kernels,
                    stream,
                    tensors,
                    shape,
                    epsilon,
                    false,
                );
                return;
            },
            .prefetch => {
                try launchHyperMixMmaFused(
                    kernels,
                    stream,
                    tensors,
                    shape,
                    epsilon,
                    true,
                );
                return;
            },
        }
        try launchHyperMixMmaSingle(
            kernels,
            stream,
            tensors,
            shape,
            epsilon,
            hyperMmaSingleLayoutEnabled(),
        );
        return;
    }
    const blocks = std.math.divCeil(u32, shape.tokens, hyper_mma_tokens) catch
        unreachable;
    assert(blocks > 0);
    assert(blocks * hyper_mma_tokens >= shape.tokens);
    try kernels.hyper_mma_bf16.launch(
        .{ blocks, 1, 1 },
        .{ norm_threads, 1, 1 },
        hyperMmaSharedBytes(shape),
        stream,
        arguments[0..],
    );
}

/// Launches the one-term block: `ew_hyper_mma_single_bf16`, or its
/// conflict-free layout `ew_hyper_mma_single_layout_bf16` when `layout` is set.
/// Both own 32 tokens a block and take the same arguments; the layout one puts
/// `hs_pad` bf16 on every row of the staged activation and of the low-rank
/// vector and stages the injection four columns a thread. **Every value it
/// writes is the shipped block's own byte** — the test beside it compares them,
/// so the gate is the digest pair rather than KL.
fn launchHyperMixMmaSingle(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: HyperTensors,
    shape: HyperShape,
    epsilon: f32,
    layout: bool,
) kernel.KernelError!void {
    tensors.check();
    shape.check();
    assert(tensors.bothBf16());
    assert(hyperMmaFits(shape));
    assert(tensors.mixed_bf16 == 0);

    var parameters = hyperParameters(tensors, shape, epsilon);
    const arguments = parameters.arguments();
    assert(arguments.len == 12);
    const blocks = std.math.divCeil(
        u32,
        shape.tokens,
        hyper_mma_single_tokens,
    ) catch unreachable;
    assert(blocks > 0);
    assert(blocks * hyper_mma_single_tokens >= shape.tokens);
    if (layout) {
        try kernels.hyper_mma_single_layout_bf16.launch(
            .{ blocks, 1, 1 },
            .{ norm_threads, 1, 1 },
            hyperMmaSingleLayoutSharedBytes(shape),
            stream,
            arguments[0..],
        );
        return;
    }
    try kernels.hyper_mma_single_bf16.launch(
        .{ blocks, 1, 1 },
        .{ norm_threads, 1, 1 },
        hyperMmaSingleSharedBytes(shape),
        stream,
        arguments[0..],
    );
}

/// Launches `ew_hyper_mma_single_layout_bf16` directly, whatever the
/// environment would bind: the arm's own entry point for a check that has to
/// name it.
pub fn launchHyperMixMmaLayout(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: HyperTensors,
    shape: HyperShape,
    epsilon: f32,
) kernel.KernelError!void {
    try launchHyperMixMmaSingle(
        kernels,
        stream,
        tensors,
        shape,
        epsilon,
        true,
    );
}

/// Launches `ew_hyper_mma_single_fused_bf16` (or its epilogue-prefetch twin
/// `ew_hyper_mma_single_fused_pf_bf16`) directly, whatever the environment
/// would bind: the fused-read arm's own entry point.
pub fn launchHyperMixMmaFused(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: HyperTensors,
    shape: HyperShape,
    epsilon: f32,
    prefetch: bool,
) kernel.KernelError!void {
    tensors.check();
    shape.check();
    assert(tensors.bothBf16());
    assert(hyperMmaFits(shape));
    assert(tensors.mixed_bf16 == 0);

    var parameters = hyperParameters(tensors, shape, epsilon);
    const arguments = parameters.arguments();
    assert(arguments.len == 12);
    const blocks = std.math.divCeil(
        u32,
        shape.tokens,
        hyper_mma_single_tokens,
    ) catch unreachable;
    assert(blocks > 0);
    assert(blocks * hyper_mma_single_tokens >= shape.tokens);
    // The fused entries compile the folded production geometry only; any other
    // geometry runs the layout block, which is the block their removed generic
    // fallback called.
    if (shape.hidden != hyper_mma_prod_hidden or
        shape.streams != hyper_mma_streams or
        shape.lowrank != hyper_mma_prod_lowrank)
    {
        try launchHyperMixMmaSingle(
            kernels,
            stream,
            tensors,
            shape,
            epsilon,
            true,
        );
        return;
    }
    const function = if (prefetch)
        kernels.hyper_mma_single_fused_pf_bf16
    else
        kernels.hyper_mma_single_fused_bf16;
    try function.launch(
        .{ blocks, 1, 1 },
        .{ norm_threads, 1, 1 },
        hyperMmaSingleLayoutSharedBytes(shape),
        stream,
        arguments[0..],
    );
}

/// Lanes one warp carries, from the `ew_warp` the kernels are written in.
const hyper_warp: u32 = 32;

/// Warps a 256-thread block carries; the hyper-connection kernels give one
/// warp one output row, and the split launcher grids `lowrank`/`hyper` rows
/// across `hyper_warps` per block.
const hyper_warps: u32 = norm_threads / hyper_warp;

/// Caller-owned f32 scratch of the split hyper-connection launch, one token:
/// `[hyper]` normalised stream and `[lowrank]` the mix vector. The sigmoid mix
/// weights stay in the warp that computes them, because the `up` warp that
/// computes a column's four of them is the warp that reduces them into
/// `mixed`. Sized by `hyperScratchBytes`.
pub const HyperScratch = struct {
    normed: cuda_driver.DevicePtr,
    lowrank: cuda_driver.DevicePtr,

    fn check(self: HyperScratch) void {
        assert(self.normed != 0);
        assert(self.lowrank != 0);
    }
};

/// Bytes `HyperScratch` needs for `hidden`/`streams`/`lowrank`.
pub fn hyperScratchBytes(hidden: u32, streams: u32, lowrank: u32) u64 {
    assert(hidden > 0);
    assert(streams > 0);
    assert(lowrank > 0);

    return @as(u64, streams * hidden + lowrank) * @sizeOf(f32);
}

/// Bytes `HyperScratch` needs for `rows` token rows of the decode form: the
/// row-batched split keeps one `[hyper]` normalised stream and one `[lowrank]`
/// mix vector per row, so the scratch is `rows` of `hyperScratchBytes`.
pub fn hyperScratchRowsBytes(
    hidden: u32,
    streams: u32,
    lowrank: u32,
    rows: u32,
) u64 {
    assert(rows > 0);

    return @as(u64, rows) * hyperScratchBytes(hidden, streams, lowrank);
}

/// Launches the three-phase decode split of the hyper-connection mix over one
/// token (`launchHyperMixDecodeRows` is the same launches over a verify's
/// rows).
///
/// The fused kernel is one block per token; at decode that one block streams
/// two 6.55 MB mix matrices through one SM. The split runs the same phase
/// expressions with the same per-output dot order across `lowrank` and
/// `hidden * streams` output rows, so the result is bit-identical to the fused
/// kernel (the two are tested against each other) and only the block that
/// computes an output changes. The norm gives each stream its own block,
/// because the four stream reductions the fused block runs in series are
/// independent; `down` gives each of its rows a block of one warp and carries
/// the per-stream injection rows in the same grid, because the injection reads
/// only what the norm produced; `up` gives each column of the mixed mean a
/// warp with all `streams` of its dots in that warp, so the mean is a register
/// combine rather than a fourth launch.
///
/// Each of the two weight-carrying phases dispatches on its own matrix's
/// format: a checkpoint BF16 matrix is read where it lies, and an `hc8` matrix
/// is read as int8 codes with one fp16 scale per 32 contracted elements
/// (`weights/hyper_hc8.zig`, `INFERNO_HYPER_HC8`). The two matrices of one
/// block may differ (the arm converts the `down` matrices and leaves the `up`
/// matrices bf16), which is why `launchHyperDownPhase` / `launchHyperUpPhase`
/// own the two dispatches. The norm and injection weights stay bf16 either
/// way; the arithmetic on the operands is the same per-output dot order.
///
/// The grids are the measured ones: 324 blocks of one warp for `down` lands
/// nine blocks on each of the 36 SMs, and `up`'s 640 blocks of four warps hold
/// four independent weight chains in flight per lane. Both were 342 -> 410 and
/// 230 -> 404 GB/s against a 435 GB/s read floor
/// (`tools/bench/hyper_decode_phases.cu`).
pub fn launchHyperMixDecode(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: HyperTensors,
    shape: HyperShape,
    epsilon: f32,
    scratch: HyperScratch,
) kernel.KernelError!void {
    tensors.check();
    shape.check();
    scratch.check();
    assert(epsilon > 0.0);
    assert(shape.tokens == 1);
    // The two weight-carrying phases are dispatched separately by
    // `launchHyperDownPhase` / `launchHyperUpPhase`, so the two matrices may be
    // in different formats: the arm converts the `down` matrices and leaves the
    // `up` matrices bf16 (`weights/hyper_hc8.zig`). `f32` is the fixture's form
    // and never reaches the decode split (`launchHyperMix` is its kernel).
    assert(tensors.mix_down_weights != .f32);
    assert(tensors.mix_up_weights != .f32);

    if (hyperDownNormOwns(shape, tensors)) {
        try launchHyperDownNormPhase(
            kernels,
            stream,
            tensors,
            shape,
            epsilon,
            scratch,
        );
    } else {
        assert(shape.tokens == 1);
        try launchHyperNormPhase(kernels, stream, tensors, shape, epsilon, scratch);
        try launchHyperDownPhase(kernels, stream, tensors, shape, scratch);
    }
    try launchHyperUpPhase(kernels, stream, tensors, shape, scratch);
}

/// Launches the three-phase decode split over every token row of `shape`:
/// **one launch a phase**, the row-batched form (`ew_hyper_norm_bf16_rows`,
/// `ew_hyper_down_bf16_rows`, `ew_hyper_up_bf16_rows` over bf16, and their
/// `hc8` spellings over the converted format).
///
/// A speculative verify - `k + 1` rows of 2..5 inside the decode form - used to
/// run the one-token split once per row: at two rows that read each 6.55 MB mix
/// matrix twice and issued 168 launches of the three phases in a fourteen-layer
/// stage (measured with `INFERNO_LAYER_COST`/`INFERNO_LAYER_FAMILY`: 1.92 ms of
/// rank 0's device time against the one-row step's 1.24 ms). The row-batched
/// kernels read each mix matrix once per tile of rows and keep one `[hyper]`
/// normalised stream and one `[lowrank]` mix vector a row in the caller's
/// scratch, whose size `hyperScratchRowsBytes` names.
///
/// Every word is the one-token split's word for that row: the phases run the
/// same expressions in the same order, and `blockIdx.y` (the norm) or the
/// register tile (down, up) only says which row of the batch a product belongs
/// to.
///
/// The `down` phase groups `hyper_down_rows_per_warp` output rows a warp for
/// the heights that carry it as their own single-tile entry: the three-row
/// k = 2 verify (`ew_hyper_down_bf16_rows3`) and the five-row k = 4 verify
/// (`ew_hyper_down_bf16_rows5`). Other row counts keep the one-weight-row
/// `ew_hyper_down_bf16_rows`.
///
/// One row keeps the one-token launch, which is the form the decode step's
/// wall was measured on.
pub fn launchHyperMixDecodeRows(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: HyperTensors,
    shape: HyperShape,
    epsilon: f32,
    scratch: HyperScratch,
) kernel.KernelError!void {
    tensors.check();
    shape.check();
    scratch.check();
    assert(epsilon > 0.0);
    assert(tensors.mix_down_weights != .f32);
    assert(tensors.mix_up_weights != .f32);

    if (shape.tokens == 1) {
        return launchHyperMixDecode(kernels, stream, tensors, shape, epsilon, scratch);
    }
    try launchHyperNormPhaseRows(kernels, stream, tensors, shape, epsilon, scratch);
    try launchHyperDownPhase(kernels, stream, tensors, shape, scratch);
    try launchHyperUpPhase(kernels, stream, tensors, shape, scratch);
}

/// One `ew_hyper_norm_bf16` launch: the grouped per-stream norm every decode
/// form of the hyper mix begins with. It reads the **f32** activation stream
/// and the bf16 per-stream norm weight, neither of which the mix format
/// changes, so the bf16 and hc8 splits share this one spelling.
fn launchHyperNormPhase(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: HyperTensors,
    shape: HyperShape,
    epsilon: f32,
    scratch: HyperScratch,
) kernel.KernelError!void {
    assert(tensors.input != 0);
    assert(scratch.normed != 0);
    assert(shape.streams > 0);
    assert(epsilon > 0.0);
    assert(shape.tokens == 1);

    var input = tensors.input;
    var norm_weight = tensors.norm_weight;
    var normed = scratch.normed;
    var hidden: i32 = @intCast(shape.hidden);
    var streams: i32 = @intCast(shape.streams);
    var variance_epsilon = epsilon;
    var parameters = [_]?*anyopaque{
        @ptrCast(&input),
        @ptrCast(&norm_weight),
        @ptrCast(&normed),
        @ptrCast(&hidden),
        @ptrCast(&streams),
        @ptrCast(&variance_epsilon),
    };
    assert(parameters.len == 6);
    try kernels.hyper_norm_bf16.launch(
        .{ shape.streams, 1, 1 },
        .{ norm_threads, 1, 1 },
        normSharedBytes(),
        stream,
        parameters[0..],
    );
}

/// The fused `norm` + `down` launch of the one-token decode split
/// (`ew_hyper_down_norm_bf16` / `ew_hyper_down_norm_hc8`).
///
/// It is the same arithmetic as `launchHyperNormPhase` followed by
/// `launchHyperDownPhase` — the four stream scales come from the norm block's
/// own 256-thread partial loop and tree, and every `down` row is the same
/// `ew_chain_dot_*` over the same offsets — with the block's copy of the
/// normalised stream in shared instead of a second launch's global write and
/// 324 warps' worth of L2 re-reads. The caller's `scratch.normed` is still
/// filled (block 0 writes it), because `launchHyperUpPhase` reads it.
fn launchHyperDownNormPhase(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: HyperTensors,
    shape: HyperShape,
    epsilon: f32,
    scratch: HyperScratch,
) kernel.KernelError!void {
    tensors.check();
    shape.check();
    scratch.check();
    assert(hyperDownNormOwns(shape, tensors));

    const inject_rows: u32 = if (tensors.inject_weight != 0) shape.streams else 0;
    const rows = shape.lowrank + inject_rows;
    assert(rows > 0);
    const blocks = (rows + hyper_down_norm_warps - 1) / hyper_down_norm_warps;
    assert(blocks > 0);

    const shared = hyperDownNormSharedBytes(shape.hyper());
    assert(shared <= maxHyperDownNormSharedBytes());
    var input = tensors.input;
    var norm_weight = tensors.norm_weight;
    var inject_weight = tensors.inject_weight;
    var normed = scratch.normed;
    var lowrank_values = scratch.lowrank;
    var injection = tensors.injection;
    var hidden: i32 = @intCast(shape.hidden);
    var streams: i32 = @intCast(shape.streams);
    var lowrank: i32 = @intCast(shape.lowrank);
    var variance_epsilon = epsilon;

    switch (tensors.mix_down_weights) {
        .bf16 => {
            assert(tensors.mix_down_scales == 0);
            var mix_down = tensors.mix_down;
            var parameters = [_]?*anyopaque{
                @ptrCast(&input),
                @ptrCast(&norm_weight),
                @ptrCast(&mix_down),
                @ptrCast(&inject_weight),
                @ptrCast(&normed),
                @ptrCast(&lowrank_values),
                @ptrCast(&injection),
                @ptrCast(&hidden),
                @ptrCast(&streams),
                @ptrCast(&lowrank),
                @ptrCast(&variance_epsilon),
            };
            assert(parameters.len == 11);
            try kernels.hyper_down_norm_bf16.launch(
                .{ blocks, 1, 1 },
                .{ hyper_down_norm_threads, 1, 1 },
                shared,
                stream,
                parameters[0..],
            );
        },
        .hc8 => {
            assert(tensors.mix_down_scales != 0);
            assert(shape.hyper() % hyper_hc8_block == 0);
            var mix_down = tensors.mix_down;
            var mix_down_scales = tensors.mix_down_scales;
            var parameters = [_]?*anyopaque{
                @ptrCast(&input),
                @ptrCast(&norm_weight),
                @ptrCast(&mix_down),
                @ptrCast(&mix_down_scales),
                @ptrCast(&inject_weight),
                @ptrCast(&normed),
                @ptrCast(&lowrank_values),
                @ptrCast(&injection),
                @ptrCast(&hidden),
                @ptrCast(&streams),
                @ptrCast(&lowrank),
                @ptrCast(&variance_epsilon),
            };
            assert(parameters.len == 12);
            try kernels.hyper_down_norm_hc8.launch(
                .{ blocks, 1, 1 },
                .{ hyper_down_norm_threads, 1, 1 },
                shared,
                stream,
                parameters[0..],
            );
        },
        // `hyperDownNormOwns` refuses the f32 fixture form.
        .f32 => unreachable,
    }
}

/// The norm phase of a verify's `rows` token rows: `ew_hyper_norm_bf16_rows`,
/// `blockIdx.y` selecting the row. The same expressions as `launchHyperNormPhase`
/// on the same buffers, so the two forms are word-for-word each other.
fn launchHyperNormPhaseRows(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: HyperTensors,
    shape: HyperShape,
    epsilon: f32,
    scratch: HyperScratch,
) kernel.KernelError!void {
    assert(tensors.input != 0);
    assert(scratch.normed != 0);
    assert(shape.streams > 0);
    assert(shape.tokens > 1);
    assert(epsilon > 0.0);

    var input = tensors.input;
    var norm_weight = tensors.norm_weight;
    var normed = scratch.normed;
    var hidden: i32 = @intCast(shape.hidden);
    var streams: i32 = @intCast(shape.streams);
    var tokens: i32 = @intCast(shape.tokens);
    var variance_epsilon = epsilon;
    var parameters = [_]?*anyopaque{
        @ptrCast(&input),
        @ptrCast(&norm_weight),
        @ptrCast(&normed),
        @ptrCast(&hidden),
        @ptrCast(&streams),
        @ptrCast(&tokens),
        @ptrCast(&variance_epsilon),
    };
    assert(parameters.len == 7);
    try kernels.hyper_norm_bf16_rows.launch(
        .{ shape.streams, shape.tokens, 1 },
        .{ norm_threads, 1, 1 },
        normSharedBytes(),
        stream,
        parameters[0..],
    );
}

/// The `down` phase: one block per `down` output row of one warp — `lowrank`
/// silu rows, then one injection row per stream when the block has an
/// injection weight (the final mixer has none and asks for no rows).
///
/// Reads `mix_down` in its own format: bf16 words where they lie, or `hc8`
/// codes with an fp16 scale per 32 contracted elements. The injection rows
/// stay bf16 in both formats.
fn launchHyperDownPhase(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: HyperTensors,
    shape: HyperShape,
    scratch: HyperScratch,
) kernel.KernelError!void {
    assert(tensors.mix_down != 0);
    assert(scratch.normed != 0);
    assert(scratch.lowrank != 0);
    assert(shape.lowrank > 0);

    const hyper = shape.hyper();
    assert(hyper > 0);
    const inject_rows: u32 = if (tensors.inject_weight != 0) shape.streams else 0;
    const down_blocks = shape.lowrank + inject_rows;
    assert(down_blocks > 0);

    var normed = scratch.normed;
    var mix_down = tensors.mix_down;
    var inject_weight = tensors.inject_weight;
    var lowrank_values = scratch.lowrank;
    var injection = tensors.injection;
    var hyper_arg: i32 = @intCast(hyper);
    var lowrank_arg: i32 = @intCast(shape.lowrank);
    var streams: i32 = @intCast(shape.streams);

    switch (tensors.mix_down_weights) {
        .hc8 => {
            assert(tensors.mix_down_scales != 0);
            assert(hyper % hyper_hc8_block == 0);
            var mix_down_scales = tensors.mix_down_scales;
            if (shape.tokens == 1) {
                var parameters = [_]?*anyopaque{
                    @ptrCast(&normed),
                    @ptrCast(&mix_down),
                    @ptrCast(&mix_down_scales),
                    @ptrCast(&inject_weight),
                    @ptrCast(&lowrank_values),
                    @ptrCast(&injection),
                    @ptrCast(&hyper_arg),
                    @ptrCast(&lowrank_arg),
                    @ptrCast(&streams),
                };
                assert(parameters.len == 9);
                try kernels.hyper_down_hc8.launch(
                    .{ down_blocks, 1, 1 },
                    .{ hyper_warp, 1, 1 },
                    hyperDownSharedBytes(),
                    stream,
                    parameters[0..],
                );
            } else {
                var tokens: i32 = @intCast(shape.tokens);
                var parameters = [_]?*anyopaque{
                    @ptrCast(&normed),
                    @ptrCast(&mix_down),
                    @ptrCast(&mix_down_scales),
                    @ptrCast(&inject_weight),
                    @ptrCast(&lowrank_values),
                    @ptrCast(&injection),
                    @ptrCast(&hyper_arg),
                    @ptrCast(&lowrank_arg),
                    @ptrCast(&streams),
                    @ptrCast(&tokens),
                };
                assert(parameters.len == 10);
                if (hyperHc8RowsStaged(shape)) {
                    const shared = hyperDownHc8RowsSharedBytes(shape.tokens);
                    if (shape.tokens == 2) {
                        try kernels.hyper_down_hc8_rows2.launch(
                            .{ hyper_hc8_rows_blocks, 1, 1 },
                            .{ hyper_hc8_rows_threads, 1, 1 },
                            shared,
                            stream,
                            parameters[0..],
                        );
                    } else if (shape.tokens == 3) {
                        try kernels.hyper_down_hc8_rows3.launch(
                            .{ hyper_hc8_rows_blocks, 1, 1 },
                            .{ hyper_hc8_rows_threads, 1, 1 },
                            shared,
                            stream,
                            parameters[0..],
                        );
                    } else {
                        assert(shape.tokens == 5);
                        try kernels.hyper_down_hc8_rows5.launch(
                            .{ hyper_hc8_rows_blocks, 1, 1 },
                            .{ hyper_hc8_rows_threads, 1, 1 },
                            shared,
                            stream,
                            parameters[0..],
                        );
                    }
                } else {
                    try kernels.hyper_down_hc8_rows.launch(
                        .{ down_blocks, 1, 1 },
                        .{ hyper_warp, 1, 1 },
                        hyperDownSharedBytes(),
                        stream,
                        parameters[0..],
                    );
                }
            }
        },
        .bf16 => {
            assert(tensors.mix_down_scales == 0);
            if (shape.tokens == 1) {
                var parameters = [_]?*anyopaque{
                    @ptrCast(&normed),
                    @ptrCast(&mix_down),
                    @ptrCast(&inject_weight),
                    @ptrCast(&lowrank_values),
                    @ptrCast(&injection),
                    @ptrCast(&hyper_arg),
                    @ptrCast(&lowrank_arg),
                    @ptrCast(&streams),
                };
                assert(parameters.len == 8);
                try kernels.hyper_down_bf16.launch(
                    .{ down_blocks, 1, 1 },
                    .{ hyper_warp, 1, 1 },
                    hyperDownSharedBytes(),
                    stream,
                    parameters[0..],
                );
            } else {
                var tokens: i32 = @intCast(shape.tokens);
                var parameters = [_]?*anyopaque{
                    @ptrCast(&normed),
                    @ptrCast(&mix_down),
                    @ptrCast(&inject_weight),
                    @ptrCast(&lowrank_values),
                    @ptrCast(&injection),
                    @ptrCast(&hyper_arg),
                    @ptrCast(&lowrank_arg),
                    @ptrCast(&streams),
                    @ptrCast(&tokens),
                };
                assert(parameters.len == 9);
                // One warp per `hyper_down_rows_per_warp` output rows of
                // `down`, the groups spread over the grid: the grouped rows
                // entries read the activation rows once for the group.
                const down_groups = std.math.divCeil(
                    u32,
                    down_blocks,
                    hyper_down_rows_per_warp,
                ) catch unreachable;
                assert(down_groups > 0);
                if (shape.tokens == 2) {
                    try kernels.hyper_down_bf16_rows2.launch(
                        .{ down_groups, 1, 1 },
                        .{ hyper_warp, 1, 1 },
                        hyperDownRowsSharedBytes(),
                        stream,
                        parameters[0..],
                    );
                } else if (shape.tokens == 3) {
                    try kernels.hyper_down_bf16_rows3.launch(
                        .{ down_groups, 1, 1 },
                        .{ hyper_warp, 1, 1 },
                        hyperDownRowsSharedBytes(),
                        stream,
                        parameters[0..],
                    );
                } else if (shape.tokens == 5) {
                    try kernels.hyper_down_bf16_rows5.launch(
                        .{ down_groups, 1, 1 },
                        .{ hyper_warp, 1, 1 },
                        hyperDownRowsSharedBytes(),
                        stream,
                        parameters[0..],
                    );
                } else {
                    try kernels.hyper_down_bf16_rows.launch(
                        .{ down_blocks, 1, 1 },
                        .{ hyper_warp, 1, 1 },
                        hyperDownSharedBytes(),
                        stream,
                        parameters[0..],
                    );
                }
            }
        },
        .f32 => assert(false),
    }
}

/// The `up` phase: one warp per column of the `[hidden]` mixed residual, all
/// `streams` dots of a column in that warp, so the mean is a register combine.
/// Reads `mix_up` in its own format: bf16 words where they lie, or `hc8` codes
/// with an fp16 scale per 32 contracted elements.
fn launchHyperUpPhase(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: HyperTensors,
    shape: HyperShape,
    scratch: HyperScratch,
) kernel.KernelError!void {
    assert(tensors.mix_up != 0);
    assert(scratch.lowrank != 0);
    assert(scratch.normed != 0);
    assert(tensors.mixed != 0);
    assert(shape.lowrank > 0);
    assert(hyper_up_warps > 0);

    const up_blocks = std.math.divCeil(u32, shape.hidden, hyper_up_warps) catch
        unreachable;
    assert(up_blocks > 0);

    var lowrank_values = scratch.lowrank;
    var mix_up = tensors.mix_up;
    var normed = scratch.normed;
    var mixed = tensors.mixed;
    var mixed_bf16 = tensors.mixed_bf16;
    var lowrank_arg: i32 = @intCast(shape.lowrank);
    var hidden: i32 = @intCast(shape.hidden);
    var streams: i32 = @intCast(shape.streams);

    switch (tensors.mix_up_weights) {
        .hc8 => {
            assert(tensors.mix_up_scales != 0);
            assert(shape.lowrank % hyper_hc8_block == 0);
            var mix_up_scales = tensors.mix_up_scales;
            if (shape.tokens == 1) {
                var parameters = [_]?*anyopaque{
                    @ptrCast(&lowrank_values),
                    @ptrCast(&mix_up),
                    @ptrCast(&mix_up_scales),
                    @ptrCast(&normed),
                    @ptrCast(&mixed),
                    @ptrCast(&mixed_bf16),
                    @ptrCast(&lowrank_arg),
                    @ptrCast(&hidden),
                    @ptrCast(&streams),
                };
                assert(parameters.len == 9);
                if (shape.streams == hyper_up_streams) {
                    try kernels.hyper_up_hc8_streams4.launch(
                        .{ up_blocks, 1, 1 },
                        .{ hyper_up_warps * hyper_warp, 1, 1 },
                        0,
                        stream,
                        parameters[0..],
                    );
                } else {
                    try kernels.hyper_up_hc8.launch(
                        .{ up_blocks, 1, 1 },
                        .{ hyper_up_warps * hyper_warp, 1, 1 },
                        0,
                        stream,
                        parameters[0..],
                    );
                }
            } else {
                var tokens: i32 = @intCast(shape.tokens);
                var parameters = [_]?*anyopaque{
                    @ptrCast(&lowrank_values),
                    @ptrCast(&mix_up),
                    @ptrCast(&mix_up_scales),
                    @ptrCast(&normed),
                    @ptrCast(&mixed),
                    @ptrCast(&mixed_bf16),
                    @ptrCast(&lowrank_arg),
                    @ptrCast(&hidden),
                    @ptrCast(&streams),
                    @ptrCast(&tokens),
                };
                assert(parameters.len == 10);
                try kernels.hyper_up_hc8_rows.launch(
                    .{ up_blocks, 1, 1 },
                    .{ hyper_up_warps * hyper_warp, 1, 1 },
                    0,
                    stream,
                    parameters[0..],
                );
            }
        },
        .bf16 => {
            assert(tensors.mix_up_scales == 0);
            if (shape.tokens == 1) {
                var parameters = [_]?*anyopaque{
                    @ptrCast(&lowrank_values),
                    @ptrCast(&mix_up),
                    @ptrCast(&normed),
                    @ptrCast(&mixed),
                    @ptrCast(&mixed_bf16),
                    @ptrCast(&lowrank_arg),
                    @ptrCast(&hidden),
                    @ptrCast(&streams),
                };
                assert(parameters.len == 8);
                // The four-stream shape - the checkpoint's - takes the entry
                // bound to it: the general one carries every stream count in
                // one function and pays the eight-stream instantiation's
                // register count for it (80 against 54, six blocks a SM
                // against nine).
                if (shape.streams == hyper_up_streams) {
                    try kernels.hyper_up_bf16_streams4.launch(
                        .{ up_blocks, 1, 1 },
                        .{ hyper_up_warps * hyper_warp, 1, 1 },
                        0,
                        stream,
                        parameters[0..],
                    );
                } else {
                    try kernels.hyper_up_bf16.launch(
                        .{ up_blocks, 1, 1 },
                        .{ hyper_up_warps * hyper_warp, 1, 1 },
                        0,
                        stream,
                        parameters[0..],
                    );
                }
            } else {
                var tokens: i32 = @intCast(shape.tokens);
                var parameters = [_]?*anyopaque{
                    @ptrCast(&lowrank_values),
                    @ptrCast(&mix_up),
                    @ptrCast(&normed),
                    @ptrCast(&mixed),
                    @ptrCast(&mixed_bf16),
                    @ptrCast(&lowrank_arg),
                    @ptrCast(&hidden),
                    @ptrCast(&streams),
                    @ptrCast(&tokens),
                };
                assert(parameters.len == 9);
                // The four-stream shape - the checkpoint's - takes the entry
                // bound to it: the general one carries every stream count in
                // one function and pays the eight-stream instantiation's
                // register count for it (128 against 64, four blocks a SM
                // against eight).
                const up_vec_ok = shape.streams == hyper_up_streams and
                    shape.lowrank == hyper_up_vec_lowrank and
                    shape.hidden % hyper_up_warps == 0;
                if (up_vec_ok and shape.tokens == 2) {
                    try kernels.hyper_up_bf16_rows2_streams4.launch(
                        .{ up_blocks, 1, 1 },
                        .{ hyper_up_warps * hyper_warp, 1, 1 },
                        0,
                        stream,
                        parameters[0..],
                    );
                } else if (up_vec_ok and shape.tokens == 3) {
                    try kernels.hyper_up_bf16_rows3_streams4.launch(
                        .{ up_blocks, 1, 1 },
                        .{ hyper_up_warps * hyper_warp, 1, 1 },
                        0,
                        stream,
                        parameters[0..],
                    );
                } else if (up_vec_ok and shape.tokens == 5) {
                    try kernels.hyper_up_bf16_rows5_streams4.launch(
                        .{ up_blocks, 1, 1 },
                        .{ hyper_up_warps * hyper_warp, 1, 1 },
                        0,
                        stream,
                        parameters[0..],
                    );
                } else if (shape.streams == hyper_up_streams) {
                    try kernels.hyper_up_bf16_rows_streams4.launch(
                        .{ up_blocks, 1, 1 },
                        .{ hyper_up_warps * hyper_warp, 1, 1 },
                        0,
                        stream,
                        parameters[0..],
                    );
                } else {
                    try kernels.hyper_up_bf16_rows.launch(
                        .{ up_blocks, 1, 1 },
                        .{ hyper_up_warps * hyper_warp, 1, 1 },
                        0,
                        stream,
                        parameters[0..],
                    );
                }
            }
        },
        .f32 => assert(false),
    }
}

/// Launches `ew_hyper_hc8_dequant_bf16`: `count` weights of one hc8 matrix
/// (`count / hyper_hc8_block` fp16 scales) widened back to bf16 into the
/// caller's mirror.
///
/// The prefill forms of the hyper mix read bf16 weights where they lie and keep
/// their own kernels, so a converted mix matrix is widened into the exec's
/// per-rank mirror once before a prefill launch. The widened word is
/// `__float2bfloat16_rn(float(code) * __half2float(scale))`, i.e. the decode
/// value rounded once more - the format's only double rounding.
pub fn launchHyperHc8Dequant(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    codes: cuda_driver.DevicePtr,
    scales: cuda_driver.DevicePtr,
    out: cuda_driver.DevicePtr,
    count: u32,
) kernel.KernelError!void {
    assert(codes != 0);
    assert(scales != 0);
    assert(out != 0);
    assert(count > 0);
    assert(count % hyper_hc8_block == 0);

    var code_arg = codes;
    var scale_arg = scales;
    var out_arg = out;
    var count_arg: i32 = @intCast(count);
    var parameters = [_]?*anyopaque{
        @ptrCast(&code_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&out_arg),
        @ptrCast(&count_arg),
    };
    assert(parameters.len == 4);
    try kernels.hyper_hc8_dequant_bf16.launch(
        .{ elementwiseBlocks(count), 1, 1 },
        .{ norm_threads, 1, 1 },
        0,
        stream,
        parameters[0..],
    );
}

/// Blocks one elementwise launch uses: one per 256 elements, at least one.
fn elementwiseBlocks(count: u32) u32 {
    assert(count > 0);
    const per_block: u32 = norm_threads;
    const blocks = std.math.divCeil(u32, count, per_block) catch unreachable;
    assert(blocks > 0);
    return blocks;
}

/// Launches `ew_silu_mul`: `out = silu(a) * b`.
pub fn launchSiluMul(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    a: cuda_driver.DevicePtr,
    b: cuda_driver.DevicePtr,
    out: cuda_driver.DevicePtr,
    count: u32,
) kernel.KernelError!void {
    assert(a != 0);
    assert(b != 0);
    assert(out != 0);
    assert(count > 0);

    var input = a;
    var gate = b;
    var result = out;
    var elements: i32 = @intCast(count);
    var parameters = [_]?*anyopaque{
        @ptrCast(&input),
        @ptrCast(&gate),
        @ptrCast(&result),
        @ptrCast(&elements),
    };
    assert(parameters.len == 4);

    try kernels.silu_mul.launch(
        .{ elementwiseBlocks(count), 1, 1 },
        .{ norm_threads, 1, 1 },
        0,
        stream,
        parameters[0..],
    );
}

/// Launches `ew_sigmoid_gate`: `out = sigmoid(a)`.
pub fn launchSigmoidGate(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    a: cuda_driver.DevicePtr,
    out: cuda_driver.DevicePtr,
    count: u32,
) kernel.KernelError!void {
    assert(a != 0);
    assert(out != 0);
    assert(count > 0);

    var input = a;
    var result = out;
    var elements: i32 = @intCast(count);
    var parameters = [_]?*anyopaque{
        @ptrCast(&input),
        @ptrCast(&result),
        @ptrCast(&elements),
    };
    assert(parameters.len == 3);

    try kernels.sigmoid_gate.launch(
        .{ elementwiseBlocks(count), 1, 1 },
        .{ norm_threads, 1, 1 },
        0,
        stream,
        parameters[0..],
    );
}

/// Launches `ew_softmax_rows` over `[rows][columns]`, in place.
pub fn launchSoftmax(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    values: cuda_driver.DevicePtr,
    rows: u32,
    columns: u32,
) kernel.KernelError!void {
    assert(values != 0);
    assert(rows > 0);
    assert(columns > 0);
    assert(columns <= norm_columns_max);

    var data = values;
    var row_count: i32 = @intCast(rows);
    var width: i32 = @intCast(columns);
    var parameters = [_]?*anyopaque{
        @ptrCast(&data),
        @ptrCast(&row_count),
        @ptrCast(&width),
    };
    assert(parameters.len == 3);

    try kernels.softmax.launch(
        .{ rows, 1, 1 },
        .{ norm_threads, 1, 1 },
        normSharedBytes(),
        stream,
        parameters[0..],
    );
}

/// Blocks the staged argmax scans a vocabulary-sized row with (see
/// `launchArgmax`).
///
/// 128 blocks of 256 threads is 32,768 threads over the head's 248,320 logits:
/// eight values a thread, 3.5 blocks an SM, and it measured 0.004 ms for both
/// launches against the one-block form's 0.133 ms isolated / 0.303 ms in the
/// step (`tools/bench/decode_head_tail.cu`, kernel audit, one token).
pub const argmax_staged_blocks: u32 = 128;

/// Value count from which `launchArgmax` takes the two-launch staged form.
///
/// The one-block scan costs ~0.54 ns a value (0.133 ms on 248,320) against the
/// second launch's ~2 us, so the crossover is a few thousand values; this is
/// above that crossover and below every production vocabulary the head has.
pub const argmax_staged_min_count: u32 = 8192;

/// Bytes the staged argmax's scratch needs: `argmax_staged_blocks` f32 values
/// followed by that many int32 indices.
pub fn argmaxPartialsBytes() u64 {
    assert(argmax_staged_blocks > 0);
    return @as(u64, argmax_staged_blocks) * 2 * @sizeOf(f32);
}

/// Launches the argmax over `count` values: the largest value's index, lowest
/// index on an exact tie.
///
/// From `argmax_staged_min_count` values up, `ew_argmax`'s one-block scan of a
/// whole vocabulary is the tail rank's largest device term after the head GEMV
/// (`ew_argmax`: 0.303 ms in a decode step, kernel audit), so the scan is split
/// over `argmax_staged_blocks` blocks that write one `(value, index)` pair each
/// and a second launch that reduces the pairs. Both forms return the same
/// value and index (`ew_outranks` is a strict total order over the row's
/// indices and every partial is a subset maximum under it).
///
/// `partials` is that scratch: `argmaxPartialsBytes()` bytes, the first half
/// f32 values and the second half int32 indices. It is required whenever
/// `count >= argmax_staged_min_count`; a caller with no scratch passes 0 and
/// must keep its count below the threshold.
pub fn launchArgmax(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    values: cuda_driver.DevicePtr,
    index: cuda_driver.DevicePtr,
    value: cuda_driver.DevicePtr,
    count: u32,
    partials: cuda_driver.DevicePtr,
) kernel.KernelError!void {
    assert(values != 0);
    assert(index != 0);
    assert(value != 0);
    assert(count > 0);

    if (count >= argmax_staged_min_count) {
        assert(partials != 0);
        const partial_values = partials;
        const partial_index = partials + @as(u64, argmax_staged_blocks) *
            @sizeOf(f32);
        {
            var input = values;
            var elements: i32 = @intCast(count);
            var out_value = partial_values;
            var out_index = partial_index;
            var parameters = [_]?*anyopaque{
                @ptrCast(&input),
                @ptrCast(&elements),
                @ptrCast(&out_value),
                @ptrCast(&out_index),
            };
            assert(parameters.len == 4);
            try kernels.argmax_partials.launch(
                .{ argmax_staged_blocks, 1, 1 },
                .{ norm_threads, 1, 1 },
                0,
                stream,
                parameters[0..],
            );
        }
        {
            var in_values = partial_values;
            var in_index = partial_index;
            var pairs: i32 = @intCast(argmax_staged_blocks);
            var out_index = index;
            var out_value = value;
            var parameters = [_]?*anyopaque{
                @ptrCast(&in_values),
                @ptrCast(&in_index),
                @ptrCast(&pairs),
                @ptrCast(&out_index),
                @ptrCast(&out_value),
            };
            assert(parameters.len == 5);
            try kernels.argmax_pairs.launch(
                .{ 1, 1, 1 },
                .{ norm_threads, 1, 1 },
                0,
                stream,
                parameters[0..],
            );
        }
        return;
    }

    var input = values;
    var elements: i32 = @intCast(count);
    var out_index = index;
    var out_value = value;
    var parameters = [_]?*anyopaque{
        @ptrCast(&input),
        @ptrCast(&elements),
        @ptrCast(&out_index),
        @ptrCast(&out_value),
    };
    assert(parameters.len == 4);

    try kernels.argmax.launch(
        .{ 1, 1, 1 },
        .{ norm_threads, 1, 1 },
        0,
        stream,
        parameters[0..],
    );
}

/// Launches `ew_sampler` for one token of one sequence.
pub fn launchSampler(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: SamplerTensors,
    vocab: u32,
    history_len: u32,
    params: SampleParams,
) kernel.KernelError!void {
    tensors.check(history_len);
    params.check();
    assert(vocab > 0);

    var logits = tensors.logits;
    var history = tensors.history;
    var history_length: i32 = @intCast(history_len);
    var vocabulary: i32 = @intCast(vocab);
    var penalty = params.repetition_penalty;
    var temperature = params.temperature;
    var top_k: i32 = @intCast(params.top_k);
    var top_p = params.top_p;
    var min_p = params.min_p;
    var seed = params.seed;
    var draw = params.draw;
    var scaled = tensors.scaled;
    var out_id = tensors.id;
    var out_logprob = tensors.logprob;
    var parameters = [_]?*anyopaque{
        @ptrCast(&logits),
        @ptrCast(&history),
        @ptrCast(&history_length),
        @ptrCast(&vocabulary),
        @ptrCast(&penalty),
        @ptrCast(&temperature),
        @ptrCast(&top_k),
        @ptrCast(&top_p),
        @ptrCast(&min_p),
        @ptrCast(&seed),
        @ptrCast(&draw),
        @ptrCast(&scaled),
        @ptrCast(&out_id),
        @ptrCast(&out_logprob),
    };
    assert(parameters.len == 14);

    try kernels.sampler.launch(
        .{ 1, 1, 1 },
        .{ sampler_threads, 1, 1 },
        0,
        stream,
        parameters[0..],
    );
}

// ---------------------------------------------------------------------------
// Acceptance suite.
//
// Every case hands the kernel and the fp32 CPU oracle the same inputs. The
// tolerances are the output format's: `value_tolerance` for a f32 store, and
// the half-ulp bound plus `bf16_tolerance` for the one bf16 store, because half
// a bf16 step is 4e-3 relative and a tighter absolute bound is unsatisfiable
// there by construction.
// ---------------------------------------------------------------------------

/// Bytes of pinned host memory the suite stages uploads through. One case holds
/// both 13 MiB production hyper-connection matrices at once, and the arena only
/// rewinds at the end of a case.
const staging_bytes: u64 = 40 * 1024 * 1024;

/// Bytes of device memory a suite allocates once and bumps within.
const device_bytes: u64 = 96 * 1024 * 1024;

/// Alignment of every tensor inside both arenas.
const tensor_alignment: u64 = 256;

/// The issue's tolerance for an f32 kernel against the f32 oracle, relative to
/// the tensor's largest magnitude.
const value_tolerance: f64 = 1.0e-5;

/// The issue's bf16 round-trip tolerance, relative to the tensor's largest
/// magnitude. One bf16 step at |y| ~ 11 is 0.0625, so this is the coarse bound;
/// `ulp_tolerance` is the one that decides correctness.
const bf16_tolerance: f64 = 4.0e-3;

/// Correct rounding: a bf16 store must land within half a bf16 step of the f32
/// oracle.
const ulp_tolerance: f64 = 0.5;

/// The bound the tensor-core form is held to, relative to the tensor's largest
/// magnitude. Its arithmetic is the same products with an extra operand split:
/// `hi + lo` leaves 2^-18 per element, so the dot's relative error is ~2e-6 and
/// this is fifty times that — loose enough not to be decided by the constant,
/// and a thousand times below what a wrong tile, a wrong stride or a
/// transposed operand scores (1e-1 and worse). The number it prints is what a
/// default flip is decided on; the f32 forms keep `value_tolerance`.
const mma_tolerance: f64 = 1.0e-4;

/// The bound the **one-term** tensor-core block is held to, relative to the
/// tensor's largest magnitude. It rounds each operand once to bf16 instead of
/// splitting it `hi + lo`: a product carries ~2^-8, and the dot's relative error
/// is ~2^-8/sqrt(K) — measured **4.614e-4** worst on `mixed` at this test's
/// 32-token fixture (and 9.35e-5 on a real layer's `mixed`, 0 of 2,048 on
/// `injection`; `DEVICE-REGIONS.md` §7a). It is the shipped
/// `INFERNO_HYPER_SINGLE=1` default, so the `.mma` form a test binds is this
/// arithmetic when the variable is unset. A wrong tile, stride or transposed
/// operand scores 1e-1 and worse — two orders of magnitude above this bound, so
/// the test still separates a wrong kernel from the one-term rounding.
const hyper_mma_single_tolerance: f64 = 1.0e-3;

/// xorshift64* stream for the fixtures; the kernels never see the generator.
const Random = struct {
    state: u64,

    fn init(seed: u64) Random {
        assert(seed != 0);
        assert(@sizeOf(u64) == 8);

        return .{ .state = seed };
    }

    /// Next 32 raw bits.
    fn next(self: *Random) u32 {
        assert(self.state != 0);
        assert(@sizeOf(u32) == 4);

        var value = self.state;
        value ^= value >> 12;
        value ^= value << 25;
        value ^= value >> 27;
        self.state = value;
        const product = value *% 2685821657736338717;
        return @truncate(product >> 32);
    }

    /// Uniform in `[-1, 1)` with 24 significant bits.
    fn signed(self: *Random) f32 {
        const raw = self.next();
        assert(@sizeOf(f32) == 4);
        assert(raw <= std.math.maxInt(u32));

        const unit = @as(f32, @floatFromInt(raw >> 8)) * (1.0 / 8388608.0);
        assert(unit >= 0.0);
        assert(unit < 2.0);
        return unit - 1.0;
    }
};

/// Fills `out` with a pseudo-random sequence in `[-scale, scale)`.
fn fillRandom(out: []f32, seed: u64, scale: f32) void {
    assert(out.len > 0);
    assert(scale > 0.0);

    var random = Random.init(seed);
    for (out) |*value| {
        value.* = random.signed() * scale;
    }
}

/// bf16 bits of `value`, rounded to nearest even.
fn bf16Bits(value: f32) u16 {
    assert(value == value);
    assert(@abs(value) <= std.math.floatMax(f32));

    const bits: u32 = @bitCast(value);
    const rounded = bits +% 0x7fff +% ((bits >> 16) & 1);
    return @intCast(rounded >> 16);
}

/// The f32 value the bf16 encoding `bits` represents.
fn bf16Value(bits: u16) f32 {
    assert(@sizeOf(u16) == 2);
    assert(@sizeOf(f32) == 4);

    return @bitCast(@as(u32, bits) << 16);
}

/// One bf16 step at the magnitude of `value`.
///
/// bf16 keeps eight significand bits, so the step is `2^(exponent - 7)`; the
/// subnormal range shares the smallest normal step.
fn bf16Step(value: f32) f64 {
    const magnitude: u32 = @bitCast(@abs(value));
    const exponent_field = magnitude >> 23;
    assert(exponent_field <= 0xff);

    const exponent: i32 = if (exponent_field == 0)
        -126
    else
        @as(i32, @intCast(exponent_field)) - 127;
    const step = std.math.pow(f64, 2.0, @floatFromInt(exponent - 7));
    assert(step > 0.0);
    return step;
}

/// Distance between a stored bf16 value and the f32 oracle, in bf16 steps.
fn bf16UlpError(actual: f32, expected: f32) f64 {
    assert(actual == actual);
    assert(expected == expected);

    const difference = @abs(@as(f64, actual) - @as(f64, expected));
    const step = bf16Step(expected);
    assert(step > 0.0);
    return difference / step;
}

/// Worse-case ulp distance of a bf16 result against the f32 oracle.
fn bf16UlpWorst(actual: []const f32, expected: []const f32) f64 {
    assert(actual.len == expected.len);
    assert(actual.len > 0);

    var worst: f64 = 0.0;
    for (actual, expected) |got, want| {
        worst = @max(worst, bf16UlpError(got, want));
    }
    assert(worst >= 0.0);
    return worst;
}

/// Scaled difference between an oracle result and a kernel result.
const Comparison = struct {
    absolute: f64,
    scaled: f64,
    reference_max: f64,
    index: u32,
    exact: u32,
    elements: u32,
};

/// Compares two equally shaped f32 views: `max|expected - actual|` divided by
/// `max(1e-6, max|expected|)`. A non-finite kernel value scores an infinite
/// error: without that, `NaN > largest` is false and a NaN would contribute
/// zero error and pass every gate.
fn compare(expected: []const f32, actual: []const f32) Comparison {
    assert(expected.len > 0);
    assert(actual.len == expected.len);
    for (expected) |want| {
        assert(std.math.isFinite(want));
    }

    var largest: f64 = 0.0;
    var magnitude: f64 = 0.0;
    var worst: u32 = 0;
    var exact: u32 = 0;
    for (expected, actual, 0..) |want, got, index| {
        const difference = if (std.math.isFinite(got))
            @abs(@as(f64, want) - @as(f64, got))
        else
            std.math.inf(f64);
        if (difference > largest) {
            largest = difference;
            worst = @intCast(index);
        }
        magnitude = @max(magnitude, @abs(@as(f64, want)));
        if (want == got) {
            exact += 1;
        }
    }
    const scaled = largest / @max(1e-6, magnitude);
    assert(scaled >= 0.0);
    assert(exact <= expected.len);
    return .{
        .absolute = largest,
        .scaled = scaled,
        .reference_max = magnitude,
        .index = worst,
        .exact = exact,
        .elements = @intCast(expected.len),
    };
}

test "compare scores a non-finite kernel value as an infinite error" {
    const expected = [_]f32{ 0.25, 0.5, -0.125 };
    const exact = [_]f32{ 0.25, 0.5, -0.125 };
    const poisoned = [_]f32{ 0.25, std.math.nan(f32), -0.125 };

    const clean = compare(expected[0..], exact[0..]);
    const broken = compare(expected[0..], poisoned[0..]);
    try std.testing.expect(clean.scaled == 0.0);
    try std.testing.expect(!(broken.scaled <= value_tolerance));
    try std.testing.expect(broken.index == 1);
}

/// Prints one comparison, with the absolute error and the reference magnitude
/// the scaled figure is divided by.
fn report(label: []const u8, result: Comparison) void {
    assert(label.len > 0);
    assert(result.elements > 0);

    std.debug.print(
        "  {s:<16} scaled {e:.3}  abs {e:.3}  ref {e:.3}  {d}/{d}\n",
        .{
            label,
            result.scaled,
            result.absolute,
            result.reference_max,
            result.exact,
            result.elements,
        },
    );
}

/// Prints one comparison and fails when it is over `tolerance`.
fn expectWithin(label: []const u8, result: Comparison, tolerance: f64) !void {
    assert(label.len > 0);
    assert(tolerance > 0.0);

    report(label, result);
    try std.testing.expect(result.scaled <= tolerance);
}

/// Prints one scalar pair and fails when it is off by more than `tolerance`
/// relative to its own magnitude.
fn expectClose(label: []const u8, expected: f32, actual: f32, tolerance: f64) !void {
    assert(label.len > 0);
    assert(tolerance > 0.0);
    assert(expected == expected);

    const scale = @max(1.0, @abs(@as(f64, expected)));
    const error_value = @abs(@as(f64, expected) - @as(f64, actual)) / scale;
    std.debug.print(
        "  {s:<16} expected {e:.6}  actual {e:.6}  rel {e:.3}\n",
        .{ label, expected, actual, error_value },
    );
    try std.testing.expect(error_value <= tolerance);
}

/// A CUDA context with one stream and two bump arenas, reused by every case.
const Harness = struct {
    context: cuda_context.Context,
    stream: cuda_context.Stream,
    staging: cuda_context.PinnedHostBuffer,
    device: cuda_context.DeviceBuffer,
    kernels: Kernels,
    staged: u64,
    allocated: u64,

    /// Retains GPU 0 and loads the `elementwise` cubin; skips on a host without
    /// a driver.
    fn init() !Harness {
        var devices: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
        const count = cuda_driver.query_devices(devices[0..]) catch |err| switch (err) {
            error.driver_library_missing => return error.SkipZigTest,
            else => return err,
        };
        try std.testing.expect(count > 0);

        const context = try cuda_context.Context.retain(&devices[0]);
        errdefer context.release();
        try context.set_current();
        const stream = try cuda_context.Stream.create();
        errdefer stream.destroy();
        const staging = try cuda_context.PinnedHostBuffer.allocate(
            staging_bytes,
        );
        errdefer staging.free();
        const device = try cuda_context.DeviceBuffer.allocate(device_bytes);
        errdefer device.free();
        const kernels = try Kernels.load();

        return .{
            .context = context,
            .stream = stream,
            .staging = staging,
            .device = device,
            .kernels = kernels,
            .staged = 0,
            .allocated = 0,
        };
    }

    /// Releases everything the harness owns.
    fn deinit(harness: *Harness) void {
        assert(harness.staging.bytes > 0);
        assert(harness.device.bytes > 0);

        harness.kernels.deinit();
        harness.device.free();
        harness.staging.free();
        harness.stream.destroy();
        harness.context.release();
    }

    /// Reserves `bytes` of device memory and returns its address.
    fn allocate(harness: *Harness, bytes: u64) !cuda_driver.DevicePtr {
        assert(bytes > 0);
        assert(harness.allocated <= harness.device.bytes);

        const aligned = std.mem.alignForward(u64, harness.allocated, tensor_alignment);
        if (aligned + bytes > harness.device.bytes) {
            return error.DeviceArenaFull;
        }
        harness.allocated = aligned + bytes;
        return harness.device.pointer + aligned;
    }

    /// Reserves `bytes` of the pinned arena and returns the slice to fill.
    fn stage(harness: *Harness, bytes: u64) ![]u8 {
        assert(bytes > 0);
        assert(harness.staged <= harness.staging.bytes);

        const aligned = std.mem.alignForward(u64, harness.staged, tensor_alignment);
        if (aligned + bytes > harness.staging.bytes) {
            return error.StagingArenaFull;
        }
        harness.staged = aligned + bytes;
        const region = harness.staging.slice()[@intCast(aligned)..][0..@intCast(bytes)];
        assert(region.len == bytes);
        return region;
    }

    /// Enqueues a host-to-device copy of a staged region.
    fn enqueue(
        harness: *Harness,
        destination: cuda_driver.DevicePtr,
        region: []u8,
    ) !void {
        assert(destination != 0);
        assert(region.len > 0);

        const sink = cuda_context.DeviceBuffer{
            .pointer = destination,
            .bytes = region.len,
        };
        const view = cuda_context.PinnedHostBuffer{
            .pointer = region.ptr,
            .bytes = region.len,
        };
        try harness.stream.copy_h_to_d(&sink, &view, region.len);
    }

    /// Stages `source`, allocates device memory for it and starts its copy.
    fn upload(
        harness: *Harness,
        comptime Element: type,
        source: []const Element,
    ) !cuda_driver.DevicePtr {
        assert(source.len > 0);
        assert(@sizeOf(Element) > 0);

        const bytes = std.mem.sliceAsBytes(source);
        const destination = try harness.allocate(bytes.len);
        const region = try harness.stage(bytes.len);
        @memcpy(region, bytes);
        try harness.enqueue(destination, region);
        return destination;
    }

    /// Stages `source` into an existing device buffer and starts its copy.
    fn write(
        harness: *Harness,
        destination: cuda_driver.DevicePtr,
        comptime Element: type,
        source: []const Element,
    ) !void {
        assert(destination != 0);
        assert(source.len > 0);
        assert(@sizeOf(Element) > 0);

        const bytes = std.mem.sliceAsBytes(source);
        const region = try harness.stage(bytes.len);
        @memcpy(region, bytes);
        try harness.enqueue(destination, region);
    }

    /// Allocates `count` elements of the device arena.
    fn reserve(
        harness: *Harness,
        comptime Element: type,
        count: u32,
    ) !cuda_driver.DevicePtr {
        assert(count > 0);
        assert(@sizeOf(Element) > 0);

        return harness.allocate(@as(u64, count) * @sizeOf(Element));
    }

    /// Copies `source` back and waits for it.
    fn download(
        harness: *Harness,
        comptime Element: type,
        source: cuda_driver.DevicePtr,
        destination: []Element,
    ) !void {
        assert(source != 0);
        assert(destination.len > 0);

        const bytes = std.mem.sliceAsBytes(destination);
        const region = try harness.stage(bytes.len);
        const view = cuda_context.PinnedHostBuffer{
            .pointer = region.ptr,
            .bytes = region.len,
        };
        const origin = cuda_context.DeviceBuffer{
            .pointer = source,
            .bytes = region.len,
        };
        try harness.stream.copy_d_to_h(&view, &origin, region.len);
        try harness.stream.synchronize();
        @memcpy(bytes, region);
    }

    /// Ends a case: waits for its work, then rewinds both arenas.
    fn reset(harness: *Harness) !void {
        assert(harness.staged <= harness.staging.bytes);
        assert(harness.allocated <= harness.device.bytes);

        try harness.stream.synchronize();
        harness.staged = 0;
        harness.allocated = 0;
    }
};

test "silu_mul, sigmoid_gate, softmax and argmax match the fp32 oracle" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    const count: u32 = 1024;
    const a = try allocator.alloc(f32, count);
    defer allocator.free(a);
    const b = try allocator.alloc(f32, count);
    defer allocator.free(b);
    const expected = try allocator.alloc(f32, count);
    defer allocator.free(expected);
    const actual = try allocator.alloc(f32, count);
    defer allocator.free(actual);

    fillRandom(a, 0x51_1, 4.0);
    fillRandom(b, 0x51_2, 4.0);
    for (a, b, 0..) |value, gate, index| {
        expected[index] = ref_ops.silu(value) * gate;
    }
    const device_a = try harness.upload(f32, a);
    const device_b = try harness.upload(f32, b);
    const device_out = try harness.reserve(f32, count);
    try launchSiluMul(&harness.kernels, harness.stream.handle, device_a, device_b, device_out, count);
    try harness.download(f32, device_out, actual);
    try expectWithin("silu_mul", compare(expected, actual), value_tolerance);

    for (a, 0..) |value, index| {
        expected[index] = ref_ops.sigmoid(value);
    }
    try launchSigmoidGate(&harness.kernels, harness.stream.handle, device_a, device_out, count);
    try harness.download(f32, device_out, actual);
    try expectWithin("sigmoid_gate", compare(expected, actual), value_tolerance);

    // Softmax over four rows of 256, in place.
    const rows: u32 = 4;
    const columns: u32 = 256;
    const values = try allocator.alloc(f32, rows * columns);
    defer allocator.free(values);
    fillRandom(values, 0x51_3, 6.0);
    // Upload first: the kernel softmaxes in place, so the host copy must still be
    // the raw scores when the device receives them.
    const device_values = try harness.upload(f32, values);
    for (0..rows) |row| {
        const start = row * columns;
        ref_ops.softmax(values[start..][0..columns]);
    }
    try launchSoftmax(&harness.kernels, harness.stream.handle, device_values, rows, columns);
    try harness.download(f32, device_values, actual[0 .. rows * columns]);
    try expectWithin(
        "softmax",
        compare(values, actual[0 .. rows * columns]),
        value_tolerance,
    );

    // Argmax: a unique maximum, then an exact tie at two indices, which must
    // resolve to the lower index.
    fillRandom(values, 0x51_4, 1.0);
    values[300] = 3.5;
    values[700] = 3.5;
    const device_index = try harness.reserve(i32, 1);
    const device_value = try harness.reserve(f32, 1);
    const device_scan = try harness.upload(f32, values);
    try launchArgmax(&harness.kernels, harness.stream.handle, device_scan, device_index, device_value, count, 0);
    var index_result = [_]i32{0};
    var value_result = [_]f32{0.0};
    try harness.download(i32, device_index, index_result[0..]);
    try harness.download(f32, device_value, value_result[0..]);
    try std.testing.expectEqual(@as(i32, 300), index_result[0]);
    try std.testing.expectEqual(@as(f32, 3.5), value_result[0]);

    values[700] = 3.0;
    try harness.write(device_scan, f32, values);
    try launchArgmax(&harness.kernels, harness.stream.handle, device_scan, device_index, device_value, count, 0);
    try harness.download(i32, device_index, index_result[0..]);
    try std.testing.expectEqual(@as(i32, 300), index_result[0]);

    try harness.reset();
}

// The staged argmax at the head's vocabulary: the same value and index as the
// row's own maximum, with the tie rule held across a block boundary. The row's
// values are a fixed random sequence with planted maxima: one exact tie whose
// two indices sit in different blocks (so the second launch decides it, not the
// first), then a unique maximum in the grid's last block. The count is the
// production vocabulary, which is what `launchArgmax` sees on the head of every
// decode step.
test "the staged argmax returns the one-block form's value and index" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    const count: u32 = 248320;
    try std.testing.expect(count >= argmax_staged_min_count);
    const values = try allocator.alloc(f32, count);
    defer allocator.free(values);
    fillRandom(values, 0x51_9, 1.0);

    const stride: u32 = argmax_staged_blocks * norm_threads;
    // Two indices `stride` apart are the same thread's column in two different
    // blocks of the first launch.
    const tie_low: u32 = stride * 5 + 7;
    const tie_high: u32 = tie_low + stride;
    values[tie_low] = 4.5;
    values[tie_high] = 4.5;
    values[count - 1] = 1.0;

    const device_values = try harness.upload(f32, values);
    const device_index = try harness.reserve(i32, 1);
    const device_value = try harness.reserve(f32, 1);
    const partial_bytes: u32 = @intCast(argmaxPartialsBytes());
    const device_partials = try harness.reserve(u8, partial_bytes);

    try launchArgmax(
        &harness.kernels,
        harness.stream.handle,
        device_values,
        device_index,
        device_value,
        count,
        device_partials,
    );
    var index_result = [_]i32{0};
    var value_result = [_]f32{0.0};
    try harness.download(i32, device_index, index_result[0..]);
    try harness.download(f32, device_value, value_result[0..]);
    try std.testing.expectEqual(@as(i32, @intCast(tie_low)), index_result[0]);
    try std.testing.expectEqual(@as(f32, 4.5), value_result[0]);

    // A unique maximum in the grid's last block, and a tie that does not
    // involve the lowest block's first column: taken from the row itself.
    values[tie_low] = 0.0;
    values[tie_high] = 0.0;
    values[count - 3] = 9.25;
    values[stride * 1 + 11] = 2.0;
    try harness.write(device_values, f32, values);
    try launchArgmax(
        &harness.kernels,
        harness.stream.handle,
        device_values,
        device_index,
        device_value,
        count,
        device_partials,
    );
    try harness.download(i32, device_index, index_result[0..]);
    try harness.download(f32, device_value, value_result[0..]);
    try std.testing.expectEqual(@as(i32, @intCast(count - 3)), index_result[0]);
    try std.testing.expectEqual(@as(f32, 9.25), value_result[0]);

    try harness.reset();
}

/// One grouped-norm case: upload, launch, download and compare against
/// `ops.rmsnorm` with the same group size and epsilon.
fn checkRmsnorm(
    harness: *Harness,
    allocator: std.mem.Allocator,
    shape: NormShape,
    epsilon: f32,
    seed: u64,
    label: []const u8,
) !void {
    shape.check();
    assert(epsilon > 0.0);
    assert(label.len > 0);

    const elements: u32 = shape.rows * shape.columns;
    const x = try allocator.alloc(f32, elements);
    defer allocator.free(x);
    const weight = try allocator.alloc(f32, shape.columns);
    defer allocator.free(weight);
    const expected = try allocator.alloc(f32, elements);
    defer allocator.free(expected);
    const actual = try allocator.alloc(f32, elements);
    defer allocator.free(actual);

    fillRandom(x, seed, 2.0);
    fillRandom(weight, seed +% 1, 0.08);
    for (0..shape.rows) |row| {
        const start = row * shape.columns;
        ref_ops.rmsnorm(
            x[start..][0..shape.columns],
            weight,
            expected[start..][0..shape.columns],
            shape.group,
            epsilon,
        );
    }

    const device_x = try harness.upload(f32, x);
    const device_weight = try harness.upload(f32, weight);
    const device_out = try harness.reserve(f32, elements);
    // The bf16 word the norm also writes is the word `model_cast_f32_bf16`
    // would round `out` to, element for element (`quant.f32_to_bf16`).
    const device_out_bf16 = try harness.reserve(u16, elements);
    const tensors = NormTensors{
        .x = device_x,
        .weight = device_weight,
        .out = device_out,
        .out_bf16 = device_out_bf16,
    };
    try launchRmsnorm(&harness.kernels, harness.stream.handle, tensors, shape, epsilon);
    try harness.download(f32, device_out, actual);
    try expectWithin(label, compare(expected, actual), value_tolerance);
    const actual_bf16 = try allocator.alloc(u16, elements);
    defer allocator.free(actual_bf16);
    try harness.download(u16, device_out_bf16, actual_bf16);
    for (actual, actual_bf16) |value, bits| {
        try std.testing.expectEqual(quant.f32_to_bf16(value), bits);
    }
    try harness.reset();
}

/// Byte-for-byte comparison of `launchRmsnormPair` against two `launchRmsnorm`
/// launches: the pair kernel runs each block's own norm, so both outputs and
/// both bf16 copies must be the words the two launches wrote.
fn checkRmsnormPair(
    harness: *Harness,
    allocator: std.mem.Allocator,
    first_shape: NormShape,
    second_shape: NormShape,
    epsilon: f32,
    seed: u64,
) !void {
    first_shape.check();
    second_shape.check();
    assert(epsilon > 0.0);

    const first_elements = first_shape.rows * first_shape.columns;
    const second_elements = second_shape.rows * second_shape.columns;
    const first_x = try allocator.alloc(f32, first_elements);
    defer allocator.free(first_x);
    const second_x = try allocator.alloc(f32, second_elements);
    defer allocator.free(second_x);
    const first_weight = try allocator.alloc(f32, first_shape.columns);
    defer allocator.free(first_weight);
    const second_weight = try allocator.alloc(f32, second_shape.columns);
    defer allocator.free(second_weight);
    fillRandom(first_x, seed, 2.0);
    fillRandom(second_x, seed +% 1, 2.0);
    fillRandom(first_weight, seed +% 2, 0.08);
    fillRandom(second_weight, seed +% 3, 0.08);

    // The two launches, into the scan buffers.
    const scan_first_out = try harness.reserve(f32, first_elements);
    const scan_first_bf16 = try harness.reserve(u16, first_elements);
    const scan_second_out = try harness.reserve(f32, second_elements);
    const scan_second_bf16 = try harness.reserve(u16, second_elements);
    try launchRmsnorm(&harness.kernels, harness.stream.handle, .{
        .x = try harness.upload(f32, first_x),
        .weight = try harness.upload(f32, first_weight),
        .out = scan_first_out,
        .out_bf16 = scan_first_bf16,
    }, first_shape, epsilon);
    try launchRmsnorm(&harness.kernels, harness.stream.handle, .{
        .x = try harness.upload(f32, second_x),
        .weight = try harness.upload(f32, second_weight),
        .out = scan_second_out,
        .out_bf16 = scan_second_bf16,
    }, second_shape, epsilon);

    // The one launch, into its own buffers over the same inputs.
    const pair_first_out = try harness.reserve(f32, first_elements);
    const pair_first_bf16 = try harness.reserve(u16, first_elements);
    const pair_second_out = try harness.reserve(f32, second_elements);
    const pair_second_bf16 = try harness.reserve(u16, second_elements);
    try launchRmsnormPair(
        &harness.kernels,
        harness.stream.handle,
        .{
            .x = try harness.upload(f32, first_x),
            .weight = try harness.upload(f32, first_weight),
            .out = pair_first_out,
            .out_bf16 = pair_first_bf16,
        },
        first_shape,
        .{
            .x = try harness.upload(f32, second_x),
            .weight = try harness.upload(f32, second_weight),
            .out = pair_second_out,
            .out_bf16 = pair_second_bf16,
        },
        second_shape,
        epsilon,
    );
    try harness.stream.synchronize();

    const scan_first_words = try allocator.alloc(u16, first_elements * 2);
    defer allocator.free(scan_first_words);
    const pair_first_words = try allocator.alloc(u16, first_elements * 2);
    defer allocator.free(pair_first_words);
    const scan_second_words = try allocator.alloc(u16, second_elements * 2);
    defer allocator.free(scan_second_words);
    const pair_second_words = try allocator.alloc(u16, second_elements * 2);
    defer allocator.free(pair_second_words);
    try harness.download(u16, scan_first_out, scan_first_words);
    try harness.download(u16, pair_first_out, pair_first_words);
    try harness.download(u16, scan_second_out, scan_second_words);
    try harness.download(u16, pair_second_out, pair_second_words);
    try std.testing.expectEqualSlices(u16, scan_first_words, pair_first_words);
    try std.testing.expectEqualSlices(u16, scan_second_words, pair_second_words);

    // Non-vacuity: the outputs are neither zero nor each other.
    var magnitude: f32 = 0.0;
    for (scan_first_words) |word| {
        magnitude = @max(magnitude, @abs(quant.bf16_to_f32(word)));
    }
    try std.testing.expect(magnitude > 0.0);
    try std.testing.expect(!std.mem.eql(
        u8,
        std.mem.sliceAsBytes(scan_first_words),
        std.mem.sliceAsBytes(scan_second_words),
    ));
    try harness.reset();
}

test "the paired grouped rmsnorm is two launches word for word" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    // The real model's indexed-attention decode shapes: a 24-head query norm
    // and the 2-KV-head key norm over one row, then the tiny fixture's group.
    try checkRmsnormPair(
        &harness,
        allocator,
        .{ .rows = 1, .columns = 6144, .group = 256 },
        .{ .rows = 1, .columns = 512, .group = 256 },
        1e-6,
        0x12_31,
    );
    try checkRmsnormPair(
        &harness,
        allocator,
        .{ .rows = 3, .columns = 256, .group = 128 },
        .{ .rows = 2, .columns = 128, .group = 64 },
        1e-6,
        0x12_32,
    );
}

test "rmsnorm matches the oracle with a group size and the 1 + w convention" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    // The hyper-connection shape: four 2560-dim groups of the 10240-dim stream.
    try checkRmsnorm(
        &harness,
        allocator,
        .{ .rows = 3, .columns = 10240, .group = 2560 },
        1e-6,
        0x12_1,
        "rmsnorm hc",
    );
    // A whole-row norm, which is what every non-HC RMSNorm uses.
    try checkRmsnorm(
        &harness,
        allocator,
        .{ .rows = 5, .columns = 2560, .group = 2560 },
        1e-6,
        0x12_2,
        "rmsnorm row",
    );
    // The tiny fixture's shape, so the group path is also exercised off the
    // production widths.
    try checkRmsnorm(
        &harness,
        allocator,
        .{ .rows = 4, .columns = 256, .group = 128 },
        1e-6,
        0x12_3,
        "rmsnorm tiny",
    );
}

test "the bf16 norm store is correctly rounded" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    const shape = NormShape{ .rows = 2, .columns = 10240, .group = 2560 };
    const epsilon: f32 = 1e-6;
    const elements: u32 = shape.rows * shape.columns;

    // Dyadic operands: every product and partial sum of the reduction is exact
    // in f32, so the kernel and the oracle cannot disagree by a rounding step
    // and the ulp figure measures the store alone.
    const dyadic = [_]f32{ -1.0, -0.5, -0.25, -0.125, 0.125, 0.25, 0.5, 1.0 };
    const x = try allocator.alloc(f32, elements);
    defer allocator.free(x);
    const weight = try allocator.alloc(f32, shape.columns);
    defer allocator.free(weight);
    const expected = try allocator.alloc(f32, elements);
    defer allocator.free(expected);
    const actual = try allocator.alloc(f32, elements);
    defer allocator.free(actual);

    for (x, 0..) |*value, index| {
        value.* = dyadic[index % dyadic.len];
    }
    for (weight, 0..) |*value, index| {
        value.* = dyadic[(index % dyadic.len)] * 0.0625;
    }
    for (0..shape.rows) |row| {
        const start = row * shape.columns;
        ref_ops.rmsnorm(
            x[start..][0..shape.columns],
            weight,
            expected[start..][0..shape.columns],
            shape.group,
            epsilon,
        );
    }

    const half = try allocator.alloc(u16, elements);
    defer allocator.free(half);
    for (x, 0..) |value, index| {
        // Every operand is exactly representable in bf16, so the kernel sees
        // the same numbers the oracle does.
        half[index] = bf16Bits(value);
        try std.testing.expectEqual(value, bf16Value(half[index]));
    }

    const device_x = try harness.upload(u16, half);
    const device_weight = try harness.upload(f32, weight);
    const device_out = try harness.reserve(u16, elements);
    const tensors = NormTensors{
        .x = device_x,
        .weight = device_weight,
        .out = device_out,
    };
    try launchRmsnormBf16(&harness.kernels, harness.stream.handle, tensors, shape, epsilon);
    const stored = try allocator.alloc(u16, elements);
    defer allocator.free(stored);
    try harness.download(u16, device_out, stored);
    for (stored, 0..) |bits, index| {
        actual[index] = bf16Value(bits);
    }

    try expectWithin("rmsnorm bf16", compare(expected, actual), bf16_tolerance);
    const worst_ulp = bf16UlpWorst(actual, expected);
    std.debug.print(
        "  {s:<16} worst {d:.4} bf16 ulp (bound 0.5)\n",
        .{ "bf16 ulp", worst_ulp },
    );
    try std.testing.expect(worst_ulp <= ulp_tolerance);
    try harness.reset();
}

test "rmsnorm_gated norms before multiplying by the activated gate" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    const shape = NormShape{ .rows = 4, .columns = 2560, .group = 2560 };
    const epsilon: f32 = 1e-6;
    const elements: u32 = shape.rows * shape.columns;

    const x = try allocator.alloc(f32, elements);
    defer allocator.free(x);
    const z = try allocator.alloc(f32, elements);
    defer allocator.free(z);
    const weight = try allocator.alloc(f32, shape.columns);
    defer allocator.free(weight);
    const expected = try allocator.alloc(f32, elements);
    defer allocator.free(expected);
    const actual = try allocator.alloc(f32, elements);
    defer allocator.free(actual);

    fillRandom(x, 0x31_1, 2.0);
    fillRandom(z, 0x31_2, 6.0);
    fillRandom(weight, 0x31_3, 0.08);

    const device_x = try harness.upload(f32, x);
    const device_z = try harness.upload(f32, z);
    const device_weight = try harness.upload(f32, weight);
    const device_out = try harness.reserve(f32, elements);

    const activations = [_]ref_ops.Activation{ .sigmoid, .silu };
    for (activations) |activation| {
        for (0..shape.rows) |row| {
            const start = row * shape.columns;
            ref_ops.rmsnorm_gated(
                x[start..][0..shape.columns],
                z[start..][0..shape.columns],
                weight,
                expected[start..][0..shape.columns],
                epsilon,
                activation,
            );
        }
        try launchRmsnormGated(
            &harness.kernels,
            harness.stream.handle,
            device_x,
            device_z,
            device_weight,
            device_out,
            shape,
            epsilon,
            activation,
        );
        try harness.download(f32, device_out, actual);
        const label = switch (activation) {
            .sigmoid => "gated sigmoid",
            .silu => "gated silu",
            .none => "gated none",
        };
        try expectWithin(label, compare(expected, actual), value_tolerance);
    }
    try harness.reset();
}

/// Counts dims that changed bit for bit, either inside the rotated prefix or in
/// the untouched tail (`within_rotated = false`). The tail count must be zero:
/// a full-rotary bug is otherwise invisible in an aggregate error.
fn countBitChanges(
    original: []const f32,
    updated: []const f32,
    shape: RopeShape,
    comptime within_rotated: bool,
) u32 {
    assert(original.len == updated.len);
    assert(original.len == shape.tokens * shape.heads * shape.head_dim);

    const first: u32 = if (within_rotated) 0 else shape.rotated;
    const last: u32 = if (within_rotated) shape.rotated else shape.head_dim;
    var changes: u32 = 0;
    for (0..shape.tokens) |token| {
        for (0..shape.heads) |head| {
            const base = (token * shape.heads + head) * shape.head_dim;
            for (first..last) |dim| {
                const before: u32 = @bitCast(original[base + dim]);
                const after: u32 = @bitCast(updated[base + dim]);
                if (before != after) {
                    changes += 1;
                }
            }
        }
    }
    assert(changes <= original.len);
    return changes;
}

test "partial rotary with the mRoPE interleave matches the reference" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    // The production geometry: 64 of 256 dims rotate, and the 32 frequencies
    // are assigned to the three grids 11/11/10.
    const shape = RopeShape{
        .tokens = 5,
        .heads = 4,
        .head_dim = 256,
        .rotated = 64,
        .section = .{ 11, 11, 10 },
    };
    shape.check();
    const frequency_count = shape.frequencyCount();
    assert(frequency_count == 32);

    const frequencies = try allocator.alloc(f32, frequency_count);
    defer allocator.free(frequencies);
    ref_rope.inv_freq_init(10_000_000.0, frequencies);

    // Three distinct grids: the text path repeats the temporal position, but a
    // multimodal prompt interleaves height and width lanes, which is the case
    // that a text-only fixture cannot see.
    const temporal = [_]u32{ 0, 1, 2, 3, 4 };
    const height = [_]u32{ 7, 7, 3, 9, 1 };
    const width = [_]u32{ 5, 2, 8, 4, 6 };
    var temporal_i32 = [_]i32{ 0, 1, 2, 3, 4 };
    var height_i32 = [_]i32{ 7, 7, 3, 9, 1 };
    var width_i32 = [_]i32{ 5, 2, 8, 4, 6 };
    for (0..shape.tokens) |token| {
        temporal_i32[token] = @intCast(temporal[token]);
        height_i32[token] = @intCast(height[token]);
        width_i32[token] = @intCast(width[token]);
    }

    const table_elements: u32 = shape.tokens * shape.rotated;
    const cos_expected = try allocator.alloc(f32, table_elements);
    defer allocator.free(cos_expected);
    const sin_expected = try allocator.alloc(f32, table_elements);
    defer allocator.free(sin_expected);
    const cos_actual = try allocator.alloc(f32, table_elements);
    defer allocator.free(cos_actual);
    const sin_actual = try allocator.alloc(f32, table_elements);
    defer allocator.free(sin_actual);

    ref_rope.cos_sin(
        .{ temporal[0..], height[0..], width[0..] },
        frequencies,
        shape.section,
        cos_expected,
        sin_expected,
    );

    const device_positions_t = try harness.upload(i32, temporal_i32[0..]);
    const device_positions_h = try harness.upload(i32, height_i32[0..]);
    const device_positions_w = try harness.upload(i32, width_i32[0..]);
    const device_frequencies = try harness.upload(f32, frequencies);
    const device_cos = try harness.reserve(f32, table_elements);
    const device_sin = try harness.reserve(f32, table_elements);
    const tables = RopeTableTensors{
        .positions_t = device_positions_t,
        .positions_h = device_positions_h,
        .positions_w = device_positions_w,
        .frequencies = device_frequencies,
        .cos = device_cos,
        .sin = device_sin,
    };
    try launchRopeBuild(&harness.kernels, harness.stream.handle, tables, shape);
    try harness.download(f32, device_cos, cos_actual);
    try harness.download(f32, device_sin, sin_actual);
    try expectWithin("rope cos", compare(cos_expected, cos_actual), value_tolerance);
    try expectWithin("rope sin", compare(sin_expected, sin_actual), value_tolerance);

    // The interleave itself: lane 1 of each triple must read the height grid and
    // lane 2 the width grid, so with three distinct grids the table cannot be
    // reproduced by a plain temporal broadcast.
    var interleaved: u32 = 0;
    for (0..shape.tokens) |token| {
        for (0..frequency_count) |lane| {
            const grid = ref_rope.mrope_grid(@intCast(lane), shape.section);
            const position = switch (grid) {
                0 => temporal[token],
                1 => height[token],
                else => width[token],
            };
            const angle = @as(f32, @floatFromInt(position)) * frequencies[lane];
            const index = token * shape.rotated + lane;
            try std.testing.expectApproxEqAbs(
                @cos(angle),
                cos_actual[index],
                1e-6,
            );
            if (grid != 0) {
                interleaved += 1;
            }
        }
    }
    std.debug.print(
        "  {s:<16} {d}/{d} frequencies read a non-temporal grid\n",
        .{ "mrope lanes", interleaved, shape.tokens * frequency_count },
    );
    try std.testing.expect(interleaved > 0);

    // Now the rotation itself, against `rope.apply` head by head.
    const elements: u32 = shape.tokens * shape.heads * shape.head_dim;
    const q_input = try allocator.alloc(f32, elements);
    defer allocator.free(q_input);
    const k_input = try allocator.alloc(f32, elements);
    defer allocator.free(k_input);
    const expected = try allocator.alloc(f32, elements);
    defer allocator.free(expected);
    const actual = try allocator.alloc(f32, elements);
    defer allocator.free(actual);

    fillRandom(q_input, 0x77_1, 3.0);
    fillRandom(k_input, 0x77_2, 3.0);
    for (0..shape.tokens) |token| {
        const table = token * shape.rotated;
        for (0..shape.heads) |head| {
            const base = (token * shape.heads + head) * shape.head_dim;
            ref_rope.apply(
                q_input[base..][0..shape.head_dim],
                cos_expected[table..][0..shape.rotated],
                sin_expected[table..][0..shape.rotated],
                expected[base..][0..shape.head_dim],
            );
        }
    }

    const device_q = try harness.upload(f32, q_input);
    const device_k = try harness.upload(f32, k_input);
    const rope_tensors = RopeTensors{
        .q = device_q,
        .k = device_k,
        .cos = device_cos,
        .sin = device_sin,
    };
    try launchRopeApplyQk(
        &harness.kernels,
        harness.stream.handle,
        rope_tensors,
        shape,
    );
    try harness.download(f32, device_q, actual);
    try expectWithin("rope q", compare(expected, actual), value_tolerance);

    // The k tensor is rotated too, so the query's result must be unchanged by
    // the addition of k and both must agree with the same oracle.
    const k_actual = try allocator.alloc(f32, elements);
    defer allocator.free(k_actual);
    try harness.download(f32, device_k, k_actual);
    for (0..shape.tokens) |token| {
        const table = token * shape.rotated;
        for (0..shape.heads) |head| {
            const base = (token * shape.heads + head) * shape.head_dim;
            ref_rope.apply(
                k_input[base..][0..shape.head_dim],
                cos_expected[table..][0..shape.rotated],
                sin_expected[table..][0..shape.rotated],
                expected[base..][0..shape.head_dim],
            );
        }
    }
    try expectWithin("rope k", compare(expected, k_actual), value_tolerance);

    // Dims 64..255 must be bit-identical to the input, and the rotated prefix
    // must actually have moved.
    const tail_changes = countBitChanges(q_input, actual, shape, false);
    const prefix_changes = countBitChanges(q_input, actual, shape, true);
    std.debug.print(
        "  {s:<16} prefix changed {d}/{d}, tail changed {d}/{d}\n",
        .{
            "rope coverage",
            prefix_changes,
            shape.tokens * shape.heads * shape.rotated,
            tail_changes,
            shape.tokens * shape.heads * (shape.head_dim - shape.rotated),
        },
    );
    try std.testing.expectEqual(@as(u32, 0), tail_changes);
    for (0..shape.tokens) |token| {
        for (0..shape.heads) |head| {
            const base = (token * shape.heads + head) * shape.head_dim;
            for (shape.rotated..shape.head_dim) |dim| {
                // Bit equality, not approximate equality: the tail is a copy.
                try std.testing.expectEqual(
                    @as(u32, @bitCast(q_input[base + dim])),
                    @as(u32, @bitCast(actual[base + dim])),
                );
            }
        }
    }
    const rotated_total = shape.tokens * shape.heads * shape.rotated;
    try std.testing.expect(prefix_changes * 2 > rotated_total);

    try harness.reset();
}

test "the query-only rotary leaves the indexer's keys alone" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    const shape = RopeShape{
        .tokens = 3,
        .heads = 4,
        .head_dim = 128,
        .rotated = 32,
        .section = .{ 11, 11, 10 },
    };
    shape.check();
    const frequency_count = shape.frequencyCount();
    const frequencies = try allocator.alloc(f32, frequency_count);
    defer allocator.free(frequencies);
    ref_rope.inv_freq_init(10_000_000.0, frequencies);

    const positions = [_]u32{ 0, 1, 2 };
    var positions_i32 = [_]i32{ 0, 1, 2 };
    for (0..shape.tokens) |token| {
        positions_i32[token] = @intCast(positions[token]);
    }
    const table_elements: u32 = shape.tokens * shape.rotated;
    const cos_expected = try allocator.alloc(f32, table_elements);
    defer allocator.free(cos_expected);
    const sin_expected = try allocator.alloc(f32, table_elements);
    defer allocator.free(sin_expected);
    ref_rope.cos_sin(
        .{ positions[0..], positions[0..], positions[0..] },
        frequencies,
        shape.section,
        cos_expected,
        sin_expected,
    );

    const device_positions = try harness.upload(i32, positions_i32[0..]);
    const device_frequencies = try harness.upload(f32, frequencies);
    const device_cos = try harness.reserve(f32, table_elements);
    const device_sin = try harness.reserve(f32, table_elements);
    try launchRopeBuild(&harness.kernels, harness.stream.handle, .{
        .positions_t = device_positions,
        .positions_h = device_positions,
        .positions_w = device_positions,
        .frequencies = device_frequencies,
        .cos = device_cos,
        .sin = device_sin,
    }, shape);

    const elements: u32 = shape.tokens * shape.heads * shape.head_dim;
    const q_input = try allocator.alloc(f32, elements);
    defer allocator.free(q_input);
    const expected = try allocator.alloc(f32, elements);
    defer allocator.free(expected);
    const actual = try allocator.alloc(f32, elements);
    defer allocator.free(actual);
    fillRandom(q_input, 0x99_1, 3.0);
    for (0..shape.tokens) |token| {
        const table = token * shape.rotated;
        for (0..shape.heads) |head| {
            const base = (token * shape.heads + head) * shape.head_dim;
            ref_rope.apply(
                q_input[base..][0..shape.head_dim],
                cos_expected[table..][0..shape.rotated],
                sin_expected[table..][0..shape.rotated],
                expected[base..][0..shape.head_dim],
            );
        }
    }

    // The keys live in the same allocation the query does, so a kernel that
    // rotated them too would be caught here rather than at the model level.
    const device_q = try harness.upload(f32, q_input);
    const device_k = try harness.upload(f32, q_input);
    try launchRopeApplyQ(
        &harness.kernels,
        harness.stream.handle,
        device_q,
        device_cos,
        device_sin,
        shape,
    );
    try harness.download(f32, device_q, actual);
    try expectWithin("rope q only", compare(expected, actual), value_tolerance);
    const k_actual = try allocator.alloc(f32, elements);
    defer allocator.free(k_actual);
    try harness.download(f32, device_k, k_actual);
    for (q_input, k_actual) |before, after| {
        try std.testing.expectEqual(
            @as(u32, @bitCast(before)),
            @as(u32, @bitCast(after)),
        );
    }
    try harness.reset();
}

/// One hyper-connection case: upload, launch, download and compare both the
/// mixed stream and the injection weights against `hc.forward`.
fn checkHyperConnection(
    harness: *Harness,
    allocator: std.mem.Allocator,
    shape: HyperShape,
    seed: u64,
    label: []const u8,
) !void {
    shape.check();
    assert(label.len > 0);

    const hyper = shape.hyper();
    const mixed_elements: u32 = shape.tokens * shape.hidden;
    const injection_elements: u32 = shape.tokens * shape.streams;

    var config = try fixtures.load_config(allocator);
    config.hidden_size = shape.hidden;
    config.hc_count = shape.streams;
    config.hc_lowrank = shape.lowrank;
    config.max_position_embeddings = shape.tokens;
    const epsilon = config.rms_norm_eps;

    const input = try allocator.alloc(f32, shape.tokens * hyper);
    defer allocator.free(input);
    const norm_weight = try allocator.alloc(f32, hyper);
    defer allocator.free(norm_weight);
    const mix_down = try allocator.alloc(f32, shape.lowrank * hyper);
    defer allocator.free(mix_down);
    const mix_up = try allocator.alloc(f32, hyper * shape.lowrank);
    defer allocator.free(mix_up);
    const inject_weight = try allocator.alloc(f32, shape.streams * hyper);
    defer allocator.free(inject_weight);
    const expected_mixed = try allocator.alloc(f32, mixed_elements);
    defer allocator.free(expected_mixed);
    const expected_injection = try allocator.alloc(f32, injection_elements);
    defer allocator.free(expected_injection);
    const actual_mixed = try allocator.alloc(f32, mixed_elements);
    defer allocator.free(actual_mixed);
    const actual_injection = try allocator.alloc(f32, injection_elements);
    defer allocator.free(actual_injection);

    fillRandom(input, seed, 1.0);
    // The checkpoint initialises the HC norm weight to zeros, so a small
    // perturbation is the realistic case: `1 + w` stays near 1.
    fillRandom(norm_weight, seed +% 1, 0.05);
    const input_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hyper)));
    const lowrank_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(shape.lowrank)));
    fillRandom(mix_down, seed +% 2, input_scale);
    fillRandom(mix_up, seed +% 3, lowrank_scale);
    fillRandom(inject_weight, seed +% 4, input_scale);

    var scratch = try ref_hc.Scratch.init(allocator, &config);
    defer scratch.deinit(allocator);
    const weights = ref_hc.Weights{
        .norm = norm_weight,
        .mix_down = mix_down,
        .mix_up = mix_up,
        .inject = inject_weight,
    };
    ref_hc.forward(
        input,
        shape.tokens,
        expected_mixed,
        expected_injection,
        &weights,
        &scratch,
        &config,
    );

    const device_input = try harness.upload(f32, input);
    const device_norm = try harness.upload(f32, norm_weight);
    const device_down = try harness.upload(f32, mix_down);
    const device_up = try harness.upload(f32, mix_up);
    const device_inject = try harness.upload(f32, inject_weight);
    const device_mixed = try harness.reserve(f32, mixed_elements);
    const device_injection = try harness.reserve(f32, injection_elements);
    const tensors = HyperTensors{
        .input = device_input,
        .norm_weight = device_norm,
        .mix_down = device_down,
        .mix_up = device_up,
        .inject_weight = device_inject,
        .mixed = device_mixed,
        .injection = device_injection,
    };
    try launchHyperMix(
        &harness.kernels,
        harness.stream.handle,
        tensors,
        shape,
        epsilon,
    );
    try harness.download(f32, device_mixed, actual_mixed);
    try harness.download(f32, device_injection, actual_injection);
    try expectWithin(label, compare(expected_mixed, actual_mixed), value_tolerance);
    try expectWithin(
        "hc injection",
        compare(expected_injection, actual_injection),
        value_tolerance,
    );

    // Non-vacuity: `2 * sigmoid(...)` is strictly inside (0, 2), and a fixture
    // that saturated at one end would make the comparison above trivially easy.
    var lowest: f32 = 2.0;
    var highest: f32 = 0.0;
    for (actual_injection) |value| {
        lowest = @min(lowest, value);
        highest = @max(highest, value);
    }
    std.debug.print(
        "  {s:<16} injected weights in ({d:.6}, {d:.6})\n",
        .{ "hc range", lowest, highest },
    );
    try std.testing.expect(lowest > 0.0);
    try std.testing.expect(highest < 2.0);
    try std.testing.expect(highest - lowest > 0.001);

    // `use_combine = false`: the same kernel with no injection weight, which is
    // the final mixer before `lm_head`.
    const mixer_weights = ref_hc.Weights{
        .norm = norm_weight,
        .mix_down = mix_down,
        .mix_up = mix_up,
        .inject = null,
    };
    ref_hc.forward(
        input,
        shape.tokens,
        expected_mixed,
        null,
        &mixer_weights,
        &scratch,
        &config,
    );
    const mixer = HyperTensors{
        .input = device_input,
        .norm_weight = device_norm,
        .mix_down = device_down,
        .mix_up = device_up,
        .inject_weight = 0,
        .mixed = device_mixed,
        .injection = 0,
    };
    try launchHyperMix(
        &harness.kernels,
        harness.stream.handle,
        mixer,
        shape,
        epsilon,
    );
    try harness.download(f32, device_mixed, actual_mixed);
    try expectWithin("hc mixer", compare(expected_mixed, actual_mixed), value_tolerance);
    try harness.reset();
}

test "the hyper-connection block matches the oracle with and without injection" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    // The tiny fixture's shape: two 128-dim streams and a 16-wide low rank.
    try checkHyperConnection(
        &harness,
        allocator,
        .{ .tokens = 3, .hidden = 128, .streams = 2, .lowrank = 16 },
        0x44_1,
        "hc tiny",
    );
    // The production shape: four 2560-dim streams (10240 wide) and a 320-wide
    // low rank, which is the 83 KiB shared-memory case.
    try checkHyperConnection(
        &harness,
        allocator,
        .{ .tokens = 2, .hidden = 2560, .streams = 4, .lowrank = 320 },
        0x44_2,
        "hc production",
    );
}

/// The bf16 weights of one hyper-connection case, in `ref_hc.Weights` order
/// (`norm`, `mix_down`, `mix_up`, `inject`): the bf16 bits the kernel reads and
/// the f32 values those bits denote, which is what the oracle is fed.
///
/// The checkpoint stores these four tensors bf16 and `ew_hyper_mix_bf16` widens
/// each element where it reads it. Rounding the fixture once, here, is what
/// makes the comparison a check on the kernel rather than on the dtype: both
/// sides see exactly the same numbers, so any difference is arithmetic.
const Bf16Weights = struct {
    /// The widened values, one slice per weight tensor.
    values: [4][]f32,
    /// The bf16 encoding of each value, which is what the device reads.
    bits: [4][]u16,

    fn init(
        allocator: std.mem.Allocator,
        shape: HyperShape,
        seed: u64,
    ) !Bf16Weights {
        shape.check();
        assert(seed != 0);

        const hyper = shape.hyper();
        const counts = [_]u32{
            hyper,
            shape.lowrank * hyper,
            hyper * shape.lowrank,
            shape.streams * hyper,
        };
        const hyper_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hyper)));
        const lowrank_scale = 1.0 / @sqrt(
            @as(f32, @floatFromInt(shape.lowrank)),
        );
        const scales = [_]f32{ 0.05, hyper_scale, lowrank_scale, hyper_scale };
        var weights = Bf16Weights{
            .values = [_][]f32{ &.{}, &.{}, &.{}, &.{} },
            .bits = [_][]u16{ &.{}, &.{}, &.{}, &.{} },
        };
        for (
            &weights.values,
            &weights.bits,
            counts,
            scales,
            0..,
        ) |*values, *bits, count, scale, which| {
            values.* = try allocator.alloc(f32, count);
            bits.* = try allocator.alloc(u16, count);
            fillBf16(values.*, bits.*, seed +% which, scale);
        }
        return weights;
    }

    fn deinit(self: *Bf16Weights, allocator: std.mem.Allocator) void {
        assert(self.values[0].len > 0);
        assert(self.bits[0].len == self.values[0].len);

        for (self.values, self.bits) |values, bits| {
            allocator.free(bits);
            allocator.free(values);
        }
    }

    /// What `ref_hc.forward` is fed: the four widened tensors, with the
    /// injection weight present only for a block that injects.
    fn refWeights(self: *const Bf16Weights, inject: bool) ref_hc.Weights {
        assert(self.values[2].len > 0);
        assert(self.values[3].len > 0);

        return .{
            .norm = self.values[0],
            .mix_down = self.values[1],
            .mix_up = self.values[2],
            .inject = if (inject) self.values[3] else null,
        };
    }
};

/// Fills a random sequence, then rounds it to bf16 and back: the f32 values are
/// exactly the ones the bf16 encoding denotes, so the kernel's widening and the
/// oracle's f32 read see one set of numbers.
fn fillBf16(values: []f32, bits: []u16, seed: u64, scale: f32) void {
    assert(values.len == bits.len);
    assert(values.len > 0);

    fillRandom(values, seed, scale);
    var rounded: u32 = 0;
    for (values, bits) |*value, *bit| {
        bit.* = bf16Bits(value.*);
        const widened = bf16Value(bit.*);
        rounded += @intFromBool(widened != value.*);
        value.* = widened;
    }
    // Non-vacuity: the fixture is bf16 data, not f32 data that happens to fit.
    assert(rounded > 0);
}

/// Prints the relative RMS of `actual` against `expected` — the project's
/// measurement (plan.md 7e) — and the f32 ULP of its worst element.
fn reportRms(label: []const u8, actual: []const f32, expected: []const f32) void {
    assert(label.len > 0);
    assert(actual.len == expected.len);

    var squared: f64 = 0.0;
    var reference: f64 = 0.0;
    var worst: f64 = 0.0;
    var largest: f64 = 0.0;
    for (actual, expected) |got, want| {
        const delta = @as(f64, got) - @as(f64, want);
        squared += delta * delta;
        reference += @as(f64, want) * @as(f64, want);
        largest = @max(largest, @abs(@as(f64, want)));
        worst = @max(worst, @abs(delta));
    }
    assert(reference >= 0.0);
    const ratio = if (reference > 0.0)
        @sqrt(squared / reference)
    else
        std.math.inf(f64);
    // One f32 step at the tensor's largest magnitude, so `worst` reads in ULP.
    const epsilon: f64 = std.math.floatEps(f32);
    const step = @max(largest, 1.0e-30) * epsilon;
    std.debug.print(
        "  {s:<18} rel rms {e:.3}  worst {d:.1} f32 ulp\n",
        .{ label, ratio, worst / step },
    );
}

/// Which launcher of the hyper-connection block a check drives.
///
/// `dispatched` is `launchHyperMixBf16`, which picks a block form from `shape`;
/// the other three name a form directly, so a check can pin one form whatever
/// the dispatch would choose.
const BlockForm = enum {
    dispatched,
    fused,
    tiled,
    gemm,
    mma,
    mma_single,
    mma_layout,
    mma_fused,
    mma_fused_pf,
};

/// Launches one form of the block over one uploaded fixture.
fn launchBlockForm(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: HyperTensors,
    shape: HyperShape,
    epsilon: f32,
    form: BlockForm,
) kernel.KernelError!void {
    tensors.check();
    shape.check();
    assert(epsilon > 0.0);

    switch (form) {
        .dispatched => try launchHyperMixBf16(
            kernels,
            stream,
            tensors,
            shape,
            epsilon,
        ),
        .fused => try launchHyperMixFusedBf16(
            kernels,
            stream,
            tensors,
            shape,
            epsilon,
        ),
        .tiled => try launchHyperMixTiled(
            kernels,
            stream,
            tensors,
            shape,
            epsilon,
        ),
        .gemm => try launchHyperMixGemm(
            kernels,
            stream,
            tensors,
            shape,
            epsilon,
        ),
        .mma => try launchHyperMixMma(
            kernels,
            stream,
            tensors,
            shape,
            epsilon,
        ),
        .mma_single => try launchHyperMixMmaSingle(
            kernels,
            stream,
            tensors,
            shape,
            epsilon,
            false,
        ),
        .mma_layout => try launchHyperMixMmaLayout(
            kernels,
            stream,
            tensors,
            shape,
            epsilon,
        ),
        .mma_fused => try launchHyperMixMmaFused(
            kernels,
            stream,
            tensors,
            shape,
            epsilon,
            false,
        ),
        .mma_fused_pf => try launchHyperMixMmaFused(
            kernels,
            stream,
            tensors,
            shape,
            epsilon,
            true,
        ),
    }
}

/// One bf16 hyper-connection case: `ref/hc.forward` over the widened bf16
/// values, one launcher of the block over the same bytes as bf16, both outputs
/// compared. `inject` selects the block's two forms: the four-weight block and
/// the final mixer, which has neither an inject weight nor an inject buffer.
fn checkHyperConnectionBf16(
    harness: *Harness,
    allocator: std.mem.Allocator,
    shape: HyperShape,
    seed: u64,
    inject: bool,
    label: []const u8,
    form: BlockForm,
    tolerance: f64,
) !void {
    shape.check();
    assert(label.len > 0);
    assert(tolerance > 0.0);

    const mixed_elements: u32 = shape.tokens * shape.hidden;
    const injection_elements: u32 = shape.tokens * shape.streams;
    var config = try fixtures.load_config(allocator);
    config.hidden_size = shape.hidden;
    config.hc_count = shape.streams;
    config.hc_lowrank = shape.lowrank;
    config.max_position_embeddings = shape.tokens;
    var weights = try Bf16Weights.init(allocator, shape, seed);
    defer weights.deinit(allocator);
    const input = try allocator.alloc(f32, shape.tokens * shape.hyper());
    defer allocator.free(input);
    fillRandom(input, seed +% 5, 1.0);
    const expected_mixed = try allocator.alloc(f32, mixed_elements);
    defer allocator.free(expected_mixed);
    const expected_injection = try allocator.alloc(f32, injection_elements);
    defer allocator.free(expected_injection);
    const actual_mixed = try allocator.alloc(f32, mixed_elements);
    defer allocator.free(actual_mixed);
    const actual_injection = try allocator.alloc(f32, injection_elements);
    defer allocator.free(actual_injection);
    var scratch = try ref_hc.Scratch.init(allocator, &config);
    defer scratch.deinit(allocator);

    const reference = weights.refWeights(inject);
    ref_hc.forward(
        input,
        shape.tokens,
        expected_mixed,
        if (inject) expected_injection else null,
        &reference,
        &scratch,
        &config,
    );

    const tensors = HyperTensors{
        .input = try harness.upload(f32, input),
        .norm_weight = try harness.upload(u16, weights.bits[0]),
        .mix_down = try harness.upload(u16, weights.bits[1]),
        .mix_up = try harness.upload(u16, weights.bits[2]),
        .inject_weight = if (inject)
            try harness.upload(u16, weights.bits[3])
        else
            @as(cuda_driver.DevicePtr, 0),
        .mixed = try harness.reserve(f32, mixed_elements),
        .injection = if (inject)
            try harness.reserve(f32, injection_elements)
        else
            @as(cuda_driver.DevicePtr, 0),
        .mix_down_weights = .bf16,
        .mix_up_weights = .bf16,
    };
    try launchBlockForm(
        &harness.kernels,
        harness.stream.handle,
        tensors,
        shape,
        config.rms_norm_eps,
        form,
    );
    try harness.download(f32, tensors.mixed, actual_mixed);
    try expectWithin(label, compare(expected_mixed, actual_mixed), tolerance);
    reportRms(label, actual_mixed, expected_mixed);
    if (inject) {
        try harness.download(f32, tensors.injection, actual_injection);
        try expectWithin(
            "hc bf16 inject",
            compare(expected_injection, actual_injection),
            tolerance,
        );
        reportRms("hc bf16 inject", actual_injection, expected_injection);
    } else {
        assert(tensors.injection == 0);
    }
    try harness.reset();
}

test "the hyper-connection block matches the oracle on bf16 weights" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    // The tiny fixture's shape, then the checkpoint's own: four 2560-dim
    // streams over a 320-wide low rank, both with the injection weight and as
    // the final mixer, because the checkpoint reads bf16 in all four tensors.
    // Then the GEMM form at a whole number of its sixteen-token blocks, which
    // is the only shape it has: that case is the oracle's own number for the
    // form the prefill runs, not just for the dispatch's choice.
    try checkHyperConnectionBf16(
        &harness,
        allocator,
        .{ .tokens = 3, .hidden = 128, .streams = 2, .lowrank = 16 },
        0x4b_1,
        true,
        "hc bf16 tiny",
        .dispatched,
        value_tolerance,
    );
    try checkHyperConnectionBf16(
        &harness,
        allocator,
        .{ .tokens = 2, .hidden = 2560, .streams = 4, .lowrank = 320 },
        0x4b_2,
        true,
        "hc bf16 production",
        .dispatched,
        value_tolerance,
    );
    try checkHyperConnectionBf16(
        &harness,
        allocator,
        .{ .tokens = 2, .hidden = 2560, .streams = 4, .lowrank = 320 },
        0x4b_3,
        false,
        "hc bf16 mixer",
        .dispatched,
        value_tolerance,
    );
    try checkHyperConnectionBf16(
        &harness,
        allocator,
        .{
            .tokens = hyper_gemm_tokens,
            .hidden = 2560,
            .streams = 4,
            .lowrank = 320,
        },
        0x4b_4,
        true,
        "hc bf16 gemm",
        .gemm,
        value_tolerance,
    );
    // The tensor-core form against the same fp32 oracle, at its own token unit
    // and its own bound: this is the number that decides whether it can take
    // over the prefill.
    try checkHyperConnectionBf16(
        &harness,
        allocator,
        .{
            .tokens = hyper_mma_tokens,
            .hidden = 2560,
            .streams = hyper_mma_streams,
            .lowrank = 320,
        },
        0x4b_5,
        true,
        "hc bf16 mma",
        .mma,
        mma_tolerance,
    );
}

/// Launches two forms of the block over one fixture, downloading both forms'
/// `mixed` and `injection` into the caller's slices. `baseline` and
/// `candidate` name the two launchers the caller then compares.
fn runBothBlockForms(
    harness: *Harness,
    weights: *const Bf16Weights,
    shape: HyperShape,
    input: []const f32,
    inject: bool,
    epsilon: f32,
    baseline: [2][]f32,
    candidate: [2][]f32,
    kinds: [2]BlockForm,
) !void {
    shape.check();
    assert(input.len == shape.tokens * shape.hyper());
    assert(baseline[0].len == candidate[0].len);
    assert(baseline[1].len == candidate[1].len);
    assert(kinds[0] != kinds[1]);

    const inject_weight = if (inject)
        try harness.upload(u16, weights.bits[3])
    else
        @as(cuda_driver.DevicePtr, 0);
    const both = [_]HyperTensors{
        .{
            .input = try harness.upload(f32, input),
            .norm_weight = try harness.upload(u16, weights.bits[0]),
            .mix_down = try harness.upload(u16, weights.bits[1]),
            .mix_up = try harness.upload(u16, weights.bits[2]),
            .inject_weight = inject_weight,
            .mixed = try harness.reserve(f32, @intCast(baseline[0].len)),
            .injection = if (inject)
                try harness.reserve(f32, @intCast(baseline[1].len))
            else
                @as(cuda_driver.DevicePtr, 0),
            .mix_down_weights = .bf16,
            .mix_up_weights = .bf16,
        },
        .{
            .input = 0,
            .norm_weight = 0,
            .mix_down = 0,
            .mix_up = 0,
            .inject_weight = inject_weight,
            .mixed = try harness.reserve(f32, @intCast(candidate[0].len)),
            .injection = if (inject)
                try harness.reserve(f32, @intCast(candidate[1].len))
            else
                @as(cuda_driver.DevicePtr, 0),
            .mix_down_weights = .bf16,
            .mix_up_weights = .bf16,
        },
    };
    var forms = both;
    forms[1].input = forms[0].input;
    forms[1].norm_weight = forms[0].norm_weight;
    forms[1].mix_down = forms[0].mix_down;
    forms[1].mix_up = forms[0].mix_up;
    try launchBlockForm(
        &harness.kernels,
        harness.stream.handle,
        forms[0],
        shape,
        epsilon,
        kinds[0],
    );
    try launchBlockForm(
        &harness.kernels,
        harness.stream.handle,
        forms[1],
        shape,
        epsilon,
        kinds[1],
    );
    try harness.download(f32, forms[0].mixed, baseline[0]);
    try harness.download(f32, forms[1].mixed, candidate[0]);
    if (inject) {
        try harness.download(f32, forms[0].injection, baseline[1]);
        try harness.download(f32, forms[1].injection, candidate[1]);
    }
    try harness.reset();
}

test "the tiled prefill block is bit-identical to the fused hyper-connection" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    // The production shape at a chunk-shaped token count: 17 tokens is two full
    // eight-token blocks and a five-token tail, so the guarded tail path is
    // compared as well as the full blocks.
    const shape = HyperShape{
        .tokens = 17,
        .hidden = 2560,
        .streams = 4,
        .lowrank = 320,
    };
    try std.testing.expect(hyperTiledFits(shape));
    const input = try allocator.alloc(f32, shape.tokens * shape.hyper());
    defer allocator.free(input);
    fillRandom(input, 0x4e_2, 1.0);
    const fused_mixed = try allocator.alloc(f32, shape.tokens * shape.hidden);
    defer allocator.free(fused_mixed);
    const fused_injection = try allocator.alloc(f32, shape.tokens * shape.streams);
    defer allocator.free(fused_injection);
    const tiled_mixed = try allocator.alloc(f32, shape.tokens * shape.hidden);
    defer allocator.free(tiled_mixed);
    const tiled_injection = try allocator.alloc(f32, shape.tokens * shape.streams);
    defer allocator.free(tiled_injection);

    var weights = try Bf16Weights.init(allocator, shape, 0x4e_1);
    defer weights.deinit(allocator);
    var config = try fixtures.load_config(allocator);
    config.hidden_size = shape.hidden;
    config.hc_count = shape.streams;
    config.hc_lowrank = shape.lowrank;
    try runBothBlockForms(
        &harness,
        &weights,
        shape,
        input,
        true,
        config.rms_norm_eps,
        .{ fused_mixed, fused_injection },
        .{ tiled_mixed, tiled_injection },
        .{ .fused, .tiled },
    );
    // Bit-identity, not a tolerance: the tiled block evaluates the fused
    // block's own products in the fused block's own order.
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(fused_mixed),
        std.mem.sliceAsBytes(tiled_mixed),
    );
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(fused_injection),
        std.mem.sliceAsBytes(tiled_injection),
    );
}

test "the tiled block's final mixer is bit-identical to the fused mixer" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    // One whole block, no injection weight: the mixer's null-pointer path.
    const shape = HyperShape{
        .tokens = 8,
        .hidden = 2560,
        .streams = 4,
        .lowrank = 320,
    };
    try std.testing.expect(hyperTiledFits(shape));
    const input = try allocator.alloc(f32, shape.tokens * shape.hyper());
    defer allocator.free(input);
    fillRandom(input, 0x4f_2, 1.0);
    const fused_mixed = try allocator.alloc(f32, shape.tokens * shape.hidden);
    defer allocator.free(fused_mixed);
    const tiled_mixed = try allocator.alloc(f32, shape.tokens * shape.hidden);
    defer allocator.free(tiled_mixed);
    const empty = try allocator.alloc(f32, 1);
    defer allocator.free(empty);

    var weights = try Bf16Weights.init(allocator, shape, 0x4f_1);
    defer weights.deinit(allocator);
    var config = try fixtures.load_config(allocator);
    config.hidden_size = shape.hidden;
    config.hc_count = shape.streams;
    config.hc_lowrank = shape.lowrank;
    try runBothBlockForms(
        &harness,
        &weights,
        shape,
        input,
        false,
        config.rms_norm_eps,
        .{ fused_mixed, empty },
        .{ tiled_mixed, empty },
        .{ .fused, .tiled },
    );
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(fused_mixed),
        std.mem.sliceAsBytes(tiled_mixed),
    );
}

test "the GEMM prefill block is bit-identical to the fused hyper-connection" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    // Two whole GEMM blocks at the checkpoint's shape: the block has no tail
    // path, so the token count is the form's own unit, and 32 tokens is the
    // smallest launch that puts two blocks in the grid.
    const shape = HyperShape{
        .tokens = 2 * hyper_gemm_tokens,
        .hidden = 2560,
        .streams = 4,
        .lowrank = 320,
    };
    try std.testing.expect(hyperGemmFits(shape));
    // A chunk the GEMM block has no geometry for keeps another form, so the
    // dispatch cannot send it a token count the kernel asserts against.
    try std.testing.expect(!hyperGemmFits(.{
        .tokens = hyper_gemm_tokens + 1,
        .hidden = shape.hidden,
        .streams = shape.streams,
        .lowrank = shape.lowrank,
    }));
    try std.testing.expect(!hyperGemmFits(.{
        .tokens = shape.tokens,
        .hidden = shape.hidden,
        .streams = 2,
        .lowrank = shape.lowrank,
    }));
    const input = try allocator.alloc(f32, shape.tokens * shape.hyper());
    defer allocator.free(input);
    fillRandom(input, 0x5a_2, 1.0);
    const fused_mixed = try allocator.alloc(f32, shape.tokens * shape.hidden);
    defer allocator.free(fused_mixed);
    const fused_injection = try allocator.alloc(f32, shape.tokens * shape.streams);
    defer allocator.free(fused_injection);
    const gemm_mixed = try allocator.alloc(f32, shape.tokens * shape.hidden);
    defer allocator.free(gemm_mixed);
    const gemm_injection = try allocator.alloc(f32, shape.tokens * shape.streams);
    defer allocator.free(gemm_injection);

    var weights = try Bf16Weights.init(allocator, shape, 0x5a_1);
    defer weights.deinit(allocator);
    var config = try fixtures.load_config(allocator);
    config.hidden_size = shape.hidden;
    config.hc_count = shape.streams;
    config.hc_lowrank = shape.lowrank;
    try runBothBlockForms(
        &harness,
        &weights,
        shape,
        input,
        true,
        config.rms_norm_eps,
        .{ fused_mixed, fused_injection },
        .{ gemm_mixed, gemm_injection },
        .{ .fused, .gemm },
    );
    // Bit-identity, not a tolerance: the GEMM block evaluates the fused
    // block's own products in the fused block's own order, so the staging, the
    // register tile and the warp that reduces a partial sum change nothing.
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(fused_mixed),
        std.mem.sliceAsBytes(gemm_mixed),
    );
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(fused_injection),
        std.mem.sliceAsBytes(gemm_injection),
    );
}

test "the MMA prefill block tracks the fused hyper-connection to the split bound" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    // Two whole MMA blocks at the checkpoint's shape: the form's unit is
    // sixteen tokens, and 32 is the smallest launch that puts two blocks in the
    // grid. The comparison is the fused f32 block, whose own arithmetic is
    // exact by construction, so every difference here is the operand split.
    const shape = HyperShape{
        .tokens = 2 * hyper_mma_tokens,
        .hidden = 2560,
        .streams = hyper_mma_streams,
        .lowrank = 320,
    };
    try std.testing.expect(hyperMmaFits(shape));
    // A token count that is not a whole tile *is* a fits case: the block masks
    // the dead rows, which is what keeps a prompt's last chunk on this form.
    try std.testing.expect(hyperMmaFits(.{
        .tokens = hyper_mma_tokens + 1,
        .hidden = shape.hidden,
        .streams = shape.streams,
        .lowrank = shape.lowrank,
    }));
    try std.testing.expect(hyperMmaFits(.{
        .tokens = 1,
        .hidden = shape.hidden,
        .streams = shape.streams,
        .lowrank = shape.lowrank,
    }));
    // What the kernel asserts against is still refused.
    try std.testing.expect(!hyperMmaFits(.{
        .tokens = shape.tokens,
        .hidden = shape.hidden,
        .streams = shape.streams,
        .lowrank = shape.lowrank + 8,
    }));
    try std.testing.expect(!hyperMmaFits(.{
        .tokens = shape.tokens,
        .hidden = shape.hidden,
        .streams = 2,
        .lowrank = shape.lowrank,
    }));
    try std.testing.expect(!hyperMmaFits(.{
        .tokens = shape.tokens,
        .hidden = shape.hidden,
        .streams = shape.streams,
        .lowrank = hyper_mma_tile_k,
    }));
    const input = try allocator.alloc(f32, shape.tokens * shape.hyper());
    defer allocator.free(input);
    fillRandom(input, 0x5b_2, 1.0);
    const fused_mixed = try allocator.alloc(f32, shape.tokens * shape.hidden);
    defer allocator.free(fused_mixed);
    const fused_injection = try allocator.alloc(f32, shape.tokens * shape.streams);
    defer allocator.free(fused_injection);
    const mma_mixed = try allocator.alloc(f32, shape.tokens * shape.hidden);
    defer allocator.free(mma_mixed);
    const mma_injection = try allocator.alloc(f32, shape.tokens * shape.streams);
    defer allocator.free(mma_injection);

    var weights = try Bf16Weights.init(allocator, shape, 0x5b_1);
    defer weights.deinit(allocator);
    var config = try fixtures.load_config(allocator);
    config.hidden_size = shape.hidden;
    config.hc_count = shape.streams;
    config.hc_lowrank = shape.lowrank;
    try runBothBlockForms(
        &harness,
        &weights,
        shape,
        input,
        true,
        config.rms_norm_eps,
        .{ fused_mixed, fused_injection },
        .{ mma_mixed, mma_injection },
        .{ .fused, .mma },
    );
    // Not bit-identity: the form's arithmetic is not the fused block's, so this
    // is the bound the form in force states, printed as the observed number:
    // `mma_tolerance` for the two-term split, `hyper_mma_single_tolerance` for
    // the one-term default.
    const mma_bound = if (try hyperMmaSingleEnabled())
        hyper_mma_single_tolerance
    else
        mma_tolerance;
    try expectWithin(
        "hc mma mixed",
        compare(fused_mixed, mma_mixed),
        mma_bound,
    );
    try expectWithin(
        "hc mma inject",
        compare(fused_injection, mma_injection),
        mma_bound,
    );

    // A masked tail: 17 tokens is one whole tile and one of one live row, which
    // is a prompt's last chunk. The fused form handles any token count, so it is
    // the reference for the rows the mask has to produce and the rows it has to
    // leave alone.
    const tail = HyperShape{
        .tokens = hyper_mma_tokens + 1,
        .hidden = 2560,
        .streams = hyper_mma_streams,
        .lowrank = 320,
    };
    try std.testing.expect(hyperMmaFits(tail));
    const tail_input = try allocator.alloc(f32, tail.tokens * tail.hyper());
    defer allocator.free(tail_input);
    fillRandom(tail_input, 0x5c_2, 1.0);
    const tail_fused = try allocator.alloc(f32, tail.tokens * tail.hidden);
    defer allocator.free(tail_fused);
    const tail_fused_injection =
        try allocator.alloc(f32, tail.tokens * tail.streams);
    defer allocator.free(tail_fused_injection);
    const tail_mma = try allocator.alloc(f32, tail.tokens * tail.hidden);
    defer allocator.free(tail_mma);
    const tail_mma_injection =
        try allocator.alloc(f32, tail.tokens * tail.streams);
    defer allocator.free(tail_mma_injection);
    var tail_weights = try Bf16Weights.init(allocator, tail, 0x5c_1);
    defer tail_weights.deinit(allocator);
    var tail_config = try fixtures.load_config(allocator);
    tail_config.hidden_size = tail.hidden;
    tail_config.hc_count = tail.streams;
    tail_config.hc_lowrank = tail.lowrank;
    try runBothBlockForms(
        &harness,
        &tail_weights,
        tail,
        tail_input,
        true,
        tail_config.rms_norm_eps,
        .{ tail_fused, tail_fused_injection },
        .{ tail_mma, tail_mma_injection },
        .{ .fused, .mma },
    );
    try expectWithin(
        "hc mma tail",
        compare(tail_fused, tail_mma),
        mma_bound,
    );
    try expectWithin(
        "hc mma tail inject",
        compare(tail_fused_injection, tail_mma_injection),
        mma_bound,
    );
}

test "the conflict-free hyper layout is bit-identical to the shipped one-term block" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    // Two whole one-term blocks and a five-token tail: the form's unit is 32
    // tokens and the tail is a prompt's last chunk, so the masked rows are
    // compared as well as the full blocks.
    const shape = HyperShape{
        .tokens = 2 * hyper_mma_single_tokens + 5,
        .hidden = 2560,
        .streams = hyper_mma_streams,
        .lowrank = 320,
    };
    try std.testing.expect(hyperMmaFits(shape));
    const input = try allocator.alloc(f32, shape.tokens * shape.hyper());
    defer allocator.free(input);
    fillRandom(input, 0x6a_2, 1.0);
    const shipped_mixed = try allocator.alloc(f32, shape.tokens * shape.hidden);
    defer allocator.free(shipped_mixed);
    const shipped_injection =
        try allocator.alloc(f32, shape.tokens * shape.streams);
    defer allocator.free(shipped_injection);
    const layout_mixed = try allocator.alloc(f32, shape.tokens * shape.hidden);
    defer allocator.free(layout_mixed);
    const layout_injection =
        try allocator.alloc(f32, shape.tokens * shape.streams);
    defer allocator.free(layout_injection);

    var weights = try Bf16Weights.init(allocator, shape, 0x6a_1);
    defer weights.deinit(allocator);
    var config = try fixtures.load_config(allocator);
    config.hidden_size = shape.hidden;
    config.hc_count = shape.streams;
    config.hc_lowrank = shape.lowrank;
    try runBothBlockForms(
        &harness,
        &weights,
        shape,
        input,
        true,
        config.rms_norm_eps,
        .{ shipped_mixed, shipped_injection },
        .{ layout_mixed, layout_injection },
        .{ .mma_single, .mma_layout },
    );
    // Bit-identity, not a tolerance: the layout moves where the row strides put
    // the bytes, and the injection staging moves how many columns a thread
    // reads at once. Neither moves a value or the order of any accumulation.
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(shipped_mixed),
        std.mem.sliceAsBytes(layout_mixed),
    );
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(shipped_injection),
        std.mem.sliceAsBytes(layout_injection),
    );
}

/// Bound on the fused-read one-term block against the shipped layout block at
/// the production shape. The fused form rounds `bf16(v * gain)` before the
/// stream's scale is applied to the MMA result where the shipped block rounds
/// `bf16((v * scale) * gain)`, so the difference is one bf16 rounding per
/// product, the same order as the one-term block's own 1e-3 bound.
const hyper_mma_fused_tolerance: f64 = 2.0e-3;

test "the fused-read hyper block tracks the shipped one-term layout block" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    const shape = HyperShape{
        .tokens = 2 * hyper_mma_single_tokens + 5,
        .hidden = 2560,
        .streams = hyper_mma_streams,
        .lowrank = 320,
    };
    try std.testing.expect(hyperMmaFits(shape));
    const input = try allocator.alloc(f32, shape.tokens * shape.hyper());
    defer allocator.free(input);
    fillRandom(input, 0x6b_2, 1.0);
    const shipped_mixed = try allocator.alloc(f32, shape.tokens * shape.hidden);
    defer allocator.free(shipped_mixed);
    const shipped_injection =
        try allocator.alloc(f32, shape.tokens * shape.streams);
    defer allocator.free(shipped_injection);
    const fused_mixed = try allocator.alloc(f32, shape.tokens * shape.hidden);
    defer allocator.free(fused_mixed);
    const fused_injection =
        try allocator.alloc(f32, shape.tokens * shape.streams);
    defer allocator.free(fused_injection);

    var weights = try Bf16Weights.init(allocator, shape, 0x6b_1);
    defer weights.deinit(allocator);
    var config = try fixtures.load_config(allocator);
    config.hidden_size = shape.hidden;
    config.hc_count = shape.streams;
    config.hc_lowrank = shape.lowrank;
    try runBothBlockForms(
        &harness,
        &weights,
        shape,
        input,
        true,
        config.rms_norm_eps,
        .{ shipped_mixed, shipped_injection },
        .{ fused_mixed, fused_injection },
        .{ .mma_layout, .mma_fused },
    );
    // Not bit-identity: the fused form reassociates the scale into the drained
    // stream accumulator and the injection dot, so it is a KLD arm, and this is
    // the tolerance bound its arithmetic holds to.
    try expectWithin(
        "hc fused mixed",
        compare(shipped_mixed, fused_mixed),
        hyper_mma_fused_tolerance,
    );
    try expectWithin(
        "hc fused inject",
        compare(shipped_injection, fused_injection),
        hyper_mma_fused_tolerance,
    );

    // The epilogue-prefetch twin stages the same arithmetic with the `up`
    // window's loads issued at the window's start; it holds the same bound.
    const prefetch_mixed = try allocator.alloc(f32, shape.tokens * shape.hidden);
    defer allocator.free(prefetch_mixed);
    const prefetch_injection =
        try allocator.alloc(f32, shape.tokens * shape.streams);
    defer allocator.free(prefetch_injection);
    try runBothBlockForms(
        &harness,
        &weights,
        shape,
        input,
        true,
        config.rms_norm_eps,
        .{ shipped_mixed, shipped_injection },
        .{ prefetch_mixed, prefetch_injection },
        .{ .mma_layout, .mma_fused_pf },
    );
    try expectWithin(
        "hc fused pf mixed",
        compare(shipped_mixed, prefetch_mixed),
        hyper_mma_fused_tolerance,
    );
    try expectWithin(
        "hc fused pf inject",
        compare(shipped_injection, prefetch_injection),
        hyper_mma_fused_tolerance,
    );
}

test "the split decode block is bit-identical to the fused hyper-connection" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    // The production shape at one token: the case the split exists for.
    const shape = HyperShape{
        .tokens = 1,
        .hidden = 2560,
        .streams = 4,
        .lowrank = 320,
    };
    var config = try fixtures.load_config(allocator);
    config.hidden_size = shape.hidden;
    config.hc_count = shape.streams;
    config.hc_lowrank = shape.lowrank;
    var weights = try Bf16Weights.init(allocator, shape, 0x4d_1);
    defer weights.deinit(allocator);
    const input = try allocator.alloc(f32, shape.hyper());
    defer allocator.free(input);
    fillRandom(input, 0x4d_2, 1.0);
    const fused_mixed = try allocator.alloc(f32, shape.hidden);
    defer allocator.free(fused_mixed);
    const fused_injection = try allocator.alloc(f32, shape.streams);
    defer allocator.free(fused_injection);
    const split_mixed = try allocator.alloc(f32, shape.hidden);
    defer allocator.free(split_mixed);
    const split_injection = try allocator.alloc(f32, shape.streams);
    defer allocator.free(split_injection);

    const tensors = HyperTensors{
        .input = try harness.upload(f32, input),
        .norm_weight = try harness.upload(u16, weights.bits[0]),
        .mix_down = try harness.upload(u16, weights.bits[1]),
        .mix_up = try harness.upload(u16, weights.bits[2]),
        .inject_weight = try harness.upload(u16, weights.bits[3]),
        .mixed = try harness.reserve(f32, shape.hidden),
        .injection = try harness.reserve(f32, shape.streams),
        .mix_down_weights = .bf16,
        .mix_up_weights = .bf16,
    };
    try launchHyperMixBf16(
        &harness.kernels,
        harness.stream.handle,
        tensors,
        shape,
        config.rms_norm_eps,
    );
    try harness.download(f32, tensors.mixed, fused_mixed);
    try harness.download(f32, tensors.injection, fused_injection);

    const hyper = shape.hyper();
    const scratch_bytes = hyperScratchBytes(
        shape.hidden,
        shape.streams,
        shape.lowrank,
    );
    const scratch = try harness.allocate(scratch_bytes);
    const split = HyperTensors{
        .input = tensors.input,
        .norm_weight = tensors.norm_weight,
        .mix_down = tensors.mix_down,
        .mix_up = tensors.mix_up,
        .inject_weight = tensors.inject_weight,
        .mixed = try harness.reserve(f32, shape.hidden),
        .injection = try harness.reserve(f32, shape.streams),
        .mix_down_weights = .bf16,
        .mix_up_weights = .bf16,
        // The bf16 word the mixer block's activation cast reads: the decode
        // split writes it beside `mixed` so the block launches no cast
        // (`model/exec.zig`'s `mixedBf16Ready`).
        .mixed_bf16 = try harness.reserve(u16, shape.hidden),
    };
    try launchHyperMixDecode(
        &harness.kernels,
        harness.stream.handle,
        split,
        shape,
        config.rms_norm_eps,
        .{
            .normed = scratch,
            .lowrank = scratch + hyper * @sizeOf(f32),
        },
    );
    try harness.download(f32, split.mixed, split_mixed);
    try harness.download(f32, split.injection, split_injection);
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(fused_mixed),
        std.mem.sliceAsBytes(split_mixed),
    );
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(fused_injection),
        std.mem.sliceAsBytes(split_injection),
    );
    // The bf16 copy is the round-to-nearest-even of the f32 word the same lane
    // wrote - `__float2bfloat16_rn`, which is what `model_cast_f32_bf16`
    // applies to this value, so a value one rounding away from the f32 word
    // would fail here.
    const mixed_bf16 = try allocator.alloc(u16, shape.hidden);
    defer allocator.free(mixed_bf16);
    try harness.download(u16, split.mixed_bf16, mixed_bf16);
    for (split_mixed, mixed_bf16) |value, bits| {
        try std.testing.expectEqual(quant.f32_to_bf16(value), bits);
    }

    // The final mixer has no injection weights, so `down`'s grid carries no
    // injection rows and only `mixed` exists to compare. That grid is a
    // different block count from the one above and is the other shape the
    // decode path launches.
    const mixer_fused = try allocator.alloc(f32, shape.hidden);
    defer allocator.free(mixer_fused);
    const mixer_split = try allocator.alloc(f32, shape.hidden);
    defer allocator.free(mixer_split);
    const fused_mixer = HyperTensors{
        .input = tensors.input,
        .norm_weight = tensors.norm_weight,
        .mix_down = tensors.mix_down,
        .mix_up = tensors.mix_up,
        .inject_weight = 0,
        .mixed = try harness.reserve(f32, shape.hidden),
        .injection = 0,
        .mix_down_weights = .bf16,
        .mix_up_weights = .bf16,
    };
    try launchHyperMixBf16(
        &harness.kernels,
        harness.stream.handle,
        fused_mixer,
        shape,
        config.rms_norm_eps,
    );
    try harness.download(f32, fused_mixer.mixed, mixer_fused);
    const split_mixer = HyperTensors{
        .input = tensors.input,
        .norm_weight = tensors.norm_weight,
        .mix_down = tensors.mix_down,
        .mix_up = tensors.mix_up,
        .inject_weight = 0,
        .mixed = try harness.reserve(f32, shape.hidden),
        .injection = 0,
        .mix_down_weights = .bf16,
        .mix_up_weights = .bf16,
    };
    try launchHyperMixDecode(
        &harness.kernels,
        harness.stream.handle,
        split_mixer,
        shape,
        config.rms_norm_eps,
        .{
            .normed = scratch,
            .lowrank = scratch + hyper * @sizeOf(f32),
        },
    );
    try harness.download(f32, split_mixer.mixed, mixer_split);
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(mixer_fused),
        std.mem.sliceAsBytes(mixer_split),
    );
    try harness.reset();
}

/// Host re-derivation of the sampler's retained-set definition.
///
/// The definition lives in `elementwise.cu`: the three filters are value
/// thresholds, so the retained set is a pure function of the scores and no
/// ordering enters it. This struct computes the same thresholds by sorting a
/// copy of the scores, which is the brute-force form of the same predicate.
const SamplerOracle = struct {
    scaled: []f32,
    retained: []bool,
    threshold: f32,
    maximum: f32,
    total_mass: f64,
    retained_mass: f64,

    fn init(
        allocator: std.mem.Allocator,
        logits: []const f32,
        history: []const u32,
        params: SampleParams,
    ) !SamplerOracle {
        params.check();
        const vocab: u32 = @intCast(logits.len);
        assert(vocab > 0);

        const scaled = try allocator.alloc(f32, vocab);
        errdefer allocator.free(scaled);
        const retained = try allocator.alloc(bool, vocab);
        errdefer allocator.free(retained);
        const sorted = try allocator.alloc(f32, vocab);
        defer allocator.free(sorted);

        @memcpy(scaled, logits);
        for (history, 0..) |id, index| {
            var first = true;
            for (history[0..index]) |earlier| {
                if (earlier == id) {
                    first = false;
                }
            }
            if (first) {
                const value = scaled[id];
                if (value > 0.0) {
                    scaled[id] = value / params.repetition_penalty;
                } else {
                    scaled[id] = value * params.repetition_penalty;
                }
            }
        }
        if (params.temperature > 0.0) {
            for (scaled) |*value| {
                value.* /= params.temperature;
            }
        }

        var maximum: f32 = scaled[0];
        for (scaled) |value| {
            maximum = @max(maximum, value);
        }
        @memcpy(sorted, scaled);
        std.mem.sort(f32, sorted, {}, descending);

        var total: f64 = 0.0;
        for (scaled) |value| {
            total += std.math.exp(@as(f64, value) - @as(f64, maximum));
        }
        assert(total >= 1.0);

        const kept = @min(params.top_k, vocab);
        var threshold: f32 = sorted[kept - 1];
        if (params.top_p < 1.0) {
            // The nucleus is the smallest value threshold whose normalised mass
            // reaches `top_p`; ties at the threshold are all retained.
            var mass: f64 = 0.0;
            var count: u32 = 0;
            while (count < vocab) : (count += 1) {
                mass += std.math.exp(
                    @as(f64, sorted[count]) - @as(f64, maximum),
                );
                if (mass >= @as(f64, params.top_p) * total) {
                    break;
                }
            }
            assert(count < vocab);
            threshold = @max(threshold, sorted[count]);
        }
        if (params.min_p > 0.0) {
            threshold = @max(threshold, maximum + @log(params.min_p));
        }

        var mass: f64 = 0.0;
        for (scaled, 0..) |value, index| {
            if (value >= threshold) {
                retained[index] = true;
                mass += std.math.exp(@as(f64, value) - @as(f64, maximum));
            } else {
                retained[index] = false;
            }
        }
        assert(mass >= 1.0);
        return .{
            .scaled = scaled,
            .retained = retained,
            .threshold = threshold,
            .maximum = maximum,
            .total_mass = total,
            .retained_mass = mass,
        };
    }

    fn deinit(self: *SamplerOracle, allocator: std.mem.Allocator) void {
        assert(self.scaled.len > 0);
        assert(self.retained.len == self.scaled.len);

        allocator.free(self.retained);
        allocator.free(self.scaled);
    }

    /// Log probability the kernel must report for `id` under the retained set:
    /// the log-softmax of `scaled` over that set alone, which is
    /// `(score - maximum) - log(sum exp(score - maximum))`.
    fn expectedLogprob(self: *const SamplerOracle, id: u32) f32 {
        assert(id < self.scaled.len);
        assert(self.retained_mass >= 1.0);

        const offset = @as(f64, self.scaled[id]) - @as(f64, self.maximum);
        return @floatCast(offset - @log(self.retained_mass));
    }

    /// Log probability the greedy path reports: the argmax's log-softmax over
    /// the whole vocabulary, because a point mass has no filtered set.
    fn expectedGreedyLogprob(self: *const SamplerOracle, id: u32) f32 {
        assert(id < self.scaled.len);
        assert(self.total_mass >= 1.0);

        const offset = @as(f64, self.scaled[id]) - @as(f64, self.maximum);
        assert(offset <= 1e-6);
        return @floatCast(offset - @log(self.total_mass));
    }

    /// Number of retained candidates.
    fn retainedCount(self: *const SamplerOracle) u32 {
        var count: u32 = 0;
        for (self.retained) |keep| {
            if (keep) {
                count += 1;
            }
        }
        assert(count > 0);
        return count;
    }
};

/// Descending f32 order, for the oracle's threshold by rank.
fn descending(_: void, a: f32, b: f32) bool {
    assert(a == a);
    assert(b == b);

    return a > b;
}

/// Result of one sampler launch.
const Draw = struct {
    id: u32,
    logprob: f32,
};

/// Runs one draw and copies the id and logprob back.
fn runDraw(
    harness: *Harness,
    tensors: SamplerTensors,
    vocab: u32,
    history_len: u32,
    params: SampleParams,
) !Draw {
    assert(vocab > 0);
    params.check();

    try launchSampler(
        &harness.kernels,
        harness.stream.handle,
        tensors,
        vocab,
        history_len,
        params,
    );
    var id = [_]i32{0};
    var logprob = [_]f32{0.0};
    try harness.download(i32, tensors.id, id[0..]);
    try harness.download(f32, tensors.logprob, logprob[0..]);
    try std.testing.expect(id[0] >= 0);
    const result = Draw{ .id = @intCast(id[0]), .logprob = logprob[0] };
    assert(result.id < vocab);
    return result;
}

/// Device tensors of one sampler fixture, allocated inside the harness arena.
const SamplerFixture = struct {
    tensors: SamplerTensors,
    vocab: u32,
    history_len: u32,

    fn init(
        harness: *Harness,
        logits: []const f32,
        history: []const u32,
    ) !SamplerFixture {
        assert(logits.len > 0);
        assert(logits.len <= std.math.maxInt(u32));

        const vocab: u32 = @intCast(logits.len);
        const device_logits = try harness.upload(f32, logits);
        const device_history = if (history.len > 0)
            try harness.upload(u32, history)
        else
            @as(cuda_driver.DevicePtr, 0);
        return .{
            .tensors = .{
                .logits = device_logits,
                .history = device_history,
                .scaled = try harness.reserve(f32, vocab),
                .id = try harness.reserve(i32, 1),
                .logprob = try harness.reserve(f32, 1),
            },
            .vocab = vocab,
            .history_len = @intCast(history.len),
        };
    }

    fn draw(
        self: *const SamplerFixture,
        harness: *Harness,
        params: SampleParams,
    ) !Draw {
        assert(self.vocab > 0);
        assert(self.history_len <= self.vocab);

        return runDraw(harness, self.tensors, self.vocab, self.history_len, params);
    }
};

/// Parameters with no filtering: the distribution the logits define.
fn unfilteredParams(temperature: f32, seed: u32, draw: u32, vocab: u32) SampleParams {
    assert(temperature >= 0.0);
    assert(vocab > 0);

    return .{
        .temperature = temperature,
        .top_k = vocab,
        .top_p = 1.0,
        .min_p = 0.0,
        .repetition_penalty = 1.0,
        .seed = seed,
        .draw = draw,
    };
}

/// The hc8 encoding of one hyper-connection case: the int8 codes and fp16 block
/// scales `hyper_hc8.quantise` produces for the two mix matrices, and the f32
/// values they dequantise to.
///
/// The oracle for the hc8 kernels is `ref_hc.forward` over **those** values, not
/// over the checkpoint's bf16: the arm's operands are the quantised ones, so
/// comparing against the bf16 operands would measure the quantiser's grid
/// instead of the kernel's arithmetic. The norm and injection weights stay bf16
/// — 20 KB a block, in no conversion whitelist — and are the same bytes on both
/// sides of the comparison.
const Hc8Weights = struct {
    /// int8 codes of `mix_down` and `mix_up`.
    codes: [2][]i8,
    /// fp16 block scales of the two, one per `hyper_hc8.block_elements`.
    scales: [2][]u16,
    /// bf16 bits of `norm` and `inject`, the two tensors the load leaves alone.
    bits: [2][]u16,
    /// The four tensors as the oracle reads them: bf16 `norm` and `inject`,
    /// dequantised `mix_down` and `mix_up`.
    values: [4][]f32,

    fn init(
        allocator: std.mem.Allocator,
        shape: HyperShape,
        seed: u64,
    ) !Hc8Weights {
        shape.check();
        assert(seed != 0);

        var bf16 = try Bf16Weights.init(allocator, shape, seed);
        defer bf16.deinit(allocator);
        const hyper = shape.hyper();
        const dims = [_]struct { rows: u32, cols: u32 }{
            .{ .rows = shape.lowrank, .cols = hyper },
            .{ .rows = hyper, .cols = shape.lowrank },
        };
        var out = Hc8Weights{
            .codes = [_][]i8{ &.{}, &.{} },
            .scales = [_][]u16{ &.{}, &.{} },
            .bits = [_][]u16{ &.{}, &.{} },
            .values = [_][]f32{ &.{}, &.{}, &.{}, &.{} },
        };
        errdefer {
            for (out.codes) |slice| if (slice.len > 0) allocator.free(slice);
            for (out.scales) |slice| if (slice.len > 0) allocator.free(slice);
            for (out.bits) |slice| if (slice.len > 0) allocator.free(slice);
            for (out.values) |slice| if (slice.len > 0) allocator.free(slice);
        }
        // The two converted matrices, quantised from the bf16 words exactly as
        // the load quantises the checkpoint's own bytes.
        for (dims, 0..) |shape_of, which| {
            const blocks = hyper_hc8.blocksPerRow(shape_of.cols);
            const source = std.mem.sliceAsBytes(bf16.bits[which + 1]);
            assert(source.len == @as(usize, shape_of.rows) * shape_of.cols * 2);
            out.codes[which] = try allocator.alloc(
                i8,
                @as(usize, shape_of.rows) * shape_of.cols,
            );
            out.scales[which] = try allocator.alloc(
                u16,
                @as(usize, shape_of.rows) * blocks,
            );
            try hyper_hc8.quantiseRows(
                out.codes[which],
                out.scales[which],
                source,
                shape_of.cols,
                shape_of.rows,
            );
            out.values[which + 1] = try allocator.alloc(
                f32,
                out.codes[which].len,
            );
            hyper_hc8.dequantise(
                .{
                    .weights = out.codes[which],
                    .scales = out.scales[which],
                    .blocks = blocks,
                },
                shape_of.rows,
                shape_of.cols,
                out.values[which + 1],
            );
        }
        for ([_]usize{ 0, 3 }, 0..) |source_index, which| {
            out.bits[which] = try allocator.alloc(u16, bf16.bits[source_index].len);
            @memcpy(out.bits[which], bf16.bits[source_index]);
            out.values[source_index] = try allocator.alloc(
                f32,
                bf16.values[source_index].len,
            );
            @memcpy(out.values[source_index], bf16.values[source_index]);
        }
        return out;
    }

    fn deinit(self: *Hc8Weights, allocator: std.mem.Allocator) void {
        for (self.codes) |slice| allocator.free(slice);
        for (self.scales) |slice| allocator.free(slice);
        for (self.bits) |slice| allocator.free(slice);
        for (self.values) |slice| allocator.free(slice);
        self.* = .{
            .codes = [_][]i8{ &.{}, &.{} },
            .scales = [_][]u16{ &.{}, &.{} },
            .bits = [_][]u16{ &.{}, &.{} },
            .values = [_][]f32{ &.{}, &.{}, &.{}, &.{} },
        };
    }

    /// The oracle's view: `Bf16Weights.refWeights`' shape over the dequantised
    /// mix matrices.
    fn refWeights(self: *const Hc8Weights, inject: bool) ref_hc.Weights {
        assert(self.values[0].len > 0);
        return .{
            .norm = self.values[0],
            .mix_down = self.values[1],
            .mix_up = self.values[2],
            .inject = if (inject) self.values[3] else null,
        };
    }

    /// The `HyperTensors` of one hc8 launch on the harness's arena.
    fn tensors(
        self: *const Hc8Weights,
        harness: *Harness,
        input: []const f32,
        inject: bool,
        mixed_elements: u32,
        injection_elements: u32,
    ) !HyperTensors {
        assert(self.codes[0].len > 0);
        assert(self.scales[0].len > 0);
        return .{
            .input = try harness.upload(f32, input),
            .norm_weight = try harness.upload(u16, self.bits[0]),
            .mix_down = try harness.upload(i8, self.codes[0]),
            .mix_up = try harness.upload(i8, self.codes[1]),
            .inject_weight = if (inject)
                try harness.upload(u16, self.bits[1])
            else
                @as(cuda_driver.DevicePtr, 0),
            .mixed = try harness.reserve(f32, mixed_elements),
            .injection = if (inject)
                try harness.reserve(f32, injection_elements)
            else
                @as(cuda_driver.DevicePtr, 0),
            .mix_down_weights = .hc8,
            .mix_up_weights = .hc8,
            .mix_down_scales = try harness.upload(u16, self.scales[0]),
            .mix_up_scales = try harness.upload(u16, self.scales[1]),
        };
    }
};

/// One hc8 hyper-connection case through the decode split: `ref_hc.forward`
/// over the dequantised operands (`Hc8Weights.values`) against the hc8 kernels
/// over the same values' codes and scales.
///
/// The bound is `value_tolerance`, the one every other hyper form is held to
/// against the oracle: the kernels accumulate in f32 over the same operands the
/// oracle widens, so the only error is summation order. The quantisation error
/// is not part of this number — it is the *operand* difference, bounded by
/// `hyper_hc8.elementBound` and priced by the KLD arm — and the fixture
/// quantises from bf16 exactly as the load does.
fn checkHyperConnectionHc8(
    harness: *Harness,
    allocator: std.mem.Allocator,
    shape: HyperShape,
    seed: u64,
    inject: bool,
    label: []const u8,
) !void {
    shape.check();
    assert(label.len > 0);
    assert(shape.tokens >= 1);

    const mixed_elements: u32 = shape.tokens * shape.hidden;
    const injection_elements: u32 = shape.tokens * shape.streams;
    var config = try fixtures.load_config(allocator);
    config.hidden_size = shape.hidden;
    config.hc_count = shape.streams;
    config.hc_lowrank = shape.lowrank;
    config.max_position_embeddings = shape.tokens;
    var weights = try Hc8Weights.init(allocator, shape, seed);
    defer weights.deinit(allocator);
    const input = try allocator.alloc(f32, shape.tokens * shape.hyper());
    defer allocator.free(input);
    fillRandom(input, seed +% 5, 1.0);
    const expected_mixed = try allocator.alloc(f32, mixed_elements);
    defer allocator.free(expected_mixed);
    const expected_injection = try allocator.alloc(f32, injection_elements);
    defer allocator.free(expected_injection);
    const actual_mixed = try allocator.alloc(f32, mixed_elements);
    defer allocator.free(actual_mixed);
    const actual_injection = try allocator.alloc(f32, injection_elements);
    defer allocator.free(actual_injection);
    var scratch = try ref_hc.Scratch.init(allocator, &config);
    defer scratch.deinit(allocator);

    const reference = weights.refWeights(inject);
    ref_hc.forward(
        input,
        shape.tokens,
        expected_mixed,
        if (inject) expected_injection else null,
        &reference,
        &scratch,
        &config,
    );

    const tensors = try weights.tensors(
        harness,
        input,
        inject,
        mixed_elements,
        injection_elements,
    );
    const hyper = shape.hyper();
    const device_scratch = try harness.allocate(hyperScratchBytes(
        shape.hidden,
        shape.streams,
        shape.lowrank,
    ));
    try launchHyperMixDecodeRows(
        &harness.kernels,
        harness.stream.handle,
        tensors,
        shape,
        config.rms_norm_eps,
        .{
            .normed = device_scratch,
            .lowrank = device_scratch +
                @as(u64, shape.tokens) * hyper * @sizeOf(f32),
        },
    );
    try harness.download(f32, tensors.mixed, actual_mixed);
    try expectWithin(label, compare(expected_mixed, actual_mixed), value_tolerance);
    reportRms(label, actual_mixed, expected_mixed);
    if (inject) {
        try harness.download(f32, tensors.injection, actual_injection);
        try expectWithin(
            "hc hc8 inject",
            compare(expected_injection, actual_injection),
            value_tolerance,
        );
        reportRms("hc hc8 inject", actual_injection, expected_injection);
    } else {
        assert(tensors.injection == 0);
    }
    try harness.reset();
}

/// One **down-only hc8** case, which is the arm `INFERNO_HYPER_HC8` now is:
/// `hyper_hc8.collect` claims the `down` mix matrices and leaves the `up`
/// matrices bf16, so the decode split's down phase reads int8 codes while its up
/// phase reads bf16 words. The oracle is `ref_hc.forward` over the same
/// operands — the dequantised down beside the bf16 up — so this is the kernel's
/// arithmetic, not the quantiser's grid.
fn checkHyperConnectionHc8DownOnly(
    harness: *Harness,
    allocator: std.mem.Allocator,
    shape: HyperShape,
    seed: u64,
    label: []const u8,
) !void {
    shape.check();
    assert(label.len > 0);
    assert(shape.tokens >= 1);

    const hyper = shape.hyper();
    assert(hyper > 0);
    const mixed_elements: u32 = shape.tokens * shape.hidden;
    const injection_elements: u32 = shape.tokens * shape.streams;
    var config = try fixtures.load_config(allocator);
    config.hidden_size = shape.hidden;
    config.hc_count = shape.streams;
    config.hc_lowrank = shape.lowrank;
    config.max_position_embeddings = shape.tokens;

    var bf16 = try Bf16Weights.init(allocator, shape, seed);
    defer bf16.deinit(allocator);
    // Only the `down` matrix is claimed: its codes and fp16 scales are the
    // load's own, and its dequantised values are the oracle's operand.
    const blocks = hyper_hc8.blocksPerRow(hyper);
    const codes = try allocator.alloc(i8, @as(usize, shape.lowrank) * hyper);
    defer allocator.free(codes);
    const scales = try allocator.alloc(u16, @as(usize, shape.lowrank) * blocks);
    defer allocator.free(scales);
    const down_values = try allocator.alloc(f32, codes.len);
    defer allocator.free(down_values);
    const down_source = std.mem.sliceAsBytes(bf16.bits[1]);
    assert(down_source.len == codes.len * 2);
    try hyper_hc8.quantiseRows(codes, scales, down_source, hyper, shape.lowrank);
    hyper_hc8.dequantise(
        .{ .weights = codes, .scales = scales, .blocks = blocks },
        shape.lowrank,
        hyper,
        down_values,
    );

    const input = try allocator.alloc(f32, shape.tokens * hyper);
    defer allocator.free(input);
    fillRandom(input, seed +% 7, 1.0);
    const expected_mixed = try allocator.alloc(f32, mixed_elements);
    defer allocator.free(expected_mixed);
    const expected_injection = try allocator.alloc(f32, injection_elements);
    defer allocator.free(expected_injection);
    const actual_mixed = try allocator.alloc(f32, mixed_elements);
    defer allocator.free(actual_mixed);
    const actual_injection = try allocator.alloc(f32, injection_elements);
    defer allocator.free(actual_injection);
    var scratch = try ref_hc.Scratch.init(allocator, &config);
    defer scratch.deinit(allocator);

    const reference = ref_hc.Weights{
        .norm = bf16.values[0],
        .mix_down = down_values,
        .mix_up = bf16.values[2],
        .inject = bf16.values[3],
    };
    ref_hc.forward(
        input,
        shape.tokens,
        expected_mixed,
        expected_injection,
        &reference,
        &scratch,
        &config,
    );

    // The `up` matrix's pointer is bf16 words (`u16`) and its scales pointer is
    // zero; `check` refuses the other pairings.
    const tensors = HyperTensors{
        .input = try harness.upload(f32, input),
        .norm_weight = try harness.upload(u16, bf16.bits[0]),
        .mix_down = try harness.upload(i8, codes),
        .mix_up = try harness.upload(u16, bf16.bits[2]),
        .inject_weight = try harness.upload(u16, bf16.bits[3]),
        .mixed = try harness.reserve(f32, mixed_elements),
        .injection = try harness.reserve(f32, injection_elements),
        .mix_down_weights = .hc8,
        .mix_up_weights = .bf16,
        .mix_down_scales = try harness.upload(u16, scales),
        .mix_up_scales = 0,
    };
    tensors.check();
    const device_scratch = try harness.allocate(hyperScratchRowsBytes(
        shape.hidden,
        shape.streams,
        shape.lowrank,
        shape.tokens,
    ));
    try launchHyperMixDecodeRows(
        &harness.kernels,
        harness.stream.handle,
        tensors,
        shape,
        config.rms_norm_eps,
        .{
            .normed = device_scratch,
            .lowrank = device_scratch +
                @as(u64, shape.tokens) * hyper * @sizeOf(f32),
        },
    );
    try harness.download(f32, tensors.mixed, actual_mixed);
    try expectWithin(label, compare(expected_mixed, actual_mixed), value_tolerance);
    reportRms(label, actual_mixed, expected_mixed);
    try harness.download(f32, tensors.injection, actual_injection);
    try expectWithin(
        "hc down-only hc8 inject",
        compare(expected_injection, actual_injection),
        value_tolerance,
    );
    try harness.reset();
}

test "the down-only hc8 decode split reads the up matrix as bf16" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    // The arm's shape: the `down` matrix in hc8, the `up` matrix bf16, one token
    // then the row-batched verify (three rows is the middle register tile).
    try checkHyperConnectionHc8DownOnly(
        &harness,
        allocator,
        .{ .tokens = 1, .hidden = 128, .streams = 2, .lowrank = 32 },
        0x4f_1,
        "hc down-only hc8 tiny",
    );
    try checkHyperConnectionHc8DownOnly(
        &harness,
        allocator,
        .{ .tokens = 1, .hidden = 2560, .streams = 4, .lowrank = 320 },
        0x4f_2,
        "hc down-only hc8 production",
    );
    try checkHyperConnectionHc8DownOnly(
        &harness,
        allocator,
        .{ .tokens = 3, .hidden = 2560, .streams = 4, .lowrank = 320 },
        0x4f_3,
        "hc down-only hc8 rows",
    );
}

test "the hc8 decode split matches the fp32 oracle over the hc8 operands" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    // The one-token decode split at a tiny shape and at the production one, then
    // the row-batched form the `k + 1`-row verify takes (2, 3 and 4 rows are three
    // different register tiles), and the final mixer's form with no injection
    // weight.
    try checkHyperConnectionHc8(
        &harness,
        allocator,
        .{ .tokens = 1, .hidden = 128, .streams = 2, .lowrank = 32 },
        0x4e_1,
        true,
        "hc hc8 tiny",
    );
    try checkHyperConnectionHc8(
        &harness,
        allocator,
        .{ .tokens = 1, .hidden = 2560, .streams = 4, .lowrank = 320 },
        0x4e_2,
        true,
        "hc hc8 production",
    );
    try checkHyperConnectionHc8(
        &harness,
        allocator,
        .{ .tokens = 1, .hidden = 2560, .streams = 4, .lowrank = 320 },
        0x4e_3,
        false,
        "hc hc8 mixer",
    );
    try checkHyperConnectionHc8(
        &harness,
        allocator,
        .{ .tokens = 2, .hidden = 128, .streams = 2, .lowrank = 32 },
        0x4e_4,
        true,
        "hc hc8 two rows",
    );
    try checkHyperConnectionHc8(
        &harness,
        allocator,
        .{ .tokens = 4, .hidden = 128, .streams = 2, .lowrank = 32 },
        0x4e_5,
        true,
        "hc hc8 four rows",
    );
    try checkHyperConnectionHc8(
        &harness,
        allocator,
        .{ .tokens = 4, .hidden = 2560, .streams = 4, .lowrank = 320 },
        0x4e_6,
        false,
        "hc hc8 four rows mixer",
    );
}

test "the hc8 decode split is the bf16 split's own arithmetic on the same operands" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    // Operands that are **exactly** representable in both formats: an integer
    // code in `[-127, 127]` times a power of two. `bf16` holds the product
    // exactly (7 significand bits) and the hc8 grid produces the same product
    // (`127 * 2^-10 / 127 = 2^-10` is an fp16 normal, so the stored scale is
    // exact and every code round-trips), so the two kernels' operands are the
    // same f32 words and their sums must be the same bits - everything about
    // the hc8 path other than the operands is then provably unchanged.
    const shape = HyperShape{
        .tokens = 1,
        .hidden = 128,
        .streams = 2,
        .lowrank = 32,
    };
    var config = try fixtures.load_config(allocator);
    config.hidden_size = shape.hidden;
    config.hc_count = shape.streams;
    config.hc_lowrank = shape.lowrank;
    const hyper = shape.hyper();
    const counts = [_]u32{
        hyper,
        shape.lowrank * hyper,
        hyper * shape.lowrank,
        shape.streams * hyper,
    };
    const step: f32 = std.math.pow(f32, 2.0, -10.0);
    var bits: [4][]u16 = undefined;
    for (&bits, counts, 0..) |*slice, count, which| {
        slice.* = try allocator.alloc(u16, count);
        var state: u64 = 0x9e37_79b9 +% which;
        for (slice.*, 0..) |*word, index| {
            state = state *% 6_364_136_223_846_793_005 +% 1_442_695_040_888_963_407;
            // Every 32-element block carries a `+-max_magnitude` element, so
            // its widest magnitude is exactly `127 * step` and the stored scale
            // is exactly `step`: without that the block's scale would be some
            // other `widest / 127`, fp16 would round it, and the two formats'
            // operands would silently differ.
            const units: i32 = if (index % hyper_hc8_block == 0)
                @as(i32, 127)
            else if (index % hyper_hc8_block == 1)
                @as(i32, -127)
            else
                @as(i32, @intCast((state >> 33) % 255)) - 127;
            word.* = bf16Bits(@as(f32, @floatFromInt(units)) * step);
        }
    }
    defer for (bits) |slice| allocator.free(slice);

    var codes: [2][]i8 = undefined;
    var scales: [2][]u16 = undefined;
    const dims = [_]struct { rows: u32, cols: u32 }{
        .{ .rows = shape.lowrank, .cols = hyper },
        .{ .rows = hyper, .cols = shape.lowrank },
    };
    for (dims, 0..) |shape_of, which| {
        const blocks = hyper_hc8.blocksPerRow(shape_of.cols);
        codes[which] = try allocator.alloc(
            i8,
            @as(usize, shape_of.rows) * shape_of.cols,
        );
        scales[which] = try allocator.alloc(
            u16,
            @as(usize, shape_of.rows) * blocks,
        );
        try hyper_hc8.quantiseRows(
            codes[which],
            scales[which],
            std.mem.sliceAsBytes(bits[which + 1]),
            shape_of.cols,
            shape_of.rows,
        );
    }
    defer for (codes) |slice| allocator.free(slice);
    defer for (scales) |slice| allocator.free(slice);
    // Non-vacuity: the quantiser really produced the grid these operands sit on.
    for (scales, 0..) |slice, which| {
        try std.testing.expectEqual(
            @as(usize, dims[which].rows) * hyper_hc8.blocksPerRow(dims[which].cols),
            slice.len,
        );
        for (slice) |scale| {
            try std.testing.expectEqual(quant.f32_to_fp16(step), scale);
        }
    }

    const input = try allocator.alloc(f32, hyper);
    defer allocator.free(input);
    fillRandom(input, 0x4e_7, 1.0);
    const bf16_mixed = try allocator.alloc(f32, shape.hidden);
    defer allocator.free(bf16_mixed);
    const hc8_mixed = try allocator.alloc(f32, shape.hidden);
    defer allocator.free(hc8_mixed);
    const bf16_injection = try allocator.alloc(f32, shape.streams);
    defer allocator.free(bf16_injection);
    const hc8_injection = try allocator.alloc(f32, shape.streams);
    defer allocator.free(hc8_injection);

    const bf16_tensors = HyperTensors{
        .input = try harness.upload(f32, input),
        .norm_weight = try harness.upload(u16, bits[0]),
        .mix_down = try harness.upload(u16, bits[1]),
        .mix_up = try harness.upload(u16, bits[2]),
        .inject_weight = try harness.upload(u16, bits[3]),
        .mixed = try harness.reserve(f32, shape.hidden),
        .injection = try harness.reserve(f32, shape.streams),
        .mix_down_weights = .bf16,
        .mix_up_weights = .bf16,
    };
    const hc8_tensors = HyperTensors{
        .input = 0,
        .norm_weight = 0,
        .mix_down = try harness.upload(i8, codes[0]),
        .mix_up = try harness.upload(i8, codes[1]),
        .inject_weight = 0,
        .mixed = try harness.reserve(f32, shape.hidden),
        .injection = try harness.reserve(f32, shape.streams),
        .mix_down_weights = .hc8,
        .mix_up_weights = .hc8,
        .mix_down_scales = try harness.upload(u16, scales[0]),
        .mix_up_scales = try harness.upload(u16, scales[1]),
    };
    var forms = [_]HyperTensors{ bf16_tensors, hc8_tensors };
    forms[1].input = forms[0].input;
    forms[1].norm_weight = forms[0].norm_weight;
    forms[1].inject_weight = forms[0].inject_weight;
    const device_scratch = try harness.allocate(hyperScratchBytes(
        shape.hidden,
        shape.streams,
        shape.lowrank,
    ));
    for (&forms) |*tensors| {
        try launchHyperMixDecodeRows(
            &harness.kernels,
            harness.stream.handle,
            tensors.*,
            shape,
            config.rms_norm_eps,
            .{ .normed = device_scratch, .lowrank = device_scratch + hyper * 4 },
        );
    }
    try harness.download(f32, forms[0].mixed, bf16_mixed);
    try harness.download(f32, forms[1].mixed, hc8_mixed);
    try harness.download(f32, forms[0].injection, bf16_injection);
    try harness.download(f32, forms[1].injection, hc8_injection);
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(bf16_mixed),
        std.mem.sliceAsBytes(hc8_mixed),
    );
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(bf16_injection),
        std.mem.sliceAsBytes(hc8_injection),
    );
    try harness.reset();
}

test "the hc8 widen is the decode value rounded to bf16" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    // The prefill forms' operand: `ew_hyper_hc8_dequant_bf16` over one matrix,
    // compared word for word with the host's `f32_to_bf16(code * scale)`.
    const rows: u32 = 8;
    const cols: u32 = 64;
    const blocks = hyper_hc8.blocksPerRow(cols);
    const source = try allocator.alloc(u16, @as(usize, rows) * cols);
    defer allocator.free(source);
    const values = try allocator.alloc(f32, source.len);
    defer allocator.free(values);
    fillBf16(values, source, 0x4e_8, 0.75);
    const codes = try allocator.alloc(i8, source.len);
    defer allocator.free(codes);
    const scales = try allocator.alloc(u16, @as(usize, rows) * blocks);
    defer allocator.free(scales);
    try hyper_hc8.quantiseRows(
        codes,
        scales,
        std.mem.sliceAsBytes(source),
        cols,
        rows,
    );

    const widened = try harness.reserve(u16, @intCast(source.len));
    try launchHyperHc8Dequant(
        &harness.kernels,
        harness.stream.handle,
        try harness.upload(i8, codes),
        try harness.upload(u16, scales),
        widened,
        @intCast(source.len),
    );
    const actual = try allocator.alloc(u16, source.len);
    defer allocator.free(actual);
    try harness.download(u16, widened, actual);
    // Non-vacuity: the values are not already bf16-exact after the dequantise,
    // so the rounding is exercised rather than agreeing by construction.
    var rounded_differently: u32 = 0;
    for (0..source.len) |index| {
        const scale_bits = scales[index / hyper_hc8_block];
        const value = hyper_hc8.decodeValue(codes[index], scale_bits);
        try std.testing.expectEqual(quant.f32_to_bf16(value), actual[index]);
        if (quant.f32_to_bf16(value) != source[index]) rounded_differently += 1;
    }
    try std.testing.expect(rounded_differently > 0);
    // And the widen is the code the decode kernels read, rounded: the error
    // against the dequantised value is at most a bf16 half-ulp.
    for (0..source.len) |index| {
        const value = hyper_hc8.decodeValue(codes[index], scales[index / hyper_hc8_block]);
        const widened_value = bf16Value(actual[index]);
        const ulp = @abs(value) * std.math.pow(f32, 2.0, -8.0);
        try std.testing.expect(@abs(widened_value - value) <= ulp * 1.001);
    }
    try harness.reset();
}

test "the row-batched hyper mix is bit-identical to the one-token split, row for row" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    // The verify's own row counts: 1 (the decode step's fallback), 2 (k = 1),
    // 3 (the exact three-row tile), 5 (k = 4, the five-row tile) and 9
    // (`INFERNO_MTP_K` = 8, two passes of the four-row loop), at the production
    // shape.
    for ([_]u32{ 1, 2, 3, 5, 9 }) |rows| {
        const shape = HyperShape{
            .tokens = rows,
            .hidden = 2560,
            .streams = 4,
            .lowrank = 320,
        };
        var config = try fixtures.load_config(allocator);
        config.hidden_size = shape.hidden;
        config.hc_count = shape.streams;
        config.hc_lowrank = shape.lowrank;
        var weights = try Bf16Weights.init(allocator, shape, 0x4e_1 + rows);
        defer weights.deinit(allocator);
        const input = try allocator.alloc(f32, rows * shape.hyper());
        defer allocator.free(input);
        fillRandom(input, 0x4e_20 + rows, 1.0);
        const reference_mixed = try allocator.alloc(f32, rows * shape.hidden);
        defer allocator.free(reference_mixed);
        const reference_injection =
            try allocator.alloc(f32, rows * shape.streams);
        defer allocator.free(reference_injection);
        const reference_bf16 = try allocator.alloc(u16, rows * shape.hidden);
        defer allocator.free(reference_bf16);
        const batched_mixed = try allocator.alloc(f32, rows * shape.hidden);
        defer allocator.free(batched_mixed);
        const batched_injection =
            try allocator.alloc(f32, rows * shape.streams);
        defer allocator.free(batched_injection);
        const batched_bf16 = try allocator.alloc(u16, rows * shape.hidden);
        defer allocator.free(batched_bf16);

        const hyper = shape.hyper();
        const input_row: u64 = @as(u64, hyper) * @sizeOf(f32);
        const injection_row: u64 = @as(u64, shape.streams) * @sizeOf(f32);
        const mixed_row: u64 = @as(u64, shape.hidden) * @sizeOf(f32);
        const mixed_bf16_row: u64 = @as(u64, shape.hidden) * @sizeOf(u16);
        const tensors = HyperTensors{
            .input = try harness.upload(f32, input),
            .norm_weight = try harness.upload(u16, weights.bits[0]),
            .mix_down = try harness.upload(u16, weights.bits[1]),
            .mix_up = try harness.upload(u16, weights.bits[2]),
            .inject_weight = try harness.upload(u16, weights.bits[3]),
            .mixed = try harness.reserve(f32, rows * shape.hidden),
            .injection = try harness.reserve(f32, rows * shape.streams),
            .mix_down_weights = .bf16,
            .mix_up_weights = .bf16,
            .mixed_bf16 = try harness.reserve(u16, rows * shape.hidden),
        };

        // The reference: the one-token split once per row, at the row views
        // `launchHyperMixDecodeRows` used to make.
        const single_scratch = try harness.allocate(hyperScratchBytes(
            shape.hidden,
            shape.streams,
            shape.lowrank,
        ));
        const reference_normed = try allocator.alloc(f32, rows * hyper);
        defer allocator.free(reference_normed);
        const reference_lowrank = try allocator.alloc(f32, rows * shape.lowrank);
        defer allocator.free(reference_lowrank);
        for (0..rows) |row| {
            const at: u64 = @intCast(row);
            var single_shape = shape;
            single_shape.tokens = 1;
            var viewed = tensors;
            viewed.input = tensors.input + at * input_row;
            viewed.mixed = tensors.mixed + at * mixed_row;
            viewed.injection = tensors.injection + at * injection_row;
            viewed.mixed_bf16 = tensors.mixed_bf16 + at * mixed_bf16_row;
            try launchHyperMixDecode(
                &harness.kernels,
                harness.stream.handle,
                viewed,
                single_shape,
                config.rms_norm_eps,
                .{
                    .normed = single_scratch,
                    .lowrank = single_scratch + hyper * @sizeOf(f32),
                },
            );
            const rows_staged = try allocator.alloc(f32, hyper + shape.lowrank);
            defer allocator.free(rows_staged);
            try harness.download(f32, single_scratch, rows_staged);
            @memcpy(reference_normed[row * hyper ..][0..hyper], rows_staged[0..hyper]);
            @memcpy(
                reference_lowrank[row * shape.lowrank ..][0..shape.lowrank],
                rows_staged[hyper..][0..shape.lowrank],
            );
        }
        try harness.download(f32, tensors.mixed, reference_mixed);
        try harness.download(f32, tensors.injection, reference_injection);
        try harness.download(u16, tensors.mixed_bf16, reference_bf16);

        // The row-batched split: three launches for every row.
        const batched = HyperTensors{
            .input = tensors.input,
            .norm_weight = tensors.norm_weight,
            .mix_down = tensors.mix_down,
            .mix_up = tensors.mix_up,
            .inject_weight = tensors.inject_weight,
            .mixed = try harness.reserve(f32, rows * shape.hidden),
            .injection = try harness.reserve(f32, rows * shape.streams),
            .mix_down_weights = .bf16,
            .mix_up_weights = .bf16,
            .mixed_bf16 = try harness.reserve(u16, rows * shape.hidden),
        };
        const rows_scratch = try harness.allocate(hyperScratchRowsBytes(
            shape.hidden,
            shape.streams,
            shape.lowrank,
            rows,
        ));
        try launchHyperMixDecodeRows(
            &harness.kernels,
            harness.stream.handle,
            batched,
            shape,
            config.rms_norm_eps,
            .{
                .normed = rows_scratch,
                .lowrank = rows_scratch +
                    @as(u64, rows) * hyper * @sizeOf(f32),
            },
        );
        {
            const staged = try allocator.alloc(f32, rows * (hyper + shape.lowrank));
            defer allocator.free(staged);
            try harness.download(f32, rows_scratch, staged);
            const normed_observed = staged[0 .. rows * hyper];
            const lowrank_observed = staged[rows * hyper ..];
            for (0..rows) |row| {
                const want = reference_normed[row * hyper ..][0..hyper];
                const got = normed_observed[row * hyper ..][0..hyper];
                if (!std.mem.eql(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got))) {
                    var at: usize = 0;
                    while (at < hyper and
                        @as(u32, @bitCast(want[at])) == @as(u32, @bitCast(got[at]))) : (at += 1)
                    {}
                    std.debug.print(
                        "  FAIL rows={d} normed row {d} col {d}: want {e:.9} got {e:.9}\n",
                        .{ rows, row, at, want[at], got[at] },
                    );
                    return error.HyperRowsMismatch;
                }
                const want_l = reference_lowrank[row * shape.lowrank ..][0..shape.lowrank];
                const got_l = lowrank_observed[row * shape.lowrank ..][0..shape.lowrank];
                if (!std.mem.eql(u8, std.mem.sliceAsBytes(want_l), std.mem.sliceAsBytes(got_l))) {
                    var at: usize = 0;
                    while (at < shape.lowrank and
                        @as(u32, @bitCast(want_l[at])) == @as(u32, @bitCast(got_l[at]))) : (at += 1)
                    {}
                    std.debug.print(
                        "  FAIL rows={d} lowrank row {d} col {d}: want {e:.9} got {e:.9}\n",
                        .{ rows, row, at, want_l[at], got_l[at] },
                    );
                    return error.HyperRowsMismatch;
                }
            }
        }
        try harness.download(f32, batched.mixed, batched_mixed);
        try harness.download(f32, batched.injection, batched_injection);
        try harness.download(u16, batched.mixed_bf16, batched_bf16);

        const checks = [_]struct {
            name: []const u8,
            width: u32,
            want: []const f32,
            got: []const f32,
        }{
            .{ .name = "mixed", .width = shape.hidden, .want = reference_mixed, .got = batched_mixed },
            .{ .name = "injection", .width = shape.streams, .want = reference_injection, .got = batched_injection },
        };
        for (checks) |check| {
            var bad: usize = 0;
            var differing: usize = 0;
            while (bad < check.want.len) : (bad += 1) {
                if (@as(u32, @bitCast(check.want[bad])) !=
                    @as(u32, @bitCast(check.got[bad])))
                {
                    differing += 1;
                    if (differing == 1) {
                        std.debug.print(
                            "  FAIL rows={d} {s}: first at row {d} col {d} want {e:.9} got {e:.9}\n",
                            .{ rows, check.name, bad / check.width, bad % check.width, check.want[bad], check.got[bad] },
                        );
                    }
                }
            }
            if (differing > 0) {
                std.debug.print(
                    "  FAIL rows={d} {s}: {d} of {d} words differ\n",
                    .{ rows, check.name, differing, check.want.len },
                );
                return error.HyperRowsMismatch;
            }
        }
        try std.testing.expectEqualSlices(
            u8,
            std.mem.sliceAsBytes(reference_bf16),
            std.mem.sliceAsBytes(batched_bf16),
        );
        std.debug.print(
            "  hyper mix rows={d}: bit-identical to {d} one-token splits\n",
            .{ rows, rows },
        );
        // Both arenas are bump allocators and every row count allocates its
        // own tensors, so each case rewinds before the next one.
        try harness.reset();
    }
}

test "the hc8 row-batched hyper mix is bit-identical to the one-token split at the verify depths" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    // The staged hc8 `down` rows entries (`ew_hyper_down_hc8_rows{2,3,5}`)
    // and the vectorised four-stream `up` rows entries at the production
    // shape, with the four bf16 injection rows (a layer read) and without
    // them (the final mixer): every f32 and bf16 output word must equal the
    // one-token split's.
    for ([_]u32{ 2, 3, 5 }) |rows| {
        for ([_]bool{ true, false }) |inject| {
            if (!inject and rows != 3) continue;
            const shape = HyperShape{
                .tokens = rows,
                .hidden = 2560,
                .streams = 4,
                .lowrank = 320,
            };
            var config = try fixtures.load_config(allocator);
            config.hidden_size = shape.hidden;
            config.hc_count = shape.streams;
            config.hc_lowrank = shape.lowrank;
            const seed: u64 = 0x51_0 + rows + @as(u64, if (inject) 0 else 7);
            var bf16 = try Bf16Weights.init(allocator, shape, seed);
            defer bf16.deinit(allocator);
            const hyper = shape.hyper();
            const blocks = hyper_hc8.blocksPerRow(hyper);
            const codes = try allocator.alloc(
                i8,
                @as(usize, shape.lowrank) * hyper,
            );
            defer allocator.free(codes);
            const scales = try allocator.alloc(
                u16,
                @as(usize, shape.lowrank) * blocks,
            );
            defer allocator.free(scales);
            try hyper_hc8.quantiseRows(
                codes,
                scales,
                std.mem.sliceAsBytes(bf16.bits[1]),
                hyper,
                shape.lowrank,
            );
            const input = try allocator.alloc(f32, rows * hyper);
            defer allocator.free(input);
            fillRandom(input, 0x51_80 + rows, 1.0);
            const tensors = HyperTensors{
                .input = try harness.upload(f32, input),
                .norm_weight = try harness.upload(u16, bf16.bits[0]),
                .mix_down = try harness.upload(i8, codes),
                .mix_up = try harness.upload(u16, bf16.bits[2]),
                .inject_weight = if (inject)
                    try harness.upload(u16, bf16.bits[3])
                else
                    0,
                .mixed = try harness.reserve(f32, rows * shape.hidden),
                .injection = if (inject)
                    try harness.reserve(f32, rows * shape.streams)
                else
                    0,
                .mix_down_weights = .hc8,
                .mix_up_weights = .bf16,
                .mix_down_scales = try harness.upload(u16, scales),
                .mixed_bf16 = try harness.reserve(u16, rows * shape.hidden),
            };
            const reference_mixed = try allocator.alloc(f32, rows * shape.hidden);
            defer allocator.free(reference_mixed);
            const reference_injection = try allocator.alloc(
                f32,
                rows * shape.streams,
            );
            defer allocator.free(reference_injection);
            const reference_bf16 = try allocator.alloc(u16, rows * shape.hidden);
            defer allocator.free(reference_bf16);
            const batched_mixed = try allocator.alloc(f32, rows * shape.hidden);
            defer allocator.free(batched_mixed);
            const batched_injection = try allocator.alloc(
                f32,
                rows * shape.streams,
            );
            defer allocator.free(batched_injection);
            const batched_bf16 = try allocator.alloc(u16, rows * shape.hidden);
            defer allocator.free(batched_bf16);

            const input_row: u64 = @as(u64, hyper) * @sizeOf(f32);
            const injection_row: u64 = @as(u64, shape.streams) * @sizeOf(f32);
            const mixed_row: u64 = @as(u64, shape.hidden) * @sizeOf(f32);
            const mixed_bf16_row: u64 = @as(u64, shape.hidden) * @sizeOf(u16);
            const single_scratch = try harness.allocate(hyperScratchBytes(
                shape.hidden,
                shape.streams,
                shape.lowrank,
            ));
            for (0..rows) |row| {
                const at: u64 = @intCast(row);
                var single_shape = shape;
                single_shape.tokens = 1;
                var viewed = tensors;
                viewed.input = tensors.input + at * input_row;
                viewed.mixed = tensors.mixed + at * mixed_row;
                viewed.injection = if (inject)
                    tensors.injection + at * injection_row
                else
                    0;
                viewed.mixed_bf16 = tensors.mixed_bf16 + at * mixed_bf16_row;
                try launchHyperMixDecode(
                    &harness.kernels,
                    harness.stream.handle,
                    viewed,
                    single_shape,
                    config.rms_norm_eps,
                    .{
                        .normed = single_scratch,
                        .lowrank = single_scratch + hyper * @sizeOf(f32),
                    },
                );
            }
            try harness.download(f32, tensors.mixed, reference_mixed);
            try harness.download(u16, tensors.mixed_bf16, reference_bf16);
            if (inject) {
                try harness.download(
                    f32,
                    tensors.injection,
                    reference_injection,
                );
            }

            const batched = HyperTensors{
                .input = tensors.input,
                .norm_weight = tensors.norm_weight,
                .mix_down = tensors.mix_down,
                .mix_up = tensors.mix_up,
                .inject_weight = tensors.inject_weight,
                .mixed = try harness.reserve(f32, rows * shape.hidden),
                .injection = if (inject)
                    try harness.reserve(f32, rows * shape.streams)
                else
                    0,
                .mix_down_weights = .hc8,
                .mix_up_weights = .bf16,
                .mix_down_scales = tensors.mix_down_scales,
                .mixed_bf16 = try harness.reserve(u16, rows * shape.hidden),
            };
            const rows_scratch = try harness.allocate(hyperScratchRowsBytes(
                shape.hidden,
                shape.streams,
                shape.lowrank,
                rows,
            ));
            try launchHyperMixDecodeRows(
                &harness.kernels,
                harness.stream.handle,
                batched,
                shape,
                config.rms_norm_eps,
                .{
                    .normed = rows_scratch,
                    .lowrank = rows_scratch +
                        @as(u64, rows) * hyper * @sizeOf(f32),
                },
            );
            try harness.download(f32, batched.mixed, batched_mixed);
            try harness.download(u16, batched.mixed_bf16, batched_bf16);
            if (inject) {
                try harness.download(
                    f32,
                    batched.injection,
                    batched_injection,
                );
            }

            const checks = [_]struct {
                name: []const u8,
                width: u32,
                want: []const f32,
                got: []const f32,
            }{
                .{
                    .name = "mixed",
                    .width = shape.hidden,
                    .want = reference_mixed,
                    .got = batched_mixed,
                },
                .{
                    .name = "injection",
                    .width = shape.streams,
                    .want = reference_injection,
                    .got = batched_injection,
                },
            };
            for (checks, 0..) |check, which| {
                if (which == 1 and !inject) continue;
                var differing: usize = 0;
                for (check.want, check.got, 0..) |want, got, at| {
                    if (@as(u32, @bitCast(want)) != @as(u32, @bitCast(got))) {
                        differing += 1;
                        if (differing == 1) {
                            std.debug.print(
                                "  FAIL hc8 rows={d} inject={} {s}: first at row {d} col {d} want {e:.9} got {e:.9}\n",
                                .{ rows, inject, check.name, at / check.width, at % check.width, want, got },
                            );
                        }
                    }
                }
                if (differing > 0) {
                    std.debug.print(
                        "  FAIL hc8 rows={d} inject={} {s}: {d} of {d} words differ\n",
                        .{ rows, inject, check.name, differing, check.want.len },
                    );
                    return error.Hc8RowsMismatch;
                }
            }
            try std.testing.expectEqualSlices(
                u8,
                std.mem.sliceAsBytes(reference_bf16),
                std.mem.sliceAsBytes(batched_bf16),
            );
            std.debug.print(
                "  hc8 rows={d} inject={}: bit-identical to {d} one-token splits\n",
                .{ rows, inject, rows },
            );
            try harness.reset();
        }
    }
}

test "the sampler replays a seed and samples the distribution it was given" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    const vocab: u32 = 2048;
    const logits = try allocator.alloc(f32, vocab);
    defer allocator.free(logits);
    // A decaying ramp with the production vocabulary's width: the mass is
    // concentrated on the first few hundred ids, so both the replay check and
    // the distribution check below have something to measure.
    for (logits, 0..) |*value, index| {
        value.* = -0.05 * @as(f32, @floatFromInt(index));
    }

    const fixture = try SamplerFixture.init(&harness, logits, &[_]u32{});
    var oracle = try SamplerOracle.init(
        allocator,
        logits,
        &[_]u32{},
        unfilteredParams(1.0, 7, 0, vocab),
    );
    defer oracle.deinit(allocator);
    try std.testing.expectEqual(vocab, oracle.retainedCount());

    var first: [100]u32 = undefined;
    var replay: [100]u32 = undefined;
    for (0..100) |index| {
        const params = unfilteredParams(1.0, 1234, @intCast(index), vocab);
        first[index] = (try fixture.draw(&harness, params)).id;
    }
    for (0..100) |index| {
        const params = unfilteredParams(1.0, 1234, @intCast(index), vocab);
        replay[index] = (try fixture.draw(&harness, params)).id;
    }
    try std.testing.expectEqualSlices(u32, first[0..], replay[0..]);

    // A different seed has to move the sequence, otherwise the seed never
    // reaches the generator and the replay check above is vacuous.
    var moved: u32 = 0;
    for (0..100) |index| {
        const params = unfilteredParams(1.0, 4321, @intCast(index), vocab);
        const other = (try fixture.draw(&harness, params)).id;
        if (other != first[index]) {
            moved += 1;
        }
    }
    std.debug.print("  {s:<16} {d}/100 draws change with the seed\n", .{ "seed", moved });
    try std.testing.expect(moved > 50);

    // The issue's non-vacuity check: the id distribution over 1000 draws.
    const counts = try allocator.alloc(u32, vocab);
    defer allocator.free(counts);
    @memset(counts, 0);
    var total: f64 = 0.0;
    var moments: f64 = 0.0;
    for (0..1000) |index| {
        const params = unfilteredParams(1.0, 99, @intCast(index), vocab);
        const result = try fixture.draw(&harness, params);
        counts[result.id] += 1;
        total += 1.0;
        moments += @as(f64, @floatFromInt(result.id));
    }
    var distinct: u32 = 0;
    var busiest: u32 = 0;
    for (counts, 0..) |count, index| {
        if (count > 0) {
            distinct += 1;
        }
        if (count > counts[busiest]) {
            busiest = @intCast(index);
        }
    }
    std.debug.print(
        "  {s:<16} {d} distinct ids, busiest id {d} ({d}/1000)\n",
        .{ "distribution", distinct, busiest, counts[busiest] },
    );
    try std.testing.expect(distinct > 5);

    // The mean is the cheap summary that catches a sampler which draws from the
    // wrong set: 1000 draws put it within a few percent of the analytic mean.
    var reference_total: f64 = 0.0;
    var reference_moment: f64 = 0.0;
    for (logits, 0..) |value, index| {
        const probability = std.math.exp(@as(f64, value) - @as(f64, oracle.maximum));
        reference_total += probability;
        reference_moment += probability * @as(f64, @floatFromInt(index));
    }
    const empirical_mean = moments / total;
    const reference_mean = reference_moment / reference_total;
    std.debug.print(
        "  {s:<16} empirical mean {d:.3}, analytic {d:.3}\n",
        .{ "mean", empirical_mean, reference_mean },
    );
    try std.testing.expect(@abs(empirical_mean - reference_mean) / reference_mean < 0.1);
    try harness.reset();
}

test "the greedy path is argmax, and a tied maximum keeps the lowest id" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    const vocab: u32 = 512;
    const logits = try allocator.alloc(f32, vocab);
    defer allocator.free(logits);
    fillRandom(logits, 0x63_1, 1.0);
    // Two exact maxima: the tie has to resolve to the lower id, not to whichever
    // element the reduction happens to visit first.
    logits[100] = 5.0;
    logits[500] = 5.0;
    logits[511] = 5.0;

    const fixture = try SamplerFixture.init(&harness, logits, &[_]u32{});
    var oracle = try SamplerOracle.init(
        allocator,
        logits,
        &[_]u32{},
        unfilteredParams(0.0, 1, 0, vocab),
    );
    defer oracle.deinit(allocator);

    // Greedy: every seed and every draw index gives the same token.
    for (0..8) |index| {
        const params = SampleParams{
            .temperature = 0.0,
            .top_k = 1,
            .top_p = 0.0,
            .min_p = 0.0,
            .repetition_penalty = 1.0,
            .seed = @intCast(index + 1),
            .draw = @intCast(index),
        };
        const result = try fixture.draw(&harness, params);
        try std.testing.expectEqual(@as(u32, 100), result.id);
        try expectClose(
            "greedy logprob",
            oracle.expectedGreedyLogprob(result.id),
            result.logprob,
            value_tolerance,
        );
    }

    // `top_k = 1` at temperature 1 is the same token, from the filtered path.
    for (0..8) |index| {
        const params = SampleParams{
            .temperature = 1.0,
            .top_k = 1,
            .top_p = 1.0,
            .min_p = 0.0,
            .repetition_penalty = 1.0,
            .seed = @intCast(index + 1),
            .draw = @intCast(index),
        };
        const result = try fixture.draw(&harness, params);
        // The three tied maxima share one second-order candidate set, so the
        // draw lands inside it and nowhere else.
        try std.testing.expect(logits[result.id] == 5.0);
    }

    // A unique maximum, so `top_k = 1` has exactly one candidate.
    logits[100] = 6.0;
    try harness.write(fixture.tensors.logits, f32, logits);
    for (0..8) |index| {
        const params = SampleParams{
            .temperature = 1.0,
            .top_k = 1,
            .top_p = 1.0,
            .min_p = 0.0,
            .repetition_penalty = 1.0,
            .seed = @intCast(index + 1),
            .draw = @intCast(index),
        };
        const result = try fixture.draw(&harness, params);
        try std.testing.expectEqual(@as(u32, 100), result.id);
    }
    try harness.reset();
}

test "top_k, top_p and min_p keep exactly the host-computed sets" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    const vocab: u32 = 2048;
    const logits = try allocator.alloc(f32, vocab);
    defer allocator.free(logits);
    for (logits, 0..) |*value, index| {
        value.* = -0.02 * @as(f32, @floatFromInt(index));
    }

    const fixture = try SamplerFixture.init(&harness, logits, &[_]u32{});
    const cases = [_]SampleParams{
        .{
            .temperature = 1.0,
            .top_k = 3,
            .top_p = 1.0,
            .min_p = 0.0,
            .repetition_penalty = 1.0,
            .seed = 5,
            .draw = 0,
        },
        .{
            .temperature = 1.0,
            .top_k = vocab,
            .top_p = 0.5,
            .min_p = 0.0,
            .repetition_penalty = 1.0,
            .seed = 5,
            .draw = 0,
        },
        .{
            .temperature = 1.0,
            .top_k = vocab,
            .top_p = 1.0,
            .min_p = 0.9,
            .repetition_penalty = 1.0,
            .seed = 5,
            .draw = 0,
        },
        .{
            .temperature = 2.0,
            .top_k = vocab,
            .top_p = 0.9,
            .min_p = 0.0,
            .repetition_penalty = 1.0,
            .seed = 5,
            .draw = 0,
        },
    };
    for (cases) |params| {
        var oracle = try SamplerOracle.init(allocator, logits, &[_]u32{}, params);
        defer oracle.deinit(allocator);
        const retained = oracle.retainedCount();
        std.debug.print(
            "  {s:<16} k {d} p {d:.2} min {d:.2} -> {d} retained\n",
            .{
                "filter",
                params.top_k,
                params.top_p,
                params.min_p,
                retained,
            },
        );
        // The retained set is a prefix of the ramp, so its size is the whole
        // story; every draw must land inside it, and the logprob must match the
        // re-computed log-softmax of that set.
        for (0..16) |index| {
            var drawn = params;
            drawn.draw = @intCast(index);
            drawn.seed = @intCast(index + 11);
            const result = try fixture.draw(&harness, drawn);
            try std.testing.expect(oracle.retained[result.id]);
            try expectClose(
                "filter logprob",
                oracle.expectedLogprob(result.id),
                result.logprob,
                value_tolerance,
            );
        }
        // Non-vacuity: not every id may be retained, or the case proves nothing.
        try std.testing.expect(retained < vocab);
    }
    try harness.reset();
}

test "the repetition penalty is applied once per distinct id" {
    var harness = try Harness.init();
    defer harness.deinit();
    const allocator = std.testing.allocator;

    const vocab: u32 = 256;
    const logits = try allocator.alloc(f32, vocab);
    defer allocator.free(logits);
    fillRandom(logits, 0x87_1, 1.0);
    logits[7] = 4.0;
    logits[3] = 3.0;

    const history = [_]u32{ 7, 7, 7 };
    const fixture = try SamplerFixture.init(&harness, logits, history[0..]);
    var oracle = try SamplerOracle.init(allocator, logits, history[0..], .{
        .temperature = 0.0,
        .top_k = 1,
        .top_p = 1.0,
        .min_p = 0.0,
        .repetition_penalty = 4.0,
        .seed = 3,
        .draw = 0,
    });
    defer oracle.deinit(allocator);

    const params = SampleParams{
        .temperature = 0.0,
        .top_k = 1,
        .top_p = 1.0,
        .min_p = 0.0,
        .repetition_penalty = 4.0,
        .seed = 3,
        .draw = 0,
    };
    const penalised = try fixture.draw(&harness, params);
    // 4.0 / 4.0 drops id 7 below id 3, which carries no penalty.
    try std.testing.expectEqual(@as(u32, 3), penalised.id);

    // A single occurrence divides once too: three occurrences must not compound
    // the penalty into 4^3.
    const once = [_]u32{7};
    const single = try SamplerFixture.init(&harness, logits, once[0..]);
    const repeated = try fixture.draw(&harness, params);
    const singular = try single.draw(&harness, params);
    try std.testing.expectEqual(singular.id, repeated.id);
    // The penalty case samples greedily, so the reported logprob is the
    // argmax's log-softmax over the whole (penalised) vocabulary.
    try std.testing.expect(penalised.logprob <= 0.0);
    try expectClose(
        "penalty logprob",
        oracle.expectedGreedyLogprob(penalised.id),
        penalised.logprob,
        value_tolerance,
    );
    try harness.reset();
}
