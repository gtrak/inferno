//! The vision tower (P4): the checkpoint's `model.visual.*` tensors and the
//! Qwen3-VL vision forward, on the CPU in f32.
//!
//! **What it computes**, in order (`Qwen3VLVisionModel.forward`, transformers
//! commit `d8f10a82`):
//!
//! 1. `patch_embed.proj` — a `Conv3d` (in 3, kernel 2x16x16, stride = kernel)
//!    over the patch matrix: a plain linear `[patch_dim -> hidden]`;
//! 2. the learned 48x48 `pos_embed` bilinearly interpolated to the image's
//!    patch grid (`align_corners=True`) and added;
//! 3. 27 blocks: `x += attn(norm1(x))`, `x += mlp(norm2(x))`, where the
//!    attention is full (one image, no mask) with the **axial 2-D RoPE** —
//!    `head_dim/4` frequencies from the patch row, the same from the patch
//!    column, over the whole head — and the MLP is a two-matrix
//!    `gelu_pytorch_tanh` FFN;
//! 4. `merger`: LayerNorm, concatenate each 2x2 block of four patch rows into
//!    one 4*hidden vector, `linear_fc1` -> exact `GELU` (erf) -> `linear_fc2`
//!    to `out_hidden_size` (2,560).
//!
//! The checkpoint's `deepstack_visual_indexes` is empty, so there are no
//! deepstack mergers and the merged output is the whole result.
//!
//! **Precision.** The weights are BF16 and are widened to f32 at load; the
//! whole forward is f32. The oracle is the same weights through HF's
//! `Qwen3VLVisionModel` in float32 (`tools/ref-trace/vision_tower_reference.py`),
//! gated by `host/tests/vision_encode.rs`.

use std::collections::HashMap;
use std::path::Path;

use rayon::ThreadPool;
use rayon::prelude::*;

use crate::load::mmap::Shard;
use crate::load::safetensors::Dtype;
use crate::vision::VisionError;
use crate::vision::pool;
use crate::vision::preprocess::{
    PATCH_SIZE, PatchGrid, SPATIAL_MERGE_SIZE, TEMPORAL_PATCH_SIZE, patch_position,
};

/// LayerNorm epsilon: `nn.LayerNorm(dim, eps=1e-6)` in the vision tower.
const LAYER_NORM_EPS: f32 = 1e-6;

/// RoPE base (`rope_parameters.rope_theta`, axial).
const ROPE_THETA: f32 = 10_000.0;

/// Columns of output one GEMM tile computes (one 256-bit f32 vector per lane
/// group: 4 ymm registers on AVX2+FMA, 8 xmm on plain SSE2).
const TILE_COLS: usize = 32;

/// Depth of one weight block the GEMM packs into L1 (`128 * 32 * 4 = 16 KB`).
const K_BLOCK: usize = 128;

/// A tensor read out of the checkpoint, widened to f32.
struct TensorF32 {
    values: Vec<f32>,
    dims: Vec<u32>,
}

/// `nn.Linear`: `weight [rows, cols]` row-major (the safetensors layout) and
/// `bias [rows]`.
struct Linear {
    rows: usize,
    cols: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Linear {
    /// `out[i] = bias + x[i] @ weight^T` for `m` rows of `x` (`[m, cols]`).
    fn apply(&self, pool: &ThreadPool, x: &[f32], m: usize, out: &mut [f32]) {
        debug_assert_eq!(x.len(), m * self.cols);
        debug_assert_eq!(out.len(), m * self.rows);
        gemm_nt(
            pool,
            x,
            &self.weight,
            &self.bias,
            m,
            self.rows,
            self.cols,
            out,
        );
    }
}

/// One vision block: two LayerNorms, the attention projections and the FFN.
struct Block {
    norm1_weight: Vec<f32>,
    norm1_bias: Vec<f32>,
    qkv: Linear,
    attn_proj: Linear,
    norm2_weight: Vec<f32>,
    norm2_bias: Vec<f32>,
    fc1: Linear,
    fc2: Linear,
}

/// The merger: LayerNorm, `4*hidden -> 4*hidden` fc1, exact GELU, `-> out`.
struct Merger {
    norm_weight: Vec<f32>,
    norm_bias: Vec<f32>,
    fc1: Linear,
    fc2: Linear,
}

/// The vision tower's geometry and the checkpoint's media token ids.
#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub heads: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub out_hidden_size: usize,
    pub num_position_embeddings: usize,
    /// `<|image_pad|>`: the placeholder the prompt carries once per image.
    pub image_token_id: u32,
    /// `<|video_pad|>`.
    pub video_token_id: u32,
    /// `<|vision_start|>` / `<|vision_end|>`.
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
}

impl VisionConfig {
    /// `head_dim = hidden / heads`.
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.heads
    }

    /// The square side of the learned position grid (`sqrt(num_position_embeddings)`).
    pub fn position_side(&self) -> usize {
        let side = (self.num_position_embeddings as f64).sqrt().round() as usize;
        debug_assert_eq!(side * side, self.num_position_embeddings);
        side
    }

    /// The spatial extent of one RoPE half: `head_dim / 2` (row frequencies then
    /// column frequencies, each `head_dim / 4` long).
    fn rope_half(&self) -> usize {
        self.head_dim() / 2
    }
}

/// A stage snapshot `encode_stages` can hand back: the parity seam between the
/// Rust forward and the Python reference's taps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage {
    /// The patch embedding, before the position embedding is added.
    PatchEmbed,
    /// After the interpolated position embedding is added.
    AfterPos,
    /// The output of block `index` (its residual add).
    LayerOut(usize),
    /// The merger's LayerNorm output, rows still in patch (merge-block) order.
    MergerNorm,
}

/// The stage snapshots `encode_stages` returns, in request order.
pub type Taps = Vec<(Stage, Vec<f32>)>;

/// `encode`'s answer plus the requested stage snapshots.
pub type Encoded = (Vec<f32>, Taps);

/// The tower: weights, geometry and the dedicated pool.
pub struct VisionTower {
    config: VisionConfig,
    pool: ThreadPool,
    patch_embed: Linear,
    pos_embed: Vec<f32>,
    blocks: Vec<Block>,
    merger: Merger,
}

impl VisionTower {
    /// Opens the tower from a checkpoint directory: `config.json` for the
    /// geometry and the media token ids, `model.safetensors.index.json` to find
    /// the shard that holds `model.visual.*`, and that shard's header for the
    /// tensors. `threads` is the encode pool's size (0 = `nproc - 1`).
    pub fn open(model_dir: &Path, threads: usize) -> Result<VisionTower, VisionError> {
        let config = read_config(model_dir)?;
        let tensors = read_visual_tensors(model_dir)?;
        VisionTower::from_tensors(config, tensors, threads)
    }

    /// The geometry and token ids this tower was loaded with.
    pub fn config(&self) -> &VisionConfig {
        &self.config
    }

    /// Builds a tower from already-widened tensors, keys stripped of
    /// `model.visual.`. Refuses a missing, extra or wrongly-shaped tensor, so a
    /// checkpoint whose tower changed cannot pass as this one.
    fn from_tensors(
        config: VisionConfig,
        mut tensors: HashMap<String, TensorF32>,
        threads: usize,
    ) -> Result<VisionTower, VisionError> {
        let patch_dim = 3 * config.temporal_patch_size * config.patch_size * config.patch_size;
        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let merged = hidden * config.merge_size * config.merge_size;
        if !config.hidden_size.is_multiple_of(config.heads) {
            return Err(VisionError::Checkpoint(format!(
                "hidden {} is not a multiple of {} heads",
                config.hidden_size, config.heads
            )));
        }
        if !config.head_dim().is_multiple_of(4) {
            return Err(VisionError::Checkpoint(format!(
                "head_dim {} does not give an even RoPE half",
                config.head_dim()
            )));
        }

        let patch_embed = Linear::take(
            &mut tensors,
            "patch_embed.proj.weight",
            "patch_embed.proj.bias",
            hidden,
            patch_dim,
        )?;
        let pos = take(&mut tensors, "pos_embed.weight")?;
        check_shape(
            "pos_embed.weight",
            &pos,
            &[config.num_position_embeddings, hidden],
        )?;
        let pos_embed = pos.values;

        let mut blocks = Vec::with_capacity(config.depth);
        for index in 0..config.depth {
            let prefix = format!("blocks.{index}");
            let norm1_weight = take(&mut tensors, &format!("{prefix}.norm1.weight"))?.values;
            let norm1_bias = take(&mut tensors, &format!("{prefix}.norm1.bias"))?.values;
            let norm2_weight = take(&mut tensors, &format!("{prefix}.norm2.weight"))?.values;
            let norm2_bias = take(&mut tensors, &format!("{prefix}.norm2.bias"))?.values;
            for (name, values) in [
                ("norm1.weight", &norm1_weight),
                ("norm1.bias", &norm1_bias),
                ("norm2.weight", &norm2_weight),
                ("norm2.bias", &norm2_bias),
            ] {
                if values.len() != hidden {
                    return Err(VisionError::Tensor(format!(
                        "{prefix}.{name} has {} values, want {hidden}",
                        values.len()
                    )));
                }
            }
            let qkv = Linear::take(
                &mut tensors,
                &format!("{prefix}.attn.qkv.weight"),
                &format!("{prefix}.attn.qkv.bias"),
                3 * hidden,
                hidden,
            )?;
            let attn_proj = Linear::take(
                &mut tensors,
                &format!("{prefix}.attn.proj.weight"),
                &format!("{prefix}.attn.proj.bias"),
                hidden,
                hidden,
            )?;
            let fc1 = Linear::take(
                &mut tensors,
                &format!("{prefix}.mlp.linear_fc1.weight"),
                &format!("{prefix}.mlp.linear_fc1.bias"),
                intermediate,
                hidden,
            )?;
            let fc2 = Linear::take(
                &mut tensors,
                &format!("{prefix}.mlp.linear_fc2.weight"),
                &format!("{prefix}.mlp.linear_fc2.bias"),
                hidden,
                intermediate,
            )?;
            blocks.push(Block {
                norm1_weight,
                norm1_bias,
                qkv,
                attn_proj,
                norm2_weight,
                norm2_bias,
                fc1,
                fc2,
            });
        }

        let merger_norm_weight = take(&mut tensors, "merger.norm.weight")?.values;
        let merger_norm_bias = take(&mut tensors, "merger.norm.bias")?.values;
        if merger_norm_weight.len() != hidden || merger_norm_bias.len() != hidden {
            return Err(VisionError::Tensor(format!(
                "merger.norm is not {hidden} wide"
            )));
        }
        let merger = Merger {
            norm_weight: merger_norm_weight,
            norm_bias: merger_norm_bias,
            fc1: Linear::take(
                &mut tensors,
                "merger.linear_fc1.weight",
                "merger.linear_fc1.bias",
                merged,
                merged,
            )?,
            fc2: Linear::take(
                &mut tensors,
                "merger.linear_fc2.weight",
                "merger.linear_fc2.bias",
                config.out_hidden_size,
                merged,
            )?,
        };

        if let Some(name) = tensors.keys().min() {
            return Err(VisionError::Tensor(format!(
                "the checkpoint has a visual tensor this tower does not use: {name} \
                 ({} left over)",
                tensors.len()
            )));
        }

        Ok(VisionTower {
            config,
            pool: pool::build(threads)?,
            patch_embed,
            pos_embed,
            blocks,
            merger,
        })
    }

    /// Encodes one image's patch matrix (`preprocess::preprocess`'s output) to
    /// its `[tokens, out_hidden_size]` f32 rows. `tokens == grid.tokens()`.
    pub fn encode(&self, patches: &[f32], grid: &PatchGrid) -> Result<Vec<f32>, VisionError> {
        let (embeddings, _) = self.run(patches, grid, &[])?;
        Ok(embeddings)
    }

    /// The parity seam: `encode`, plus a copy of the hidden state at each
    /// requested [`Stage`] (in patch order, `[patches, hidden]`).
    pub fn encode_stages(
        &self,
        patches: &[f32],
        grid: &PatchGrid,
        stages: &[Stage],
    ) -> Result<Encoded, VisionError> {
        self.run(patches, grid, stages)
    }

    fn run(
        &self,
        patches: &[f32],
        grid: &PatchGrid,
        want: &[Stage],
    ) -> Result<Encoded, VisionError> {
        let config = &self.config;
        let n = grid.patches();
        let hidden = config.hidden_size;
        let heads = config.heads;
        let head_dim = config.head_dim();
        let intermediate = config.intermediate_size;
        let patch_dim = self.patch_embed.cols;
        if patches.len() != n * patch_dim {
            return Err(VisionError::Shape(format!(
                "{} patch values for a {}x{}x{} grid (want {})",
                patches.len(),
                grid.t,
                grid.h,
                grid.w,
                n * patch_dim
            )));
        }
        if !(grid.h as usize).is_multiple_of(config.merge_size)
            || !(grid.w as usize).is_multiple_of(config.merge_size)
        {
            return Err(VisionError::Shape(format!(
                "grid {}x{} is not a whole number of {}-wide merge blocks",
                grid.h, grid.w, config.merge_size
            )));
        }

        let mut taps: Vec<(Stage, Vec<f32>)> = Vec::new();
        let mut snap = |stage: Stage, data: &[f32]| {
            if want.contains(&stage) {
                taps.push((stage, data.to_vec()));
            }
        };

        // 1. patch embedding
        let mut x = vec![0f32; n * hidden];
        self.patch_embed.apply(&self.pool, patches, n, &mut x);
        snap(Stage::PatchEmbed, &x);

        // 2. interpolated position embedding, in merge-block row order
        let side = config.position_side();
        self.pool.install(|| {
            x.par_chunks_mut(hidden)
                .enumerate()
                .for_each(|(row, dest)| {
                    let (py, px) = patch_position(row, grid);
                    add_interpolated_pos(dest, &self.pos_embed, side, py, px, grid);
                });
        });
        snap(Stage::AfterPos, &x);

        // 3. RoPE tables: [n, head_dim/2] each (the second half of the head is
        // the same angles, which rotate_half pairs with the first half)
        let half = config.rope_half();
        let (cos, sin) = rope_tables(grid, half, head_dim);

        let mut scratch = Scratch::new(n, hidden, heads, head_dim, intermediate);
        for (index, block) in self.blocks.iter().enumerate() {
            // x += attn(norm1(x))
            scratch.h.copy_from_slice(&x);
            layer_norm(
                &mut scratch.h,
                n,
                hidden,
                &block.norm1_weight,
                &block.norm1_bias,
            );
            block.qkv.apply(&self.pool, &scratch.h, n, &mut scratch.qkv);
            apply_rope(&mut scratch.qkv, &cos, &sin, n, heads, head_dim);
            attention(
                &self.pool,
                &scratch.qkv,
                n,
                heads,
                head_dim,
                &mut scratch.att_head,
                &mut scratch.att,
            );
            block
                .attn_proj
                .apply(&self.pool, &scratch.att, n, &mut scratch.tmp);
            self.pool.install(|| {
                x.par_iter_mut()
                    .zip(scratch.tmp.par_iter())
                    .for_each(|(a, b)| *a += *b);
            });
            // x += mlp(norm2(x))
            scratch.h.copy_from_slice(&x);
            layer_norm(
                &mut scratch.h,
                n,
                hidden,
                &block.norm2_weight,
                &block.norm2_bias,
            );
            block.fc1.apply(&self.pool, &scratch.h, n, &mut scratch.ffn);
            self.pool.install(|| {
                scratch
                    .ffn
                    .par_iter_mut()
                    .for_each(|value| *value = gelu_tanh(*value));
            });
            block
                .fc2
                .apply(&self.pool, &scratch.ffn, n, &mut scratch.tmp);
            self.pool.install(|| {
                x.par_iter_mut()
                    .zip(scratch.tmp.par_iter())
                    .for_each(|(a, b)| *a += *b);
            });
            snap(Stage::LayerOut(index), &x);
        }

        // 4. merger: LayerNorm on the patch rows, then each merge block's
        // four rows concatenated into one 4*hidden token.
        let mut normed = x;
        layer_norm(
            &mut normed,
            n,
            hidden,
            &self.merger.norm_weight,
            &self.merger.norm_bias,
        );
        snap(Stage::MergerNorm, &normed);

        let unit = config.merge_size * config.merge_size;
        let tokens = n / unit;
        let merged = hidden * unit;
        let mut token_rows = vec![0f32; tokens * merged];
        self.pool.install(|| {
            token_rows
                .par_chunks_mut(merged)
                .enumerate()
                .for_each(|(token, dest)| {
                    let base = token * unit;
                    for part in 0..unit {
                        let src = (base + part) * hidden;
                        dest[part * hidden..(part + 1) * hidden]
                            .copy_from_slice(&normed[src..src + hidden]);
                    }
                });
        });
        let mut mid = vec![0f32; tokens * merged];
        self.merger
            .fc1
            .apply(&self.pool, &token_rows, tokens, &mut mid);
        self.pool.install(|| {
            mid.par_iter_mut()
                .for_each(|value| *value = gelu_erf(*value))
        });
        let mut embeddings = vec![0f32; tokens * config.out_hidden_size];
        self.merger
            .fc2
            .apply(&self.pool, &mid, tokens, &mut embeddings);
        Ok((embeddings, taps))
    }
}

/// The per-encode working buffers, allocated once per image: `qkv` and `ffn`
/// are the largest (`n * intermediate_size` f32) and at the ceiling
/// (`2,304` patches) they are ~40 MB each.
struct Scratch {
    h: Vec<f32>,
    qkv: Vec<f32>,
    att_head: Vec<f32>,
    att: Vec<f32>,
    tmp: Vec<f32>,
    ffn: Vec<f32>,
}

impl Scratch {
    fn new(n: usize, hidden: usize, heads: usize, head_dim: usize, intermediate: usize) -> Scratch {
        debug_assert_eq!(heads * head_dim, hidden);
        Scratch {
            h: vec![0f32; n * hidden],
            qkv: vec![0f32; n * 3 * hidden],
            att_head: vec![0f32; n * hidden],
            att: vec![0f32; n * hidden],
            tmp: vec![0f32; n * hidden],
            ffn: vec![0f32; n * intermediate],
        }
    }
}

/// Reads `config.json`'s `vision_config` and the media token ids.
fn read_config(model_dir: &Path) -> Result<VisionConfig, VisionError> {
    let text = std::fs::read_to_string(model_dir.join("config.json"))?;
    let document: serde_json::Value = serde_json::from_str(&text)
        .map_err(|error| VisionError::Checkpoint(format!("config.json: {error}")))?;
    let number = |value: &serde_json::Value, key: &str| -> Result<u64, VisionError> {
        value
            .get(key)
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| {
                VisionError::Checkpoint(format!("config.json has no numeric vision_config.{key}"))
            })
    };
    let vision = document
        .get("vision_config")
        .ok_or_else(|| VisionError::Checkpoint("config.json has no vision_config".to_owned()))?;
    let token = |key: &str| -> Result<u32, VisionError> {
        document
            .get(key)
            .and_then(serde_json::Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| VisionError::Checkpoint(format!("config.json has no {key}")))
    };
    let config = VisionConfig {
        depth: number(vision, "depth")? as usize,
        hidden_size: number(vision, "hidden_size")? as usize,
        intermediate_size: number(vision, "intermediate_size")? as usize,
        heads: number(vision, "num_heads")? as usize,
        patch_size: number(vision, "patch_size")? as usize,
        temporal_patch_size: number(vision, "temporal_patch_size")? as usize,
        merge_size: number(vision, "spatial_merge_size")? as usize,
        out_hidden_size: number(vision, "out_hidden_size")? as usize,
        num_position_embeddings: number(vision, "num_position_embeddings")? as usize,
        image_token_id: token("image_token_id")?,
        video_token_id: token("video_token_id")?,
        vision_start_token_id: token("vision_start_token_id")?,
        vision_end_token_id: token("vision_end_token_id")?,
    };
    // The preprocessor's constants (preprocess.rs) and the tower's geometry are
    // one checkpoint's; a mismatch is refused here, not discovered as a silent
    // patch-order bug.
    if config.patch_size != PATCH_SIZE as usize
        || config.temporal_patch_size != TEMPORAL_PATCH_SIZE as usize
        || config.merge_size != SPATIAL_MERGE_SIZE as usize
    {
        return Err(VisionError::Checkpoint(format!(
            "patch {}/temporal {}/merge {} is not the preprocessor's {PATCH_SIZE}/{TEMPORAL_PATCH_SIZE}/{SPATIAL_MERGE_SIZE}",
            config.patch_size, config.temporal_patch_size, config.merge_size
        )));
    }
    if config.position_side() * config.position_side() != config.num_position_embeddings {
        return Err(VisionError::Checkpoint(format!(
            "num_position_embeddings {} is not a square",
            config.num_position_embeddings
        )));
    }
    Ok(config)
}

/// Reads every `model.visual.*` tensor the checkpoint's index names, widened
/// from BF16 to f32, keyed without the `model.visual.` prefix.
fn read_visual_tensors(model_dir: &Path) -> Result<HashMap<String, TensorF32>, VisionError> {
    let index_path = model_dir.join("model.safetensors.index.json");
    let text = std::fs::read_to_string(&index_path)?;
    let index: serde_json::Value = serde_json::from_str(&text)
        .map_err(|error| VisionError::Checkpoint(format!("{index_path:?}: {error}")))?;
    let weight_map = index
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| VisionError::Checkpoint("the index has no weight_map".to_owned()))?;
    let mut by_shard: HashMap<String, Vec<String>> = HashMap::new();
    for (name, shard) in weight_map {
        if name.starts_with("model.visual.") {
            let shard = shard
                .as_str()
                .ok_or_else(|| VisionError::Checkpoint(format!("{name}'s shard is a string")))?;
            by_shard
                .entry(shard.to_owned())
                .or_default()
                .push(name.clone());
        }
    }
    if by_shard.is_empty() {
        return Err(VisionError::Checkpoint(
            "the index names no model.visual.* tensors".to_owned(),
        ));
    }

    let mut out = HashMap::new();
    let mut shard_names: Vec<&String> = by_shard.keys().collect();
    shard_names.sort();
    for shard_name in shard_names {
        let names = &by_shard[shard_name];
        let shard = Shard::open(model_dir, shard_name)
            .map_err(|error| VisionError::Checkpoint(format!("{shard_name}: {error}")))?;
        let parsed = shard
            .parse()
            .map_err(|error| VisionError::Checkpoint(format!("{shard_name}: {error}")))?;
        let bytes = shard.bytes();
        for name in names {
            let tensor = parsed
                .header
                .tensors
                .iter()
                .find(|tensor| &tensor.name == name)
                .ok_or_else(|| {
                    VisionError::Tensor(format!("{shard_name} has no entry for {name}"))
                })?;
            if tensor.dtype != Dtype::Bf16 {
                return Err(VisionError::Tensor(format!(
                    "{name} is {:?}; the tower is BF16",
                    tensor.dtype
                )));
            }
            let start = usize::try_from(tensor.file_offset)
                .map_err(|_| VisionError::Tensor(format!("{name} offset is past usize")))?;
            let len = usize::try_from(tensor.byte_len)
                .map_err(|_| VisionError::Tensor(format!("{name} length is past usize")))?;
            let raw = bytes
                .get(start..start + len)
                .ok_or_else(|| VisionError::Tensor(format!("{name} runs past {shard_name}")))?;
            let (pairs, _) = raw.as_chunks::<2>();
            let values: Vec<f32> = pairs
                .iter()
                .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
                .collect();
            let key = name
                .strip_prefix("model.visual.")
                .expect("filtered by prefix")
                .to_owned();
            out.insert(
                key,
                TensorF32 {
                    values,
                    dims: tensor.dims.values().to_vec(),
                },
            );
        }
    }
    Ok(out)
}

/// Takes one tensor out of the map, if it is there.
fn take(tensors: &mut HashMap<String, TensorF32>, name: &str) -> Result<TensorF32, VisionError> {
    tensors
        .remove(name)
        .ok_or_else(|| VisionError::Tensor(format!("the tower has no {name}")))
}

impl Linear {
    /// Takes a weight/bias pair and proves the weight holds `rows * cols` values.
    ///
    /// The `Conv3d` patch embedding is rank 5 in the file `[hidden, 3, 2, 16, 16]`;
    /// its flat row order is `(out, C, kT, kH, kW)`, which is the `[rows, cols]`
    /// matrix the patchify's `(C, T, ky, kx)` vectors contract against.
    fn take(
        tensors: &mut HashMap<String, TensorF32>,
        weight_name: &str,
        bias_name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Linear, VisionError> {
        let weight = take(tensors, weight_name)?;
        if weight.values.len() != rows * cols {
            return Err(VisionError::Tensor(format!(
                "{weight_name} holds {} values, want {rows}x{cols} = {}",
                weight.values.len(),
                rows * cols
            )));
        }
        if weight.dims.first() != Some(&(rows as u32)) {
            return Err(VisionError::Tensor(format!(
                "{weight_name} starts with {:?}, want {rows}",
                weight.dims.first()
            )));
        }
        let bias = take(tensors, bias_name)?;
        if bias.values.len() != rows {
            return Err(VisionError::Tensor(format!(
                "{bias_name} holds {} values, want {rows}",
                bias.values.len()
            )));
        }
        Ok(Linear {
            rows,
            cols,
            weight: weight.values,
            bias: bias.values,
        })
    }
}

/// Proves one tensor has the wanted extents when it is rank 2 (a 5-D tensor is
/// checked by its element count in [`Linear::take`]).
fn check_shape(name: &str, tensor: &TensorF32, want: &[usize]) -> Result<(), VisionError> {
    let matches = tensor.dims.len() == want.len()
        && tensor
            .dims
            .iter()
            .zip(want)
            .all(|(got, want)| *got as usize == *want);
    if !matches {
        return Err(VisionError::Tensor(format!(
            "{name} has dims {:?}, want {want:?}",
            tensor.dims
        )));
    }
    Ok(())
}

/// `out[i, j] = bias[j] + sum_k x[i, k] * w[j, k]`, the transposed (nn.Linear)
/// GEMM the tower's every projection uses.
///
/// Parallel over column tiles of `TILE_COLS`; each tile walks `k` in
/// `K_BLOCK`-deep blocks and packs each block's weights transposed
/// (`wt[kk][jj]`, 16 KB for 128 x 32 f32) so the whole block stays in L1 while
/// its 32 accumulators are reused across the `m` rows: the inner loop is one
/// broadcast `xv` against 32 contiguous weights, which is 4 ymm FMAs per load
/// with AVX2+FMA. Accumulation order is fixed (k-block order, then row), so the
/// result is bit-identical for any thread count.
#[allow(clippy::too_many_arguments)]
fn gemm_nt(
    pool: &ThreadPool,
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    m: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), m * k);
    debug_assert_eq!(w.len(), n * k);
    debug_assert_eq!(bias.len(), n);
    debug_assert_eq!(out.len(), m * n);
    let tiles = n.div_ceil(TILE_COLS);
    let use_avx2 = wide_simd();
    let parts: Vec<Vec<f32>> = pool.install(|| {
        (0..tiles)
            .into_par_iter()
            .map(|tile| {
                let j0 = tile * TILE_COLS;
                let nc = (n - j0).min(TILE_COLS);
                let mut acc = vec![0f32; m * TILE_COLS];
                for i in 0..m {
                    acc[i * TILE_COLS..i * TILE_COLS + nc].copy_from_slice(&bias[j0..j0 + nc]);
                }
                let mut wt = vec![0f32; K_BLOCK * TILE_COLS];
                for kb in (0..k).step_by(K_BLOCK) {
                    let kc = (k - kb).min(K_BLOCK);
                    for jj in 0..nc {
                        let row = &w[(j0 + jj) * k + kb..(j0 + jj) * k + kb + kc];
                        for (kk, value) in row.iter().enumerate() {
                            wt[kk * TILE_COLS + jj] = *value;
                        }
                    }
                    // The tail lanes of a partial tile stay zero so they never
                    // contribute to their (discarded) accumulators.
                    if nc < TILE_COLS {
                        for kk in 0..kc {
                            for jj in nc..TILE_COLS {
                                wt[kk * TILE_COLS + jj] = 0.0;
                            }
                        }
                    }
                    // SAFETY: both branches run the same kernel; the avx2 branch
                    // is only taken when the CPU reports avx2+fma.
                    if use_avx2 {
                        unsafe { tile_kernel_avx2(x, kb, kc, &wt, m, k, &mut acc) };
                    } else {
                        tile_kernel_plain(x, kb, kc, &wt, m, k, &mut acc);
                    }
                }
                acc
            })
            .collect()
    });
    for (tile, part) in parts.iter().enumerate() {
        let j0 = tile * TILE_COLS;
        let nc = (n - j0).min(TILE_COLS);
        for i in 0..m {
            out[i * n + j0..i * n + j0 + nc]
                .copy_from_slice(&part[i * TILE_COLS..i * TILE_COLS + nc]);
        }
    }
}

/// The GEMM's inner kernel: `m` rows of `x` (columns `kb..kb+kc`) against one
/// `kc`-deep, `TILE_COLS`-wide, `kk`-major weight block, accumulating into `acc`.
/// Inline so each `#[target_feature]` wrapper compiles its own vector width.
#[inline(always)]
unsafe fn tile_kernel(
    x: &[f32],
    kb: usize,
    kc: usize,
    wt: &[f32],
    m: usize,
    stride: usize,
    acc_all: &mut [f32],
) {
    for i in 0..m {
        let base = i * TILE_COLS;
        let mut acc = [0f32; TILE_COLS];
        acc.copy_from_slice(&acc_all[base..base + TILE_COLS]);
        let xi = &x[i * stride + kb..i * stride + kb + kc];
        for kk in 0..kc {
            let xv = xi[kk];
            let wrow = &wt[kk * TILE_COLS..kk * TILE_COLS + TILE_COLS];
            for jj in 0..TILE_COLS {
                acc[jj] += xv * wrow[jj];
            }
        }
        acc_all[base..base + TILE_COLS].copy_from_slice(&acc);
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn tile_kernel_avx2(
    x: &[f32],
    kb: usize,
    kc: usize,
    wt: &[f32],
    m: usize,
    stride: usize,
    acc_all: &mut [f32],
) {
    // SAFETY: identical body; the caller checked avx2+fma.
    unsafe { tile_kernel(x, kb, kc, wt, m, stride, acc_all) }
}

fn tile_kernel_plain(
    x: &[f32],
    kb: usize,
    kc: usize,
    wt: &[f32],
    m: usize,
    stride: usize,
    acc_all: &mut [f32],
) {
    // SAFETY: `tile_kernel` has no unsafe operations; the wrapper exists only to
    // give LLVM the wider target.
    unsafe { tile_kernel(x, kb, kc, wt, m, stride, acc_all) }
}

/// Whether the wider f32 kernels (avx2 + fma) can be used, asked per call.
pub(crate) fn wide_simd() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// LayerNorm over `rows` rows of `cols`, in place: `y = (x - mean) / sqrt(var + eps) * w + b`
/// with the biased variance, the mean and variance accumulated in f64.
fn layer_norm(x: &mut [f32], rows: usize, cols: usize, weight: &[f32], bias: &[f32]) {
    debug_assert_eq!(x.len(), rows * cols);
    debug_assert_eq!(weight.len(), cols);
    debug_assert_eq!(bias.len(), cols);
    for row in x.chunks_mut(cols) {
        let mut sum = 0f64;
        for value in row.iter() {
            sum += f64::from(*value);
        }
        let mean = sum / cols as f64;
        let mut squares = 0f64;
        for value in row.iter() {
            let d = f64::from(*value) - mean;
            squares += d * d;
        }
        let inv = 1.0f64 / (squares / cols as f64 + f64::from(LAYER_NORM_EPS)).sqrt();
        for (index, value) in row.iter_mut().enumerate() {
            let normalised = ((f64::from(*value) - mean) * inv) as f32;
            *value = normalised * weight[index] + bias[index];
        }
    }
}

/// `x * (1 + erf(x / sqrt(2))) / 2` — the merger's `nn.GELU()` (`approximate="none"`).
fn gelu_erf(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))` — the vision MLP's
/// `gelu_pytorch_tanh`.
fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)).tanh())
}

/// `erf`, Abramowitz & Stegun 7.1.26 (|error| <= 1.5e-7 — three orders below
/// the tower's f32 noise floor).
fn erf(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = ((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_8) * t - 0.284_496_73) * t
        + 0.254_829_6;
    sign * (1.0 - poly * t * (-ax * ax).exp())
}

/// Adds the bilinearly interpolated position embedding for patch `(row, col)`
/// of `grid` into `dest` (`hidden` values).
///
/// `align_corners=True`: the axis source coordinate is
/// `index * (side - 1) / (size - 1)` (0 when `size == 1`), the two taps are
/// `floor` and `floor + 1` clamped to `[0, side - 1]` and the weight is the
/// linear hat `1 - |src - floor - offset|` — `vision_utils._interpolation_axis_taps_weights`.
fn add_interpolated_pos(
    dest: &mut [f32],
    pos_embed: &[f32],
    side: usize,
    row: u32,
    col: u32,
    grid: &PatchGrid,
) {
    let hidden = dest.len();
    let axis = |index: u32, size: u32| -> (usize, usize, f32, f32) {
        if size <= 1 {
            // A single patch along the axis reads tap 0 at weight 1 (both taps
            // clamp to 0 and their weights sum to 1 there).
            return (0, 0, 1.0, 0.0);
        }
        let src = index as f32 * (side as f32 - 1.0) / (size as f32 - 1.0);
        let floor = src.floor();
        let frac = src - floor;
        let lo = floor as usize;
        let hi = (lo + 1).min(side - 1);
        (lo, hi, 1.0 - frac, frac)
    };
    let (y0, y1, wy0, wy1) = axis(row, grid.h);
    let (x0, x1, wx0, wx1) = axis(col, grid.w);
    let w00 = wy0 * wx0;
    let w01 = wy0 * wx1;
    let w10 = wy1 * wx0;
    let w11 = wy1 * wx1;
    let rows = [
        (&pos_embed[(y0 * side + x0) * hidden..][..hidden], w00),
        (&pos_embed[(y0 * side + x1) * hidden..][..hidden], w01),
        (&pos_embed[(y1 * side + x0) * hidden..][..hidden], w10),
        (&pos_embed[(y1 * side + x1) * hidden..][..hidden], w11),
    ];
    for (values, weight) in rows {
        for (slot, value) in dest.iter_mut().zip(values) {
            *slot += weight * value;
        }
    }
}

/// The axial 2-D RoPE tables for `grid`: per patch row, `cos` and `sin` of
/// length `half = head_dim / 2` — the patch row's `half/2` frequencies
/// followed by the patch column's same `half/2` frequencies.
///
/// `Qwen3VLVisionRotaryEmbedding`: `inv_freq[j] = theta^(-2j / (head_dim/2))`,
/// angles `position * inv_freq`, recomposed `[h, w, h, w]` (the second `[h, w]`
/// is the same numbers, which the `rotate_half` pairing consumes as `cos[j+half]
/// == cos[j]`).
fn rope_tables(grid: &PatchGrid, half: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    debug_assert_eq!(half * 2, head_dim);
    let spatial_dim = half; // `spatial_dim = dim // 2` in the reference
    let frequencies = spatial_dim / 2;
    let inv_freq: Vec<f32> = (0..frequencies)
        .map(|j| 1.0 / ROPE_THETA.powf(2.0 * j as f32 / spatial_dim as f32))
        .collect();
    let n = grid.patches();
    let mut cos = vec![0f32; n * half];
    let mut sin = vec![0f32; n * half];
    for index in 0..n {
        let (row, col) = patch_position(index, grid);
        for (j, inv) in inv_freq.iter().enumerate() {
            let theta_h = row as f32 * inv;
            let theta_w = col as f32 * inv;
            cos[index * half + j] = theta_h.cos();
            sin[index * half + j] = theta_h.sin();
            cos[index * half + frequencies + j] = theta_w.cos();
            sin[index * half + frequencies + j] = theta_w.sin();
        }
    }
    (cos, sin)
}

/// `apply_rotary_pos_emb_vision` in place on the q and k halves of `qkv`
/// (`[n, 3*hidden]`): per head, for `j` in `0..head_dim/2`,
/// `(v[j], v[j + half]) = (v[j] c - v[j+half] s, v[j+half] c + v[j] s)`.
fn apply_rope(qkv: &mut [f32], cos: &[f32], sin: &[f32], n: usize, heads: usize, head_dim: usize) {
    let hidden = heads * head_dim;
    let half = head_dim / 2;
    debug_assert_eq!(qkv.len(), n * 3 * hidden);
    for index in 0..n {
        let c = &cos[index * half..(index + 1) * half];
        let s = &sin[index * half..(index + 1) * half];
        let row = &mut qkv[index * 3 * hidden..(index + 1) * 3 * hidden];
        // q then k; v is not rotated
        for part in 0..2 {
            for head in 0..heads {
                let base = part * hidden + head * head_dim;
                let v = &mut row[base..base + head_dim];
                for j in 0..half {
                    let a = v[j];
                    let b = v[j + half];
                    v[j] = a * c[j] - b * s[j];
                    v[j + half] = a * s[j] + b * c[j];
                }
            }
        }
    }
}

/// Full attention over all `n` patches of one image, per head:
/// `out = softmax(q k^T / sqrt(head_dim)) v`.
///
/// `qkv` is `[n, 3*hidden]` (layout `[q, k, v]`, heads inside each part, the
/// RoPE already applied); `head_out` and `att` are scratch of `n * hidden`,
/// `att` the `[n, heads, head_dim]` result the projection contracts.
fn attention(
    pool: &ThreadPool,
    qkv: &[f32],
    n: usize,
    heads: usize,
    head_dim: usize,
    head_out: &mut [f32],
    att: &mut [f32],
) {
    let hidden = heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    debug_assert_eq!(qkv.len(), n * 3 * hidden);
    debug_assert_eq!(head_out.len(), n * hidden);
    debug_assert_eq!(att.len(), n * hidden);
    // Per-head contiguous q, k, v (`[heads][n][head_dim]`).
    let mut qh = vec![0f32; n * hidden];
    let mut kh = vec![0f32; n * hidden];
    let mut vh = vec![0f32; n * hidden];
    pool.install(|| {
        qh.par_chunks_mut(n * head_dim)
            .zip(kh.par_chunks_mut(n * head_dim))
            .zip(vh.par_chunks_mut(n * head_dim))
            .enumerate()
            .for_each(|(head, ((q_dest, k_dest), v_dest))| {
                for index in 0..n {
                    let row = &qkv[index * 3 * hidden..(index + 1) * 3 * hidden];
                    let at = index * head_dim;
                    q_dest[at..at + head_dim]
                        .copy_from_slice(&row[head * head_dim..head * head_dim + head_dim]);
                    k_dest[at..at + head_dim].copy_from_slice(
                        &row[hidden + head * head_dim..hidden + head * head_dim + head_dim],
                    );
                    v_dest[at..at + head_dim].copy_from_slice(
                        &row[2 * hidden + head * head_dim..2 * hidden + head * head_dim + head_dim],
                    );
                }
            });
    });

    let use_avx2 = wide_simd();
    pool.install(|| {
        head_out
            .par_chunks_mut(head_dim)
            .enumerate()
            .for_each(|(task, out_row)| {
                let head = task / n;
                let index = task % n;
                let q = &qh[head * n * head_dim + index * head_dim..][..head_dim];
                let k = &kh[head * n * head_dim..(head + 1) * n * head_dim];
                let v = &vh[head * n * head_dim..(head + 1) * n * head_dim];
                let mut scores = vec![0f32; n];
                // SAFETY: the avx2 branch is only taken after the CPU check.
                if use_avx2 {
                    unsafe { attend_row_avx2(q, k, v, n, head_dim, scale, &mut scores, out_row) };
                } else {
                    attend_row_plain(q, k, v, n, head_dim, scale, &mut scores, out_row);
                }
            });
    });

    // [heads][n][head_dim] -> [n][heads * head_dim]
    pool.install(|| {
        att.par_chunks_mut(hidden)
            .enumerate()
            .for_each(|(index, row)| {
                for head in 0..heads {
                    let src = head * n * head_dim + index * head_dim;
                    row[head * head_dim..(head + 1) * head_dim]
                        .copy_from_slice(&head_out[src..src + head_dim]);
                }
            });
    });
}

/// One query row's attention: scores, softmax, `p @ v`. `scores` is scratch of
/// length `n`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn attend_row(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    for u in 0..n {
        let key = &k[u * head_dim..(u + 1) * head_dim];
        let mut acc = 0f32;
        for d in 0..head_dim {
            acc += q[d] * key[d];
        }
        scores[u] = acc * scale;
    }
    let mut max = f32::NEG_INFINITY;
    for value in scores.iter() {
        if *value > max {
            max = *value;
        }
    }
    let mut sum = 0f32;
    for value in scores.iter_mut() {
        *value = (*value - max).exp();
        sum += *value;
    }
    let inv = 1.0 / sum;
    for value in scores.iter_mut() {
        *value *= inv;
    }
    for slot in out.iter_mut() {
        *slot = 0.0;
    }
    for u in 0..n {
        let p = scores[u];
        let value = &v[u * head_dim..(u + 1) * head_dim];
        for d in 0..head_dim {
            out[d] += p * value[d];
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn attend_row_avx2(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    // SAFETY: identical body; the caller checked avx2+fma.
    unsafe { attend_row(q, k, v, n, head_dim, scale, scores, out) }
}

#[allow(clippy::too_many_arguments)]
fn attend_row_plain(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    // SAFETY: `attend_row` has no unsafe operations.
    unsafe { attend_row(q, k, v, n, head_dim, scale, scores, out) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erf_and_the_two_gelus_match_the_reference_values() {
        // torch.special.erf(0.5) = 0.5204998778130465
        assert!(
            (erf(0.5) - 0.520_499_9).abs() < 1e-6,
            "erf(0.5) = {}",
            erf(0.5)
        );
        assert!((erf(-0.5) + 0.520_499_9).abs() < 1e-6);
        // F.gelu(torch.tensor(1.0), approximate="none") / "tanh"
        let exact = gelu_erf(1.0);
        let tanh = gelu_tanh(1.0);
        assert!((exact - 0.841_344_7).abs() < 1e-6, "gelu_erf(1) = {exact}");
        assert!((tanh - 0.841_192).abs() < 1e-5, "gelu_tanh(1) = {tanh}");
    }

    #[test]
    fn layer_norm_matches_a_hand_computed_row() {
        // Two rows of 4; row 0 has mean 2.5, biased var 1.25.
        let mut x = vec![1.0f32, 2.0, 3.0, 4.0, -1.0, -1.0, 1.0, 1.0];
        let weight = vec![1.0f32; 4];
        let bias = vec![0.0f32; 4];
        layer_norm(&mut x, 2, 4, &weight, &bias);
        let inv = 1.0f32 / (1.25f32 + 1e-6).sqrt();
        for (i, want) in [-1.5f32, -0.5, 0.5, 1.5].iter().enumerate() {
            assert!(
                (x[i] - want * inv).abs() < 1e-5,
                "row 0 col {i}: {} vs {}",
                x[i],
                want * inv
            );
        }
        // Row 1: mean 0, var 1 -> (-1, -1, 1, 1) / sqrt(1 + eps)
        let inv1 = 1.0f32 / (1.0f32 + 1e-6).sqrt();
        assert!((x[4] + inv1).abs() < 1e-5);
        assert!((x[7] - inv1).abs() < 1e-5);
    }

    #[test]
    fn gemm_nt_crosses_a_tile_boundary_and_is_thread_invariant() {
        // m=3, k=5, n=40 (one full 32-wide tile and a 8-wide tail).
        let (m, k, n) = (3usize, 5usize, 40usize);
        let x: Vec<f32> = (0..m * k).map(|i| (i as f32 - 3.0) * 0.25).collect();
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i * 7) % 11) as f32 * 0.1 - 0.5)
            .collect();
        let bias: Vec<f32> = (0..n).map(|j| j as f32 * 0.01).collect();
        let pool1 = pool::build(1).expect("pool");
        let pool4 = pool::build(4).expect("pool");
        let mut out1 = vec![0f32; m * n];
        let mut out4 = vec![0f32; m * n];
        gemm_nt(&pool1, &x, &w, &bias, m, n, k, &mut out1);
        gemm_nt(&pool4, &x, &w, &bias, m, n, k, &mut out4);
        assert_eq!(out1, out4, "thread count moved a bit");
        for i in 0..m {
            for j in 0..n {
                let mut want = bias[j];
                for kk in 0..k {
                    want += x[i * k + kk] * w[j * k + kk];
                }
                assert!((out1[i * n + j] - want).abs() < 1e-5, "[{i},{j}]");
            }
        }
    }

    #[test]
    fn rope_rotates_pairs_and_preserves_each_pair_norm() {
        // head_dim 8 -> half 4, 2 frequencies per axis.
        let grid = PatchGrid { t: 1, h: 2, w: 2 };
        let (cos, sin) = rope_tables(&grid, 4, 8);
        let mut qkv: Vec<f32> = (0..grid.patches() * 3 * 2 * 8)
            .map(|i| (i as f32 * 0.37).sin())
            .collect();
        let before = qkv.clone();
        apply_rope(&mut qkv, &cos, &sin, grid.patches(), 2, 8);
        let hidden = 16usize;
        for index in 0..grid.patches() {
            for part in 0..2 {
                for head in 0..2 {
                    let base = index * 3 * hidden + part * hidden + head * 8;
                    for j in 0..4 {
                        let a0 = before[base + j];
                        let b0 = before[base + j + 4];
                        let a1 = qkv[base + j];
                        let b1 = qkv[base + j + 4];
                        let n0 = a0 * a0 + b0 * b0;
                        let n1 = a1 * a1 + b1 * b1;
                        assert!((n0 - n1).abs() < 1e-5 * n0.max(1.0), "pair norm moved");
                    }
                }
            }
            // v (part 3 is not in the loop above; part index 2) is untouched
            let v = index * 3 * hidden + 2 * hidden;
            assert_eq!(&qkv[v..v + hidden], &before[v..v + hidden]);
        }
    }

    #[test]
    fn position_interpolation_is_the_identity_on_the_full_grid() {
        // A grid equal to the table's own 48x48: every patch reads its own row
        // at weight 1 and nothing else.
        let side = 48usize;
        let hidden = 4usize;
        let pos_embed: Vec<f32> = (0..side * side * hidden).map(|i| i as f32 * 0.5).collect();
        let grid = PatchGrid { t: 1, h: 48, w: 48 };
        for row in [0u32, 5, 47] {
            for col in [0u32, 17, 47] {
                let mut dest = vec![0f32; hidden];
                add_interpolated_pos(&mut dest, &pos_embed, side, row, col, &grid);
                let src = ((row as usize * side + col as usize) * hidden)..;
                let want = &pos_embed[src.start..src.start + hidden];
                for (got, want) in dest.iter().zip(want) {
                    assert!((got - want).abs() < 1e-4, "({row},{col}): {got} vs {want}");
                }
            }
        }
    }

    #[test]
    fn position_interpolation_takes_the_two_corners_at_a_halfway_point() {
        // side 3, grid 2: row 1 maps to src = 1 * 2 / 1 = 2 (the last table row).
        // side 5, grid 3: row 1 maps to src = 1 * 4 / 2 = 2 exactly; row 0 -> 0.
        // side 3, grid 4: row 1 maps to src = 0.6667 -> taps 0 and 1 weights 1/3, 2/3.
        let side = 3usize;
        let hidden = 1usize;
        let pos_embed: Vec<f32> = (0..9).map(|i| i as f32).collect();
        let grid = PatchGrid { t: 1, h: 4, w: 4 };
        let mut dest = vec![0f32; hidden];
        add_interpolated_pos(&mut dest, &pos_embed, side, 1, 0, &grid);
        // row src = 1 * 2 / 3 = 0.6667 -> y0=0 (w 1/3), y1=1 (w 2/3); col 0 -> x=0.
        let want = (1.0 / 3.0) * 0.0 + (2.0 / 3.0) * 3.0;
        assert!((dest[0] - want).abs() < 1e-4, "{} vs {want}", dest[0]);
    }

    #[test]
    fn patch_position_inverts_the_merge_block_order() {
        let grid = PatchGrid { t: 1, h: 4, w: 6 };
        // Block order: (block_row, block_col, in_row, in_col). Row 0 -> (0,0);
        // row 1 -> (0,1); row 2 -> (1,0); row 3 -> (1,1); row 4 -> (0,2) (next
        // block column); row 12 -> (2,0) (next block row).
        let cases = [
            (0usize, (0u32, 0u32)),
            (1, (0, 1)),
            (2, (1, 0)),
            (3, (1, 1)),
            (4, (0, 2)),
            (11, (1, 5)),
            (12, (2, 0)),
        ];
        for (index, want) in cases {
            assert_eq!(patch_position(index, &grid), want, "index {index}");
        }
    }

    fn tiny_config() -> VisionConfig {
        VisionConfig {
            depth: 2,
            hidden_size: 16,
            intermediate_size: 24,
            heads: 4,
            patch_size: PATCH_SIZE as usize,
            temporal_patch_size: TEMPORAL_PATCH_SIZE as usize,
            merge_size: SPATIAL_MERGE_SIZE as usize,
            out_hidden_size: 8,
            num_position_embeddings: 16,
            image_token_id: 248056,
            video_token_id: 248057,
            vision_start_token_id: 248053,
            vision_end_token_id: 248054,
        }
    }

    fn pseudo_random(seed: u64, count: usize) -> Vec<f32> {
        // xorshift64* scaled to [-0.2, 0.2]: small enough that the tower's
        // values stay in a sane range, deterministic without a crate.
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let value = state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
            out.push((value as f32 / (1u64 << 24) as f32 - 0.5) * 0.4);
        }
        out
    }

    #[test]
    fn a_tiny_tower_produces_one_token_per_merge_block_and_is_bit_identical_across_thread_counts() {
        let config = tiny_config();
        let grid = PatchGrid { t: 1, h: 4, w: 4 };
        let patches = pseudo_random(7, grid.patches() * 3 * 2 * 16 * 16);
        let one =
            VisionTower::from_tensors(config.clone(), tiny_tensors(&config, 1), 1).expect("loads");
        let four =
            VisionTower::from_tensors(config.clone(), tiny_tensors(&config, 1), 4).expect("loads");
        let a = one.encode(&patches, &grid).expect("encodes");
        let b = four.encode(&patches, &grid).expect("encodes");
        assert_eq!(a.len(), grid.tokens() * config.out_hidden_size);
        assert_eq!(a, b, "thread count moved a bit");
        assert!(a.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn a_stage_snapshot_has_the_patch_shape_and_layer_stages_differ_by_block() {
        let config = tiny_config();
        let tower =
            VisionTower::from_tensors(config.clone(), tiny_tensors(&config, 1), 2).expect("loads");
        let grid = PatchGrid { t: 1, h: 4, w: 4 };
        let patches = pseudo_random(9, grid.patches() * 3 * 2 * 16 * 16);
        let stages = [
            Stage::PatchEmbed,
            Stage::AfterPos,
            Stage::LayerOut(0),
            Stage::LayerOut(1),
            Stage::MergerNorm,
        ];
        let (embeddings, taps) = tower
            .encode_stages(&patches, &grid, &stages)
            .expect("encodes");
        assert_eq!(embeddings.len(), grid.tokens() * config.out_hidden_size);
        assert_eq!(taps.len(), stages.len());
        for (stage, data) in &taps {
            assert_eq!(data.len(), grid.patches() * config.hidden_size, "{stage:?}");
        }
        // Adding a non-zero position embedding changes the hidden state.
        assert_ne!(taps[0].1, taps[1].1, "position embedding was not added");
        // Layer 0 and layer 1 are different blocks.
        assert_ne!(taps[2].1, taps[3].1);
    }

    /// The tiny tower's tensors, built the same way every call.
    fn tiny_tensors(config: &VisionConfig, seed: u64) -> HashMap<String, TensorF32> {
        let mut tensors: HashMap<String, TensorF32> = HashMap::new();
        let patch_dim = 3 * config.temporal_patch_size * config.patch_size * config.patch_size;
        let hidden = config.hidden_size;
        let merged = hidden * config.merge_size * config.merge_size;
        let mut counter = seed;
        let mut put = |name: &str, dims: &[usize]| {
            counter += 1;
            let count: usize = dims.iter().product();
            tensors.insert(
                name.to_owned(),
                TensorF32 {
                    values: pseudo_random(counter, count),
                    dims: dims.iter().map(|d| *d as u32).collect(),
                },
            );
        };
        put("patch_embed.proj.weight", &[hidden, patch_dim]);
        put("patch_embed.proj.bias", &[hidden]);
        put(
            "pos_embed.weight",
            &[config.num_position_embeddings, hidden],
        );
        for index in 0..config.depth {
            let p = format!("blocks.{index}");
            for name in ["norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"] {
                put(&format!("{p}.{name}"), &[hidden]);
            }
            put(&format!("{p}.attn.qkv.weight"), &[3 * hidden, hidden]);
            put(&format!("{p}.attn.qkv.bias"), &[3 * hidden]);
            put(&format!("{p}.attn.proj.weight"), &[hidden, hidden]);
            put(&format!("{p}.attn.proj.bias"), &[hidden]);
            put(
                &format!("{p}.mlp.linear_fc1.weight"),
                &[config.intermediate_size, hidden],
            );
            put(
                &format!("{p}.mlp.linear_fc1.bias"),
                &[config.intermediate_size],
            );
            put(
                &format!("{p}.mlp.linear_fc2.weight"),
                &[hidden, config.intermediate_size],
            );
            put(&format!("{p}.mlp.linear_fc2.bias"), &[hidden]);
        }
        put("merger.norm.weight", &[hidden]);
        put("merger.norm.bias", &[hidden]);
        put("merger.linear_fc1.weight", &[merged, merged]);
        put("merger.linear_fc1.bias", &[merged]);
        put(
            "merger.linear_fc2.weight",
            &[config.out_hidden_size, merged],
        );
        put("merger.linear_fc2.bias", &[config.out_hidden_size]);
        tensors
    }

    #[test]
    fn a_missing_tensor_or_a_leftover_one_is_refused() {
        let config = tiny_config();
        let mut tensors = tiny_tensors(&config, 3);
        tensors.remove("blocks.1.mlp.linear_fc2.bias");
        let refused = VisionTower::from_tensors(config.clone(), tensors, 1)
            .err()
            .expect("a missing tensor is refused");
        assert!(matches!(refused, VisionError::Tensor(_)), "{refused:?}");
        let mut tensors = tiny_tensors(&config, 3);
        tensors.insert(
            "blocks.99.norm1.weight".to_owned(),
            TensorF32 {
                values: vec![0.0; 16],
                dims: vec![16],
            },
        );
        let refused = VisionTower::from_tensors(config.clone(), tensors, 1)
            .err()
            .expect("a leftover tensor is refused");
        assert!(matches!(refused, VisionError::Tensor(_)), "{refused:?}");
    }
}
