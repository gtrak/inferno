//! The CPU vision path against its reference (P4, W20-VISION).
//!
//! Two gates, split by what they need on disk:
//!
//! * **preprocess** (`preprocess_matches_the_reference_pixel_values`, always
//!   runs): the committed fixture PNG through `vision::preprocess` against the
//!   numpy reference's patch matrix (`host/tests/fixtures/vision/pixel_values.bin`,
//!   written by `tools/ref-trace/vision_fixture.py`). This is the gate that
//!   catches a wrong patch order, intra-patch layout or resize kernel — the
//!   failures the spec calls silent quality loss;
//! * **the tower** (`the_tower_matches_the_hf_reference_embeddings`, behind
//!   `INFERNO_SHARD_LOAD=1` + `INFERNO_MODEL_DIR`): the checkpoint's own
//!   `model.visual.*` weights through `vision::tower::VisionTower` against HF's
//!   `Qwen3VLVisionModel` in float32 on the same patch matrix
//!   (`host/tests/fixtures/vision/reference.safetensors`, written by
//!   `tools/ref-trace/vision_tower_reference.py`).
//!
//! `tools/real_checkpoint_gate.py` discovers this file by its
//! `INFERNO_SHARD_LOAD` gate and runs it in the merge check: the tower needs no
//! GPU, only the checkpoint on disk.
//!
//! **The tolerance** is the constants below: the encode is a 27-layer f32
//! forward whose GEMMs sum in a different order from torch's, so the two agree
//! to f32 accumulation noise, not bit-identically. Every stage watermark (sum,
//! sum of squares, 32 sampled values) must agree within `WATERMARK_RTOL`, and
//! the final `[tokens, 2560]` rows within `EMBEDDING_RMS_RTOL` relative RMS and
//! `EMBEDDING_MAX_ABS` absolute. Observed at W20-VISION: worst watermark 2e-5
//! relative, final rel RMS 2.16e-5, max abs 1.80e-5.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use inferno_host::load::safetensors::{Dtype, parse_header, read_header_length};
use inferno_host::vision::decode;
use inferno_host::vision::preprocess::{MAX_PIXELS, PATCH_DIM, PatchGrid, preprocess};
use inferno_host::vision::tower::{Stage, VisionTower};

/// Stages the reference carries watermarks for, and the Rust names.
const STAGES: [(&str, Stage); 6] = [
    ("patch_embed", Stage::PatchEmbed),
    ("after_pos", Stage::AfterPos),
    ("layer_0_out", Stage::LayerOut(0)),
    ("layer_13_out", Stage::LayerOut(13)),
    ("last_block_out", Stage::LayerOut(26)),
    ("merger_norm", Stage::MergerNorm),
];

/// Stage watermark tolerance: sum and sum of squares of `256 x 1152` f32 values
/// (and 32 sampled values) across 27 layers of f32 accumulation. The observed
/// gap is ~1e-6 relative; 1e-4 is a gate with two orders of margin.
const WATERMARK_RTOL: f64 = 1e-4;

/// Final-embedding tolerance: relative RMS error against the reference's own
/// RMS, and an absolute floor for tiny values. Observed ~1e-6 relative.
const EMBEDDING_RMS_RTOL: f64 = 1e-4;
const EMBEDDING_MAX_ABS: f64 = 1e-4;

/// The fixture directory: `host/tests/fixtures/vision`.
fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("vision")
}

/// The reference grid and patch width (`grid.json`).
fn fixture_grid() -> (PatchGrid, usize) {
    let text = std::fs::read_to_string(fixtures().join("grid.json")).expect("grid.json");
    let document: serde_json::Value = serde_json::from_str(&text).expect("grid.json parses");
    let thw = document["grid_thw"].as_array().expect("grid_thw");
    let grid = PatchGrid {
        t: thw[0].as_u64().expect("t") as u32,
        h: thw[1].as_u64().expect("h") as u32,
        w: thw[2].as_u64().expect("w") as u32,
    };
    let patch_dim = document["patch_dim"].as_u64().expect("patch_dim") as usize;
    (grid, patch_dim)
}

/// The numpy reference's patch matrix, raw f32 le `[patches, patch_dim]`.
fn reference_pixel_values() -> Vec<f32> {
    let raw = std::fs::read(fixtures().join("pixel_values.bin")).expect("pixel_values.bin");
    assert_eq!(raw.len() % 4, 0);
    let (quads, _) = raw.as_chunks::<4>();
    quads
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect()
}

/// A tiny reader for the committed reference fixture: name -> (dtype, f32 or
/// i64 values). The fixture is ~658 KB, so reading the whole file is fine; the
/// header parse is the host's own (`load::safetensors`).
struct Fixture {
    bytes: Vec<u8>,
    offsets: HashMap<String, (Dtype, usize, usize)>,
}

impl Fixture {
    fn open(path: &Path) -> Fixture {
        let bytes = std::fs::read(path).expect("reference.safetensors");
        let header_len = read_header_length(&bytes[..8], bytes.len() as u64).expect("prefix");
        let header = parse_header(
            &bytes[8..8 + header_len as usize],
            8 + header_len,
            bytes.len() as u64,
        )
        .expect("reference header");
        let mut offsets = HashMap::new();
        for tensor in &header.tensors {
            offsets.insert(
                tensor.name.clone(),
                (
                    tensor.dtype,
                    tensor.file_offset as usize,
                    tensor.byte_len as usize,
                ),
            );
        }
        Fixture { bytes, offsets }
    }

    fn f32(&self, name: &str) -> Vec<f32> {
        let (dtype, offset, len) = self.offsets.get(name).unwrap_or_else(|| panic!("{name}"));
        assert_eq!(*dtype, Dtype::F32, "{name}");
        let raw = &self.bytes[*offset..*offset + *len];
        let (quads, _) = raw.as_chunks::<4>();
        quads.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    fn i64(&self, name: &str) -> Vec<i64> {
        let (dtype, offset, len) = self.offsets.get(name).unwrap_or_else(|| panic!("{name}"));
        assert_eq!(*dtype, Dtype::I64, "{name}");
        let raw = &self.bytes[*offset..*offset + *len];
        let (octets, _) = raw.as_chunks::<8>();
        octets.iter().map(|b| i64::from_le_bytes(*b)).collect()
    }
}

fn relative(a: f64, b: f64) -> f64 {
    let scale = a.abs().max(b.abs()).max(1e-30);
    (a - b).abs() / scale
}

/// The preprocess gate: fixture PNG -> `preprocess` -> the numpy reference's
/// patch matrix, element for element.
#[test]
fn preprocess_matches_the_reference_pixel_values() {
    let (grid, patch_dim) = fixture_grid();
    assert_eq!(patch_dim, PATCH_DIM);
    let bytes = std::fs::read(fixtures().join("fixture.png")).expect("fixture.png");
    let rgb = decode::decode(&bytes).expect("the fixture PNG decodes");
    let (got_grid, got) = preprocess(&rgb, MAX_PIXELS).expect("preprocesses");
    assert_eq!(got_grid, grid, "the resized grid moved");
    let want = reference_pixel_values();
    assert_eq!(got.len(), want.len());
    assert_eq!(got.len(), grid.patches() * patch_dim);

    let mut max_abs = 0f32;
    let mut mismatched = 0usize;
    for (a, b) in got.iter().zip(&want) {
        let diff = (a - b).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        if diff > 1e-6 {
            mismatched += 1;
        }
    }
    assert!(
        max_abs <= 1e-5,
        "pixel values differ: max abs {max_abs}, {mismatched} of {} values over 1e-6",
        got.len()
    );
    eprintln!(
        "preprocess parity: {} values, max abs diff {max_abs:e}",
        got.len()
    );
}

/// The tower gate (real checkpoint): the committed patch matrix through the
/// checkpoint's `model.visual.*` tensors, against HF's float32
/// `Qwen3VLVisionModel` on the same input.
#[test]
fn the_tower_matches_the_hf_reference_embeddings() {
    if !shard_load_enabled() {
        println!("SKIP real-checkpoint: set INFERNO_SHARD_LOAD=1 and INFERNO_MODEL_DIR");
        return;
    }
    let model_dir = match inferno_host::load::pipeline::checkpoint_directory() {
        Some(directory) => directory,
        None => {
            println!("SKIP real-checkpoint: INFERNO_MODEL_DIR names no checkpoint");
            return;
        }
    };
    let (grid, patch_dim) = fixture_grid();
    let patches = reference_pixel_values();
    assert_eq!(patches.len(), grid.patches() * patch_dim);

    let tower = VisionTower::open(&model_dir, 0).expect("the tower loads");
    let config = tower.config();
    let stages: Vec<Stage> = STAGES.iter().map(|(_, stage)| *stage).collect();
    let (embeddings, taps) = tower
        .encode_stages(&patches, &grid, &stages)
        .expect("the tower encodes");

    let reference = Fixture::open(&fixtures().join("reference.safetensors"));
    let want = reference.f32("embeddings");
    let tokens = grid.tokens();
    assert_eq!(embeddings.len(), tokens * config.out_hidden_size);
    assert_eq!(want.len(), embeddings.len());

    let mut sum_sq_err = 0f64;
    let mut sum_sq_ref = 0f64;
    let mut max_abs = 0f64;
    for (got, want) in embeddings.iter().zip(&want) {
        let err = f64::from(*got) - f64::from(*want);
        sum_sq_err += err * err;
        sum_sq_ref += f64::from(*want) * f64::from(*want);
        max_abs = max_abs.max(err.abs());
    }
    let rel_rms = (sum_sq_err / sum_sq_ref).sqrt();
    eprintln!(
        "tower parity: {tokens} tokens x {}, rel RMS {rel_rms:e}, max abs {max_abs:e}",
        config.out_hidden_size
    );
    assert!(
        rel_rms <= EMBEDDING_RMS_RTOL,
        "embeddings differ: relative RMS {rel_rms:e} > {EMBEDDING_RMS_RTOL:e}"
    );
    assert!(
        max_abs <= EMBEDDING_MAX_ABS,
        "embeddings differ: max abs {max_abs:e} > {EMBEDDING_MAX_ABS:e}"
    );

    // Stage watermarks: sum, sum of squares and 32 sampled values of the
    // hidden state, so a failure localises to a stage.
    let tap_by_stage: HashMap<Stage, &Vec<f32>> =
        taps.iter().map(|(stage, data)| (*stage, data)).collect();
    let hidden = config.hidden_size;
    let n = grid.patches();
    for (name, stage) in STAGES {
        let data = tap_by_stage.get(&stage).expect("stage was requested");
        assert_eq!(data.len(), n * hidden, "{name}");
        let shape = reference.i64(&format!("tap.{name}.shape"));
        assert_eq!(shape, vec![n as i64, hidden as i64], "{name} shape");
        let scalars = reference.f32(&format!("tap.{name}.scalars"));
        let sample = reference.f32(&format!("tap.{name}.sample"));
        let sum: f64 = data.iter().map(|v| f64::from(*v)).sum();
        let sumsq: f64 = data.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
        let sum_error = relative(sum, f64::from(scalars[0]));
        let sumsq_error = relative(sumsq, f64::from(scalars[1]));
        assert!(
            sum_error <= WATERMARK_RTOL,
            "{name}: sum {sum} vs {} (rel {sum_error:e})",
            scalars[0]
        );
        assert!(
            sumsq_error <= WATERMARK_RTOL,
            "{name}: sumsq {sumsq} vs {} (rel {sumsq_error:e})",
            scalars[1]
        );
        let mut max_sample = 0f64;
        for (which, row) in [0usize, n - 1].into_iter().enumerate() {
            for col in 0..16 {
                let got = f64::from(data[row * hidden + col]);
                let want = f64::from(sample[which * 16 + col]);
                max_sample = max_sample.max((got - want).abs());
            }
        }
        assert!(
            max_sample <= 1e-3,
            "{name}: sampled values differ by {max_sample:e}"
        );
        eprintln!(
            "  {name}: sum rel {sum_error:e}, sumsq rel {sumsq_error:e}, sampled max {max_sample:e}"
        );
    }
}

/// The convention every real-checkpoint test uses: gated on
/// `INFERNO_SHARD_LOAD=1` so a bare `cargo test` (no 132 GB checkpoint) skips
/// with a printed marker.
fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").as_deref() == Ok("1")
}

/// The latency arm (plan §7 gate 3): encode seconds per image at 256 / 1,024 /
/// 2,304 patch tokens on the tower's own pool (`nproc - 1` = 23 threads here),
/// 1 warm-up + 6 samples each. `#[ignore]`d: it is a measurement, not a merge
/// gate — run it by hand with
/// `INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=... cargo test --release --test
/// vision_encode -- --ignored --nocapture encode_latency`.
///
/// The patch matrices are synthetic (uniform in [-1, 1]) because the time does
/// not depend on the values; the pipeline cost (decode, resize) is separate and
/// small (tens of ms at 1 Mpx).
#[test]
#[ignore = "latency measurement: run with --ignored --nocapture"]
fn encode_latency_seconds_at_256_1024_2304_patches() {
    if !shard_load_enabled() {
        println!("SKIP real-checkpoint: set INFERNO_SHARD_LOAD=1 and INFERNO_MODEL_DIR");
        return;
    }
    let model_dir = match inferno_host::load::pipeline::checkpoint_directory() {
        Some(directory) => directory,
        None => {
            println!("SKIP real-checkpoint: INFERNO_MODEL_DIR names no checkpoint");
            return;
        }
    };
    let tower = VisionTower::open(&model_dir, 0).expect("the tower loads");
    let patch_dim = 3 * 2 * 16 * 16;
    // Deterministic fill, no crate.
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next = || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let v = state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        (v as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
    };
    for side in [16u32, 32, 48] {
        let grid = PatchGrid {
            t: 1,
            h: side,
            w: side,
        };
        let patches: Vec<f32> = (0..grid.patches() * patch_dim).map(|_| next()).collect();
        // warm-up
        let out = tower.encode(&patches, &grid).expect("encodes");
        assert_eq!(out.len(), grid.tokens() * tower.config().out_hidden_size);
        let mut samples = Vec::new();
        for _ in 0..6 {
            let started = std::time::Instant::now();
            let out = tower.encode(&patches, &grid).expect("encodes");
            std::hint::black_box(&out);
            samples.push(started.elapsed().as_secs_f64());
        }
        samples.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        let median = (samples[2] + samples[3]) / 2.0;
        eprintln!(
            "patches {:5} (grid {side}x{side}) -> {:4} tokens: min {:.3} s, median {:.3} s, max {:.3} s",
            grid.patches(),
            grid.tokens(),
            samples[0],
            median,
            samples[5]
        );
    }
}

/// The mRoPE gate: a two-image prompt through `splice::expand_prompt` against
/// `Qwen3VLModel.get_rope_index`'s own output (`mrope_golden.json`, written by
/// `tools/ref-trace/vision_mrope_reference.py`). No checkpoint needed.
#[test]
fn mrope_positions_match_the_hf_reference() {
    use inferno_host::vision::splice::expand_prompt;
    use inferno_host::vision::tower::VisionConfig;

    let text =
        std::fs::read_to_string(fixtures().join("mrope_golden.json")).expect("mrope_golden.json");
    let golden: serde_json::Value = serde_json::from_str(&text).expect("golden parses");
    let config = VisionConfig {
        depth: 27,
        hidden_size: 1152,
        intermediate_size: 4304,
        heads: 16,
        patch_size: 16,
        temporal_patch_size: 2,
        merge_size: 2,
        out_hidden_size: 2560,
        num_position_embeddings: 2304,
        image_token_id: golden["image_token_id"].as_u64().expect("image_token_id") as u32,
        video_token_id: 248057,
        vision_start_token_id: golden["vision_start_token_id"].as_u64().expect("start") as u32,
        vision_end_token_id: golden["vision_end_token_id"].as_u64().expect("end") as u32,
    };
    let grids: Vec<PatchGrid> = golden["grids_thw"]
        .as_array()
        .expect("grids")
        .iter()
        .map(|grid| {
            let values = grid.as_array().expect("thw");
            PatchGrid {
                t: values[0].as_u64().expect("t") as u32,
                h: values[1].as_u64().expect("h") as u32,
                w: values[2].as_u64().expect("w") as u32,
            }
        })
        .collect();

    // The un-expanded prompt: the reference's expanded tokens with each image's
    // run of image_pad ids collapsed back to one placeholder.
    let expanded_ids: Vec<u32> = golden["expanded_tokens"]
        .as_array()
        .expect("expanded_tokens")
        .iter()
        .map(|id| id.as_u64().expect("id") as u32)
        .collect();
    let mut prompt: Vec<u32> = Vec::new();
    for &id in &expanded_ids {
        if id == config.image_token_id && prompt.last() == Some(&id) {
            continue;
        }
        prompt.push(id);
    }

    let expanded = expand_prompt(&prompt, &config, &grids).expect("expands");
    assert_eq!(
        expanded.tokens, expanded_ids,
        "the expanded token ids differ from the reference's"
    );

    let want: Vec<Vec<u32>> = golden["positions_thw"]
        .as_array()
        .expect("positions")
        .iter()
        .map(|axis| {
            axis.as_array()
                .expect("axis")
                .iter()
                .map(|value| value.as_u64().expect("position") as u32)
                .collect()
        })
        .collect();
    assert_eq!(want.len(), 3);
    for (row, position) in expanded.positions.iter().enumerate() {
        for axis in 0..3 {
            assert_eq!(
                position[axis], want[axis][row],
                "row {row} axis {axis}: {:?} vs reference {}",
                position, want[axis][row]
            );
        }
    }
    let highest = expanded
        .positions
        .iter()
        .map(|p| i64::from(p[0].max(p[1]).max(p[2])))
        .max()
        .expect("rows");
    let delta = highest + 1 - expanded.tokens.len() as i64;
    assert_eq!(
        delta,
        golden["mrope_position_delta"].as_i64().expect("delta")
    );
}
