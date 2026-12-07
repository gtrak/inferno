//! The int8 prefill arm at **the chunk we ship**: does one 4,096-token forward
//! agree with the arm it replaces? (I-148)
//!
//! **The defect this file exists for.** `expert_int8_mma.cu`'s per-expert
//! launches run `grid.x = rowTiles(rows)`, one block per 64-row tile. The store
//! wrote at *tile-local* rows into an `out` pointer that was not advanced by the
//! tile's origin, and the shared-tile load read *tile-local* activation rows
//! when the caller passed no row map. So an expert with more than 64 rows - which
//! is every expert at a 4,096-token chunk with top-10 routing, ~80 rows each -
//! had its rows `64..` computed from the first tile's activations and stored over
//! the first tile's rows. The `INFERNO_INT8_PREFILL` arm's KLD numbers
//! (0.05604 at activation block 32, 0.05577 at 16) were measured by
//! `qualitygate`, which scores **66-token** forwards where an expert has one or
//! two rows: correct measurements of a path that is only correct at that size.
//!
//! **Why the kernel's own oracle gate missed it.**
//! `tools/bench/expert_int8_grouped.cu` compared the kernel against
//! `dotInt8Row` bit for bit, but capped every compared slot at `kRowsPerTile`
//! rows and sampled the first two slots, so no compared slot ever held a second
//! tile. That is fixed (the widest slot and all of its rows, plus a refusal when
//! no compared slot crosses the tile), and this file is the engine-level check.
//!
//! **What this measures.** The same prompt through **one forward** on each arm:
//! `INFERNO_INT8_PREFILL=1` (the int8 prefill GEMM) against `=0` (the shipped
//! row-batched GEMV), at a ladder of lengths whose expert row counts straddle
//! the 64-row tile: 1,024 tokens (~20 rows, the control), 3,072 (~60, still one
//! tile) and 4,096 (~80, two tiles - the chunk the wall is quoted at).
//!
//! **Why the ladder and not a logit row.** The engine has **no** call that
//! forwards more than `forward_arena.logits_rows` (66) tokens and returns
//! logits: `forward_logits` refuses `count > logits_rows` inline, and
//! `prefill_logits_at` chunks at the same bound. That is the same window that
//! keeps a 66-token `qualitygate` run blind to this defect. The one-forward
//! surface that accepts 4,096 tokens is `forward_ids`, which answers the last
//! position's top-1 id and its logit value - so the instrument is that pair at
//! each rung, and a divergence that *jumps* when the tile boundary is crossed is
//! the signal.
//!
//! **The tolerance, and where it is asserted.** Two arms are two processes (the
//! arm is read per layer from the environment, but mutating the environment of a
//! live process is `unsafe` in edition 2024 and the engine has its own threads),
//! so the digest this test prints is compared by
//! `tools/int8_tile_arm_gate.py`: the 4,096 difference must be <= 3x the 1,024
//! difference *and* <= 5e-2 relative RMS. The reasoning is that at 1,024 tokens
//! the two arms differ only by their activation arithmetic (`Q8_1` against f32,
//! the term the KLD arms measure as ~1e-3 nats), so the same difference at 4,096
//! is the control; a store that hands an expert another token's activation moves
//! tens of percent, not tenths.
//!
//! **Non-vacuity is asserted here, not assumed.** The plan must admit 4,096
//! tokens per forward (so `INFERNO_CHUNK_TOKENS=4096` is pinned or the test
//! refuses), the case call must report 4,096 tokens in one forward, and the
//! boundary-crossing arithmetic is checked and printed: 4,096 x 10 / 512 = 80
//! rows per expert against a 64-row tile.
//!
//! **Cost and gating.** `INFERNO_SHARD_LOAD=1` and `INFERNO_MODEL_DIR` like every
//! real-checkpoint test; one load and two forwards (~25 s warm), so ~75 s per
//! arm. Run it once per arm:
//!
//! ```text
//! INFERNO_CHUNK_TOKENS=4096 INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 \
//! INFERNO_SHARD_LOAD=1 INFERNO_INT8_PREFILL=1 \
//!     cargo test --release -p inferno-host --test real_int8_tiles -- --nocapture
//! ```

use std::path::PathBuf;

use inferno_host::load::pipeline::{checkpoint_directory, load_with, LoadOptions};
use inferno_host::load::{DeviceSession, LoadedModel, Session};

/// Context the plan is made for.
const CONTEXT_TOKENS: u32 = 8_192;

/// Tokens in the case forward: 4,096 x top-10 / 512 experts ~ 80 rows each,
/// against a 64-row tile.
const CASE_TOKENS: u32 = 4_096;

/// Tokens in the control forward: ~20 rows per expert, below the tile.
const CONTROL_TOKENS: u32 = 1_024;

/// The checkpoint's routed width: 512 experts, top-10 (`plan.md` §1, §7g).
const EXPERTS: u32 = 512;
const TOP_K: u32 = 10;

/// Rows one output tile covers (`kRowsPerTile` in `expert_int8_mma.cu`).
const TILE_ROWS: u32 = 64;

/// The published trace's first sixteen ids (`perfbench`'s `DEFAULT_IDS`), cycled
/// to the length the way `--past-tokens` builds its prefix.
const IDS: [u32; 16] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
];

fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").is_ok_and(|value| value == "1")
}

/// The checkpoint a *requested* run needs, or the panic that names what is
/// missing (I-102: past `INFERNO_SHARD_LOAD=1` there is no skip left).
fn requested_checkpoint(name: &str) -> PathBuf {
    checkpoint_directory().unwrap_or_else(|| {
        panic!(
            "I-102: INFERNO_SHARD_LOAD=1 asks for the real comparison ({name}), but \
             INFERNO_MODEL_DIR names no directory holding model.safetensors.index.json, so 0 \
             rows would be compared and a pass would be vacuous"
        )
    })
}

fn argmax(row: &[f32]) -> (usize, f32) {
    let mut best = 0usize;
    let mut value = f32::NEG_INFINITY;
    for (index, candidate) in row.iter().enumerate() {
        if *candidate > value {
            best = index;
            value = *candidate;
        }
    }
    (best, value)
}

/// `||row||` in f64, so the digest is a stable number a script can difference.
fn norm(row: &[f32]) -> f64 {
    row.iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt()
}

#[test]
fn one_forward_at_the_shipped_chunk_matches_the_arm_it_replaces() {
    if !shard_load_enabled() {
        eprintln!(
            "SKIP real-checkpoint test real_int8_tiles: INFERNO_SHARD_LOAD is not 1, so no \
             forward runs and a pass would be vacuous (I-102 names this file's reason)."
        );
        return;
    }
    let directory = requested_checkpoint("real int8 tile rows");
    let mut plan = Session::open(&directory, CONTEXT_TOKENS).expect("the checkpoint opens");
    let mut devices: Vec<DeviceSession> = (0..4)
        .map(|index| DeviceSession::open(index).expect("the device opens"))
        .collect();
    let options = LoadOptions::replica(CONTEXT_TOKENS);
    let load = load_with(&mut plan, &directory, &options, &mut devices).expect("the load ends");
    let rank = &load.ranks[0];
    let mut model = LoadedModel::open(&plan, &mut devices[0], 0, &rank.copies)
        .expect("the walk and the arena agree");

    let limits = model.prefill_limits().expect("the plan reports its limits");
    // The rungs, and the rows per expert each puts on an expert at top-10 over
    // 512 experts against the kernel's 64-row tile.
    const RUNGS: [u32; 3] = [1_024, 3_072, CASE_TOKENS];
    assert!(
        RUNGS[2] >= TILE_ROWS * EXPERTS / TOP_K,
        "the top rung {CASE_TOKENS} puts fewer than {TILE_ROWS} rows on the average expert, so \
         the tile boundary under test is never crossed"
    );
    let arm = std::env::var("INFERNO_INT8_PREFILL").unwrap_or_else(|_| "0".to_owned());
    eprintln!(
        "INT8 TILE ARM: INFERNO_INT8_PREFILL={arm}; rungs {RUNGS:?} tokens \
         ({} / {} / {} rows per expert against a {TILE_ROWS}-row tile); one `forward_ids` per \
         rung; the chunked-logits window is {} tokens",
        RUNGS[0] * TOP_K / EXPERTS,
        RUNGS[1] * TOP_K / EXPERTS,
        RUNGS[2] * TOP_K / EXPERTS,
        limits.chunk_tokens,
    );

    for tokens in RUNGS {
        let ids: Vec<u32> = (0..tokens as usize)
            .map(|index| IDS[index % IDS.len()])
            .collect();
        model
            .reset()
            .expect("the model returns to its start-of-sequence state");
        let report = model.forward_ids(&ids).expect(
            "the one-forward run is refused: pin INFERNO_CHUNK_TOKENS=4096, because the \
             forward's bound is state.tokens_max and the case must not silently become the control",
        );
        assert_eq!(
            tokens, report.tokens,
            "the {tokens}-token forward did not cover the whole prompt"
        );
        assert_eq!(1, report.all_finite, "a layer's residual left the reals");
        assert!(
            report.next_value.is_finite(),
            "the {tokens}-token forward's last logit is not finite: a store that never wrote a \
             row leaves staging to the head"
        );
        eprintln!(
            "DIGEST arm={arm} tokens={tokens} top1={} value={:.9}",
            report.next_token, report.next_value
        );
    }
}
