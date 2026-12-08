//! The head's **band seam**: a row's logits do not depend on which band carried
//! them.
//!
//! `state.logits` is one window of `forward_arena.logits_rows` rows, not a row
//! per chunk token, so a forward wider than the window hands its rows back in
//! window-sized bands (`inferno_model_forward_logits_loaded`), each band a
//! re-launch of `forwardHeadBf16`'s own head over the forward's final
//! activations. That is what makes a 100-chunk KLD check one forward per
//! 512-token chunk instead of eight (`qualitygate --kld-t 512`), so the seam it
//! rests on has to be held by bytes and not by the argument "each row is an
//! independent dot product":
//!
//! 1. the same forward, copied by the window path and then re-headed as one
//!    window, must be **byte-identical** — the plumbing (arena row 0, whole
//!    vocabulary stride, this rank's column offset, the copy length) is right;
//! 2. two bandings of the same activations must agree on every row they share
//!    — the row values cannot depend on `first`;
//! 3. a band narrower than `gemv.tile_tokens` (16) takes the **other** kernel
//!    (`launchGemvBf16RowsF32` rather than `...Tiled`), so the shared rows are
//!    compared across that threshold too: a chunk's last band is shorter than
//!    the window whenever `count % window` is not zero, and this is the check
//!    that says the width is not part of the arithmetic;
//! 4. a 512-token forward — the arm a cheap KLD check runs — reproduces its own
//!    last window exactly when the head is re-run over it.
//!
//! What this does **not** claim: that one forward over 512 ids gives the same
//! rows as eight forwards over 66. It cannot, and the reason is not the head —
//! a wider forward changes the router's batch, which is why `qualitygate`
//! compares whole KLD means at the two `T`s instead of trusting a chunk shape.
//! Band equality is the narrower, checkable claim this file owns.
//!
//! One load and two forwards, so it is behind `INFERNO_SHARD_LOAD=1` like every
//! other real-checkpoint test, and `tools/real_checkpoint_gate.py` runs it.

use std::path::PathBuf;

use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DeviceSession, LoadedModel, Session};

/// Context the plan is made for: the same 4,096 `qualitygate` loads at.
const CONTEXT_TOKENS: u32 = 4_096;

/// The band the third check takes, and the row it shares with the full window:
/// `BAND_UNDER_TILE` is below `gemv.tile_tokens` (16) on purpose.
const BAND_UNDER_TILE: u32 = 6;

/// Whether the load was asked for. Without it this file reads no weights at
/// all, so a default `cargo test` never touches 132 GB.
fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").is_ok_and(|value| value == "1")
}

fn checkpoint(test: &str) -> Option<PathBuf> {
    match checkpoint_directory() {
        Some(directory) => Some(directory),
        None => {
            eprintln!(
                "SKIP real-checkpoint {test}: INFERNO_MODEL_DIR names no checkpoint directory"
            );
            None
        }
    }
}

/// The ids every arm runs: fixed, distinct and inside the vocabulary.
fn ids(count: u32) -> Vec<u32> {
    (0..count).map(|index| 9707 + index * 37 % 4096).collect()
}

/// The first place two row-major `[rows][vocab]` buffers disagree, as
/// `(row, column, left, right)`. A bit comparison that only says "differ" is
/// what lets a one-row shift pass for a numerics change.
fn first_difference(left: &[f32], right: &[f32], vocab: usize) -> Option<(usize, usize, f32, f32)> {
    assert_eq!(left.len(), right.len(), "the two buffers differ in length");
    for (index, (a, b)) in left.iter().zip(right.iter()).enumerate() {
        if a.to_bits() != b.to_bits() {
            return Some((index / vocab, index % vocab, *a, *b));
        }
    }
    None
}

#[test]
fn the_banded_head_is_byte_identical_to_the_window_it_replaces() {
    if !shard_load_enabled() {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to read the ~52 GB the 4 ranks copy");
        return;
    }
    let Some(directory) = checkpoint("head bands") else {
        return;
    };
    let mut plan = Session::open(&directory, CONTEXT_TOKENS).expect("the checkpoint opens");
    let mut devices: Vec<DeviceSession> = (0..4)
        .map(|index| DeviceSession::open(index).expect("the device opens"))
        .collect();
    let load = load_with(
        &mut plan,
        &directory,
        &LoadOptions::replica(CONTEXT_TOKENS),
        &mut devices,
    )
    .expect("the load ends");
    let copies = load.ranks[0].copies.clone();
    let mut model = LoadedModel::open(&plan, &mut devices[0], 0, &copies)
        .expect("the walk and the arena agree");

    let limits = model.prefill_limits().expect("the plan answers its limits");
    let vocab = limits.vocab as usize;
    let window = limits.chunk_tokens;
    assert!(
        window > BAND_UNDER_TILE,
        "the logits window {window} is too narrow for this test's bands"
    );
    assert!(
        limits.chunk_tokens_max >= window,
        "the plan's chunk {} is below its logits window {window}",
        limits.chunk_tokens_max
    );
    eprintln!(
        "head bands: plan chunk {} of {} window rows, vocab {vocab}",
        limits.chunk_tokens_max, window
    );

    // ---- 1. The window path and one re-headed window, byte for byte --------
    let short = ids(window);
    let mut window_logits = vec![0.0f32; window as usize * vocab];
    model
        .reset()
        .expect("the model returns to its start of sequence");
    model
        .forward_logits(&short, &mut window_logits)
        .expect("one window-wide forward runs");
    let mut reheaded = vec![0.0f32; window as usize * vocab];
    model
        .head_band(0, window, &mut reheaded)
        .expect("the window's head re-runs over the same activations");
    if let Some((row, column, left, right)) = first_difference(&window_logits, &reheaded, vocab) {
        panic!(
            "the window path and the band path disagree at row {row} column {column}: \
             {left:e} against {right:e} (bits {:#x} / {:#x})",
            left.to_bits(),
            right.to_bits()
        );
    }

    // ---- 2 and 3. Two bandings of the same activations ---------------------
    // Rows [16, window) arrive in one band above the tile threshold and rows
    // [16, window) again as tails of two narrower ones; the shared rows must be
    // the same bytes, whatever kernel the width selected.
    let overlap = window - 16;
    let mut tail = vec![0.0f32; overlap as usize * vocab];
    model
        .head_band(16, overlap, &mut tail)
        .expect("the tail band runs");
    let window_tail = &window_logits[16 * vocab..];
    if let Some((row, column, left, right)) = first_difference(window_tail, &tail, vocab) {
        panic!(
            "band [16, {window}) disagrees with the window at row {} column {column}: \
             {left:e} against {right:e}",
            row + 16
        );
    }
    let split = overlap - BAND_UNDER_TILE;
    let mut narrow = vec![0.0f32; BAND_UNDER_TILE as usize * vocab];
    model
        .head_band(16 + split, BAND_UNDER_TILE, &mut narrow)
        .expect("a band below the tile threshold runs");
    let shared =
        &window_logits[((16 + split) as usize) * vocab..][..BAND_UNDER_TILE as usize * vocab];
    if let Some((row, column, left, right)) = first_difference(shared, &narrow, vocab) {
        panic!(
            "a {BAND_UNDER_TILE}-row band (below gemv.tile_tokens) disagrees with the window at \
             row {} column {column}: {left:e} against {right:e}: the banded kernel and the one \
             the window takes are not the same arithmetic",
            row + 16 + split as usize
        );
    }

    // ---- 4. The arm a cheap KLD check runs: one forward over 512 ids -------
    let wide_count = 512u32
        .min(limits.chunk_tokens_max)
        .min(limits.context_tokens);
    assert!(
        wide_count > window,
        "a {wide_count}-token forward is not wider than the {window}-row window"
    );
    let wide = ids(wide_count);
    // The rows the last window of the chunk covers, read through the band loop.
    let first = wide_count - window;
    let positions: Vec<u32> = (first..wide_count).collect();
    let mut banded = vec![0.0f32; positions.len() * vocab];
    model
        .reset()
        .expect("the model returns to its start of sequence");
    let report = model
        .prefill_logits_at(&wide, &positions, &mut banded, wide_count)
        .expect("one forward over the whole chunk returns every band");
    assert_eq!(1, report.chunks, "the chunk took more than one forward");
    assert_eq!(wide_count, report.chunk_tokens);
    let mut again = vec![0.0f32; window as usize * vocab];
    model
        .head_band(first, window, &mut again)
        .expect("the chunk's last window re-runs over the same activations");
    if let Some((row, column, left, right)) = first_difference(&banded, &again, vocab) {
        panic!(
            "{wide_count} ids: the band loop's row {} (chunk row {}) disagrees with a re-headed \
             window at column {column}: {left:e} against {right:e}",
            first + row as u32,
            row,
        );
    }
    eprintln!(
        "head bands: {wide_count} ids in {} forward(s) of {wide_count} tokens; rows {first}..{} \
         of the band loop are byte-identical to a {window}-row window",
        report.chunks,
        wide_count - 1,
    );
}
