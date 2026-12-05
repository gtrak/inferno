//! The engine against the published BF16 reference, on the reference's own ids
//! (I-031).
//!
//! **The question.** Stage R produced one greedy token (1879 at logit 3.781250)
//! from a two-token prompt over the real checkpoint. Nothing in this repo could
//! say whether that token is the model's, because every other gate is a kernel
//! against its own fp32 oracle: a self-consistent computation that agrees with
//! itself is not evidence that it computes *this* model. This file asks the only
//! independent question available on this box — does our whole forward reproduce
//! the published exllamav3 BF16 logits on the published inputs?
//!
//! **The reference is short-context and borrowed.** `plan.md` §7i: quality is
//! validated at the published trace's 2,048 positions, and a number derived from
//! it is a short-context number. The 78 GiB artefact is not downloaded; the
//! compared rows (993,280 B each for the 248,320-wide vocabulary) are fetched by
//! HTTP range in `tools/ref-trace/quality_rows.py`, together with the
//! publisher's input ids, the per-case id hash and the file size/digest. Read
//! that tool for what the fetched bytes do and do not prove.
//!
//! **M1 — the five-position gate (the comparison that found the stale head).**
//! Three assertions, each bounded by measured evidence rather than taste:
//!
//! 1. **top-1 agreement 5/5**, hard equality. Post-fix 5/5, pre-fix 1/5.
//! 2. **logit scale `max|ours| / max|ref|` in [0.5, 2.0] per row.** The stale
//!    head read pre-mixer scratch and measured 0.04-0.17x on every row; the
//!    same head after the one cast measures 0.85-1.00x. This alone catches the
//!    whole bug class and is robust to NVFP4-vs-BF16 route flips.
//! 3. **mean KL(ref||ours) <= 1.0 nat.** Post-fix mean 0.0532 with a worst row
//!    of 0.229; pre-fix 9.58. 1.0 is ~4.4x the worst observed row and 9.6x
//!    below the pre-fix value, so it fires on the bug and tolerates the real
//!    rows 3-4 divergence.
//!
//! **M2 — natural text, reported then gated only on scale.** Rows 0..54 of the
//! WikiText-2 cases are a chat-template prefix; ten rows from 55 are the first
//! real-text signal this campaign can produce. One forward over 66 ids covers
//! rows 55..64 and the next token each predicts. Top-1, mean KL, ΔPPL and the
//! worst row are reported, not gated: natural text is where route flips and
//! quantisation show up, and the number is the deliverable. The scale guard is
//! asserted because a stale head would show there too.
//!
//! **The same-engine spread.** `crosscheck.f32` holds the same prefix positions
//! from a second case whose first 55 ids are identical. Its disagreement with
//! the reference rows is the publisher's own run-to-run spread on identical
//! inputs, and it is the scale our KL has to be read against: exllamav3 differs
//! from itself more at row 4 than at row 0, which is what 48 layers and a
//! top-10 router do to a bf16 perturbation. A KL smaller than that is not a
//! signal. Natural rows have no cross-case check: the ten cases share only the
//! template prefix, so rows from 55 on describe different documents.
//!
//! **M2/M3 — the chunked prefill (I-017c stage 24).** The forward scratch is
//! `[tokens, ...]` at ~7.06 MiB/token, so a single-pass prefill cannot reach the
//! trace's 2,048 positions; `LoadedModel::prefill_logits_at` walks a prompt in
//! chunks of the plan's token bound and keeps the scratch at one chunk. The
//! natural-text forward above therefore runs **through the loop** (`asked 0` is
//! the plan bound, which is one chunk at 66 ids and reproduces stage 23's
//! numbers exactly), and `INFERNO_NATURAL_CHUNK` re-runs it at a smaller chunk
//! to measure what a chunk boundary costs: the state carry is dtype-exact (see
//! `core/src/model/tiny_check.zig`, KV rows bit-identical) but a 1-ulp residual
//! perturbation flips NVFP4 router experts, so the logits move by the amount
//! the engine already disagrees with the reference by on these rows.
//!
//! **M3 — the whole published case, and the arm that can see a 64-token tile
//! (I-134).** 2,103 ids = the 55-token template prefix plus 2,048 scored
//! positions, scored on `sample.txt`'s 60 strided rows because a full
//! 2,048-position reference is 2.0 GB against a 64 MiB fetch cap. It is a
//! **gated arm**, not a report; `INFERNO_LONG_CONTEXT` only overrides its size
//! (`=0` switches it off, and says so).
//!
//! **Why it is a gate.** Stage 96 shipped a 4.9x dense prefill kernel behind
//! this file and the only arithmetic arm it **gated** was the **5-token**
//! prefix: `gemv_fp8_rows_hmma` needs a **64-token** tile, `exec.zig` takes it
//! only when `tokens >= gemv.hmma_tokens`, so a 5-token forward runs the FFMA
//! path under both settings and the reported 9.0522e-3 could not move. That is
//! the I-102 defect one level in — a gate that cannot see the code under test.
//! So every gated arm now asserts that the forward which produced its rows was
//! **longer than one tile** (`tile_coverage_refusal`), and the 66-id natural arm
//! plus this one (32 chunks of 66) are the arms that straddle it.
//!
//! The arm also settles what a KL difference means: three runs of one arm on one
//! tree are **bit-identical** (I-134), so the same-arm spread is zero and any
//! between-arm difference is arithmetic, not noise. The floor a mean KL is read
//! against therefore comes from the reference's disagreement with *itself*
//! (`REFERENCE_SELF_KL_FLOOR`), not from repetition.
//!
//! Every run maps 132 GB and copies 52 GB into four cards, so it is behind
//! `INFERNO_SHARD_LOAD=1` like the load itself, and the checkpoint is named by
//! `INFERNO_MODEL_DIR` only. The rows are gitignored.
//!
//! **
//! What a run with no inputs does (I-102).** Without `INFERNO_SHARD_LOAD=1`
//! this file compares nothing and says so in one `SKIP real-checkpoint` line
//! that names the flag; `tools/real_checkpoint_gate.py` names this file as a
//! skip with its reason, so the gate states it rather than counting it. With the
//! flag set there is no skip left: a missing checkpoint or a missing row set
//! **fails by name**, because a run that was asked for a comparison, compared
//! zero rows, and reported `2 passed ... 0.00s` is indistinguishable from one
//! that agreed on every row. A run that does happen prints **how many reference
//! rows it compared** and the time the forwards took.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DeviceSession, LoadedModel, Session};

/// Context the plan is made for: the same 4,096 the load tests use.
const CONTEXT_TOKENS: u32 = 4_096;

/// The decoder layers every forward must cover.
const LAYERS: u32 = 48;

/// The published vocabulary: 248,320 rows, of which the reference's `vocab.json`
/// calls 248,077 valid (ids 0..=248,076).
const VOCAB: usize = 248_320;

/// The WikiText-2 chat-template prefix: rows 0..54 are template, row 55 is the
/// first position whose context contains natural text.
const PREFIX_TOKENS: usize = 55;

/// The dense prefill tile this gate has to straddle: `hmma_tokens` in
/// `core/src/kernels/gemv.zig`, the token extent of `gemv_fp8_rows_hmma`.
///
/// **Named and asserted rather than assumed.** `exec.zig` takes the tensor-core
/// tile only when `tokens >= gemv.hmma_tokens`, so an arm shorter than this runs
/// the FFMA path under either setting and its KL is identical by construction.
/// I-134: stage 96 gated a 4.9x kernel behind a 5-token arm and reported the
/// unchanged number as if it were evidence.
const TILE_TOKENS: u32 = 64;

/// The reference's disagreement with **itself** on identical inputs: the worst
/// row of `crosscheck.f32`, the second case's logits over the same 55-token
/// prefix (row 4, 0.149192 nats — `case.txt`'s `crosscheck_rows`).
///
/// It is the only noise floor this instrument has, and it is what a tile-long
/// arm's mean KL is held to: three runs of one arm on one tree are
/// **bit-identical** (I-134 measured zero spread on all three metrics on both
/// arms), so a floor taken from repetition would be zero-width and would fire
/// on any legitimate reassociation (`plan.md` 7i, 7f).
const REFERENCE_SELF_KL_FLOOR: f64 = 1.49192e-1;

/// The shipped arm's measured mean KL over the ten natural-text rows: three
/// identical runs on `d4b15c6` (I-134).
const NATURAL_KL_BASELINE: f64 = 1.4686e-1;

/// The shipped arm's measured mean KL over the 60 sampled rows of the 2,103-id
/// case: three identical runs on `d4b15c6` (I-134).
const LONG_KL_BASELINE: f64 = 2.9998e-1;

/// The vocabulary row that made stage R's one token, so its rank is reported
/// rather than left to the reader.
const STAGE_R_TOKEN: u32 = 1_879;

fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").is_ok_and(|value| value == "1")
}

/// The checkpoint a *requested* run needs, or the panic that names what is
/// missing.
///
/// I-102: past `INFERNO_SHARD_LOAD=1` there is no skip left. This guard used to
/// return with one `SKIP:` line, which `cargo test` reports as `2 passed ...
/// 0.00s` - nothing loaded, nothing compared, and a summary no reader can tell
/// from a run that compared every row.
fn requested_checkpoint(name: &str) -> PathBuf {
    checkpoint_directory().unwrap_or_else(|| {
        panic!(
            "I-102: INFERNO_SHARD_LOAD=1 asks for the real comparison ({name}), but \
             INFERNO_MODEL_DIR names no directory holding model.safetensors.index.json, so 0 \
             rows would be compared and a pass would be vacuous"
        )
    })
}

/// Where the reference rows live: `INFERNO_QUALITY_TRACE`, or this checkout's
/// fetched copy under `tools/ref-trace/traces/published/logits/quality/wiki2_r0`.
fn quality_trace_directory() -> PathBuf {
    std::env::var_os("INFERNO_QUALITY_TRACE").map_or_else(
        || {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../tools/ref-trace/traces/published/logits/quality/wiki2_r0")
        },
        PathBuf::from,
    )
}

/// The row set at `directory`, or the refusal that names what is missing and
/// how to fetch it.
///
/// `rows.f32` is the row set `quality_rows.py` writes beside its provenance
/// file; its absence means the comparison cannot happen, and a run in that state
/// must fail rather than pass with zero rows compared (I-102).
fn trace_directory_at(directory: &Path) -> Result<PathBuf, String> {
    if directory.join("rows.f32").is_file() {
        return Ok(directory.to_path_buf());
    }
    Err(format!(
        "I-102: no reference rows at {}: rows.f32 is absent, so 0 rows would be compared and a \
         pass would be vacuous. The rows are generated and gitignored - fetch them with \
         `tools/ref-trace/quality_rows.py`, or point INFERNO_QUALITY_TRACE at a directory that \
         holds them",
        directory.display()
    ))
}

/// The rows a requested run needs, or the panic that names what is missing.
fn requested_rows() -> PathBuf {
    match trace_directory_at(&quality_trace_directory()) {
        Ok(directory) => directory,
        Err(reason) => panic!("{reason}"),
    }
}

fn read_case(path: &Path) -> BTreeMap<String, String> {
    let text = std::fs::read_to_string(path).expect("the provenance file reads");
    let mut fields = BTreeMap::new();
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        fields.insert(key.trim().to_owned(), value.trim().to_owned());
    }
    fields
}

/// The published case's length: the 55 template ids plus 2,048 scored positions.
const LONG_CONTEXT: &str = "2103";

/// The long-context arm's size in ids: the whole published case by default.
///
/// **On by default, because it is the arm that can see a 64-token tile**
/// (I-134). `INFERNO_LONG_CONTEXT=0` is the only way to switch it off, and it
/// says so: an arm silenced by a variable nobody sets is the blind spot this
/// file already closed for its row set.
fn long_context_tokens() -> Option<usize> {
    let value = std::env::var("INFERNO_LONG_CONTEXT").unwrap_or_else(|_| LONG_CONTEXT.to_owned());
    let context: usize = value
        .parse()
        .expect("INFERNO_LONG_CONTEXT is a number of ids");
    if context == 0 {
        eprintln!(
            "SKIP long arm: INFERNO_LONG_CONTEXT=0, so the 60-row 2,103-id arm that straddles the \
             {TILE_TOKENS}-token tile did not run; only the 66-id natural arm still sees the \
             kernel"
        );
        return None;
    }
    assert!(context > PREFIX_TOKENS);
    assert!(context > TILE_TOKENS as usize);
    Some(context)
}

/// The refusal when a gated arm's forward cannot reach the dense tile.
///
/// The kernel's own condition is `tokens >= gemv.hmma_tokens`, so a forward of
/// exactly `TILE_TOKENS` does take the tensor core and is covered; anything
/// shorter takes the FFMA path whatever `INFERNO_DENSE_HMMA` says, its KL cannot
/// move, and gating on it says nothing about the kernel. Returns the refusal, or
/// `None` when the forward is long enough to reach the tile.
fn tile_coverage_refusal(label: &str, tokens: u32) -> Option<String> {
    assert!(!label.is_empty());
    assert!(tokens > 0);
    const { assert!(TILE_TOKENS > 1) };
    if tokens >= TILE_TOKENS {
        return None;
    }
    Some(format!(
        "{label} forward is {tokens} tokens, shorter than the {TILE_TOKENS}-token dense tile: \
         it takes the FFMA path under either setting, so its logits cannot move and a pass here \
         is not evidence about the tensor-core kernel (I-134)"
    ))
}

/// The refusal when a tile-long arm's mean KL has moved past what the
/// reference's own reproduction can explain, or `None` when it has not.
///
/// **The bound is `baseline + REFERENCE_SELF_KL_FLOOR`, and neither term is a
/// taste.** `baseline` is the arm's measured mean over three runs on the shipped
/// tree; those runs are bit-identical, so a floor taken from repetition would be
/// zero-width. The floor is the reference's own worst row of self-disagreement
/// (0.149 nats at row 4, `plan.md` 7i) — an engine that moved less than that has
/// not moved more than the instrument can see — and the bound is still 6.7x
/// tighter than the 1.0-nat M1 gate.
fn mean_kl_refusal(label: &str, mean_kl: f64, baseline: f64) -> Option<String> {
    assert!(baseline > 0.0);
    assert!(mean_kl.is_finite());
    const { assert!(REFERENCE_SELF_KL_FLOOR > 0.0) };
    let bound = baseline + REFERENCE_SELF_KL_FLOOR;
    if mean_kl <= bound {
        return None;
    }
    Some(format!(
        "{label}: mean KL is {mean_kl:.4e} nats, past the {bound:.4e}-nat bound (baseline \
         {baseline:.4e} + the reference's own {REFERENCE_SELF_KL_FLOOR:.4e} self-disagreement at \
         row 4): the forward is no longer the reference's distribution"
    ))
}

/// The refusal when a tile-long arm's forward has been silenced (I-134).
fn tile_coverage_missing(label: &str) -> Option<String> {
    assert!(!label.is_empty());
    assert!(label.chars().all(|value| !value.is_control()));
    const { assert!(TILE_TOKENS > 1) };
    Some(format!(
        "{label} did not run, so no gated arm forwarded more than the {TILE_TOKENS}-token dense \
         tile and this run says nothing about the tensor-core kernel (I-134)"
    ))
}

/// A fetched sample of the long case's reference rows.
struct Sample {
    /// Absolute positions the rows belong to, ascending.
    positions: Vec<u32>,
    /// The ids the sample's rows were produced from: `context` tokens, from
    /// token zero, because the sample carries its own inputs rather than
    /// borrowing the short run's 66.
    ids: Vec<u32>,
    /// `[positions.len()][VOCAB]` f32, row `i` being `positions[i]`.
    reference: Vec<f32>,
    /// Bytes the fetch spent: reported, because the cap is what makes a sample
    /// necessary in the first place.
    bytes: u64,
}

/// The sampled reference rows `tools/ref-trace/quality_rows.py --sample-count`
/// wrote beside the case, or the refusal that names what is missing.
///
/// **A refusal, not a skip (I-134).** The long arm is the gated arm that
/// straddles the dense tile across 32 chunked forwards, so a missing fetch used
/// to demote the only arm that can see the kernel to one printed line — the same
/// shape as the `2 passed ... 0.00s` this file's row-set guard already closed.
fn read_sample(trace: &Path) -> Result<Sample, String> {
    let provenance = trace.join("sample.txt");
    if !provenance.is_file() {
        return Err(format!(
            "I-134: no sampled long-context rows at {}: sample.txt is absent, so the 2,103-id \
             arm that straddles the {TILE_TOKENS}-token dense tile cannot run. Fetch them with \
             `python3 tools/ref-trace/quality_rows.py --sample-count 60 --sample-first 55 \
             --sample-last 2102`, or set INFERNO_LONG_CONTEXT=0 to run the short arms only",
            trace.display()
        ));
    }
    let fields = read_case(&provenance);
    let positions: Vec<u32> = fields["positions"]
        .split(',')
        .map(|value| value.parse().expect("a sampled position is a u32"))
        .collect();
    assert!(!positions.is_empty(), "the sample names no position");
    assert!(
        positions.windows(2).all(|pair| pair[1] > pair[0]),
        "the sampled positions are not ascending"
    );
    assert_eq!(
        VOCAB,
        fields["vocab"].parse::<usize>().expect("vocab is a number")
    );
    assert_eq!(
        positions.len(),
        fields["count"].parse::<usize>().expect("count is a number"),
        "the sample's id list and its row count disagree"
    );
    let ids: Vec<u32> = fields["ids"]
        .split(',')
        .map(|value| value.parse().expect("an id is a u32"))
        .collect();
    let context: usize = fields["context"].parse().expect("context is a number");
    assert_eq!(
        context,
        ids.len(),
        "the sample's context and its id list disagree"
    );
    assert!(
        positions
            .iter()
            .all(|position| (*position as usize) < context),
        "a sampled row is past the sample's own ids"
    );
    let reference = read_rows(&trace.join("sampled.f32"), positions.len());
    eprintln!(
        "sampled reference: case {} at {} ({} rows, positions {}..{}, {} B fetched)",
        fields["case"],
        &fields["revision"][..12],
        positions.len(),
        positions[0],
        positions[positions.len() - 1],
        fields["bytes_fetched"],
    );
    Ok(Sample {
        positions,
        ids,
        reference,
        bytes: fields["bytes_fetched"]
            .parse()
            .expect("bytes_fetched is a number"),
    })
}

/// This process's peak resident set size, from `/proc/self/status`'s `VmHWM`.
///
/// The number the long-context case has to report: the scratch is one chunk
/// whatever the context is, so the RSS is the checkpoint mapping plus a chunk,
/// and a second order-of-magnitude of growth would mean the context had been
/// paid for in host memory instead.
fn peak_rss_bytes() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").expect("the status file reads");
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kilobytes: u64 = rest
                .split_whitespace()
                .next()
                .expect("VmHWM has a number")
                .parse()
                .expect("VmHWM is a number");
            return kilobytes * 1024;
        }
    }
    panic!("VmHWM is not in /proc/self/status");
}

fn read_rows(path: &Path, rows: usize) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("the fetched rows read");
    assert_eq!(
        rows * VOCAB * std::mem::size_of::<f32>(),
        bytes.len(),
        "{} is not {rows} rows of {VOCAB} f32",
        path.display()
    );
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

/// `argmax` over the valid vocabulary: the published trace's own valid-id list
/// is the first 248,077 rows, and the 243 reserved rows above it must not win a
/// comparison they were never scored in.
fn argmax(row: &[f32], valid: usize) -> (usize, f32) {
    let mut best = 0usize;
    let mut value = f32::NEG_INFINITY;
    for (index, candidate) in row[..valid].iter().enumerate() {
        if *candidate > value {
            best = index;
            value = *candidate;
        }
    }
    (best, value)
}

/// The softmax denominator and the log-probabilities' shift, in f64.
fn log_sum_exp(row: &[f32], valid: usize) -> f64 {
    let max = row[..valid].iter().fold(f64::NEG_INFINITY, |worst, value| {
        worst.max(f64::from(*value))
    });
    let sum: f64 = row[..valid]
        .iter()
        .map(|value| (f64::from(*value) - max).exp())
        .sum();
    max + sum.ln()
}

/// `KL(reference || ours)` in nats over the valid vocabulary.
fn kl(reference: &[f32], ours: &[f32], valid: usize) -> f64 {
    let reference_norm = log_sum_exp(reference, valid);
    let ours_norm = log_sum_exp(ours, valid);
    let mut total = 0.0f64;
    for (r, o) in reference[..valid].iter().zip(&ours[..valid]) {
        let log_p = f64::from(*r) - reference_norm;
        let log_q = f64::from(*o) - ours_norm;
        total += log_p.exp() * (log_p - log_q);
    }
    total
}

/// `||ours - reference|| / ||reference||` over the whole row.
fn relative_rms(reference: &[f32], ours: &[f32]) -> f64 {
    let mut error = 0.0f64;
    let mut signal = 0.0f64;
    for (r, o) in reference.iter().zip(ours) {
        error += (f64::from(*o) - f64::from(*r)).powi(2);
        signal += f64::from(*r).powi(2);
    }
    (error / signal).sqrt()
}

fn rank_of(row: &[f32], valid: usize, token: u32) -> (usize, f32) {
    let value = row[token as usize];
    let better = row[..valid].iter().filter(|other| **other > value).count();
    (better + 1, value)
}

fn top_k(row: &[f32], valid: usize, k: usize) -> Vec<(usize, f32)> {
    let mut entries: Vec<(usize, f32)> = row[..valid]
        .iter()
        .enumerate()
        .map(|(index, value)| (index, *value))
        .collect();
    entries.sort_by(|left, right| right.1.total_cmp(&left.1));
    entries.truncate(k);
    entries
}

/// Metrics one set of positions produced. Every extreme keeps the row it came
/// from, so a gate's refusal names a position rather than a summary.
struct Grade {
    agreement: usize,
    crosscheck_agreement: usize,
    mean_kl: f64,
    worst_kl: f64,
    worst_position: usize,
    min_scale: f64,
    min_scale_position: usize,
    max_scale: f64,
    max_scale_position: usize,
    next_ours: usize,
    next_reference: usize,
    delta_ppl: f64,
    scored: usize,
}

/// Prints every row of one set and returns the numbers a gate is made of.
///
/// `first_position` is the row in `ids` that `reference[0]` describes: the
/// prefix set starts at 0, the natural set at 55. `reference` and `ours` are
/// sliced to the same `positions` rows. The **scale** is `max|ours| /
/// max|reference|` per row, and it is the stale-head signature: the head that
/// read pre-mixer scratch measured 0.04-0.17x, while the same head after the
/// one cast measures 0.85-1.00x. It is robust to NVFP4-vs-BF16 route flips
/// because a route flip moves individual logits, not the row's magnitude.
struct RowSet<'a> {
    label: &'a str,
    ids: &'a [u32],
    first_position: usize,
    reference: &'a [f32],
    ours: &'a [f32],
    positions: usize,
    valid: usize,
    crosscheck: Option<&'a [f32]>,
}

fn grade(set: RowSet<'_>) -> Grade {
    let RowSet {
        label,
        ids,
        first_position,
        reference,
        ours,
        positions,
        valid,
        crosscheck,
    } = set;
    assert!(positions > 0);
    assert_eq!(reference.len(), positions * VOCAB);
    assert_eq!(ours.len(), positions * VOCAB);
    if let Some(rows) = crosscheck {
        assert_eq!(rows.len(), positions * VOCAB);
    } else {
        assert!(crosscheck.is_none());
    }
    assert!(
        first_position < ids.len(),
        "row {first_position} is not one of the {} ids",
        ids.len()
    );

    let mut agreement = 0usize;
    let mut crosscheck_agreement = 0usize;
    let mut next_ours = 0usize;
    let mut next_reference = 0usize;
    let mut kl_total = 0.0f64;
    let mut worst_kl = 0.0f64;
    let mut worst_position = first_position;
    let mut min_scale = f64::INFINITY;
    let mut min_scale_position = first_position;
    let mut max_scale = 0.0f64;
    let mut max_scale_position = first_position;
    let mut log_ratio_total = 0.0f64;
    let mut scored = 0usize;
    eprintln!("{label} rows ({positions} positions):");
    eprintln!(
        "row | ref top-1 (logit) | our top-1 (logit) | agree | actual next | \
         KL(ref||ours) | scale | relRMS | max|ref| | max|ours| | rms(ref-ours) | KL(ref||cross)"
    );
    for row in 0..positions {
        let position = first_position + row;
        let reference_row = &reference[row * VOCAB..][..VOCAB];
        let our_row = &ours[row * VOCAB..][..VOCAB];
        let (reference_best, reference_value) = argmax(reference_row, valid);
        let (our_best, our_value) = argmax(our_row, valid);
        let same = reference_best == our_best;
        agreement += usize::from(same);
        if let Some(rows) = crosscheck {
            let (cross_best, _) = argmax(&rows[row * VOCAB..][..VOCAB], valid);
            crosscheck_agreement += usize::from(cross_best == reference_best);
        }
        // The last row of a set may have no published next token: the prefix
        // forward stops at the row stage 22 measured, so dPPL is over the four
        // tokens the trace actually publishes, not an invented fifth.
        if let Some(next) = ids.get(position + 1).copied() {
            let next = next as usize;
            next_ours += usize::from(our_best == next);
            next_reference += usize::from(reference_best == next);
            let reference_norm = log_sum_exp(reference_row, valid);
            let ours_norm = log_sum_exp(our_row, valid);
            let log_p = f64::from(reference_row[next]) - reference_norm;
            let log_q = f64::from(our_row[next]) - ours_norm;
            log_ratio_total += log_p - log_q;
            scored += 1;
        }
        let divergence = kl(reference_row, our_row, valid);
        kl_total += divergence;
        if divergence > worst_kl {
            worst_kl = divergence;
            worst_position = position;
        }
        let reference_max = reference_row
            .iter()
            .fold(0.0f32, |most, value| most.max(value.abs()));
        let our_max = our_row
            .iter()
            .fold(0.0f32, |most, value| most.max(value.abs()));
        assert!(
            reference_max > 0.0,
            "reference row {position} is all zero, so its scale is undefined"
        );
        let scale = f64::from(our_max) / f64::from(reference_max);
        if scale < min_scale {
            min_scale = scale;
            min_scale_position = position;
        }
        if scale > max_scale {
            max_scale = scale;
            max_scale_position = position;
        }
        let error: f64 = our_row
            .iter()
            .zip(reference_row)
            .map(|(o, r)| (f64::from(*o) - f64::from(*r)).powi(2))
            .sum::<f64>()
            .sqrt()
            / (VOCAB as f64).sqrt();
        let cross_text = crosscheck.map_or_else(
            || "        -".to_owned(),
            |rows| {
                format!(
                    "{:9.4e}",
                    kl(reference_row, &rows[row * VOCAB..][..VOCAB], valid)
                )
            },
        );
        let next_text = ids
            .get(position + 1)
            .map_or_else(|| "          -".to_owned(), |next| format!("{next:>11}"));
        eprintln!(
            "{position:3} | {reference_best:6} ({reference_value:8.4}) | \
             {our_best:6} ({our_value:8.4}) | {same:5} | {next_text} | \
             {divergence:9.4e} | {scale:5.3} | {rel:9.3e} | {reference_max:8.4} | \
             {our_max:8.4} | {error:9.3e} | {cross_text}",
            rel = relative_rms(reference_row, our_row),
        );
    }
    let mean_kl = kl_total / positions as f64;
    let delta_ppl = if scored > 0 {
        (log_ratio_total / scored as f64).exp()
    } else {
        1.0
    };
    let crosscheck_text = crosscheck.map_or_else(
        || "none (the cases share only the 55-token prefix)".to_owned(),
        |_| format!("{crosscheck_agreement}/{positions}"),
    );
    eprintln!(
        "{label} summary: top-1 {agreement}/{positions}; same-engine crosscheck \
         {crosscheck_text}; trace's actual next token ours {next_ours}/{scored}, \
         reference {next_reference}/{scored}; scale {min_scale:.4}x (row {min_scale_position}) to \
         {max_scale:.4}x (row {max_scale_position}); mean KL {mean_kl:.4e} nats; worst row \
         {worst_position} at {worst_kl:.4e}; ΔPPL {delta_ppl:.6}"
    );
    Grade {
        agreement,
        crosscheck_agreement,
        mean_kl,
        worst_kl,
        worst_position,
        min_scale,
        min_scale_position,
        max_scale,
        max_scale_position,
        next_ours,
        next_reference,
        delta_ppl,
        scored,
    }
}

/// The M1 gate as a function of the numbers, so the non-vacuity test can show
/// it refuses a stale head without loading 52 GB of checkpoint.
///
/// Returns the refusal reason, or `None` when all three bounds hold.
fn prefix_gate_refusal(grade: &Grade, positions: usize) -> Option<String> {
    if grade.agreement != positions {
        return Some(format!(
            "top-1 agreement is {}/{positions}, not {positions}/{positions}: the engine does not \
             compute the model on the reference's ids",
            grade.agreement
        ));
    }
    if grade.min_scale < 0.5 || grade.max_scale > 2.0 {
        return Some(format!(
            "logit scale is {:.4}x at row {} to {:.4}x at row {}, outside [0.5, 2.0]: this is the \
             stale-head signature (pre-fix it measured 0.04-0.17x on every row)",
            grade.min_scale, grade.min_scale_position, grade.max_scale, grade.max_scale_position,
        ));
    }
    if grade.mean_kl > 1.0 {
        return Some(format!(
            "mean KL is {:.4e} nats, above the 1.0-nat gate (post-fix 0.0532, pre-fix 9.58): the \
             forward is not the reference's distribution",
            grade.mean_kl
        ));
    }
    None
}

#[test]
fn the_engine_reproduces_the_published_bf16_reference_on_its_own_ids() {
    if !shard_load_enabled() {
        eprintln!(
            "SKIP real-checkpoint test real_quality: INFERNO_SHARD_LOAD is not 1, so 0 reference \
             rows are compared. `tools/gate.sh` runs the real-checkpoint set through \
             tools/real_checkpoint_gate.py, which names this file as a named skip with its \
             reason (I-031); with the flag set, a missing checkpoint or a missing row set fails \
             instead of skipping (I-102)."
        );
        return;
    }
    let started = std::time::Instant::now();
    let directory = requested_checkpoint("real quality");
    let trace = requested_rows();
    let fields = read_case(&trace.join("case.txt"));
    let ids: Vec<u32> = fields["ids"]
        .split(',')
        .map(|value| value.parse().expect("an id is a u32"))
        .collect();
    let positions: usize = fields["positions"].parse().expect("positions is a number");
    let natural_start: usize = fields["natural_start"]
        .parse()
        .expect("natural_start is a number");
    let natural_positions: usize = fields["natural_positions"]
        .parse()
        .expect("natural_positions is a number");
    let valid: usize = fields["valid_ids"].parse().expect("valid_ids is a number");
    assert!(
        ids.len() >= positions,
        "the provenance file has {} ids for {positions} prefix rows",
        ids.len()
    );
    assert_eq!(
        VOCAB,
        fields["vocab"].parse::<usize>().expect("vocab is a number")
    );
    assert!(valid <= VOCAB && valid > 0);
    let reference = read_rows(&trace.join("rows.f32"), positions);
    let crosscheck = read_rows(&trace.join("crosscheck.f32"), positions);
    eprintln!(
        "reference: dataset {} at {} case {} ({} positions, {} B fetched), ids {:?}",
        fields["dataset"],
        &fields["revision"][..12],
        fields["case"],
        positions,
        fields["bytes_fetched"],
        &ids[..positions],
    );

    let mut plan = Session::open(&directory, CONTEXT_TOKENS).expect("the checkpoint opens");
    let mut devices: Vec<DeviceSession> = (0..4)
        .map(|index| DeviceSession::open(index).expect("the device opens"))
        .collect();
    let options = LoadOptions::replica(CONTEXT_TOKENS);
    let load = load_with(&mut plan, &directory, &options, &mut devices).expect("the load ends");
    let rank = &load.ranks[0];
    let mut model = LoadedModel::open(&plan, &mut devices[0], 0, &rank.copies)
        .expect("the walk and the arena agree");

    // Opening a model binds and carves; it does not zero the state region, so a
    // second sequence over the same arena starts on the previous one's caches.
    // Both measurements below start where a first forward would.
    model
        .reset()
        .expect("the model returns to its start-of-sequence state");

    // Stage R's own two-token prompt first, while the state is provably clean.
    // The run log's `next token 1879 at 3.781250` came from the head reading
    // stale mixer scratch; the token this prompt actually produces is the one
    // printed here. It is a measurement, not a golden id: the published trace
    // contains no row for this context.
    const STAGE_R_PROMPT: [u32; 2] = [9707, 1879];
    let stage = model
        .forward_ids(&STAGE_R_PROMPT)
        .expect("stage R's forward runs");
    assert_eq!(1, stage.all_finite);
    eprintln!(
        "stage R prompt {:?}: next token {} at logit {:.6} (was 1879 at 3.781250 \
         before the head-input cast)",
        STAGE_R_PROMPT, stage.next_token, stage.next_value,
    );
    model
        .reset()
        .expect("the model returns to its start-of-sequence state");

    // A short buffer is refused, never silently truncated: the caller must size
    // `[positions][vocab]` from the reference it is comparing against.
    let prefix_ids = &ids[..positions];
    let mut short = vec![0.0f32; positions * VOCAB - 1];
    assert!(
        model.forward_logits(prefix_ids, &mut short).is_err(),
        "a short logits buffer must be refused"
    );

    let mut ours = vec![0.0f32; positions * VOCAB];
    let report = model
        .forward_logits(prefix_ids, &mut ours)
        .expect("the whole forward runs on the reference's ids");
    assert_eq!(prefix_ids.len() as u32, report.tokens);
    assert_eq!(LAYERS, report.layers, "the walk did not cover the model");
    assert_eq!(
        u64::MAX >> (64 - LAYERS),
        report.layer_finite,
        "the residual is not finite at every layer"
    );
    assert_eq!(1, report.all_finite);
    eprintln!(
        "ours: {} tokens, {} layers, next token {} (logit {:.6}), finite mask {:#x}, \
         {} ms, {} cold fetches",
        report.tokens,
        report.layers,
        report.next_token,
        report.next_value,
        report.layer_finite,
        report.elapsed_ns as f64 / 1e6,
        report.cold_fetches,
    );

    // ---- M1: the five-position gate --------------------------------------
    //
    // This is the comparison that found the stale-head bug, so it is a gate
    // now. The three bounds, and the measured evidence for each:
    //
    //   * top-1 agreement 5/5, hard equality. Post-fix it is 5/5; pre-fix it
    //     was 1/5.
    //   * logit scale `max|ours| / max|ref|` in [0.5, 2.0] per row. The stale
    //     head read pre-mixer scratch and measured 0.04-0.17x on every row;
    //     the same head after the one cast in `forwardMixer` measures
    //     0.85-1.00x. The band catches that whole bug class and does not care
    //     about an NVFP4-vs-BF16 route flip, which moves individual logits but
    //     not the row's magnitude.
    //   * mean KL(ref||ours) <= 1.0 nat. Post-fix mean is 0.0532 with a worst
    //     row of 0.229; pre-fix mean was 9.58. 1.0 is ~4.4x the worst observed
    //     row and 9.6x below the pre-fix value, so it fires on the bug and
    //     tolerates the real rows 3-4 divergence (which is the publisher's
    //     own run-to-run spread, not a defect).
    let prefix_grade = grade(RowSet {
        label: "prefix",
        ids: prefix_ids,
        first_position: 0,
        reference: &reference,
        ours: &ours,
        positions,
        valid,
        crosscheck: Some(&crosscheck),
    });
    if let Some(reason) = prefix_gate_refusal(&prefix_grade, positions) {
        panic!("{reason}");
    }
    eprintln!(
        "PREFIX GATE: top-1 {}/{positions}, scale {:.4}-{:.4}x inside [0.5, 2.0], \
         mean KL {:.4e} <= 1.0 nat; same-engine crosscheck {}/{positions}; trace's next token \
         ours {}/{}, reference {}/{}",
        prefix_grade.agreement,
        prefix_grade.min_scale,
        prefix_grade.max_scale,
        prefix_grade.mean_kl,
        prefix_grade.crosscheck_agreement,
        prefix_grade.next_ours,
        prefix_grade.scored,
        prefix_grade.next_reference,
        prefix_grade.scored,
    );

    // ---- M2: ten natural-text positions -----------------------------------
    //
    // The WikiText-2 cases put 2,048 scored tokens behind a 55-token
    // chat-template prefix. Rows 0..54 are template; row 55 is the first
    // position whose context contains natural text. Ten rows are 9,932,800 B
    // of the publisher's f32 logits, and one 66-id forward covers rows 55..64
    // plus the next token each row predicts.
    assert!(
        natural_start >= PREFIX_TOKENS,
        "natural rows must start past the 55-token template prefix, not at {natural_start}"
    );
    assert!(
        natural_positions > 0,
        "the provenance names no natural positions"
    );
    let natural_len = natural_start + natural_positions + 1;
    assert!(
        ids.len() >= natural_len,
        "{} ids cannot score natural rows {natural_start}..{}: {natural_len} are needed",
        ids.len(),
        natural_start + natural_positions - 1
    );
    let natural_reference = read_rows(&trace.join("natural.f32"), natural_positions);
    assert!(
        natural_reference.iter().all(|value| value.is_finite()),
        "a natural reference logit is not finite"
    );

    model
        .reset()
        .expect("the model returns to its start-of-sequence state before the natural forward");
    // Through the **chunked** path, deliberately: the same 66 ids in three
    // forwards of 22. One chunk would be the single pass the last stage
    // measured; three is the loop this lane added, and the ten rows below are
    // the external check that a chunk boundary changes nothing a reader of the
    // logits can see. (The internal delta is measured separately, below.)
    let natural_ids = &ids[..natural_len];
    let natural_all: Vec<u32> = (0..natural_len as u32).collect();
    let mut natural_ours = vec![0.0f32; natural_len * VOCAB];
    // The chunk this gate runs at. Zero is the plan's bound, which is one chunk
    // for 66 ids and therefore the same computation stage 23 measured; a
    // smaller number is the sensitivity experiment (see the M2a block for what
    // a chunk boundary does to a bf16/NVFP4 forward).
    let natural_chunk: u32 = std::env::var("INFERNO_NATURAL_CHUNK")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0);
    let natural_report = model
        .prefill_logits_at(natural_ids, &natural_all, &mut natural_ours, natural_chunk)
        .expect("the natural-text prefill runs");
    assert_eq!(natural_len as u32, natural_report.tokens);
    let asked = if natural_chunk == 0 {
        natural_report.chunk_tokens
    } else {
        natural_chunk
    };
    assert_eq!(
        (natural_len as u32).div_ceil(asked),
        natural_report.chunks,
        "the natural prefill did not take the chunk count it was asked for"
    );
    assert_eq!(
        LAYERS, natural_report.layers,
        "the natural walk did not cover the model"
    );
    assert_eq!(
        u64::MAX >> (64 - LAYERS),
        natural_report.layer_finite,
        "the natural residual is not finite at every layer"
    );
    assert_eq!(1, natural_report.all_finite);
    eprintln!(
        "natural: {} tokens (rows {natural_start}..{}) in {} chunks of {} (asked {natural_chunk}, \
         0 = the plan's bound), {} layers, {} ms, {} cold fetches, finite mask {:#x}",
        natural_report.tokens,
        natural_start + natural_positions - 1,
        natural_report.chunks,
        natural_report.chunk_tokens,
        natural_report.layers,
        natural_report.elapsed_ns as f64 / 1e6,
        natural_report.cold_fetches,
        natural_report.layer_finite,
    );
    let natural_grade = grade(RowSet {
        label: "natural",
        ids: natural_ids,
        first_position: natural_start,
        reference: &natural_reference,
        ours: &natural_ours[natural_start * VOCAB..][..natural_positions * VOCAB],
        positions: natural_positions,
        valid,
        crosscheck: None,
    });
    // The scale guard is the stale-head detector and applies to any position.
    assert!(
        natural_grade.min_scale >= 0.5 && natural_grade.max_scale <= 2.0,
        "natural logit scale is {:.4}x at row {} to {:.4}x at row {}, outside [0.5, 2.0]: this is \
         the stale-head signature",
        natural_grade.min_scale,
        natural_grade.min_scale_position,
        natural_grade.max_scale,
        natural_grade.max_scale_position,
    );
    // **I-134: this arm is gated, and it is gated only because it is long
    // enough to reach the dense tile.** 66 ids is two tiles of 64 and 2, so the
    // forward takes `gemv_fp8_rows_hmma` when the kernel is on; the coverage
    // assertion below is what makes that a property of the gate rather than a
    // coincidence of the case's length.
    if let Some(reason) = tile_coverage_refusal("natural-text", natural_report.tokens) {
        panic!("{reason}");
    }
    if let Some(reason) =
        mean_kl_refusal("natural-text", natural_grade.mean_kl, NATURAL_KL_BASELINE)
    {
        panic!("{reason}");
    }
    eprintln!(
        "NATURAL TEXT (short context, 10 positions): top-1 {}/{natural_positions}; mean KL \
         {:.4e} nats; worst row {} at {:.4e}; ΔPPL {:.6}",
        natural_grade.agreement,
        natural_grade.mean_kl,
        natural_grade.worst_position,
        natural_grade.worst_kl,
        natural_grade.delta_ppl,
    );
    eprintln!(
        "NATURAL GATE: forward {} tokens in {} chunk(s) of {} vs the {TILE_TOKENS}-token dense \
         tile (straddles it); mean KL {:.4e} <= {:.4e} nats; top-1 {}/{natural_positions} reported, \
         not gated (a {natural_positions}-row count moves by ±{:.1} rows inside one sigma of its \
         own binomial spread)",
        natural_report.tokens,
        natural_report.chunks,
        natural_report.chunk_tokens,
        natural_grade.mean_kl,
        NATURAL_KL_BASELINE + REFERENCE_SELF_KL_FLOOR,
        natural_grade.agreement,
        (natural_positions as f64 * 0.78 * 0.22).sqrt(),
    );

    // ---- I-102: what this run actually compared ----------------------------
    //
    // The vacuous pass this closes reported `2 passed ... 0.00s` with its inputs
    // absent. The two numbers that make that impossible are asserted here and
    // printed: how many reference rows were compared, and that the forwards that
    // produced the comparison took measurable time.
    let compared = positions + natural_positions;
    let scored = prefix_grade.scored + natural_grade.scored;
    let forward_ns = report.elapsed_ns + natural_report.elapsed_ns;
    assert!(
        compared > 0 && forward_ns > 0,
        "I-102: {compared} rows compared in {forward_ns} ns is a vacuous pass"
    );
    eprintln!(
        "COMPARED: {compared} reference rows ({positions} prefix + {natural_positions} natural) \
         x {VOCAB} logits = {} values; {scored} of those rows have a published next token; the \
         two forwards took {:.1} ms ({} ms prefix, {} ms natural); this test has run {:.1} s",
        compared * VOCAB,
        forward_ns as f64 / 1e6,
        report.elapsed_ns / 1_000_000,
        natural_report.elapsed_ns / 1_000_000,
        started.elapsed().as_secs_f64(),
    );
    // Where stage R's token falls in the reference's row at the same position.
    // Row 1 of the reference is the row that predicts a token from two inputs;
    // it is not the same two inputs stage R used, so this is a rank, not a verdict.
    let row = 1.min(positions - 1);
    let reference_row = &reference[row * VOCAB..][..VOCAB];
    let our_row = &ours[row * VOCAB..][..VOCAB];
    let (reference_rank, reference_logit) = rank_of(reference_row, valid, STAGE_R_TOKEN);
    let (our_rank, our_logit) = rank_of(our_row, valid, STAGE_R_TOKEN);
    eprintln!(
        "stage R's token {STAGE_R_TOKEN} at row {row}: reference rank {reference_rank} (logit {reference_logit:.6}), \
         ours rank {our_rank} (logit {our_logit:.6})"
    );
    let reference_top: Vec<String> = top_k(reference_row, valid, 5)
        .iter()
        .map(|(id, logit)| format!("{id}:{logit:.4}"))
        .collect();
    let our_top: Vec<String> = top_k(our_row, valid, 5)
        .iter()
        .map(|(id, logit)| format!("{id}:{logit:.4}"))
        .collect();
    eprintln!("reference row {row} top-5: {}", reference_top.join(" "));
    eprintln!("ours      row {row} top-5: {}", our_top.join(" "));
    assert!(
        our_row.iter().all(|value| value.is_finite()),
        "a logit is not finite"
    );

    // ---- M2a: is a chunk boundary invisible? ------------------------------
    //
    // 64 ids in one forward against the same 64 in two forwards of 32, both
    // through the loaded path's own forward. The requirement is the same
    // logits at the last position. Bit-identity is not: splitting the delta
    // rule's recurrence reassociates its decay products and the KV append is
    // per row either way, so the question is whether the difference is dtype
    // scale (bf16 activations) or a different computation.
    const CHUNK_CASE: usize = 64;
    const HALF: usize = CHUNK_CASE / 2;
    let chunk_ids = &ids[..CHUNK_CASE];
    model
        .reset()
        .expect("the model returns to its start-of-sequence state");
    let mut single = vec![0.0f32; CHUNK_CASE * VOCAB];
    let single_report = model
        .forward_logits(chunk_ids, &mut single)
        .expect("the one-chunk forward runs");
    assert_eq!(CHUNK_CASE as u32, single_report.tokens);
    model
        .reset()
        .expect("the model returns to its start-of-sequence state");
    let mut split = vec![0.0f32; VOCAB];
    let split_report = model
        .prefill_logits_at(
            chunk_ids,
            &[(CHUNK_CASE - 1) as u32],
            &mut split,
            HALF as u32,
        )
        .expect("the two-chunk prefill runs");
    assert_eq!(2, split_report.chunks, "the prefill did not split in two");
    assert_eq!(HALF as u32, split_report.chunk_tokens);
    assert_eq!(1, split_report.all_finite);
    let whole_last = &single[(CHUNK_CASE - 1) * VOCAB..][..VOCAB];
    let (whole_best, whole_value) = argmax(whole_last, valid);
    let (split_best, split_value) = argmax(&split, valid);
    let max_abs = whole_last.iter().zip(&split).fold(0.0f64, |worst, (a, b)| {
        worst.max((f64::from(*a) - f64::from(*b)).abs())
    });
    let relative = relative_rms(whole_last, &split);
    // The KL between the two last rows, on the same scale as the published
    // same-engine spread (`crosscheck.f32`: 4.5e-4 nats at row 4, which is
    // exllamav3 against itself on identical inputs).
    let chunk_kl = kl(whole_last, &split, valid);
    eprintln!(
        "CHUNK EQUIVALENCE (M2a, {CHUNK_CASE} ids): 1 chunk vs 2 x {HALF}; last-row argmax \
         {whole_best} ({whole_value:.6}) vs {split_best} ({split_value:.6}); max|dlogit| \
         {max_abs:.3e}; relative RMS {relative:.3e}; KL {chunk_kl:.4e} nats"
    );

    // (a) The greedy ids, not only this row's argmax: three steps continued
    // from each state. A chunk boundary that moved the computation would drift
    // these apart even when one row's top-1 survives.
    const STEPS: usize = 3;
    let mut single_chain = vec![single_report.next_token];
    let mut split_chain = vec![split_report.next_token];
    for _ in 1..STEPS {
        let id = *single_chain.last().expect("a chain has a head");
        single_chain.push(
            model
                .forward_ids(&[id])
                .expect("the single-pass chain decodes")
                .next_token,
        );
    }
    model
        .reset()
        .expect("the model returns to its start-of-sequence state");
    let _replayed = model
        .prefill_logits_at(
            chunk_ids,
            &[(CHUNK_CASE - 1) as u32],
            &mut split,
            HALF as u32,
        )
        .expect("the two-chunk prefill replays");
    for _ in 1..STEPS {
        let id = *split_chain.last().expect("a chain has a head");
        split_chain.push(
            model
                .forward_ids(&[id])
                .expect("the chunked chain decodes")
                .next_token,
        );
    }
    eprintln!(
        "CHUNK EQUIVALENCE greedy chains: 1 chunk {single_chain:?} vs 2 x {HALF} {split_chain:?}"
    );
    let divergence = single_chain
        .iter()
        .zip(&split_chain)
        .position(|(a, b)| a != b);
    assert_eq!(
        None, divergence,
        "the chunked state produced a different greedy continuation: {single_chain:?} vs \
         {split_chain:?}"
    );
    assert_eq!(
        whole_best, split_best,
        "chunking changed the argmax at the last position"
    );
    // The number is NOT dtype scale, and the comment must not pretend it is.
    // Measured: relative RMS 8.2e-2 with the argmax unchanged. The *state* the
    // chunk carries is dtype-exact (the Zig fixture test has the KV rows
    // bit-identical and the recurrent state within 1e-10), so what moves here
    // is what a 1-ulp residual perturbation does to an NVFP4 top-10 router:
    // individual experts flip and the row moves by the amount the engine
    // already disagrees with the reference by at these rows (0.16-0.30 relRMS).
    // A decorrelated computation measures 1.0, so the bound below refuses real
    // breakage and admits the router's amplification, which is measured, not
    // hoped for.
    assert!(
        relative <= 0.25,
        "chunking moved the last row by {relative:.3e} relative, past the router-amplification \
         ceiling of 0.25 (measured 8.2e-2; a decorrelated row measures 1.0)"
    );

    // ---- M3: the long-context case, on a fetched sample -------------------
    //
    // 2,103 ids is 32 forwards of 66: the case `plan.md` §7i calls the short
    // -context quality reference, scored on a sample of rows because a whole
    // row is 993,280 B and the fetch cap is 64 MiB. **Gated, not reported
    // (I-134)**: every one of its 32 chunks is a 66-token forward, which is the
    // only arm that reaches the 64-token dense tile repeatedly.
    let Some(context) = long_context_tokens() else {
        // The arm was switched off, which is a reportable state of the gate and
        // not a pass: name it so a run that skipped the only tile-straddling arm
        // cannot read as evidence about the kernel.
        if let Some(reason) = tile_coverage_missing("the 2,103-id sampled arm") {
            eprintln!("TILE COVERAGE WARNING: {reason}");
        }
        return;
    };
    let sample = match read_sample(&trace) {
        Ok(sample) => sample,
        Err(reason) => panic!("{reason}"),
    };
    assert!(
        sample.ids.len() >= context,
        "the sample carries {} ids, the run asked for {context}",
        sample.ids.len()
    );
    let contexts = &sample.ids[..context];
    let mut sampled_ours = vec![0.0f32; sample.positions.len() * VOCAB];
    model
        .reset()
        .expect("the model returns to its start-of-sequence state");
    let rss_before = peak_rss_bytes();
    let vram_before = devices[0].free_vram().expect("free VRAM is readable");
    let long = model
        .prefill_logits_at(contexts, &sample.positions, &mut sampled_ours, 0)
        .expect("the long-context prefill runs");
    let vram_after = devices[0].free_vram().expect("free VRAM is readable");
    eprintln!(
        "LONG CONTEXT: {context} ids in {} chunks of {}; {} layers, finite mask {:#x}, \
         {} ms, {} cold fetches; peak RSS {:.3} GiB; device-0 free VRAM {:.3} -> {:.3} GiB",
        long.chunks,
        long.chunk_tokens,
        long.layers,
        long.layer_finite,
        long.elapsed_ns as f64 / 1e6,
        long.cold_fetches,
        peak_rss_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        vram_before as f64 / (1024.0 * 1024.0 * 1024.0),
        vram_after as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    eprintln!(
        "LONG CONTEXT RSS before the prefill: {:.3} GiB",
        rss_before as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    assert_eq!(
        1, long.all_finite,
        "the long-context residual is not finite"
    );
    assert_eq!(sample.positions.len() as u32, long.sampled);

    let mut agreements = 0usize;
    let mut kl_total = 0.0f64;
    let mut worst = (sample.positions[0], 0.0f64);
    let mut min_scale = f64::INFINITY;
    let mut max_scale = 0.0f64;
    let mut min_at = sample.positions[0];
    let mut max_at = sample.positions[0];
    eprintln!("LONG CONTEXT rows (sampled):");
    for (slot, position) in sample.positions.iter().enumerate() {
        let reference_row = &sample.reference[slot * VOCAB..][..VOCAB];
        let our_row = &sampled_ours[slot * VOCAB..][..VOCAB];
        let (reference_best, reference_value) = argmax(reference_row, valid);
        let (our_best, our_value) = argmax(our_row, valid);
        let same = reference_best == our_best;
        agreements += usize::from(same);
        let divergence = kl(reference_row, our_row, valid);
        kl_total += divergence;
        if divergence > worst.1 {
            worst = (*position, divergence);
        }
        let reference_max = reference_row
            .iter()
            .fold(0.0f32, |most, value| most.max(value.abs()));
        let our_max = our_row
            .iter()
            .fold(0.0f32, |most, value| most.max(value.abs()));
        let scale = f64::from(our_max) / f64::from(reference_max);
        if scale < min_scale {
            min_scale = scale;
            min_at = *position;
        }
        if scale > max_scale {
            max_scale = scale;
            max_at = *position;
        }
        eprintln!(
            "{position:5} | ref {reference_best:6} ({reference_value:8.4}) | ours \
             {our_best:6} ({our_value:8.4}) | agree {same:5} | KL {divergence:9.4e} | scale \
             {scale:5.3}"
        );
        assert!(
            our_row.iter().all(|value| value.is_finite()),
            "a long-context logit at position {position} is not finite"
        );
    }
    let sampled_count = sample.positions.len();
    let mean_kl = kl_total / sampled_count as f64;
    eprintln!(
        "LONG CONTEXT (short context, {sampled_count} sampled positions of rows \
         {PREFIX_TOKENS}..{}): top-1 {agreements}/{sampled_count}; mean KL {mean_kl:.4e} nats; \
         worst row {} at {:.4e}; scale {min_scale:.4} (row {min_at}) to {max_scale:.4} (row \
         {max_at}); {} B fetched for this sample",
        context - 1,
        worst.0,
        worst.1,
        sample.bytes,
    );
    // Gated on the stale-head signature (applies at any position: `plan.md` §7i
    // — a 2,048-position number stands for nothing at 262,144) **and** on the
    // I-134 pair: the forward must straddle the dense tile, and its mean KL must
    // stay inside the reference's own self-disagreement of the shipped baseline.
    assert!(
        min_scale >= 0.5 && max_scale <= 2.0,
        "long-context logit scale is {min_scale:.4}x (row {min_at}) to {max_scale:.4}x (row \
         {max_at}), outside [0.5, 2.0]: the stale-head signature"
    );
    if let Some(reason) = tile_coverage_refusal("long-context chunk", long.chunk_tokens) {
        panic!("{reason}");
    }
    if let Some(reason) = mean_kl_refusal("long-context", mean_kl, LONG_KL_BASELINE) {
        panic!("{reason}");
    }
    eprintln!(
        "LONG GATE: every chunk is {} tokens vs the {TILE_TOKENS}-token dense tile (straddles \
         it); mean KL {mean_kl:.4e} <= {:.4e} nats; top-1 {agreements}/{sampled_count} reported, \
         not gated (a +2-row shift is inside one sigma, {:.1} rows)",
        long.chunk_tokens,
        LONG_KL_BASELINE + REFERENCE_SELF_KL_FLOOR,
        (sampled_count as f64 * 0.78 * 0.22).sqrt(),
    );
}

/// **Non-vacuity of the I-134 tile-long arms.** The blind spot being closed was
/// a gate whose only arithmetic arm was 5 tokens long, so the fix has to be
/// shown to fire: a 5-token forward must be refused by name, a 66-token one must
/// pass, a mean KL past `baseline + floor` must be refused, and both arms'
/// measured numbers on both kernels must pass (the bound is an A/B instrument,
/// not a verdict on the tensor-core kernel — I-134 measured HMMA at 1.7446e-1
/// on the natural rows and 2.2198e-1 on the 60 sampled rows, inside it).
#[test]
fn the_tile_long_arms_refuse_a_forward_that_cannot_see_the_kernel() {
    let refusal = tile_coverage_refusal("prefix", 5).expect("5 tokens must be refused");
    assert!(
        refusal.contains("5 tokens") && refusal.contains("shorter than the 64-token dense tile"),
        "the coverage refusal must name both the forward and the tile: {refusal}"
    );
    assert_eq!(None, tile_coverage_refusal("natural-text", 66));
    assert_eq!(None, tile_coverage_refusal("long-context chunk", 66));
    // 64 is the tile itself: `tokens >= hmma_tokens` takes the tensor core, so
    // exactly 64 does reach the kernel and must not be refused.
    assert_eq!(None, tile_coverage_refusal("tile", TILE_TOKENS));
    assert!(tile_coverage_missing("nothing").is_some());

    for (label, baseline) in [
        ("natural-text", NATURAL_KL_BASELINE),
        ("long-context", LONG_KL_BASELINE),
    ] {
        assert_eq!(None, mean_kl_refusal(label, baseline, baseline));
        // The four numbers I-134 measured, on both kernels.
        assert_eq!(None, mean_kl_refusal(label, baseline * 1.19, baseline));
        let refusal = mean_kl_refusal(label, baseline * 2.5, baseline)
            .expect("2.5x the baseline must be refused");
        assert!(
            refusal.contains(label) && refusal.contains("past the"),
            "the KL refusal must name the arm and the bound: {refusal}"
        );
        // Stage 22's stale head is 9.58 nats: the arm bound still catches it.
        assert!(mean_kl_refusal(label, 9.58, baseline).is_some());
    }
}
/// **Non-vacuity of the M1 gate.** The bounds must be shown to fire. Stage 22
/// measured the stale head at top-1 1/5, scale 0.04-0.17x and mean KL 9.58
/// nats; the fixed head at 5/5, 0.85-1.00x and 0.0532. This feeds both to the
/// same gate the real run uses, so the refusal is exercised on the exact
/// numbers the bug produced, not on a synthetic perturbation nobody saw.
#[test]
fn the_quality_gate_refuses_the_measured_stale_head() {
    let mut stale = Grade {
        agreement: 1,
        crosscheck_agreement: 0,
        mean_kl: 9.58,
        worst_kl: 9.58,
        worst_position: 0,
        min_scale: 0.04,
        min_scale_position: 0,
        max_scale: 0.17,
        max_scale_position: 4,
        next_ours: 0,
        next_reference: 0,
        delta_ppl: 1105.0,
        scored: 4,
    };
    let refusal = prefix_gate_refusal(&stale, 5).expect("the stale head must be refused");
    assert!(
        refusal.contains("top-1 agreement is 1/5"),
        "the gate refused for the wrong reason: {refusal}"
    );
    // Each bound fires on its own, so a pass cannot hide behind another check.
    stale.agreement = 5;
    let refusal = prefix_gate_refusal(&stale, 5).expect("the stale scale must be refused");
    assert!(
        refusal.contains("outside [0.5, 2.0]"),
        "the scale bound did not fire: {refusal}"
    );
    stale.min_scale = 0.85;
    stale.max_scale = 1.0;
    let refusal = prefix_gate_refusal(&stale, 5).expect("the stale KL must be refused");
    assert!(
        refusal.contains("above the 1.0-nat gate"),
        "the KL bound did not fire: {refusal}"
    );

    let fixed = Grade {
        agreement: 5,
        mean_kl: 0.0532,
        worst_kl: 0.229,
        min_scale: 0.8483,
        max_scale: 0.9984,
        ..stale
    };
    assert_eq!(
        None,
        prefix_gate_refusal(&fixed, 5),
        "the fixed head's own measured numbers must pass the gate"
    );
}

/// **Non-vacuity of the inputs (I-102).** In a worktree whose reference rows are
/// absent this file reported `2 passed ... 0.00s`: the comparison never happened
/// and the summary said "passed", which is the same blind spot
/// `tools/real_checkpoint_gate.py` closed one level up (I-101) - a guard whose
/// absence is undetectable is not a guard.
///
/// So the guard that decides whether the rows are there is a test in its own
/// right. Absence must refuse *by name*, and the refusal must count the rows it
/// did not compare and say how to fetch them; presence must resolve, so the
/// guard is about the input and not about the shape of the path.
#[test]
fn a_missing_reference_row_set_refuses_instead_of_passing() {
    let directory =
        std::env::temp_dir().join(format!("inferno-quality-absent-{}", std::process::id()));
    std::fs::create_dir_all(&directory).expect("the scratch directory");
    let refusal = trace_directory_at(&directory)
        .expect_err("a directory with no rows.f32 must refuse, not compare nothing");
    assert!(
        refusal.contains("0 rows would be compared"),
        "the refusal must count the rows it did not compare: {refusal}"
    );
    assert!(
        refusal.contains("quality_rows.py"),
        "the refusal must say how to fetch the rows: {refusal}"
    );
    assert!(
        refusal.contains(&directory.display().to_string()),
        "the refusal must name the directory it looked in: {refusal}"
    );
    // The other direction. The guard stats the row set, so an empty file
    // resolves it; `read_rows` is what refuses a row set of the wrong length,
    // and that refusal is exercised by every real run.
    std::fs::write(directory.join("rows.f32"), []).expect("a placeholder row file");
    assert_eq!(Ok(directory.clone()), trace_directory_at(&directory));
    std::fs::remove_dir_all(&directory).expect("the scratch directory is removed");
}
