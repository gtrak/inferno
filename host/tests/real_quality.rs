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
//! first `positions` rows (993,280 B each for the 248,320-wide vocabulary) are
//! fetched by HTTP range in `tools/ref-trace/quality_rows.py`, together with the
//! publisher's input ids, the per-case id hash and the file size/digest. Read
//! that tool for what the 12,315,502 bytes do and do not prove.
//!
//! **What is reported, never gated.** Top-1 agreement per position, KL of the
//! reference distribution against ours, relative RMS of the logit vectors, the
//! ΔPPL those rows imply on the four next tokens the trace publishes, and the
//! magnitude comparison (`max|logit|` on both sides). Tolerances are a decision
//! for the orchestrator after the numbers exist (`plan.md` §7e/§7i); the only
//! assertions here are structural — the forward covered every layer, every row
//! is finite, and the buffer arithmetic is the reference's.
//!
//! **The same-engine spread.** `crosscheck.f32` holds the same positions from a
//! second case whose first 55 ids are identical. Its disagreement with the
//! reference rows is the publisher's own run-to-run spread on identical inputs,
//! and it is the scale our KL has to be read against: exllamav3 differs from
//! itself more at row 4 than at row 0, which is what 48 layers and a top-10
//! router do to a bf16 perturbation. A KL smaller than that is not a signal.
//!
//! Every run maps 132 GB and copies 65.7 GB into four cards, so it is behind
//! `INFERNO_SHARD_LOAD=1` like the load itself, and the checkpoint is named by
//! `INFERNO_MODEL_DIR` only. The rows are gitignored; without them this test
//! skips.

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

/// The vocabulary row that made stage R's one token, so its rank is reported
/// rather than left to the reader.
const STAGE_R_TOKEN: u32 = 1_879;

fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").is_ok_and(|value| value == "1")
}

/// The checkpoint's directory, or a skip.
fn checkpoint(name: &str) -> Option<PathBuf> {
    let directory = checkpoint_directory();
    if directory.is_none() {
        eprintln!("SKIP: set INFERNO_MODEL_DIR to the checkpoint ({name})");
    }
    directory
}

/// The provenance file `quality_rows.py` writes beside the rows.
fn trace_directory() -> Option<PathBuf> {
    let directory = std::env::var_os("INFERNO_QUALITY_TRACE").map_or_else(
        || {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../tools/ref-trace/traces/published/logits/quality/wiki2_r0")
        },
        PathBuf::from,
    );
    if !directory.join("rows.f32").is_file() {
        eprintln!(
            "SKIP: no fetched reference rows at {} — run tools/ref-trace/quality_rows.py",
            directory.display()
        );
        return None;
    }
    Some(directory)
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

#[test]
fn the_engine_reproduces_the_published_bf16_reference_on_its_own_ids() {
    if !shard_load_enabled() {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to read the ~52 GB the 4 ranks copy");
        return;
    }
    let Some(directory) = checkpoint("real quality") else {
        return;
    };
    let Some(trace) = trace_directory() else {
        return;
    };
    let fields = read_case(&trace.join("case.txt"));
    let ids: Vec<u32> = fields["ids"]
        .split(',')
        .map(|value| value.parse().expect("an id is a u32"))
        .collect();
    let positions: usize = fields["positions"].parse().expect("positions is a number");
    let valid: usize = fields["valid_ids"].parse().expect("valid_ids is a number");
    assert_eq!(
        positions,
        ids.len(),
        "the provenance file has {} ids for {positions} rows",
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
        ids,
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
    let mut short = vec![0.0f32; positions * VOCAB - 1];
    assert!(
        model.forward_logits(&ids, &mut short).is_err(),
        "a short logits buffer must be refused"
    );

    let mut ours = vec![0.0f32; positions * VOCAB];
    let report = model
        .forward_logits(&ids, &mut ours)
        .expect("the whole forward runs on the reference's ids");
    assert_eq!(ids.len() as u32, report.tokens);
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

    let mut agreement = 0usize;
    let mut crosscheck_agreement = 0usize;
    let mut next_token_ours = 0usize;
    let mut next_token_reference = 0usize;
    let mut kl_total = 0.0f64;
    let mut crosscheck_kl_total = 0.0f64;
    let mut log_ratio_total = 0.0f64;
    let mut scored = 0usize;
    eprintln!(
        "row | ref top-1 (logit) | our top-1 (logit) | agree | actual next | \
         KL(ref||ours) | relRMS | max|ref| | max|ours| | rms(ref-ours) | KL(ref||cross)"
    );
    for position in 0..positions {
        let reference_row = &reference[position * VOCAB..][..VOCAB];
        let our_row = &ours[position * VOCAB..][..VOCAB];
        let cross_row = &crosscheck[position * VOCAB..][..VOCAB];
        let (reference_best, reference_value) = argmax(reference_row, valid);
        let (our_best, our_value) = argmax(our_row, valid);
        let (cross_best, _) = argmax(cross_row, valid);
        let same = reference_best == our_best;
        agreement += if same { 1 } else { 0 };
        crosscheck_agreement += if cross_best == reference_best { 1 } else { 0 };
        let next = ids.get(position + 1).copied();
        if let Some(next) = next {
            next_token_ours += if our_best == next as usize { 1 } else { 0 };
            next_token_reference += if reference_best == next as usize {
                1
            } else {
                0
            };
            let reference_norm = log_sum_exp(reference_row, valid);
            let ours_norm = log_sum_exp(our_row, valid);
            let log_p = f64::from(reference_row[next as usize]) - reference_norm;
            let log_q = f64::from(our_row[next as usize]) - ours_norm;
            log_ratio_total += log_p - log_q;
            scored += 1;
        }
        let divergence = kl(reference_row, our_row, valid);
        kl_total += divergence;
        let cross_divergence = kl(reference_row, cross_row, valid);
        crosscheck_kl_total += cross_divergence;
        let error: f64 = our_row
            .iter()
            .zip(reference_row)
            .map(|(o, r)| (f64::from(*o) - f64::from(*r)).powi(2))
            .sum::<f64>()
            .sqrt()
            / (VOCAB as f64).sqrt();
        eprintln!(
            "{position:3} | {reference_best:6} ({reference_value:8.4}) | \
             {our_best:6} ({our_value:8.4}) | {same:5} | {next:>11?} | \
             {divergence:9.4e} | {rel:9.3e} | {max_ref:8.4} | {max_ours:8.4} | \
             {error:9.3e} | {cross_divergence:9.4e}",
            rel = relative_rms(reference_row, our_row),
            max_ref = reference_row
                .iter()
                .fold(0.0f32, |most, value| most.max(value.abs())),
            max_ours = our_row
                .iter()
                .fold(0.0f32, |most, value| most.max(value.abs())),
        );
    }
    let mean_kl = kl_total / positions as f64;
    let mean_crosscheck_kl = crosscheck_kl_total / positions as f64;
    eprintln!(
        "agreement: top-1 {agreement}/{positions}; same-engine crosscheck {crosscheck_agreement}/{positions}; \
         trace's actual next token ours {next_token_ours}/{scored}, reference {next_token_reference}/{scored}; \
         mean KL(ref||ours) {mean_kl:.4e} nats; mean KL(ref||crosscheck) {mean_crosscheck_kl:.4e} nats"
    );
    let delta_ppl = (log_ratio_total / scored as f64).exp();
    eprintln!("ΔPPL (ours against the reference on the trace's own next tokens): {delta_ppl:.6}");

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
}
