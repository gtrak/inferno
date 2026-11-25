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
//! Every run maps 132 GB and copies 52 GB into four cards, so it is behind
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

/// The WikiText-2 chat-template prefix: rows 0..54 are template, row 55 is the
/// first position whose context contains natural text.
const PREFIX_TOKENS: usize = 55;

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
    let natural_ids = &ids[..natural_len];
    let mut natural_ours = vec![0.0f32; natural_len * VOCAB];
    let natural_report = model
        .forward_logits(natural_ids, &mut natural_ours)
        .expect("the natural-text forward runs");
    assert_eq!(natural_len as u32, natural_report.tokens);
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
        "natural: {} tokens (rows {natural_start}..{}), {} layers, {} ms, {} cold fetches, \
         finite mask {:#x}",
        natural_report.tokens,
        natural_start + natural_positions - 1,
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
    // Top-1 and KL are reported, not gated: natural text is where route flips
    // live, and I-031's job here is to produce the number, not to make it pass.
    assert!(
        natural_grade.min_scale >= 0.5 && natural_grade.max_scale <= 2.0,
        "natural logit scale is {:.4}x at row {} to {:.4}x at row {}, outside [0.5, 2.0]: this is \
         the stale-head signature",
        natural_grade.min_scale,
        natural_grade.min_scale_position,
        natural_grade.max_scale,
        natural_grade.max_scale_position,
    );
    eprintln!(
        "NATURAL TEXT (short context, 10 positions): top-1 {}/{natural_positions}; mean KL \
         {:.4e} nats; worst row {} at {:.4e}; ΔPPL {:.6}",
        natural_grade.agreement,
        natural_grade.mean_kl,
        natural_grade.worst_position,
        natural_grade.worst_kl,
        natural_grade.delta_ppl,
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
