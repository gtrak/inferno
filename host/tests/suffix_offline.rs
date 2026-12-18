//! The suffix drafter's **offline** harness: device-free evaluation of the
//! drafter over a recorded greedy stream, and the structured prompt's design
//! check (W9-SUFFIX, `.agents/tasks/w9-suffix-drafter-2026-12-17.md`).
//!
//! **Why offline.** The round's accept rule writes the target's own id at the
//! first disagreement (`engine::speculate::Round::accept`), so over a recorded
//! unassisted stream the assisted stream is that stream id for id — there is
//! nothing to verify, only to measure: how much of the stream a suffix drafter
//! would have drafted, at which depths and match thresholds. That costs no
//! device, so it quotes depths the core cannot verify yet (`k = 8` is nine rows
//! against the decode form's five, `mtp_k_max + 1`) as **acceptance** numbers,
//! never as a wall.
//!
//! **What it is not.** These are accept rates of a drafter against a stream
//! already recorded; the tok/s they imply is a model over the measured verify
//! rows, not a measurement. The live arms are `host/tests/suffix_measure.rs`.
//!
//! Run it:
//! `INFERNO_MODEL_DIR=... INFERNO_SUFFIX_STREAM=/tmp/suffix-s.stream \
//!  cargo test --release --test suffix_offline -- --nocapture`

#[path = "support/mod.rs"]
#[allow(dead_code)]
mod support;

use std::path::PathBuf;

use support::stream::RecordedStream;
use support::structured;
use support::suffix_eval::{describe, evaluate_suffix, probe_history};

/// `INFERNO_MODEL_DIR`: the checkpoint whose tokenizer renders the structured
/// prompt. Unset skips the prompt check.
fn checkpoint() -> Option<PathBuf> {
    match std::env::var("INFERNO_MODEL_DIR") {
        Ok(text) if !text.trim().is_empty() => Some(PathBuf::from(text)),
        _ => {
            eprintln!("SKIP: set INFERNO_MODEL_DIR for the structured prompt");
            None
        }
    }
}

/// The structured prompt is the size and shape the suffix drafter needs: ~1-2k
/// tokens of a tool-calling transcript whose recorded calls repeat, so a suffix
/// drafter reproduces the repeated blocks when the model continues the pattern.
#[test]
fn the_structured_prompt_is_the_size_and_shape_the_suffix_drafter_needs() {
    let Some(directory) = checkpoint() else {
        return;
    };
    let text = structured::text(&directory).expect("the prompt renders");
    let tokens = structured::tokens(&directory).expect("the prompt tokenizes");
    println!(
        "structured prompt: {} chars, {} tokens",
        text.len(),
        tokens.len()
    );
    assert!(
        (800..=2600).contains(&tokens.len()),
        "the structured prompt is {} tokens: the brief asks for ~1-2k",
        tokens.len()
    );
    // The tail the model continues from, and the tool call it repeats.
    let tokenizer = inferno_host::tokenizer::Tokenizer::from_model_directory(&directory)
        .expect("the tokenizer");
    let tail: String = tokenizer
        .decode(&tokens[tokens.len().saturating_sub(40)..])
        .chars()
        .collect();
    println!("last 40 tokens decode to: {tail:?}");
    // The prompt-design check: over the prompt's own tokens, how much would the
    // suffix drafter have reproduced? The ledger turns have three recorded calls
    // with identical boilerplate, so the answer is not zero; the generated
    // call's own accept rate is `suffix_measure`'s to measure.
    for (drafts, min_match) in [(4usize, 2usize), (4, 3), (4, 4), (8, 3)] {
        let report = probe_history(&tokens, drafts, min_match, 0);
        println!(
            "prompt self-probe: {}",
            describe(&format!("drafts {drafts} min_match {min_match}"), &report)
        );
    }
    let report = probe_history(&tokens, 4, 3, 0);
    assert!(
        report.accepted * 5 >= report.ids,
        "the structured prompt must carry at least a fifth of itself as suffix-draftable \
         repetition: {} accepted over {} ids",
        report.accepted,
        report.ids
    );
}

/// The offline evaluation over a recorded greedy stream: every depth from 1 to
/// 8 (past the engine's five-row verify bound) and the match thresholds.
#[test]
fn a_recorded_stream_is_evaluated_at_every_suffix_depth() {
    let Some(path) = std::env::var("INFERNO_SUFFIX_STREAM")
        .ok()
        .filter(|text| !text.trim().is_empty())
        .map(PathBuf::from)
    else {
        eprintln!("SKIP: set INFERNO_SUFFIX_STREAM to a stream suffix_measure wrote");
        return;
    };
    let stream = RecordedStream::read(&path);
    println!(
        "stream {}: prompt {} tokens, {} emitted ids",
        path.display(),
        stream.prompt_len,
        stream.emitted().len()
    );
    if let Some(directory) = checkpoint() {
        let tokenizer = inferno_host::tokenizer::Tokenizer::from_model_directory(&directory)
            .expect("the tokenizer");
        let text = tokenizer.decode(stream.emitted());
        let head: String = text.chars().take(1200).collect();
        println!("emitted text: {head:?}");
    }
    let mut table = String::new();
    for drafts in 1..=8usize {
        let report = evaluate_suffix(&stream, drafts, 3);
        assert_eq!(
            report.ids,
            stream.emitted().len() - 1,
            "the loop consumes the recorded stream but its last pending id"
        );
        let line = describe(&format!("drafts {drafts} min_match 3"), &report);
        println!("{line}");
        table.push_str(&line);
        table.push('\n');
    }
    for min_match in [2usize, 4, 5] {
        for drafts in [4usize, 8] {
            let report = evaluate_suffix(&stream, drafts, min_match);
            println!(
                "{}",
                describe(&format!("drafts {drafts} min_match {min_match}"), &report)
            );
        }
    }
    if let Some(out) = std::env::var("INFERNO_SUFFIX_EVAL_OUT")
        .ok()
        .filter(|text| !text.trim().is_empty())
    {
        std::fs::write(&out, table).expect("writing the evaluation table");
    }
}
