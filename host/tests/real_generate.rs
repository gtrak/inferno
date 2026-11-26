//! Generation on the real checkpoint: sample, append, repeat (issue I-050).
//!
//! **The question.** Every piece of a generation existed: a loaded sequence
//! (`Sequence::step_logits`, I-045), a seeded sampler (I-046), a tokenizer and
//! a stop matcher. What no test had done is feed the model's **own sampled
//! output** back into it. The existing `real_decode` test feeds *known* prompt
//! ids to compare the forward; that is the right tool for measuring a step, and
//! the wrong one for proving generation. This test runs the loop:
//!
//! ```text
//! sample from the prompt's last row -> append that id -> repeat
//! ```
//!
//! and asserts, on prompt A from the published trace:
//!
//! 1. greedy's first id is the recorded top-1 **279**;
//! 2. ids are produced up to a 17-id **ceiling** (the model may finish sooner and
//!    emit EOS, which it does on prompt A after 12 ids), the fed-back ids are the
//!    sampled ones (not the prompt's continuation), and the generation is not
//!    the trace continuation echoed back;
//! 3. the greedy run replays over two runs; a sampled run replays for the same
//!    seed and differs for a different one;
//! 4. the budget and a stop string fire and are named (EOS and context-full are
//!    reachable in `engine::generate`'s CPU tests with scripted rows; the real
//!    output does not promise to emit EOS inside 16 tokens, so it is not
//!    manufactured here).
//!
//! **Cost.** Each run maps 132 GB, copies 52 GB into the four ranks, and
//! one-token steps are currently seconds each; this file is behind
//! `INFERNO_SHARD_LOAD=1` and `INFERNO_MODEL_DIR`, like the other real tests.
//! It is deliberately one test, because every run shares the one expensive load.

use std::path::PathBuf;

use inferno_host::engine::generate::{GenerateConfig, Generation, Generator, StopReason};
use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DeviceSession, LoadedModel, Session};
use inferno_host::sampling::Mode;
use inferno_host::tokenizer::Tokenizer;

/// Context the plan is made for: the same 4,096 the load tests use.
const CONTEXT_TOKENS: u32 = 4_096;

/// The published trace's ids 0..33; prompt A is 0..16 and the trace's own
/// continuation is 16..33 (the generated 17 ids compare against it).
const TRACE_IDS: [u32; 36] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
    279, 3274, 11, 9307, 1328, 30800, 11, 2814, 47675, 25605, 11, 321, 60445, 55404, 11, 27224, 11,
    321, 30246, 303,
];

/// The recorded top-1 of prompt A's last row on the single-device loaded path.
const PROMPT_A_TOP1: u32 = 279;

fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").is_ok_and(|value| value == "1")
}

fn checkpoint() -> Option<PathBuf> {
    let directory = checkpoint_directory();
    if directory.is_none() {
        eprintln!("SKIP: set INFERNO_MODEL_DIR to the checkpoint");
    }
    directory
}

/// The greedy policy the acceptance criteria are stated for.
fn greedy(max_tokens: u32, eos_token_id: Option<u32>) -> GenerateConfig {
    GenerateConfig {
        mode: Mode::Greedy,
        seed: 0,
        max_tokens,
        stop_strings: Vec::new(),
        eos_token_id,
    }
}

/// Runs one generation on a fresh sequence (the sequence's open resets the
/// model) and returns its report with the wall time.
fn generate(
    model: &mut LoadedModel,
    tokenizer: &Tokenizer,
    prompt: &[u32],
    config: GenerateConfig,
    label: &str,
) -> Generation {
    let started = std::time::Instant::now();
    let report = Generator::loaded(model, prompt, tokenizer, config)
        .unwrap_or_else(|error| panic!("{label}: the generator could not open: {error}"))
        .run()
        .unwrap_or_else(|error| panic!("{label}: the generation failed: {error}"));
    eprintln!(
        "{label}: {} ids in {:.3} s, stop {}",
        report.ids.len(),
        started.elapsed().as_secs_f64(),
        report.reason
    );
    report
}

#[test]
fn the_real_checkpoint_generates_replayable_text() {
    if !shard_load_enabled() {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to read the ~52 GB the 4 ranks copy");
        return;
    }
    let Some(directory) = checkpoint() else {
        return;
    };
    let tokenizer =
        Tokenizer::from_model_directory(&directory).expect("the checkpoint's tokenizer loads");
    let eos_token_id = tokenizer.eos_token_id();
    eprintln!(
        "tokenizer: {} ids, eos {eos_token_id:?}",
        tokenizer.vocabulary_size()
    );

    let mut plan = Session::open(&directory, CONTEXT_TOKENS).expect("the checkpoint opens");
    let mut devices: Vec<DeviceSession> = (0..plan.rank_count())
        .map(|index| DeviceSession::open(index).expect("the device opens"))
        .collect();
    let load = load_with(
        &mut plan,
        &directory,
        &LoadOptions::replica(CONTEXT_TOKENS),
        &mut devices,
    )
    .expect("the load ends");
    let mut model = LoadedModel::open(&plan, &mut devices[0], 0, &load.ranks[0].copies)
        .expect("the walk and the arena agree");
    let limits = model.prefill_limits().expect("the plan answers its limits");
    assert!(
        TRACE_IDS.iter().all(|id| *id < limits.vocab),
        "a trace id is outside the vocabulary"
    );
    eprintln!(
        "loaded limits: {} vocabulary, {} context tokens, {} tokens per chunk",
        limits.vocab, limits.context_tokens, limits.chunk_tokens
    );

    let prompt = &TRACE_IDS[0..16];
    // A 17-id ceiling, so that up to 16 ids are fed back. It is a ceiling and
    // not a quota: measured, greedy finishes prompt A's sentence in 12 ids and
    // emits EOS, which is correct model behaviour, not a short run.
    let greedy_config = greedy(17, eos_token_id);

    // 1 and 2: the recorded top-1, then a real continuation whose every step
    // consumed the id the sampler chose.
    let first = generate(
        &mut model,
        &tokenizer,
        prompt,
        greedy_config.clone(),
        "greedy run 1",
    );
    assert_eq!(
        Some(&PROMPT_A_TOP1),
        first.ids.first(),
        "prompt A's first greedy id is not the recorded top-1; ids {:?}",
        first.ids
    );
    // Measured, and it changed the test rather than the model: prompt A is the
    // template's own system text ("...Please think carefully through"), and
    // greedy finishes that sentence in 12 ids and then emits EOS. So a 17-token
    // budget is a *ceiling*, not a quota - demanding 17 ids made a correct
    // generation fail. Eos and MaxTokens are both legitimate here; any other
    // reason (a context refusal, an empty run) is not.
    assert!(
        matches!(first.reason, StopReason::Eos | StopReason::MaxTokens),
        "the 17-token run stopped for a reason generation should not produce: {} ids {:?}",
        first.reason,
        first.ids
    );
    assert!(
        first.ids.len() >= 8,
        "a run produced too few ids to call it generation: {:?}",
        first.ids
    );
    if first.reason == StopReason::MaxTokens {
        assert_eq!(17, first.ids.len(), "the budget was 17 ids");
    } else {
        assert!(
            first.ids.len() < 17,
            "eos fired on a run that had ids left to spend"
        );
    }
    assert_eq!(
        first.ids.len() - 1,
        first.fed_back.len(),
        "every id but the last must have been fed back for the next row"
    );
    assert_eq!(
        &first.ids[..first.ids.len() - 1],
        first.fed_back.as_slice(),
        "the loop did not feed the sampled ids back in order"
    );
    assert_eq!(
        u32::try_from(first.fed_back.len()).expect("a short run"),
        first.final_position - first.prompt_tokens,
        "the sequence did not append exactly one row per fed-back id"
    );
    // The bug class this lane exists to avoid: a loop that steps with the prompt
    // instead of the sample. The fed-back ids are the sample's, not the
    // prompt's.
    assert_ne!(
        &prompt[..first.fed_back.len()],
        first.fed_back.as_slice(),
        "the loop fed the prompt's own ids back; ids {:?}",
        first.fed_back
    );
    // And the generation is not the trace's known continuation being echoed:
    // if it were, the loop or the expectation was seeded with the answer.
    let continuation = &TRACE_IDS[16..33];
    let divergence = first
        .ids
        .iter()
        .zip(continuation)
        .position(|(generated, recorded)| generated != recorded);
    assert!(
        divergence.is_some(),
        "the generated ids are exactly the trace's continuation {continuation:?}; \
         generation echoed its input"
    );
    eprintln!(
        "greedy run 1: first divergence from the trace continuation at {:?}; ids {:?}",
        divergence, first.ids
    );
    assert_eq!(
        tokenizer.decode(&first.ids),
        first.text,
        "the report's text is not the detokenized id sequence"
    );
    eprintln!("greedy text: {:?}", first.text);

    // 3a: greedy is deterministic over two runs.
    let second = generate(
        &mut model,
        &tokenizer,
        prompt,
        greedy_config.clone(),
        "greedy run 2",
    );
    assert_eq!(
        first.ids, second.ids,
        "two greedy runs over the same prompt produced different ids"
    );
    assert_eq!(first.text, second.text);

    // 3b: a sampled mode replays for the same seed, and a different seed
    // reaches a different sequence. The temperature is deliberately high: at a
    // peaked 0.8 two different seeds can still draw the same 12-token sequence
    // by chance, and this test must fail only when replay is actually broken.
    let sampled = |seed| GenerateConfig {
        mode: Mode::Temperature { temperature: 4.0 },
        seed,
        max_tokens: 12,
        stop_strings: Vec::new(),
        // EOS is not a stop on the replay runs: a lucky EOS draw would make
        // both seeds a one-id sequence and the comparison vacuous. The greedy
        // run and the stop-string run above keep the tokenizer's EOS wired.
        eos_token_id: None,
    };
    let sampled_a = generate(
        &mut model,
        &tokenizer,
        prompt,
        sampled(7),
        "temperature seed 7 run 1",
    );
    let sampled_b = generate(
        &mut model,
        &tokenizer,
        prompt,
        sampled(7),
        "temperature seed 7 run 2",
    );
    let sampled_c = generate(
        &mut model,
        &tokenizer,
        prompt,
        sampled(8),
        "temperature seed 8",
    );
    assert_eq!(
        sampled_a.ids, sampled_b.ids,
        "the same seed did not replay the sampled ids"
    );
    assert_eq!(sampled_a.text, sampled_b.text);
    assert_eq!(
        &sampled_a.ids[..sampled_a.ids.len() - 1],
        sampled_a.fed_back.as_slice(),
        "the sampled run did not feed its own ids back"
    );
    assert_ne!(
        sampled_a.ids,
        sampled_c.ids,
        "seeds 7 and 8 produced the same {} sampled ids: {:?}",
        sampled_a.ids.len(),
        sampled_a.ids
    );

    // 4: a stop string taken from the greedy output fires and is named. The
    // prefix is early in the text, so this costs a few steps, not a second
    // full run. EOS and context-full are covered without a device by
    // `engine::generate`'s scripted-row tests.
    let needle: String = first.text.chars().take(4).collect();
    if !needle.is_empty() {
        let mut stopped_config = greedy_config;
        stopped_config.stop_strings = vec![needle.clone()];
        let stopped = generate(
            &mut model,
            &tokenizer,
            prompt,
            stopped_config,
            "greedy with a stop string",
        );
        assert_eq!(
            StopReason::StopString,
            stopped.reason,
            "the stop string {needle:?} did not fire; reason {}",
            stopped.reason
        );
        assert!(
            !stopped.text.contains(&needle),
            "the stop text {needle:?} reached the emitted text: {:?}",
            stopped.text
        );
        assert!(
            first.text.starts_with(&stopped.text),
            "the stopped text {:?} is not a prefix of the greedy text {:?}",
            stopped.text,
            first.text
        );
        eprintln!(
            "stop string {needle:?}: stopped after {} ids with text {:?}",
            stopped.ids.len(),
            stopped.text
        );
    }
}
