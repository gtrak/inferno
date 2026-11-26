//! Generating tokens from the loaded checkpoint (issue I-050).
//!
//! [`Generator`] is the loop the tree did not have: it owns a loaded
//! [`Sequence`], one [`Sampler`] for the request, and the stop surface, and
//! iterates **sample from the row -> append that same id -> repeat**. The one
//! row already in hand is the prompt's last logits row; every later row is the
//! one [`Sequence::step_logits`] produced after appending the sampled id. That
//! is the difference between generating and replaying: `host/tests/real_decode.rs`
//! deliberately feeds *known* continuation ids to measure the forward, while
//! this loop must feed back the id the sampler chose, or it is not generating.
//!
//! **The stop surface is named.** EOS is checked by token id first, then a stop
//! string on the incremental decoded text, then the token budget. The order is
//! the tiny path's (`core/src/model/generate.zig`): an id that is both EOS and
//! the budget's last token reports EOS. A sequence whose position has reached
//! the plan's context is [`StopReason::ContextLimit`], never a panic: the check
//! happens before the step, and a core `OutOfRange` from the step itself (its
//! own context refusal) maps to the same reason.
//!
//! **Cost, and why there is no device-side top-k here.** A sampling draw ranks
//! the full 248,320-row vocabulary on the host: I-046 measured **18 ms**, while
//! today's one-token forward is ~5.5 s, so the draw is **0.3 % of the step**.
//! Greedy is one comparison pass and never sorts. A device-side top-k is the
//! right fix when decode reaches the ~6.7 ms/token budget it was measured
//! against, and it is deliberately **not built in this lane**: at 5.5 s/step it
//! cannot be seen, and a kernel there would put an unmeasured path between the
//! sampler and the rows the greedy gate compares. Note what the future change
//! needs: [`RowSource`] hands back a full-width row and [`Sampler::sample`]
//! returns an index into it as the token id, so a pre-truncated row has to
//! arrive with its own token ids (or be scattered back into a full-width row,
//! which leaves the sort). Both halves are deliberately out of this lane. Do
//! not "optimise" the full-width sort here before decode time makes it
//! measurable.
//!
//! **Testability.** The loop is generic over [`RowSource`], so the sampler ->
//! step plumbing, every stop reason, the context refusal and the detokenized
//! text are exercised by the module's tests with scripted rows and the
//! committed byte-level tokenizer — no device. The real-checkpoint test is
//! `host/tests/real_generate.rs`, behind `INFERNO_SHARD_LOAD=1`, and it is the
//! only place that opens the model.

use crate::engine::loaded::Sequence;
use crate::load::{LoadError, LoadedModel};
use crate::sampling::{Mode, Refusal, Sampler};
use crate::stop::StopMatcher;
use crate::tokenizer::Tokenizer;

/// Why a generation ended.
///
/// Every reason is reachable on its own: the unit tests drive each one through
/// the same loop the real checkpoint uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The sampled id was the request's EOS token.
    Eos,
    /// A stop string completed in the decoded text.
    StopString,
    /// The run produced `max_tokens` ids.
    MaxTokens,
    /// The sequence reached the plan's context before it could append another id.
    ContextLimit,
}

impl StopReason {
    /// The reason as the report and a CLI print it.
    pub fn as_str(&self) -> &'static str {
        match self {
            StopReason::Eos => "eos",
            StopReason::StopString => "stop_string",
            StopReason::MaxTokens => "max_tokens",
            StopReason::ContextLimit => "context_limit",
        }
    }
}

impl std::fmt::Display for StopReason {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One request's generation policy.
///
/// The sampler mode and seed are per request; `eos_token_id` is the
/// tokenizer's EOS (or `None` when the tokenizer config names none), and
/// `stop_strings` are matched on the decoded text, never on token ids.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateConfig {
    /// How a token is drawn from each row; `Mode::Greedy` is `temperature = 0`.
    pub mode: Mode,
    /// The sampler stream's seed. Greedy consumes no randomness.
    pub seed: u64,
    /// The ceiling: the run reports [`StopReason::MaxTokens`] on its last id.
    pub max_tokens: u32,
    /// Strings that end the generation when they appear in the decoded text.
    pub stop_strings: Vec<String>,
    /// The tokenizer's EOS id, when it has one.
    pub eos_token_id: Option<u32>,
}

impl GenerateConfig {
    /// Refuses a policy that cannot produce a token, without opening a model.
    ///
    /// [`Generator::loaded`] calls this before the prompt's prefill, so an
    /// invalid temperature or `top_k = 0` costs no forward and no device memory.
    pub fn validate(&self) -> Result<(), GenerateError> {
        if self.max_tokens == 0 {
            return Err(GenerateError::ZeroBudget);
        }
        // Construction validates the mode; the RNG state is discarded here and
        // the generator builds the sampler it actually draws from.
        Sampler::new(self.mode, self.seed)?;
        Ok(())
    }
}

/// What one generation produced.
#[derive(Debug, Clone, PartialEq)]
pub struct Generation {
    /// Every sampled id, including the id that fired the stop reason.
    pub ids: Vec<u32>,
    /// The ids the loop fed back through [`RowSource::step_row`], in order.
    ///
    /// It is always `ids[..ids.len() - 1]` when the run ended on a stop reason:
    /// the final id needs no next row. Asserting this equality is how a test
    /// tells "sampled and fed back" from "replayed a known continuation".
    pub fed_back: Vec<u32>,
    /// The decoded text, with stop text and special tokens omitted.
    pub text: String,
    /// The condition that ended the run.
    pub reason: StopReason,
    /// Prompt ids the sequence held when the generation started.
    pub prompt_tokens: u32,
    /// The sequence's position after the run: prompt plus `fed_back` ids.
    pub final_position: u32,
}

/// Why a generator could not be built or could not run.
#[derive(Debug, thiserror::Error)]
pub enum GenerateError {
    /// The loaded sequence refused the prompt or a step.
    #[error("the loaded sequence refused: {0}")]
    Load(#[from] LoadError),
    /// The sampler refused the request's mode or a row.
    #[error("the sampler refused: {0}")]
    Sampling(#[from] Refusal),
    /// `max_tokens = 0` asks for a run that can never emit a token.
    #[error("max_tokens must be at least 1; 0 cannot emit a token")]
    ZeroBudget,
}

/// The rows a generator samples from.
///
/// Implemented by the real [`Sequence`] and by the tests' scripted sources.
/// The first row is the prompt's last logits row; [`Self::step_row`] appends
/// `token` at the current position and writes the row of the appended position.
pub trait RowSource {
    /// The next free KV row: prompt tokens plus ids appended so far.
    fn position(&self) -> u32;

    /// The prompt's last logits row, the first row to sample.
    fn prompt_row(&self) -> &[f32];

    /// Appends `token` at [`Self::position`] and writes its logits row.
    ///
    /// `LoadError::OutOfRange` is the loaded path's end-of-context refusal; the
    /// generator reports it as [`StopReason::ContextLimit`], never as an error.
    fn step_row(&mut self, token: u32, row: &mut [f32]) -> Result<(), LoadError>;
}

impl RowSource for Sequence<'_> {
    fn position(&self) -> u32 {
        Sequence::position(self)
    }

    fn prompt_row(&self) -> &[f32] {
        self.prompt_logits()
    }

    fn step_row(&mut self, token: u32, row: &mut [f32]) -> Result<(), LoadError> {
        self.step_logits(token, row).map(|_| ())
    }
}

/// The generation loop: one loaded sequence, one sampler, one stop surface.
pub struct Generator<'t, S: RowSource> {
    rows: S,
    sampler: Sampler,
    tokenizer: &'t Tokenizer,
    stop: StopMatcher,
    eos: Option<u32>,
    max_tokens: u32,
    context_tokens: u32,
    /// The row the next token is drawn from; after the first draw this is the
    /// row of the position the sampled id was appended at.
    row: Vec<f32>,
    prompt_tokens: u32,
    generated: Vec<u32>,
    fed_back: Vec<u32>,
    text: String,
    /// Bytes of `tokenizer.decode(&generated)` already emitted or suppressed.
    emitted_bytes: usize,
    reason: Option<StopReason>,
}

impl<'t, 'm> Generator<'t, Sequence<'m>> {
    /// Opens a loaded sequence over `prompt` and prepares its generation.
    ///
    /// The model must not already own a sequence (the borrow checker enforces
    /// that for the Rust path; the core refuses a second one by code), and
    /// `prompt` is tokenizer output, not text. The sequence's own open resets
    /// the caches and prefills the prompt; this call copies the prompt's last
    /// logits row, because that row is the first thing sampled.
    pub fn loaded(
        model: &'m mut LoadedModel,
        prompt: &[u32],
        tokenizer: &'t Tokenizer,
        config: GenerateConfig,
    ) -> Result<Generator<'t, Sequence<'m>>, GenerateError> {
        // Validate before the prompt's prefill: the mode and the budget are
        // caller bugs, and a bad one must not cost a forward.
        config.validate()?;
        let limits = model.prefill_limits()?;
        let sequence = model.sequence(prompt)?;
        Generator::over(sequence, tokenizer, limits.context_tokens, config)
    }
}

impl<'t, S: RowSource> Generator<'t, S> {
    /// Builds a generator over any row source.
    ///
    /// `context_tokens` is the plan's context (the core's `PrefillLimits`);
    /// the loop refuses to step past it with [`StopReason::ContextLimit`].
    pub fn over(
        rows: S,
        tokenizer: &'t Tokenizer,
        context_tokens: u32,
        config: GenerateConfig,
    ) -> Result<Self, GenerateError> {
        config.validate()?;
        let sampler = Sampler::new(config.mode, config.seed)?;
        let row = rows.prompt_row().to_vec();
        if row.is_empty() {
            return Err(Refusal::EmptyLogits.into());
        }
        Ok(Self {
            prompt_tokens: rows.position(),
            rows,
            sampler,
            tokenizer,
            stop: StopMatcher::new(config.stop_strings),
            eos: config.eos_token_id,
            max_tokens: config.max_tokens,
            context_tokens,
            row,
            generated: Vec::new(),
            fed_back: Vec::new(),
            text: String::new(),
            emitted_bytes: 0,
            reason: None,
        })
    }

    /// Runs until a stop reason fires and returns what was produced.
    pub fn run(mut self) -> Result<Generation, GenerateError> {
        while self.reason.is_none() {
            self.advance()?;
        }
        Ok(self.finish())
    }

    /// Samples one id, decides whether it stops, and (when it does not) feeds
    /// exactly that id back to the sequence for the next row.
    fn advance(&mut self) -> Result<(), GenerateError> {
        let token = self.sampler.sample(&self.row)?;
        self.generated.push(token);

        // EOS first: the id that is both EOS and the last budget token is an
        // EOS stop, the same precedence the tiny path's loop pins.
        if self.eos == Some(token) {
            self.reason = Some(StopReason::Eos);
            return Ok(());
        }

        // Decode and match before the budget test, so the last permitted token's
        // text is emitted and a stop string that completes on that token is
        // reported as a stop string rather than as the budget.
        let delta = self
            .tokenizer
            .decode_delta(&self.generated, &mut self.emitted_bytes);
        if !delta.is_empty() {
            let (emit, stopped) = self.stop.feed(&delta);
            self.text.push_str(&emit);
            if stopped {
                self.reason = Some(StopReason::StopString);
                return Ok(());
            }
        }

        if self.generated.len() >= self.max_tokens as usize {
            self.reason = Some(StopReason::MaxTokens);
            return Ok(());
        }
        if self.rows.position() >= self.context_tokens {
            self.reason = Some(StopReason::ContextLimit);
            return Ok(());
        }

        match self.rows.step_row(token, &mut self.row) {
            Ok(()) => {
                self.fed_back.push(token);
                Ok(())
            }
            // The core's context refusal is an `OutOfRange` code and no Rust
            // panic: the sampled id is a valid vocabulary row entry, and the
            // buffer is exactly one row, so the step's only remaining refusal
            // here is "no KV row left". Report it, and keep the ids produced.
            Err(LoadError::OutOfRange) => {
                self.reason = Some(StopReason::ContextLimit);
                Ok(())
            }
            Err(other) => Err(other.into()),
        }
    }

    /// Flushes the stop matcher and any held-back decoded text, and assembles
    /// the report.
    fn finish(mut self) -> Generation {
        let reason = self.reason.expect("run loops until a stop reason is set");
        // A stop string owns everything from its first byte onward: text the
        // matcher dropped must not reappear through the decode hold-back. Every
        // other reason ends ordinary text, so its held-back suffix is emitted.
        if reason != StopReason::StopString {
            // A run that ends without a stop string still holds back a suffix
            // that could have grown into one; it is ordinary text and belongs
            // in the report.
            let held = self.stop.flush();
            self.text.push_str(&held);
            // The last token's decoding may have been held back as an
            // incomplete character; once the run is over, the tokenizer's own
            // answer is final.
            let decoded = self.tokenizer.decode(&self.generated);
            if decoded.len() > self.emitted_bytes {
                self.text.push_str(&decoded[self.emitted_bytes..]);
            }
        }
        Generation {
            ids: self.generated,
            fed_back: self.fed_back,
            text: self.text,
            reason,
            prompt_tokens: self.prompt_tokens,
            final_position: self.rows.position(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The committed byte-level fixture: one token per byte, so the ids in these
    /// tests are their own text and a stop string is exactly the bytes.
    fn fixture() -> Tokenizer {
        Tokenizer::from_file("tests/fixtures/model/tokenizer.json")
            .expect("the fixture tokenizer is committed")
    }

    /// A row of `width` values whose only maximum is `winner`.
    fn row_with_argmax(width: usize, winner: u32) -> Vec<f32> {
        assert!((winner as usize) < width);
        let mut row = vec![-1.0; width];
        row[winner as usize] = 10.0;
        row
    }

    /// A source whose next row is a pure function of the id just fed back:
    /// token 65 ('A') -> 66 ('B') -> ... -> 90 ('Z') -> 65. A loop that feeds
    /// anything other than the sampled id breaks the chain on the first step.
    struct CountedRows {
        position: u32,
        context_tokens: u32,
        prompt_row: Vec<f32>,
        fed: Vec<u32>,
    }

    impl CountedRows {
        fn new(prompt_len: u32, context_tokens: u32) -> Self {
            Self {
                position: prompt_len,
                context_tokens,
                prompt_row: row_with_argmax(256, 65),
                fed: Vec::new(),
            }
        }
    }

    impl RowSource for CountedRows {
        fn position(&self) -> u32 {
            self.position
        }

        fn prompt_row(&self) -> &[f32] {
            &self.prompt_row
        }

        fn step_row(&mut self, token: u32, row: &mut [f32]) -> Result<(), LoadError> {
            assert!(
                self.position < self.context_tokens,
                "the generator stepped into a full context"
            );
            self.fed.push(token);
            self.position += 1;
            let next = 65 + (token - 65 + 1) % 26;
            row.copy_from_slice(&row_with_argmax(256, next));
            Ok(())
        }
    }

    /// A source that hands out scripted rows, one per step, and records the ids
    /// it was asked to append.
    struct ScriptedRows {
        position: u32,
        context_tokens: u32,
        prompt_row: Vec<f32>,
        rows: Vec<Vec<f32>>,
        next: usize,
        fed: Vec<u32>,
        /// When set, `step_row` refuses exactly as the core does at the end of
        /// its KV arena.
        refuse_step: bool,
    }

    impl ScriptedRows {
        fn new(prompt_row: Vec<f32>, rows: Vec<Vec<f32>>) -> Self {
            Self {
                position: 0,
                context_tokens: u32::MAX,
                prompt_row,
                rows,
                next: 0,
                fed: Vec::new(),
                refuse_step: false,
            }
        }
    }

    impl RowSource for ScriptedRows {
        fn position(&self) -> u32 {
            self.position
        }

        fn prompt_row(&self) -> &[f32] {
            &self.prompt_row
        }

        fn step_row(&mut self, token: u32, row: &mut [f32]) -> Result<(), LoadError> {
            assert!(
                self.position < self.context_tokens,
                "the generator stepped into a full context"
            );
            if self.refuse_step {
                return Err(LoadError::OutOfRange);
            }
            self.fed.push(token);
            let next = self.rows.get(self.next).expect("the source has a row");
            assert_eq!(row.len(), next.len());
            row.copy_from_slice(next);
            self.next += 1;
            self.position += 1;
            Ok(())
        }
    }

    fn greedy(max_tokens: u32) -> GenerateConfig {
        GenerateConfig {
            mode: Mode::Greedy,
            seed: 0,
            max_tokens,
            stop_strings: Vec::new(),
            eos_token_id: None,
        }
    }

    #[test]
    fn greedy_samples_one_row_and_feeds_that_exact_id_back() {
        let tokenizer = fixture();
        // Prompt row says 'A'; row(A) says 'B'; row(B) says 'C'; row(C) says 'D'.
        let source = CountedRows::new(4, 64);
        let report = Generator::over(source, &tokenizer, 64, greedy(4))
            .expect("the config is valid")
            .run()
            .expect("the script runs out");
        assert_eq!(vec![65, 66, 67, 68], report.ids);
        assert_eq!(
            vec![65, 66, 67],
            report.fed_back,
            "each non-final id was fed back"
        );
        assert_eq!(report.ids[..report.ids.len() - 1], report.fed_back);
        assert_eq!("ABCD", report.text);
        assert_eq!(StopReason::MaxTokens, report.reason);
        assert_eq!(4, report.prompt_tokens);
        assert_eq!(7, report.final_position);
    }

    #[test]
    fn greedy_takes_the_prompt_rows_argmax_as_its_first_id() {
        let tokenizer = fixture();
        // The real checkpoint's prompt A row has top-1 279; this is the same
        // seam at the real 248,320-row width, without a device.
        let source = ScriptedRows::new(row_with_argmax(248_320, 279), Vec::new());
        let report = Generator::over(source, &tokenizer, 4096, greedy(1))
            .expect("the config is valid")
            .run()
            .expect("one greedy draw");
        assert_eq!(vec![279], report.ids);
        assert!(report.fed_back.is_empty(), "the final id needs no next row");
        assert_eq!(StopReason::MaxTokens, report.reason);
    }

    /// A row with four equal-probability candidate ids and nothing else. Under
    /// top-k = 4 every draw is a fair choice among them, and the source keys
    /// the next row on the id just fed back, so a wrong feedback changes the
    /// whole chain.
    fn four_way_row(previous: u32) -> Vec<f32> {
        let mut row = vec![f32::NEG_INFINITY; 256];
        for candidate in 0..4 {
            let token = 65 + (previous - 65 + candidate * 5) % 26;
            row[token as usize] = 0.0;
        }
        row
    }

    struct FairRows {
        position: u32,
        fed: Vec<u32>,
        prompt_row: Vec<f32>,
    }

    impl FairRows {
        fn new() -> Self {
            Self {
                position: 0,
                fed: Vec::new(),
                prompt_row: four_way_row(65),
            }
        }
    }

    impl RowSource for FairRows {
        fn position(&self) -> u32 {
            self.position
        }

        fn prompt_row(&self) -> &[f32] {
            &self.prompt_row
        }

        fn step_row(&mut self, token: u32, row: &mut [f32]) -> Result<(), LoadError> {
            self.fed.push(token);
            row.copy_from_slice(&four_way_row(token));
            self.position += 1;
            Ok(())
        }
    }

    #[test]
    fn the_same_seed_replays_and_another_seed_diverges() {
        let tokenizer = fixture();
        let mode = Mode::TopK {
            temperature: 1.0,
            top_k: 4,
        };
        let config = |seed| GenerateConfig {
            mode,
            seed,
            max_tokens: 32,
            stop_strings: Vec::new(),
            eos_token_id: None,
        };
        let run = |seed| {
            Generator::over(FairRows::new(), &tokenizer, 64, config(seed))
                .expect("the config is valid")
                .run()
                .expect("the script runs out")
        };
        let first = run(7);
        let replay = run(7);
        let other = run(8);
        assert_eq!(
            first.ids, replay.ids,
            "the same seed must replay the same ids"
        );
        assert_eq!(32, first.ids.len());
        assert_eq!(
            &first.ids[..first.ids.len() - 1],
            first.fed_back.as_slice(),
            "a sampled id was not the id fed back"
        );
        assert!(
            first.ids.iter().any(|id| *id != first.ids[0]),
            "a constant id sequence passes a replay test: {:?}",
            first.ids
        );
        let differing = first
            .ids
            .iter()
            .zip(&other.ids)
            .filter(|(left, right)| left != right)
            .count();
        assert!(
            differing > 0,
            "seeds 7 and 8 produced the same 32 ids: {:?}",
            first.ids
        );
    }

    #[test]
    fn eos_stops_on_its_own_id_and_is_distinguishable() {
        let tokenizer = fixture();
        // The fixture's EOS is the special token 256: decoded text must not
        // contain it, while the id stays in the report so the reason is checkable.
        let mut config = greedy(16);
        config.eos_token_id = Some(256);
        let source = ScriptedRows::new(
            row_with_argmax(300, 65),
            vec![row_with_argmax(300, 66), row_with_argmax(300, 256)],
        );
        let report = Generator::over(source, &tokenizer, 64, config)
            .expect("the config is valid")
            .run()
            .expect("the script runs out");
        assert_eq!(vec![65, 66, 256], report.ids);
        assert_eq!(vec![65, 66], report.fed_back);
        assert_eq!("AB", report.text);
        assert_eq!(StopReason::Eos, report.reason);
    }

    #[test]
    fn eos_outranks_the_budget_when_one_id_is_both() {
        let tokenizer = fixture();
        let mut config = greedy(2);
        config.eos_token_id = Some(u32::from(b'B'));
        let source = ScriptedRows::new(
            row_with_argmax(256, u32::from(b'A')),
            vec![row_with_argmax(256, u32::from(b'B'))],
        );
        let report = Generator::over(source, &tokenizer, 64, config)
            .expect("the config is valid")
            .run()
            .expect("the script runs out");
        assert_eq!(StopReason::Eos, report.reason);
        assert_eq!(2, report.ids.len());
    }

    #[test]
    fn a_stop_string_stops_and_never_reaches_the_text() {
        let tokenizer = fixture();
        let mut config = greedy(32);
        config.stop_strings = vec!["STOP".to_owned()];
        // Spell "hello STOP tail" one byte per step; the run must stop on the P.
        let ids: Vec<u32> = b"hello STOP tail"
            .iter()
            .map(|byte| u32::from(*byte))
            .collect();
        let mut rows = Vec::new();
        for window in ids.windows(2) {
            rows.push(row_with_argmax(256, window[1]));
        }
        let source = ScriptedRows::new(row_with_argmax(256, ids[0]), rows);
        let report = Generator::over(source, &tokenizer, 64, config)
            .expect("the config is valid")
            .run()
            .expect("the script runs out");
        assert_eq!(StopReason::StopString, report.reason);
        assert_eq!("hello ", report.text);
        assert!(!report.text.contains("STOP"));
        assert_eq!(
            10,
            report.ids.len(),
            "the stop string's own ids are included"
        );
        assert_eq!(9, report.fed_back.len());
    }

    #[test]
    fn a_stop_string_outranks_the_budget_on_the_same_token() {
        let tokenizer = fixture();
        // "AB!": the stop completes on the third id, which is also the budget.
        let mut config = greedy(3);
        config.stop_strings = vec!["!".to_owned()];
        let source = ScriptedRows::new(
            row_with_argmax(256, u32::from(b'A')),
            vec![
                row_with_argmax(256, u32::from(b'B')),
                row_with_argmax(256, u32::from(b'!')),
            ],
        );
        let report = Generator::over(source, &tokenizer, 64, config)
            .expect("the config is valid")
            .run()
            .expect("the script runs out");
        assert_eq!(StopReason::StopString, report.reason);
        assert_eq!("AB", report.text);
        assert_eq!(3, report.ids.len());
    }

    #[test]
    fn a_budget_stop_releases_a_held_back_stop_prefix() {
        let tokenizer = fixture();
        // "AB" is a proper prefix of the stop string, so the matcher holds both
        // ids; the budget ends the run and the held text must still be emitted.
        let mut config = greedy(2);
        config.stop_strings = vec!["ABC".to_owned()];
        let source = ScriptedRows::new(
            row_with_argmax(256, u32::from(b'A')),
            vec![row_with_argmax(256, u32::from(b'B'))],
        );
        let report = Generator::over(source, &tokenizer, 64, config)
            .expect("the config is valid")
            .run()
            .expect("the script runs out");
        assert_eq!(StopReason::MaxTokens, report.reason);
        assert_eq!("AB", report.text);
    }

    #[test]
    fn the_budget_stops_after_its_last_permitted_id_and_is_named() {
        let tokenizer = fixture();
        let source = CountedRows::new(2, 64);
        let report = Generator::over(source, &tokenizer, 64, greedy(3))
            .expect("the config is valid")
            .run()
            .expect("the script runs out");
        assert_eq!(StopReason::MaxTokens, report.reason);
        assert_eq!(3, report.ids.len());
        assert_eq!(2, report.fed_back.len());
    }

    #[test]
    fn a_full_context_is_a_named_stop_not_a_panic() {
        let tokenizer = fixture();
        // Prompt of 8, context 10: two ids can be appended, the third is sampled
        // from the row at position 10 and then cannot be appended.
        let source = CountedRows::new(8, 10);
        let report = Generator::over(source, &tokenizer, 10, greedy(16))
            .expect("the config is valid")
            .run()
            .expect("a full context is a stop, not an error");
        assert_eq!(StopReason::ContextLimit, report.reason);
        assert_eq!(vec![65, 66, 67], report.ids);
        assert_eq!(vec![65, 66], report.fed_back);
        assert_eq!(10, report.final_position);
    }

    #[test]
    fn a_step_refused_for_context_is_reported_as_the_same_limit() {
        let tokenizer = fixture();
        // The Generator's pre-check passes (position < context), so this forces
        // the core's own `OutOfRange` path: it must become the named reason, not
        // an error and never a panic.
        let mut source = ScriptedRows::new(row_with_argmax(256, 65), Vec::new());
        source.refuse_step = true;
        let report = Generator::over(source, &tokenizer, 64, greedy(8))
            .expect("the config is valid")
            .run()
            .expect("the core refusal is mapped");
        assert_eq!(StopReason::ContextLimit, report.reason);
        assert_eq!(vec![65], report.ids);
        assert!(report.fed_back.is_empty());
    }

    #[test]
    fn an_invalid_mode_is_refused_by_name_not_defaulted() {
        let tokenizer = fixture();
        let source = CountedRows::new(1, 64);
        let mut config = greedy(4);
        config.mode = Mode::TopK {
            temperature: 1.0,
            top_k: 0,
        };
        assert!(matches!(
            config.validate(),
            Err(GenerateError::Sampling(Refusal::ZeroTopK))
        ));
        let refused = Generator::over(source, &tokenizer, 64, config);
        assert!(matches!(
            refused,
            Err(GenerateError::Sampling(Refusal::ZeroTopK))
        ));
    }

    #[test]
    fn a_zero_budget_is_refused_by_name() {
        let tokenizer = fixture();
        assert!(matches!(
            greedy(0).validate(),
            Err(GenerateError::ZeroBudget)
        ));
        let source = CountedRows::new(1, 64);
        let refused = Generator::over(source, &tokenizer, 64, greedy(0));
        assert!(matches!(refused, Err(GenerateError::ZeroBudget)));
    }

    #[test]
    fn an_empty_prompt_row_is_refused_by_name() {
        let tokenizer = fixture();
        let source = ScriptedRows::new(Vec::new(), Vec::new());
        let refused = Generator::over(source, &tokenizer, 64, greedy(4));
        assert!(matches!(
            refused,
            Err(GenerateError::Sampling(Refusal::EmptyLogits))
        ));
    }

    #[test]
    fn the_report_names_the_prompt_and_the_final_position() {
        let tokenizer = fixture();
        let source = CountedRows::new(16, 64);
        let report = Generator::over(source, &tokenizer, 64, greedy(2))
            .expect("the config is valid")
            .run()
            .expect("the script runs out");
        assert_eq!(16, report.prompt_tokens);
        // Two ids sampled, one fed back: position 16 + 1.
        assert_eq!(17, report.final_position);
        assert_eq!(2, report.ids.len());
    }
}
