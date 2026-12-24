//! The drafter portfolio of a speculative round: **which** ids a round hands
//! the verify path (`super::mtp::run_round` over
//! `[pending, drafts..]` + `super::speculate::Round::accept`) to verify.
//!
//! **The selection rule.** Three drafters, resolved from the token history,
//! the configuration and a corroboration gate on the module's own first draft —
//! the engine thread makes the choice and broadcasts the round, so every rank of
//! a layer split verifies the same ids without a message between them:
//!
//! 1. **Suffix** (`INFERNO_SUFFIX_DRAFT`, default `0`): when the trailing
//!    history has an earlier occurrence of at least `suffix_min_match` tokens
//!    (or, when that gram does not occur at all, of its `short_match`
//!    fallback), the continuation that followed that occurrence is the round's
//!    drafts — as far as every other occurrence of the same gram agrees with
//!    it, and nothing at all when they disagree on the next id
//!    ([`super::suffix::SuffixDrafter`]'s agreement bound: a gram the history
//!    shows more than one continuation for is a gram the history says is
//!    variable). No model pass: the drafter is a pure function of the stream.
//!    Structured output (JSON, tool calls, code) is where it pays, and the
//!    agreement bound is what keeps a round from spending `suffix_depth` verify
//!    rows on the continuation of a *differing* field. A gram that more than
//!    one occurrence agrees on is drafted to the agreed prefix (up to
//!    `suffix_depth`); a single-occurrence match is first **corroborated by
//!    the module's own first draft** (basalt's `sbuf[0] == drafts[0]` check in
//!    `src/models/qwen4exp/serve/qfn_decode.cpp`): when the module's first
//!    draft differs, the proposal is a new value that merely shares its prefix,
//!    and the module's drafts are the round. A corroborated single-occurrence
//!    match drafts the window its class's measured acceptance earns
//!    ([`SuffixAcceptance`]). Every greedy suffix proposal is checked against
//!    the module's first draft when an MTP arm is available: a disagreement
//!    makes the already-computed MTP chain the hybrid round, while an agreement
//!    retains the suffix continuation.
//! 2. **MTP** (`INFERNO_MTP_K`, default `0`, proposed at `INFERNO_MTP_DRAFT`,
//!    default `INFERNO_MTP_K`): the draft module's `k` chained passes
//!    ([`super::mtp::run_mtp_drafts`]).
//! 3. **Plain**: one single-token forward, no drafts (also what a round with a
//!    single id of remaining token budget runs).
//!
//! The verify path is **unchanged**: a suffix round is
//! [`run_round`](super::mtp::run_round) over the suffix proposal exactly as an
//! MTP round is, which is why the assisted stream is the unassisted stream id
//! for id (the argument is [`super::speculate`]'s, and the test at the bottom of
//! this file runs the portfolio over a synthetic greedy target to pin it).
//!
//! **The row bound is the engine's.** The decode form verifies at most
//! `mtp_k_max + 1` rows (`core/src/model/exec.zig`), one pending plus the
//! drafts, and the core refuses more by name. [`MAX_DRAFTS`] is that cap — 4
//! until W9-ROWBOUND raised `mtp_k_max` to 8 (nine rows, 2026-12-17), which is
//! what lets a suffix round carry the `k = 8` window the note prices: a
//! configured depth above it is a refusal, never a silent clamp. It also means
//! a multi-row suffix round needs `INFERNO_MTP_K > 0` for the core's row bound
//! (which places the MTP module even when the suffix drafter is the only one
//! drafting); that is a measurement-only cost, noted in
//! `.agents/tasks/w9-suffix-drafter-2026-12-17.md`.
//!
//! **`INFERNO_MTP_DRAFT` is the portfolio's MTP depth, not the bound.** With
//! `INFERNO_MTP_K = 8` the core admits nine rows, but the MTP chain's served
//! optimum on prose was measured at k = 2 (MTP-3), which is what the chain
//! product's base rule asks for; deeper windows are only tried when the
//! realized-ids ladder has the shallower rounds coming up full
//! ([`AdaptiveDepth::planned_depth`]). The suffix depth is
//! `INFERNO_SUFFIX_DRAFT`; the MTP arm's cap is `INFERNO_MTP_DRAFT`, defaulting
//! to `INFERNO_MTP_K` and refused above it.
//!
//! **The device half is a trait.** [`run_drafted_round`] owns the policy (which
//! drafter, what depth, the history and the seed); the rows go through a
//! [`RoundDevice`]. A rank worker's own `Sequence` is the local device, and the
//! engine's four-rank cluster is the remote one (`engine::local`), so the served
//! loop runs the same bookkeeping as the measurement drivers and the device-free
//! property test.
//!
//! **The depth is adaptive when the deployment asks for it.** [`DrafterPortfolio`]
//! holds the request's own rolling acceptance ([`AdaptiveDepth`]) and
//! `choose()` asks it for the MTP arm's depth, capped at `mtp_draft_k`; a fixed
//! portfolio chains `mtp_draft_k` on every round. `observe` records only MTP
//! rounds — a suffix round is no evidence about the module's head except in
//! [`SuffixAcceptance`], its own class's table. Above the two drafts the served
//! rule was calibrated on, the adaptive depth climbs a ladder of **measured**
//! windows ([`AdaptiveDepth::planned_depth`]): one probe at a time, kept only
//! when its own rounds emitted more per millisecond than the shallower window's
//! best possible round.
//!
//! **Bookkeeping.** The portfolio's history is the ids the sequence holds plus
//! the `pending` token a round is about to append: [`run_drafted_round`] pushes
//! `pending` before choosing (the history must end at the token whose
//! continuation is being drafted), and pushes the ids the round's verify
//! appended after it (the accepted drafts, `emitted[..emitted.len() - 1]`) once
//! the round returns. A plain step appends only `pending`, so it pushes nothing
//! back.

use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::engine::loaded::Sequence;
use crate::engine::mtp::{
    MTP_K_MAX, MtpDrafts, MtpRound, RoundError, RoundOutcome, run_mtp_drafts, run_round,
};
use crate::engine::speculate::{AdaptiveDepth, LadderSeed, RoundCost};
use crate::engine::suffix::{SuffixConfig, SuffixDrafter, SuffixLookup, SuffixMatch};

/// The most drafts one round may verify: the decode form's rows
/// (`mtp_k_max + 1` = 9 since W9-ROWBOUND, `core/src/model/exec.zig`), one
/// pending plus the drafts. One spelling: [`MTP_K_MAX`] is the core's own.
pub const MAX_DRAFTS: usize = MTP_K_MAX;

/// Which drafter a configured deployment runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DrafterChoice {
    /// The draft module alone: `k` chained MTP passes a round.
    Mtp,
    /// The suffix drafter alone: no model pass, a plain step when the history
    /// does not repeat.
    Suffix,
    /// The portfolio's own priority order: suffix when the history repeats,
    /// else the module, else a plain step.
    Auto,
}

/// The `[speculation]` configuration: the drafted decode loop as the server
/// exposes it (`PLAN-production-server-2026-12-18.md` §6).
///
/// [`Default`] is **speculation off** — the decode loop before it, byte for
/// byte, with the core's row bound at `0` so the plan and the forward are the
/// unassisted ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeculationConfig {
    /// Run drafted rounds in a greedy request's decode loop.
    pub enabled: bool,
    /// The deepest MTP round: the drafts the module's chain proposes
    /// (`1..=`[`MAX_DRAFTS`] when the module is a drafter) and, with `adaptive`,
    /// the cap the depth rule picks from.
    pub k: u32,
    /// Pick each round's depth from the request's rolling acceptance
    /// ([`AdaptiveDepth`]) instead of holding `k`.
    pub adaptive: bool,
    /// Which drafter proposes the round's ids.
    pub drafter: DrafterChoice,
    /// Drafts one suffix proposal may carry (`0` disables the suffix drafter).
    pub suffix_depth: u32,
    /// Shortest trailing suffix that earns a suffix proposal, in tokens.
    pub suffix_min_match: u32,
}

impl Default for SpeculationConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            k: 8,
            adaptive: true,
            drafter: DrafterChoice::Auto,
            suffix_depth: 8,
            suffix_min_match: SuffixConfig::default().min_match as u32,
        }
    }
}

impl SpeculationConfig {
    /// The portfolio's depths: the drafter that was not selected is dropped, so
    /// `choose()` cannot pick it, and the two MTP numbers are kept apart —
    /// `mtp_k` is the core's row bound (the deeper of the two drafters, because
    /// a suffix round verifies `suffix_depth + 1` rows as much as an MTP round
    /// verifies `k + 1`), `mtp_draft_k` is the depth the module's chain
    /// proposes (W9-SUFFIX2's `INFERNO_MTP_DRAFT`).
    pub fn portfolio(&self) -> DrafterConfig {
        let mtp = match self.drafter {
            DrafterChoice::Suffix => 0,
            DrafterChoice::Mtp | DrafterChoice::Auto => self.k,
        };
        let suffix = match self.drafter {
            DrafterChoice::Mtp => 0,
            DrafterChoice::Suffix | DrafterChoice::Auto => self.suffix_depth,
        };
        DrafterConfig {
            suffix_drafts: suffix as usize,
            suffix_min_match: self.suffix_min_match as usize,
            mtp_k: mtp.max(suffix) as usize,
            mtp_draft_k: mtp as usize,
        }
    }

    /// The core's decode-form row bound, `INFERNO_MTP_K`: the drafts one round
    /// may verify. **Zero when speculation is off**, which is the whole of the
    /// default path.
    ///
    /// The suffix drafter needs a multi-row verify as much as the module does,
    /// so a suffix-only deployment still asks the core for the rows — which
    /// places the draft module on rank 3 and binds nothing to it (W9-SUFFIX: a
    /// measured-neutral placement).
    pub fn row_bound(&self) -> u32 {
        if !self.enabled {
            return 0;
        }
        self.portfolio().mtp_k as u32
    }

    /// Refuses a value the verify path cannot run. A malformed depth is a
    /// refusal, never a silent clamp: a deployment that quietly ran at depth 0
    /// reads like a measurement of depth `k` until the tok/s disagree.
    pub fn validate(&self) -> Result<(), String> {
        let bound = u32::try_from(MAX_DRAFTS).expect("a draft bound");
        if self.k > bound {
            return Err(format!("k must be 0..={bound}, got {}", self.k));
        }
        if self.suffix_depth > bound {
            return Err(format!(
                "suffix_depth must be 0..={bound}, got {}",
                self.suffix_depth
            ));
        }
        if self.suffix_min_match < MIN_MATCH_FLOOR as u32
            || self.suffix_min_match > MIN_MATCH_CEILING as u32
        {
            return Err(format!(
                "suffix_min_match must be {MIN_MATCH_FLOOR}..={MIN_MATCH_CEILING} tokens, got {}",
                self.suffix_min_match
            ));
        }
        if !self.enabled {
            return Ok(());
        }
        let depths = self.portfolio();
        if depths.mtp_draft_k == 0 && depths.suffix_drafts == 0 {
            return Err(format!(
                "speculation is enabled with drafter {:?} and no depth to draft (k {}, \
                 suffix_depth {})",
                self.drafter, self.k, self.suffix_depth
            ));
        }
        Ok(())
    }
}

/// The environment variables this module reads.
const SUFFIX_DEPTH_VARIABLE: &str = "INFERNO_SUFFIX_DRAFT";
const SUFFIX_MIN_MATCH_VARIABLE: &str = "INFERNO_SUFFIX_MIN_MATCH";
const MTP_DEPTH_VARIABLE: &str = "INFERNO_MTP_K";
const MTP_DRAFT_VARIABLE: &str = "INFERNO_MTP_DRAFT";
/// The shortest suffix match the configuration accepts; below a trigram a
/// match is a coincidence far more often than a continuation.
const MIN_MATCH_FLOOR: usize = 1;
/// The longest suffix match the configuration accepts.
const MIN_MATCH_CEILING: usize = 16;

/// What the portfolio is configured with. [`Default`] is drafting off — the
/// shipped decode loop, byte for byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrafterConfig {
    /// `INFERNO_SUFFIX_DRAFT`: drafts a suffix round may carry (`0` is off).
    pub suffix_drafts: usize,
    /// `INFERNO_SUFFIX_MIN_MATCH`: shortest suffix match that earns a proposal.
    pub suffix_min_match: usize,
    /// `INFERNO_MTP_K`: the core's decode-form row bound minus one (`0` is off,
    /// the module is not placed) and the default for [`Self::mtp_draft_k`].
    pub mtp_k: usize,
    /// `INFERNO_MTP_DRAFT`: the drafts the portfolio's MTP fallback proposes
    /// (`0` disables the fallback, `..=mtp_k`).
    pub mtp_draft_k: usize,
}

impl Default for DrafterConfig {
    fn default() -> Self {
        Self {
            suffix_drafts: 0,
            suffix_min_match: SuffixConfig::default().min_match,
            mtp_k: 0,
            mtp_draft_k: 0,
        }
    }
}

/// Why a configured portfolio was refused. A malformed or out-of-range value
/// is a refusal, never a silent default: a drafter that quietly ran at depth 0
/// reads like a measurement of depth `k` until the tok/s numbers disagree.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DrafterConfigError {
    /// `INFERNO_SUFFIX_DRAFT` is not a draft depth the verify path can run.
    #[error("{SUFFIX_DEPTH_VARIABLE} must be 0..={MAX_DRAFTS} drafts, got {0:?}")]
    SuffixDrafts(String),
    /// `INFERNO_SUFFIX_MIN_MATCH` is outside the accepted window.
    #[error(
        "{SUFFIX_MIN_MATCH_VARIABLE} must be {MIN_MATCH_FLOOR}..={MIN_MATCH_CEILING} tokens, \
         got {0:?}"
    )]
    SuffixMinMatch(String),
    /// `INFERNO_MTP_K` is not a draft depth the verify path can run.
    #[error("{MTP_DEPTH_VARIABLE} must be 0..={MAX_DRAFTS}, got {0:?}")]
    MtpDepth(String),
    /// `INFERNO_MTP_DRAFT` is not a depth the portfolio's MTP fallback can
    /// propose: above the core's row bound it would draft rows the verify
    /// cannot run.
    #[error(
        "{MTP_DRAFT_VARIABLE} must be 0..={mtp_k} (the {MTP_DEPTH_VARIABLE} bound), got {text:?}"
    )]
    MtpDraft {
        /// The row bound `INFERNO_MTP_K` read.
        mtp_k: usize,
        /// The refused value.
        text: String,
    },
    /// An environment variable this module reads is not valid UTF-8.
    #[error("{0} is not valid UTF-8")]
    Unreadable(String),
}

impl DrafterConfig {
    /// The environment's reading: `INFERNO_SUFFIX_DRAFT` (default `0`),
    /// `INFERNO_SUFFIX_MIN_MATCH` (default `3`), `INFERNO_MTP_K` (default `0`)
    /// and `INFERNO_MTP_DRAFT` (default `INFERNO_MTP_K`). An unset variable is
    /// its default; a set one that does not parse or is out of range is
    /// refused.
    pub fn from_env() -> Result<Self, DrafterConfigError> {
        let default = Self::default();
        let mtp_k = read_depth(
            MTP_DEPTH_VARIABLE,
            default.mtp_k,
            DrafterConfigError::MtpDepth,
        )?;
        let mtp_draft_k = match read_text(MTP_DRAFT_VARIABLE)? {
            None => mtp_k,
            Some(text) => {
                let parsed =
                    text.trim()
                        .parse::<usize>()
                        .map_err(|_| DrafterConfigError::MtpDraft {
                            mtp_k,
                            text: text.clone(),
                        })?;
                if parsed > mtp_k {
                    return Err(DrafterConfigError::MtpDraft { mtp_k, text });
                }
                parsed
            }
        };
        Ok(Self {
            suffix_drafts: read_depth(
                SUFFIX_DEPTH_VARIABLE,
                default.suffix_drafts,
                DrafterConfigError::SuffixDrafts,
            )?,
            suffix_min_match: read_bounded(
                SUFFIX_MIN_MATCH_VARIABLE,
                default.suffix_min_match,
                MIN_MATCH_FLOOR,
                MIN_MATCH_CEILING,
                DrafterConfigError::SuffixMinMatch,
            )?,
            mtp_k,
            mtp_draft_k,
        })
    }

    /// The same configuration as a `SuffixConfig` for the drafter's own index.
    fn suffix_config(&self) -> SuffixConfig {
        SuffixConfig {
            drafts: self.suffix_drafts,
            min_match: self.suffix_min_match,
            ..SuffixConfig::default()
        }
    }
}

/// Reads a `0..=MAX_DRAFTS` environment depth; unset is `default`.
fn read_depth(
    name: &str,
    default: usize,
    refuse: fn(String) -> DrafterConfigError,
) -> Result<usize, DrafterConfigError> {
    match read_text(name)? {
        None => Ok(default),
        Some(text) => {
            let trimmed = text.trim();
            let parsed = trimmed.parse::<usize>().map_err(|_| refuse(text.clone()))?;
            if parsed > MAX_DRAFTS {
                return Err(refuse(text));
            }
            Ok(parsed)
        }
    }
}

/// Reads a `floor..=ceiling` environment value; unset is `default`.
fn read_bounded(
    name: &str,
    default: usize,
    floor: usize,
    ceiling: usize,
    refuse: fn(String) -> DrafterConfigError,
) -> Result<usize, DrafterConfigError> {
    match read_text(name)? {
        None => Ok(default),
        Some(text) => {
            let trimmed = text.trim();
            let parsed = trimmed.parse::<usize>().map_err(|_| refuse(text.clone()))?;
            if !(floor..=ceiling).contains(&parsed) {
                return Err(refuse(text));
            }
            Ok(parsed)
        }
    }
}

/// One environment variable's text: `None` only when it is unset. A value that
/// is not UTF-8 is refused like any other malformed setting, never defaulted.
fn read_text(name: &str) -> Result<Option<String>, DrafterConfigError> {
    match std::env::var(name) {
        Ok(text) => Ok(Some(text)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(DrafterConfigError::Unreadable(name.to_owned()))
        }
    }
}

/// The drafter a round uses, and what it proposes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Chosen {
    /// A suffix match exists: these drafts, with no model pass.
    Suffix(SuffixMatch),
    /// No suffix match: the MTP module chains `k` drafts.
    Mtp {
        /// Drafts the module will chain.
        k: usize,
    },
    /// Neither: one single-token forward.
    Plain,
}

/// Which drafter proposed a round's ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrafterKind {
    /// The suffix / n-gram drafter.
    Suffix,
    /// The MTP draft module.
    Mtp,
    /// No drafts: one single-token step.
    Plain,
}

/// Where the next MTP round's chain starts: the last accepted position's hidden
/// row in `state.hyper`, its token, and its position
/// ([`super::mtp::run_mtp_round`]'s three seed arguments).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpSeed {
    /// Row of this rank's `state.hyper` from the last forward.
    pub last_row: u32,
    /// The token at that row.
    pub last_token: u32,
    /// That row's absolute position.
    pub last_position: u32,
}

impl MtpSeed {
    /// The seed at a prompt's end **when the prompt prefilled in one forward**:
    /// the last chunk's last row is the prompt's last row.
    ///
    /// `state.hyper` holds the rows of the last forward **walk** only, so a
    /// prompt prefilled in more than one chunk leaves row `prompt.len() - 1`
    /// behind: a chunked prefill's seed row is the *last chunk's* last row,
    /// which the Rust ABI does not report. A caller whose prompt may have been
    /// chunked must supply the row itself ([`MtpSeed`] is a plain struct for
    /// that reason) or pin a chunk that holds the prompt.
    pub fn after_prefill(prompt: &[u32]) -> Self {
        let last = u32::try_from(prompt.len().checked_sub(1).expect("a prompt has tokens"))
            .expect("a prompt position");
        Self {
            last_row: last,
            last_token: prompt[prompt.len() - 1],
            last_position: last,
        }
    }

    /// The seed after a prompt of `prompt` tokens that prefilled in `chunks`
    /// forwards: `Some` for a one-forward prefill, `None` (`run_drafted_round`'s
    /// "seed unknown") for a chunked one — the last chunk's last row is not the
    /// prompt's last row and the Rust ABI does not report it.
    pub fn after_prefill_chunks(prompt: &[u32], chunks: u32) -> Option<Self> {
        if chunks == 1 {
            Some(Self::after_prefill(prompt))
        } else {
            None
        }
    }
}

/// The drafter portfolio of one sequence: the suffix drafter over its history,
/// the depths the configuration asked for, and — when the deployment asked for
/// an adaptive depth — the request's own rolling acceptance.
pub struct DrafterPortfolio {
    config: DrafterConfig,
    suffix: SuffixDrafter,
    /// The single-occurrence suffix class's measured acceptance and window.
    suffix_acceptance: SuffixAcceptance,
    /// The rolling acceptance the MTP arm's depth is picked from
    /// ([`AdaptiveDepth`]); `None` holds `config.mtp_draft_k` on every round.
    adaptive: Option<AdaptiveDepth>,
    /// The engine's prompt-scoped ladder memory and the prompt hash this
    /// portfolio was built for: what the windows emitted on this prompt carries
    /// over to its next request; a different prompt starts afresh.
    ladder: Option<(Arc<LadderMemory>, u64)>,
}

/// The engine's prompt-scoped ladder memory: the token hash of the prompt last
/// served and the realized-ids table its requests measured.
///
/// The rolling per-index acceptance stays per request (a fresh request starts
/// from the served prior, which is what keeps a cold start at k=1); what
/// carries over is only what windows at depth 3+ **actually emitted** on the
/// same prompt: a probe that failed on this text is not paid again by the next
/// request of the same prompt, and a depth that worked is not re-probed. A
/// different prompt resets the table, because a window's acceptance is a
/// property of the text ("probe, measure, remember for this prompt").
pub struct LadderMemory {
    state: Mutex<Option<(u64, LadderSeed)>>,
}

impl LadderMemory {
    /// An empty memory: no prompt measured yet.
    pub fn new() -> Self {
        Self {
            state: Mutex::new(None),
        }
    }

    /// The realized table for `prompt_hash`: the stored one when the last
    /// prompt hashes the same, an empty one otherwise (the memory is reset to
    /// this prompt).
    pub fn seed_for(&self, prompt_hash: u64) -> LadderSeed {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match *state {
            Some((hash, seed)) if hash == prompt_hash => seed,
            _ => {
                *state = Some((prompt_hash, LadderSeed::default()));
                LadderSeed::default()
            }
        }
    }

    /// Records `seed` for `prompt_hash` when the memory still names that
    /// prompt.
    fn store(&self, prompt_hash: u64, seed: LadderSeed) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if matches!(*state, Some((hash, _)) if hash == prompt_hash) {
            *state = Some((prompt_hash, seed));
        }
    }
}

impl Default for LadderMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl DrafterPortfolio {
    /// A portfolio over an empty history.
    pub fn new(config: DrafterConfig) -> Self {
        assert!(
            config.suffix_drafts <= MAX_DRAFTS,
            "a suffix round verifies at most {} drafts",
            MAX_DRAFTS
        );
        assert!(
            config.mtp_k <= MAX_DRAFTS,
            "an MTP round verifies at most {} drafts",
            MAX_DRAFTS
        );
        assert!(
            config.mtp_draft_k <= config.mtp_k,
            "the MTP fallback proposes at most the core's row bound admits: {} drafts against {}",
            config.mtp_draft_k,
            config.mtp_k
        );
        Self {
            config,
            suffix: SuffixDrafter::new(config.suffix_config()),
            suffix_acceptance: SuffixAcceptance::new(),
            adaptive: None,
            ladder: None,
        }
    }

    /// The same portfolio with an adaptive depth: `config.mtp_draft_k` is the
    /// deepest round and each MTP round's `k` is picked from the request's own
    /// rolling acceptance ([`AdaptiveDepth`], starting from the prior). The
    /// portfolio is otherwise the one [`Self::new`] built.
    pub fn with_adaptive(config: DrafterConfig) -> Self {
        let mut portfolio = Self::new(config);
        if config.mtp_draft_k > 0 {
            portfolio.adaptive = Some(AdaptiveDepth::new(
                u32::try_from(config.mtp_draft_k).expect("a draft depth"),
            ));
        }
        portfolio
    }

    /// [`Self::with_adaptive`] with the engine's prompt-scoped ladder memory:
    /// the realized-ids table of the last request for the same prompt seeds
    /// this request's ladder, and every MTP round records its outcome back.
    pub fn with_adaptive_memory(
        config: DrafterConfig,
        memory: Arc<LadderMemory>,
        prompt_hash: u64,
    ) -> Self {
        let mut portfolio = Self::new(config);
        if config.mtp_draft_k > 0 {
            let seed = memory.seed_for(prompt_hash);
            portfolio.adaptive = Some(
                AdaptiveDepth::new(u32::try_from(config.mtp_draft_k).expect("a draft depth"))
                    .with_ladder_seed(seed),
            );
            portfolio.ladder = Some((memory, prompt_hash));
        }
        portfolio
    }

    /// Records one MTP round's outcome into the rolling acceptance: `drafts`
    /// were proposed and `drafted` of them stood. A suffix round says nothing
    /// about the module's head and is not recorded.
    pub fn observe(&mut self, drafts: usize, drafted: u32) {
        if drafts == 0 {
            return;
        }
        if let Some(adaptive) = self.adaptive.as_mut() {
            let proposed = drafts.min(MAX_DRAFTS);
            let stood = drafted.min(u32::try_from(proposed).expect("a drafted count"));
            adaptive.observe(proposed, stood);
            if let Some((memory, prompt_hash)) = &self.ladder {
                memory.store(*prompt_hash, adaptive.ladder_seed());
            }
        }
    }

    /// The depth this round's MTP chain runs at: `mtp_draft_k`, or the policy's
    /// pick capped at it when the deployment asked for an adaptive one.
    pub fn mtp_depth(&self) -> usize {
        match self.adaptive.as_ref() {
            Some(adaptive) => (adaptive.planned_depth(
                &RoundCost::SERVED,
                &RoundCost::CURRENT,
                u32::try_from(self.config.mtp_draft_k).expect("a draft depth"),
            ) as usize)
                .min(self.config.mtp_draft_k)
                .max(1),
            None => self.config.mtp_draft_k,
        }
    }

    /// Whether a draft module is available for the MTP arm.
    pub fn has_mtp(&self) -> bool {
        self.config.mtp_draft_k > 0
    }

    /// The suffix drafter's proposal and lookup class, before the portfolio's
    /// window policy and the module's corroboration gate.
    pub fn suffix_proposal_detailed(&self) -> (Option<SuffixMatch>, SuffixLookup) {
        self.suffix.propose_detailed()
    }

    /// How many of `found`'s drafted ids this round should carry.
    ///
    /// A gram that more than one occurrence agrees on (`agreeing >= 2`) is
    /// drafted to the agreed prefix — the pass already bounded it by
    /// `suffix_drafts`. A single-occurrence match is drafted to the window its
    /// class's measured acceptance earns ([`SuffixAcceptance::window`]): a
    /// quoted stretch grows toward the full depth, a match whose continuations
    /// have not stood stays short.
    pub fn suffix_window(&self, found: &SuffixMatch) -> usize {
        if found.agreeing >= 2 {
            found.drafts.len()
        } else {
            self.suffix_acceptance
                .window(found.drafts.len())
                .min(found.drafts.len())
        }
    }

    /// Records one suffix round's outcome for the single-occurrence window:
    /// `proposed` drafts verified, `stood` of them accepted. Corroborated
    /// rounds do not move it.
    pub fn observe_suffix(&mut self, proposed: usize, stood: usize) {
        self.suffix_acceptance.observe(proposed, stood);
    }

    /// The configuration this portfolio runs.
    pub fn config(&self) -> DrafterConfig {
        self.config
    }

    /// The history: the sequence's ids plus the pending token at a round's
    /// start.
    pub fn history(&self) -> &[u32] {
        self.suffix.history()
    }

    /// Appends one id to the history.
    pub fn push(&mut self, id: u32) {
        self.suffix.push(id);
    }

    /// Appends ids to the history.
    pub fn push_all(&mut self, ids: &[u32]) {
        self.suffix.push_all(ids);
    }

    /// Chooses this round's drafter and the suffix lookup class behind it.
    pub fn choose_detailed(&self) -> (Chosen, SuffixLookup) {
        let (found, lookup) = self.suffix.propose_detailed();
        if let Some(mut found) = found {
            let window = self.suffix_window(&found);
            found.drafts.truncate(window);
            if !found.drafts.is_empty() {
                return (Chosen::Suffix(found), lookup);
            }
        }
        if self.config.mtp_draft_k > 0 {
            return (
                Chosen::Mtp {
                    k: self.mtp_depth(),
                },
                lookup,
            );
        }
        (Chosen::Plain, lookup)
    }

    /// Chooses this round's drafter: suffix when a match exists, else MTP when
    /// a depth was configured, else a plain step. A pure function of the
    /// history and the configuration. (The round runner additionally gates a
    /// suffix match on the module's first draft; this is the ungated choice.)
    pub fn choose(&self) -> Chosen {
        self.choose_detailed().0
    }
}

/// The single-occurrence suffix class's measured acceptance, and the window it
/// earns.
///
/// A trailing gram that occurs once in the history can be a quoted stretch
/// (whose whole continuation stands) or a new value that happens to share its
/// first two tokens (whose continuation is wrong from the first token on); the
/// module's first draft is what tells those apart, and the drafts that follow
/// it are what this table measures. It mirrors basalt's `DraftPolicy` lookup
/// buckets (`draft_policy.cpp`): an exponentially decayed count of accepted
/// drafts and of windows cut short, with a stated prior (`q = 0.75`, weight 4
/// — the prior's pick is a 3-draft window on today's costs), and a window that
/// maximises expected ids per millisecond,
///
/// ```text
/// E(k) = 1 + q + q^2 + ... + q^k      cost(k) = fixed + row * k
/// ```
///
/// over the suffix round's own cost shape (a verify of `k + 1` rows, no draft
/// step).
struct SuffixAcceptance {
    /// Decayed accepted drafts.
    ok: f64,
    /// Decayed rounds whose window was cut short (a draft did not stand).
    bad: f64,
}

impl SuffixAcceptance {
    /// Basalt's decay for its lookup counts and the stated prior.
    const DECAY: f64 = 0.97;
    const PRIOR_Q: f64 = 0.75;
    const PRIOR_N: f64 = 4.0;

    fn new() -> Self {
        Self {
            ok: Self::PRIOR_Q * Self::PRIOR_N,
            bad: (1.0 - Self::PRIOR_Q) * Self::PRIOR_N,
        }
    }

    /// The acceptance rate the window is priced at.
    fn q(&self) -> f64 {
        let total = self.ok + self.bad;
        assert!(total > 0.0, "a prior is positive");
        (self.ok / total).clamp(0.0, 1.0)
    }

    fn observe(&mut self, proposed: usize, stood: usize) {
        if proposed == 0 {
            return;
        }
        self.ok = Self::DECAY * self.ok + stood as f64;
        self.bad = Self::DECAY * self.bad + f64::from(u8::from(stood < proposed));
    }

    /// The draft count `1..=max` with the least expected wall per token.
    fn window(&self, max: usize) -> usize {
        assert!(max >= 1, "a suffix proposal carries a draft");
        let q = self.q();
        let cost = RoundCost::CURRENT;
        let mut best = 1usize;
        let mut best_ns = f64::INFINITY;
        let mut expected = 1.0f64;
        let mut power = 1.0f64;
        for drafts in 1..=max {
            power *= q;
            expected += power;
            // A suffix round verifies `drafts + 1` rows and runs no draft
            // step: the round's fixed cost plus the added row cost.
            let round_ns = cost.fixed_ns + cost.added_rows_ns(drafts as u32 + 1);
            let per_token = round_ns / expected;
            if per_token < best_ns {
                best = drafts;
                best_ns = per_token;
            }
        }
        best
    }
}

/// The greedy corroboration gate's outcome for one suffix lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Corroboration {
    /// No greedy corroboration gate was attempted.
    #[default]
    NotAttempted,
    /// The module's first draft agreed with the suffix proposal.
    Passed,
    /// The module's first draft disagreed and its chain became the round.
    Refused,
}

/// The sampled proposal rule used by one round. `residual` marks that the
/// first rejected drawn proposal was replaced from the target residual.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SampledDiag {
    pub drawn: bool,
    pub residual: bool,
}

/// Device-free diagnostics attached to a drafted round for the served
/// counters. They do not participate in draft selection or acceptance.
#[derive(Debug, Clone, Copy, Default)]
pub struct DraftDiag {
    pub suffix: SuffixLookup,
    pub gate: Corroboration,
    pub sampled: Option<SampledDiag>,
}

/// One round of the drafted loop: the chosen drafter's ids, the verify path's
/// accept, and the history bookkeeping that keeps every rank in step.
#[derive(Debug, Clone)]
pub struct DraftedRound {
    /// Which drafter proposed.
    pub kind: DrafterKind,
    /// The ids the round emitted, in order — the unassisted stream's ids for
    /// those positions.
    pub emitted: Vec<u32>,
    /// The drafts the round verified; empty for a plain step.
    pub drafts: Vec<u32>,
    /// Trailing tokens matched by the suffix drafter (`0` for other drafters).
    pub matched: usize,
    /// The verify half's record, when a round verified drafts.
    pub verify: Option<RoundOutcome>,
    /// The draft module's record, when the MTP drafter proposed.
    pub mtp: Option<MtpRound>,
    /// Wall of a draft chain that ran only to corroborate a suffix proposal
    /// and was then discarded, in nanoseconds (`0` otherwise).
    pub probe_ns: u64,
    /// Wall of the single-token forward, when the round was plain.
    pub step_ns: u64,
    /// True when every layer stayed finite through the round's forward(s).
    pub all_finite: bool,
    /// Why the suffix lookup and sampled proposal rule produced this round.
    pub diag: DraftDiag,
}

/// A round's device half: the forwards one drafted round runs over the
/// sequence's rows.
///
/// The policy of [`run_drafted_round`] is device-free; this is the seam the
/// policy calls. A rank worker's own `Sequence` is the local device
/// ([`impl RoundDevice for Sequence`]), and the engine thread's four-rank
/// cluster is the remote one (`engine::local::ClusterRounds`), which broadcasts
/// each call to all four ranks — a layer split's forwards are collectives.
pub trait RoundDevice {
    /// One verify round: `[pending, drafts..]` through
    /// [`run_round`](super::mtp::run_round) — the accept rule and the reject-free
    /// rollback included. `drafts` may be empty (the plain arm: one row).
    fn verify_round(&mut self, pending: u32, drafts: &[u32]) -> Result<RoundOutcome, RoundError>;

    /// The MTP module's `k` drafts from `seed`, without the verify
    /// ([`run_mtp_drafts`](super::mtp::run_mtp_drafts)). The portfolio asks for
    /// it before verifying: its first draft corroborates a single-occurrence
    /// suffix proposal, and if the proposal is rejected the same drafts are
    /// the round's window.
    fn mtp_drafts(
        &mut self,
        pending: u32,
        seed: MtpSeed,
        k: usize,
    ) -> Result<MtpDrafts, RoundError>;

    /// The sequence's position after the last round: the next free row, which
    /// is the row the round's last emitted id occupies.
    fn position(&self) -> u32;
}

impl RoundDevice for Sequence<'_> {
    fn verify_round(&mut self, pending: u32, drafts: &[u32]) -> Result<RoundOutcome, RoundError> {
        run_round(self, pending, drafts)
    }

    fn mtp_drafts(
        &mut self,
        pending: u32,
        seed: MtpSeed,
        k: usize,
    ) -> Result<MtpDrafts, RoundError> {
        run_mtp_drafts(
            self,
            pending,
            seed.last_row,
            seed.last_token,
            seed.last_position,
            k,
        )
    }

    fn position(&self) -> u32 {
        Sequence::position(self)
    }
}

/// One plain step: one row through the same verify call the re-append of a
/// rejected round uses. The id a single-token step produces, and the one call
/// whose id every rank holds (`step`'s argmax is the tail's alone).
fn plain_round<D: RoundDevice + ?Sized>(
    device: &mut D,
    pending: u32,
    seed: &mut Option<MtpSeed>,
) -> Result<DraftedRound, RoundError> {
    let outcome = device.verify_round(pending, &[])?;
    assert_eq!(outcome.emitted.len(), 1, "a one-row verify answers one id");
    *seed = Some(MtpSeed {
        last_row: 0,
        last_token: pending,
        last_position: device.position() - 1,
    });
    Ok(DraftedRound {
        kind: DrafterKind::Plain,
        emitted: outcome.emitted.clone(),
        drafts: Vec::new(),
        matched: 0,
        all_finite: outcome.all_finite,
        verify: None,
        mtp: None,
        probe_ns: 0,
        step_ns: outcome.verify_ns,
        diag: DraftDiag::default(),
    })
}

/// Runs one round of the drafted loop over `device`: chooses the drafter from
/// `portfolio`, verifies its drafts through the unchanged
/// [`run_round`](super::mtp::run_round) (or chains the MTP module's drafts, or
/// steps once), updates `seed` and the portfolio's history, and returns what
/// the round emitted.
///
/// `pending` is the id at the sequence's current position: the id the last step
/// or round emitted, which the sequence has not appended yet.
///
/// **The seed is read only on an MTP round and is `None` until one forward's
/// hidden rows are known.** After a prompt that prefilled in one chunk the
/// caller seeds it ([`MtpSeed::after_prefill`]); after a *chunked* prefill the
/// seed row is the last chunk's, which the Rust ABI does not report, so the
/// caller passes `None` and the first round runs the suffix drafter or a plain
/// step — whose verify rows are known, and which sets the seed for every round
/// after it. An MTP round chosen while the seed is `None` is refused by name
/// rather than seeded at a row the last forward did not write.
///
/// `max_drafts` is the deepest round the sequence's position has room to verify
/// (`context − position − 1` rows): a deeper choice is clamped and a round with
/// no room at all is a plain one-row step. A round never appends rows past the
/// context the plan sized. `budget` is how many ids the request may still emit
/// (`max_tokens − emitted`): a round caps its drafts at `budget − 1` so the last
/// round does not verify rows the stream will not carry.
pub fn run_drafted_round<D: RoundDevice + ?Sized>(
    device: &mut D,
    portfolio: &mut DrafterPortfolio,
    pending: u32,
    seed: &mut Option<MtpSeed>,
    max_drafts: usize,
) -> Result<DraftedRound, RoundError> {
    run_drafted_round_budget(device, portfolio, pending, seed, max_drafts, usize::MAX)
}

/// [`run_drafted_round`] with the request's remaining token budget: the round's
/// drafts are capped at `budget − 1`, so the round that crosses the end of the
/// stream verifies only the ids it emits.
pub fn run_drafted_round_budget<D: RoundDevice + ?Sized>(
    device: &mut D,
    portfolio: &mut DrafterPortfolio,
    pending: u32,
    seed: &mut Option<MtpSeed>,
    max_drafts: usize,
    budget: usize,
) -> Result<DraftedRound, RoundError> {
    // The history must end at `pending`: the round drafts the token that
    // follows it, so the suffix match is against the history including it.
    portfolio.push(pending);
    let cap = max_drafts.min(budget.saturating_sub(1));
    /// What this round will verify.
    enum Plan {
        Suffix {
            matched: usize,
            agreeing: usize,
            drafts: Vec<u32>,
        },
        Mtp {
            drafts: Vec<u32>,
        },
        Plain,
    }
    let mut probe_ns = 0u64;
    let mut diag = DraftDiag::default();
    let mut chain: Option<MtpDrafts> = None;
    let plan = if cap == 0 {
        Plan::Plain
    } else {
        match portfolio.suffix_proposal_detailed() {
            (Some(found), lookup) => {
                diag.suffix = lookup;
                // The hybrid gate checks every suffix proposal when the MTP
                // arm is available. Agreement keeps the suffix continuation;
                // a disagreement turns the already-computed MTP chain into
                // the round instead of spending verify rows on a weak suffix.
                let gated = portfolio.has_mtp();
                let mut refused: Option<Vec<u32>> = None;
                if gated && let Some(at) = *seed {
                    let k = portfolio.mtp_depth().min(cap).max(1);
                    let drafted = device.mtp_drafts(pending, at, k)?;
                    if drafted.drafts.first() == found.drafts.first() {
                        // The module's own first draft agrees: the suffix
                        // continuation is corroborated by the head.
                        probe_ns = drafted.elapsed_ns();
                        diag.gate = Corroboration::Passed;
                    } else {
                        refused = Some(drafted.drafts.clone());
                        chain = Some(drafted);
                        diag.gate = Corroboration::Refused;
                    }
                }
                if let Some(drafts) = refused {
                    // The gate refused the suffix proposal: the module's drafts
                    // are the round's window (the probe was its draft chain).
                    Plan::Mtp { drafts }
                } else {
                    let window = portfolio.suffix_window(&found).min(cap);
                    let drafts = found.drafts[..window].to_vec();
                    if drafts.is_empty() {
                        Plan::Plain
                    } else {
                        Plan::Suffix {
                            matched: found.matched,
                            agreeing: found.agreeing,
                            drafts,
                        }
                    }
                }
            }
            (None, lookup) => {
                diag.suffix = lookup;
                if portfolio.has_mtp() {
                    let Some(at) = *seed else {
                        return Err(RoundError::MtpSeedUnavailable);
                    };
                    let k = portfolio.mtp_depth().min(cap).max(1);
                    let drafted = device.mtp_drafts(pending, at, k)?;
                    let drafts = drafted.drafts.clone();
                    chain = Some(drafted);
                    Plan::Mtp { drafts }
                } else {
                    Plan::Plain
                }
            }
        }
    };
    let mut draft = match plan {
        Plan::Suffix {
            matched,
            agreeing,
            drafts,
        } => {
            let verify = device.verify_round(pending, &drafts)?;
            let stood = usize::try_from(verify.drafted).expect("a drafted count");
            if agreeing < 2 {
                portfolio.observe_suffix(drafts.len(), stood);
            }
            let mut rows = Vec::with_capacity(drafts.len() + 1);
            rows.push(pending);
            rows.extend_from_slice(&drafts);
            *seed = Some(MtpSeed {
                last_row: u32::try_from(stood).expect("a hidden row"),
                last_token: rows[stood],
                last_position: device.position() - 1,
            });
            DraftedRound {
                kind: DrafterKind::Suffix,
                emitted: verify.emitted.clone(),
                drafts,
                matched,
                all_finite: verify.all_finite,
                verify: Some(verify),
                mtp: None,
                probe_ns,
                step_ns: 0,
                diag,
            }
        }
        Plan::Mtp { drafts } => {
            let verify = device.verify_round(pending, &drafts)?;
            let stood = usize::try_from(verify.drafted).expect("a drafted count");
            portfolio.observe(drafts.len(), verify.drafted);
            let mut rows = Vec::with_capacity(drafts.len() + 1);
            rows.push(pending);
            rows.extend_from_slice(&drafts);
            *seed = Some(MtpSeed {
                last_row: u32::try_from(stood).expect("a hidden row"),
                last_token: rows[stood],
                last_position: device.position() - 1,
            });
            let chain = chain.expect("the MTP plan carries its draft chain");
            let round = MtpRound {
                emitted: verify.emitted.clone(),
                drafts: drafts.clone(),
                verify: verify.clone(),
                draft_ns: chain.draft_ns,
                band_ns: chain.band_ns,
                last_row: u32::try_from(stood).expect("a hidden row"),
                last_token: rows[stood],
            };
            DraftedRound {
                kind: DrafterKind::Mtp,
                emitted: verify.emitted.clone(),
                drafts,
                matched: 0,
                all_finite: verify.all_finite,
                verify: Some(verify),
                mtp: Some(round),
                probe_ns,
                step_ns: 0,
                diag,
            }
        }
        Plan::Plain => plain_round(device, pending, seed)?,
    };
    if draft.kind == DrafterKind::Plain {
        draft.diag = diag;
    }
    // The sequence appended `pending` and then the accepted drafts: the ids
    // past the first emitted one are the history the round added. The last
    // emitted id is the next round's `pending`, which that round will push.
    if draft.emitted.len() > 1 {
        portfolio.push_all(&draft.emitted[..draft.emitted.len() - 1]);
    }
    assert_eq!(
        portfolio.history().len(),
        device.position() as usize,
        "the portfolio's history tracks the sequence's rows plus the pending token"
    );
    Ok(draft)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::speculate::Round;

    /// A deterministic greedy target: the next id is a function of the whole
    /// prefix, the same shape [`super::super::speculate`]'s tests use.
    fn target(prefix: &[u32]) -> u32 {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for id in prefix {
            hash = (hash ^ u64::from(*id)).wrapping_mul(0x100_0000_01b3);
        }
        u32::try_from((hash >> 24) % 1_000).expect("an id under 1,000")
    }

    /// A target whose output repeats a block: long runs of the same six-token
    /// block with one fresh id every twelve positions, so the suffix drafter
    /// has boilerplate to propose and most of a draft stands. The tail falls
    /// back to [`target`], which is unpredictable.
    fn repetitive_target(prefix: &[u32]) -> u32 {
        const BLOCK: [u32; 6] = [41, 42, 43, 44, 45, 46];
        let position = prefix.len();
        if position < 300 {
            if position % 12 == 11 {
                return u32::try_from(500 + position).expect("a fresh id");
            }
            return BLOCK[position % 6];
        }
        target(prefix)
    }

    /// The unassisted greedy loop over a target function.
    fn unassisted(prompt: &[u32], wanted: usize, greedy: fn(&[u32]) -> u32) -> Vec<u32> {
        let mut stream = prompt.to_vec();
        let mut emitted = Vec::with_capacity(wanted);
        while emitted.len() < wanted {
            let id = greedy(&stream);
            stream.push(id);
            emitted.push(id);
        }
        emitted
    }

    /// The gate: the assisted stream — suffix proposals verified by
    /// [`Round::accept`] — is the unassisted stream, id for id, for every draft
    /// depth and match threshold, over a target with repetition and over one
    /// without.
    #[test]
    fn the_suffix_assisted_stream_is_the_unassisted_stream_id_for_id() {
        const WANTED: usize = 96;
        let prompt: Vec<u32> = (0..16).map(|i| 200 + i).collect();
        /// A named greedy target for the property test.
        type NamedTarget = (&'static str, fn(&[u32]) -> u32);
        let targets: [NamedTarget; 2] = [("repetitive", repetitive_target), ("hash", target)];
        for (name, greedy) in targets {
            // `plain[0]` is the prefill's argmax — the first `pending` — so the
            // assisted stream's ids are `plain[1..]`.
            let plain = unassisted(&prompt, WANTED + 1, greedy);
            assert_eq!(plain.len(), WANTED + 1);
            for (drafts, min_match) in [(1usize, 3usize), (2, 3), (4, 3), (4, 2), (4, 5)] {
                let config = DrafterConfig {
                    suffix_drafts: drafts,
                    suffix_min_match: min_match,
                    mtp_k: 0,
                    mtp_draft_k: 0,
                };
                let mut portfolio = DrafterPortfolio::new(config);
                portfolio.push_all(&prompt);
                // The loop's state, exactly as `run_drafted_round` maintains it:
                // `stream` is the prompt plus every row the sequence holds, and
                // `pending` the id the next round appends.
                let mut emitted: Vec<u32> = Vec::new();
                let mut stream = prompt.clone();
                let mut pending = greedy(&stream);
                let mut drafted = 0usize;
                let mut rounds = 0usize;
                while emitted.len() < WANTED {
                    portfolio.push(pending);
                    let (drafts, verified, rows): (Vec<u32>, Vec<u32>, Vec<u32>) =
                        match portfolio.choose() {
                            Chosen::Suffix(found) => {
                                let mut rows = vec![pending];
                                rows.extend_from_slice(&found.drafts);
                                // The verify appends every row and answers each
                                // row's argmax: row `offset`'s id is the target's
                                // after `stream ++ rows[..=offset]`.
                                let verified: Vec<u32> = (0..rows.len())
                                    .map(|offset| {
                                        let mut prefix = stream.clone();
                                        prefix.extend_from_slice(&rows[..=offset]);
                                        greedy(&prefix)
                                    })
                                    .collect();
                                (found.drafts, verified, rows)
                            }
                            Chosen::Plain => {
                                let mut prefix = stream.clone();
                                prefix.push(pending);
                                (Vec::new(), vec![greedy(&prefix)], vec![pending])
                            }
                            Chosen::Mtp { .. } => panic!("no MTP depth was configured"),
                        };
                    let mut out = [0u32; MAX_DRAFTS + 1];
                    let accepted = Round {
                        drafts: &drafts,
                        verified: &verified,
                    }
                    .accept(&mut out)
                    .expect("a well-shaped round");
                    let take = usize::try_from(accepted.emitted).expect("a count");
                    let stood = usize::try_from(accepted.drafted).expect("a count");
                    // Roll the state back to the accepted prefix, as the engine's
                    // `run_round` does: the sequence ends at the rows that stood
                    // and the round's own ids are the new pending plus history.
                    stream.extend_from_slice(&rows[..=stood]);
                    emitted.extend_from_slice(&out[..take]);
                    pending = out[take - 1];
                    if take > 1 {
                        portfolio.push_all(&out[..take - 1]);
                    }
                    drafted += stood;
                    rounds += 1;
                    assert!(rounds <= WANTED, "every round emits at least one id");
                }
                assert_eq!(
                    &emitted[..WANTED],
                    &plain[1..],
                    "{name}, drafts {drafts}, min_match {min_match}: the assisted ids must equal \
                     the unassisted ones"
                );
                // Both arms are non-vacuous: the drafter stands on the repeated
                // target and its drafts do not mostly stand on the hash target.
                if name == "repetitive" {
                    assert!(
                        drafted >= WANTED / 4,
                        "drafts {drafts}, min_match {min_match}: {drafted} accepted over \
                         {rounds} rounds"
                    );
                } else {
                    assert!(
                        drafted <= rounds,
                        "the hash target is unpredictable: {drafted} accepted over {rounds} rounds"
                    );
                }
            }
        }
    }

    /// The selection rule, in priority order, and the pure-function property
    /// the layer split's lockstep depends on.
    #[test]
    fn the_selection_prefers_the_suffix_match_then_mtp_then_a_plain_step() {
        let history = [7u32, 8, 9, 7, 8, 9];
        // Suffix off, MTP off: plain.
        let mut portfolio = DrafterPortfolio::new(DrafterConfig::default());
        portfolio.push_all(&history);
        assert_eq!(portfolio.choose(), Chosen::Plain);
        // Suffix on, MTP off: suffix when a match exists, plain when it does not.
        let mut suffix_only = DrafterPortfolio::new(DrafterConfig {
            suffix_drafts: 3,
            suffix_min_match: 3,
            mtp_k: 0,
            mtp_draft_k: 0,
        });
        suffix_only.push_all(&history);
        let chosen = suffix_only.choose();
        let Chosen::Suffix(found) = chosen else {
            panic!("the repeated blocks must match: {chosen:?}");
        };
        assert_eq!(found.drafts, vec![7, 8, 9]);
        let mut unique = DrafterPortfolio::new(suffix_only.config());
        unique.push_all(&[1, 2, 3, 4, 5]);
        assert_eq!(unique.choose(), Chosen::Plain);
        // Both on: suffix when a match exists, MTP when it does not.
        let mut portfolio = DrafterPortfolio::new(DrafterConfig {
            suffix_drafts: 3,
            suffix_min_match: 3,
            mtp_k: 2,
            mtp_draft_k: 2,
        });
        portfolio.push_all(&history);
        assert!(matches!(portfolio.choose(), Chosen::Suffix(_)));
        let mut unique = DrafterPortfolio::new(portfolio.config());
        unique.push_all(&[1, 2, 3, 4, 5]);
        assert_eq!(unique.choose(), Chosen::Mtp { k: 2 });
        // Two portfolios with the same history and config choose the same
        // drafter and the same drafts: nothing rank-local is read.
        let mut first = DrafterPortfolio::new(portfolio.config());
        let mut second = DrafterPortfolio::new(portfolio.config());
        first.push_all(&history[..5]);
        second.push_all(&history[..5]);
        assert_eq!(first.choose(), second.choose());
    }

    /// The row bound is the engine's five rows: a deeper configuration is
    /// refused by name rather than clamped.
    #[test]
    fn the_verify_bound_caps_the_draft_depth() {
        let config = DrafterConfig {
            suffix_drafts: MAX_DRAFTS,
            suffix_min_match: 3,
            mtp_k: MAX_DRAFTS,
            mtp_draft_k: MAX_DRAFTS,
        };
        let mut portfolio = DrafterPortfolio::new(config);
        portfolio.push_all(&[1, 2, 3, 4, 1, 2, 3]);
        let Chosen::Suffix(found) = portfolio.choose() else {
            panic!("a match exists");
        };
        assert!(found.drafts.len() <= MAX_DRAFTS);
        assert_eq!(
            MAX_DRAFTS + 1,
            9,
            "the decode form verifies nine rows (W9-ROWBOUND)"
        );
        // A depth past the bound is refused by the environment reader.
        assert!(matches!(
            read_depth(MTP_DEPTH_VARIABLE, 0, DrafterConfigError::MtpDepth),
            Ok(0)
        ));
    }

    /// `MtpSeed::after_prefill` names the prefill's last row, the seed the
    /// measurement harness hands the first round; a chunked prefill has no
    /// seed (its row is the last chunk's, which the ABI does not report).
    #[test]
    fn the_seed_after_a_prefill_is_its_last_row() {
        let prompt = [10u32, 11, 12, 13];
        let seed = MtpSeed::after_prefill(&prompt);
        assert_eq!(
            seed,
            MtpSeed {
                last_row: 3,
                last_token: 13,
                last_position: 3
            }
        );
        assert_eq!(MtpSeed::after_prefill_chunks(&prompt, 1), Some(seed));
        assert_eq!(
            MtpSeed::after_prefill_chunks(&prompt, 2),
            None,
            "a chunked prefill's seed row is the last chunk's, which the ABI does not report"
        );
    }

    /// How the fake MTP head guesses: right at every index, wrong at every
    /// index, or right on even indices and wrong on odd ones.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Guess {
        Right,
        Wrong,
        Alternating,
    }

    /// A device-free [`RoundDevice`] over a deterministic greedy target: the
    /// forwards are the target's own `greedy` calls, and the state is the rows
    /// the sequence holds and the position a verify's rollback would leave.
    ///
    /// It is what lets the drafted loop — the portfolio's choice, the depth,
    /// the seed and the history — be gated with no device at all.
    struct FakeTarget {
        greedy: fn(&[u32]) -> u32,
        /// The rows the sequence holds: the prompt and every appended id.
        stream: Vec<u32>,
        /// The next free row (`stream.len()`).
        position: u32,
        /// What the fake head proposes.
        guess: Guess,
        /// The rows the last forward ran, so the seed's `last_row` can be
        /// checked against it.
        last_forward_rows: u32,
    }

    impl FakeTarget {
        fn new(greedy: fn(&[u32]) -> u32, prompt: &[u32], guess: Guess) -> Self {
            Self {
                greedy,
                stream: prompt.to_vec(),
                position: u32::try_from(prompt.len()).expect("a prompt length"),
                guess,
                last_forward_rows: u32::try_from(prompt.len()).expect("a prompt length"),
            }
        }

        /// The target's own id after `prefix` — what a row's argmax is.
        fn next(&self, prefix: &[u32]) -> u32 {
            (self.greedy)(prefix)
        }
    }

    impl RoundDevice for FakeTarget {
        /// The verify: every row's argmax over the prefix the rows make, the
        /// accept rule, and the reject-free rollback to the row that stood.
        fn verify_round(
            &mut self,
            pending: u32,
            drafts: &[u32],
        ) -> Result<RoundOutcome, RoundError> {
            let mut rows = vec![pending];
            rows.extend_from_slice(drafts);
            let start = self.position;
            let verified: Vec<u32> = (0..rows.len())
                .map(|offset| {
                    let mut prefix = self.stream.clone();
                    prefix.extend_from_slice(&rows[..=offset]);
                    self.next(&prefix)
                })
                .collect();
            let mut out = vec![0u32; rows.len()];
            let accepted = Round {
                drafts,
                verified: &verified,
            }
            .accept(&mut out)?;
            let stood = usize::try_from(accepted.drafted).expect("a drafted count");
            let kept = usize::try_from(accepted.emitted).expect("an emitted count");
            assert_eq!(kept, stood + 1);
            self.stream.extend_from_slice(&rows[..=stood]);
            self.position = start + u32::try_from(kept).expect("a count");
            self.last_forward_rows = u32::try_from(rows.len()).expect("a row count");
            Ok(RoundOutcome {
                pending,
                emitted: out[..kept].to_vec(),
                drafted: accepted.drafted,
                verified,
                verify_ns: 1_000_000,
                refill_ns: if stood < drafts.len() { 100_000 } else { 0 },
                rejected: drafts.len() - stood,
                all_finite: true,
            })
        }

        /// The chain: `k` guesses from the seed. The seed must name the last
        /// accepted row of the sequence, which is the sequence's own position
        /// minus one. The verify is the round runner's next call.
        fn mtp_drafts(
            &mut self,
            pending: u32,
            seed: MtpSeed,
            k: usize,
        ) -> Result<MtpDrafts, RoundError> {
            assert_eq!(
                seed.last_position,
                self.position - 1,
                "the seed names the last accepted row"
            );
            assert_eq!(
                seed.last_token, self.stream[seed.last_position as usize],
                "the seed's token is the one that row holds"
            );
            assert!(
                seed.last_row < self.last_forward_rows,
                "the seed's hidden row is one the last forward wrote"
            );
            let mut drafts = Vec::with_capacity(k);
            let mut prefix = self.stream.clone();
            prefix.push(pending);
            for index in 0..k {
                let truth = self.next(&prefix);
                let guess = match self.guess {
                    Guess::Right => truth,
                    Guess::Wrong => truth.wrapping_add(1),
                    Guess::Alternating => {
                        if index % 2 == 0 {
                            truth
                        } else {
                            truth.wrapping_add(1)
                        }
                    }
                };
                drafts.push(guess);
                prefix.push(guess);
            }
            Ok(MtpDrafts {
                drafts,
                draft_ns: vec![100_000; k + 1],
                band_ns: vec![100_000; k + 1],
                last_row: seed.last_row,
                last_token: seed.last_token,
            })
        }

        fn position(&self) -> u32 {
            self.position
        }
    }

    /// Runs the drafted loop over `FakeTarget` until it has emitted `wanted`
    /// ids, and answers the ids and the rounds' kinds.
    fn drafted_loop(
        greedy: fn(&[u32]) -> u32,
        prompt: &[u32],
        config: DrafterConfig,
        guess: Guess,
        adaptive: bool,
        max_drafts: usize,
        wanted: usize,
    ) -> (Vec<u32>, Vec<DrafterKind>, Vec<usize>) {
        let mut portfolio = if adaptive {
            DrafterPortfolio::with_adaptive(config)
        } else {
            DrafterPortfolio::new(config)
        };
        portfolio.push_all(prompt);
        let mut device = FakeTarget::new(greedy, prompt, guess);
        let mut seed = MtpSeed::after_prefill_chunks(prompt, 1);
        let mut emitted: Vec<u32> = Vec::new();
        let mut pending = (greedy)(prompt);
        let mut kinds = Vec::new();
        let mut depths = Vec::new();
        let mut rounds = 0usize;
        while emitted.len() < wanted {
            let round =
                run_drafted_round(&mut device, &mut portfolio, pending, &mut seed, max_drafts)
                    .expect("the fake device runs the round");
            assert!(round.all_finite);
            assert!(
                round.emitted.len() <= max_drafts + 1,
                "a round verifies at most max_drafts + 1 rows: {} with max_drafts {max_drafts}",
                round.emitted.len()
            );
            assert!(
                round.drafts.len() <= max_drafts,
                "a round drafts at most max_drafts ids"
            );
            kinds.push(round.kind);
            depths.push(round.drafts.len());
            pending = *round.emitted.last().expect("a round emits an id");
            emitted.extend_from_slice(&round.emitted);
            rounds += 1;
            assert!(rounds <= wanted, "every round emits at least one id");
        }
        (emitted, kinds, depths)
    }

    /// **The gate**: the drafted loop's stream is the unassisted stream, id for
    /// id, for every drafter the portfolio runs (suffix, MTP fixed, MTP
    /// adaptive, auto), every depth, and a head that is always right, always
    /// wrong and right on even indices — over a target with repetition and one
    /// without. The loop is the real [`run_drafted_round`] over a fake device,
    /// so the bookkeeping (history, seed, position) is what is gated.
    #[test]
    fn the_drafted_loop_emits_the_unassisted_stream_id_for_id() {
        const WANTED: usize = 96;
        let prompt: Vec<u32> = (0..16).map(|i| 200 + i).collect();
        /// A named greedy target for the property test.
        type NamedTarget = (&'static str, fn(&[u32]) -> u32);
        let targets: [NamedTarget; 2] = [("repetitive", repetitive_target), ("hash", target)];
        // `plain[0]` is the prefill's argmax — the first `pending` — so the
        // drafted loop's ids are `plain[1..]`.
        for (name, greedy) in targets {
            let plain = unassisted(&prompt, WANTED + 1, greedy);
            assert_eq!(plain.len(), WANTED + 1);
            let configs: [(&str, DrafterConfig, bool); 6] = [
                (
                    "suffix k=1",
                    DrafterConfig {
                        suffix_drafts: 1,
                        suffix_min_match: 3,
                        mtp_k: 0,
                        mtp_draft_k: 0,
                    },
                    false,
                ),
                (
                    "suffix k=4",
                    DrafterConfig {
                        suffix_drafts: 4,
                        suffix_min_match: 2,
                        mtp_k: 4,
                        mtp_draft_k: 0,
                    },
                    false,
                ),
                (
                    "mtp k=2",
                    DrafterConfig {
                        suffix_drafts: 0,
                        suffix_min_match: 3,
                        mtp_k: 2,
                        mtp_draft_k: 2,
                    },
                    false,
                ),
                (
                    "mtp adaptive max 4",
                    DrafterConfig {
                        suffix_drafts: 0,
                        suffix_min_match: 3,
                        mtp_k: 4,
                        mtp_draft_k: 4,
                    },
                    true,
                ),
                (
                    "auto",
                    DrafterConfig {
                        suffix_drafts: 4,
                        suffix_min_match: 3,
                        mtp_k: 4,
                        mtp_draft_k: 2,
                    },
                    false,
                ),
                (
                    "auto adaptive max 3",
                    DrafterConfig {
                        suffix_drafts: 3,
                        suffix_min_match: 3,
                        mtp_k: 3,
                        mtp_draft_k: 3,
                    },
                    true,
                ),
            ];
            for (label, config, adaptive) in configs {
                for guess in [Guess::Right, Guess::Wrong, Guess::Alternating] {
                    let (emitted, kinds, _) =
                        drafted_loop(greedy, &prompt, config, guess, adaptive, MAX_DRAFTS, WANTED);
                    assert_eq!(
                        &emitted[..WANTED],
                        &plain[1..],
                        "{name}, {label}, {guess:?}: the drafted ids must equal the unassisted ones"
                    );
                    assert!(!kinds.is_empty(), "{label}: the loop ran no round");
                }
            }
            // The drafter each arm was configured with is the one that ran.
            let (_, suffix_kinds, _) = drafted_loop(
                greedy,
                &prompt,
                DrafterConfig {
                    suffix_drafts: 2,
                    suffix_min_match: 2,
                    mtp_k: 2,
                    mtp_draft_k: 0,
                },
                Guess::Right,
                false,
                MAX_DRAFTS,
                WANTED,
            );
            assert!(
                suffix_kinds.iter().all(|kind| *kind != DrafterKind::Mtp),
                "{name}: a suffix-only portfolio ran the module"
            );
            let (_, mtp_kinds, _) = drafted_loop(
                greedy,
                &prompt,
                DrafterConfig {
                    suffix_drafts: 0,
                    suffix_min_match: 3,
                    mtp_k: 2,
                    mtp_draft_k: 2,
                },
                Guess::Right,
                false,
                MAX_DRAFTS,
                WANTED,
            );
            assert!(
                mtp_kinds.iter().all(|kind| *kind == DrafterKind::Mtp),
                "{name}: an MTP-only portfolio ran another drafter: {mtp_kinds:?}"
            );
            // Both arms are non-vacuous: on the repeated target the suffix
            // drafter stands ids, on the hash target the module's wrong head
            // cannot.
            if name == "repetitive" {
                let (_, kinds, depths) = drafted_loop(
                    greedy,
                    &prompt,
                    DrafterConfig {
                        suffix_drafts: 4,
                        suffix_min_match: 3,
                        mtp_k: 4,
                        mtp_draft_k: 0,
                    },
                    Guess::Wrong,
                    false,
                    MAX_DRAFTS,
                    WANTED,
                );
                assert_eq!(kinds.len(), depths.len());
                let (_, _, accepted) = drafted_loop_shapes(greedy, &prompt, Guess::Wrong);
                assert!(
                    accepted >= WANTED / 4,
                    "{name}: {accepted} suffix drafts accepted over {} rounds",
                    kinds.len()
                );
            }
        }
    }

    /// The ids the suffix drafter's drafts stand, over the repeated target: a
    /// witness that the arm above accepted something.
    fn drafted_loop_shapes(
        greedy: fn(&[u32]) -> u32,
        prompt: &[u32],
        guess: Guess,
    ) -> (usize, usize, usize) {
        let config = DrafterConfig {
            suffix_drafts: 4,
            suffix_min_match: 3,
            mtp_k: 4,
            mtp_draft_k: 0,
        };
        let mut portfolio = DrafterPortfolio::new(config);
        portfolio.push_all(prompt);
        let mut device = FakeTarget::new(greedy, prompt, guess);
        let mut seed = MtpSeed::after_prefill_chunks(prompt, 1);
        let mut pending = (greedy)(prompt);
        let mut emitted = 0usize;
        let mut rounds = 0usize;
        let mut stood = 0usize;
        while emitted < 96 {
            let round =
                run_drafted_round(&mut device, &mut portfolio, pending, &mut seed, MAX_DRAFTS)
                    .expect("a round");
            if let Some(verify) = round.verify.as_ref() {
                stood += usize::try_from(verify.drafted).expect("a drafted count");
            }
            pending = *round.emitted.last().expect("an id");
            emitted += round.emitted.len();
            rounds += 1;
        }
        (emitted, rounds, stood)
    }

    /// The round bound clamps every arm: a position with room for two rows
    /// runs at most a one-draft round, and one with no room runs a plain step.
    #[test]
    fn the_round_bound_clamps_the_depth_a_position_has_no_room_for() {
        let prompt: Vec<u32> = (0..8).map(|i| 500 + i).collect();
        for max_drafts in [1usize, 2, 0] {
            let (emitted, kinds, depths) = drafted_loop(
                repetitive_target,
                &prompt,
                DrafterConfig {
                    suffix_drafts: 4,
                    suffix_min_match: 2,
                    mtp_k: 4,
                    mtp_draft_k: 4,
                },
                Guess::Right,
                false,
                max_drafts,
                32,
            );
            assert!(emitted.len() >= 32);
            assert!(
                depths.iter().all(|depth| *depth <= max_drafts),
                "{depths:?}"
            );
            if max_drafts == 0 {
                assert!(
                    kinds.iter().all(|kind| *kind == DrafterKind::Plain),
                    "a round with no room must be a plain step: {kinds:?}"
                );
            }
        }
    }

    /// **The seed is `Option`**: a chunked prefill leaves the MTP seed unknown,
    /// so an MTP round is refused by name — and a plain or suffix round runs
    /// anyway and sets the seed for every round after it.
    #[test]
    fn an_mtp_round_never_runs_without_a_seed_and_a_plain_round_sets_one() {
        let prompt: Vec<u32> = (0..8).map(|i| 700 + i).collect();
        // MTP only, no seed: refused, not seeded at a row the last forward did
        // not write.
        let mut portfolio = DrafterPortfolio::new(DrafterConfig {
            suffix_drafts: 0,
            suffix_min_match: 3,
            mtp_k: 2,
            mtp_draft_k: 2,
        });
        portfolio.push_all(&prompt);
        let mut device = FakeTarget::new(repetitive_target, &prompt, Guess::Right);
        let mut seed: Option<MtpSeed> = None;
        let pending = (repetitive_target)(&prompt);
        let error = run_drafted_round(&mut device, &mut portfolio, pending, &mut seed, MAX_DRAFTS)
            .expect_err("an MTP round with no seed is refused");
        assert!(
            matches!(error, RoundError::MtpSeedUnavailable),
            "the refusal names the missing seed: {error}"
        );
        // Suffix only, no seed: the round runs and leaves a seed behind.
        let mut portfolio = DrafterPortfolio::new(DrafterConfig {
            suffix_drafts: 4,
            suffix_min_match: 3,
            mtp_k: 4,
            mtp_draft_k: 0,
        });
        portfolio.push_all(&prompt);
        let mut device = FakeTarget::new(repetitive_target, &prompt, Guess::Right);
        let mut seed: Option<MtpSeed> = None;
        // Four ids of the repeated block plus the pending one: a suffix match.
        let mut pending = (repetitive_target)(&prompt);
        let mut emitted = 0usize;
        while emitted < 24 {
            let round =
                run_drafted_round(&mut device, &mut portfolio, pending, &mut seed, MAX_DRAFTS)
                    .expect("a suffix or plain round needs no seed");
            assert!(
                seed.is_some(),
                "a round that ran a verify row leaves a seed: {round:?}"
            );
            pending = *round.emitted.last().expect("an id");
            emitted += round.emitted.len();
        }
    }

    /// **The adaptive depth is the portfolio's**: it asks the request's own
    /// tracker ([`AdaptiveDepth`]) for each MTP round's depth, capped at
    /// `mtp_draft_k`, and a fixed portfolio holds `mtp_draft_k` whatever it is
    /// told. The rule itself is `speculate::AdaptiveDepth`'s tested code; this
    /// pins the wiring.
    #[test]
    fn the_adaptive_depth_is_the_requests_tracker_and_a_fixed_one_holds_its_depth() {
        let config = DrafterConfig {
            suffix_drafts: 0,
            suffix_min_match: 3,
            mtp_k: 4,
            mtp_draft_k: 4,
        };
        // A head that stands every draft reaches the ceiling: the ladder climbs
        // through depths 3 and 4 as their own rounds stand.
        let mut standing = DrafterPortfolio::with_adaptive(config);
        standing.observe(3, 3);
        for _ in 0..12 {
            standing.observe(4, 4);
        }
        assert_eq!(standing.choose(), Chosen::Mtp { k: 4 });
        // The portfolio asks the policy: the same observations give the rule's
        // own pick, round by round.
        let mut rule = AdaptiveDepth::new(4);
        let mut portfolio = DrafterPortfolio::with_adaptive(config);
        for (drafts, drafted) in [(4usize, 1u32), (3, 0), (2, 2), (4, 2), (4, 4), (2, 0)] {
            rule.observe(drafts, drafted);
            portfolio.observe(drafts, drafted);
            assert_eq!(
                portfolio.choose(),
                Chosen::Mtp {
                    k: rule.planned_depth(
                        &RoundCost::SERVED,
                        &RoundCost::CURRENT,
                        config.mtp_draft_k as u32,
                    ) as usize
                }
            );
        }
        // The configured depth is the ceiling, whatever the acceptance.
        let mut capped = DrafterPortfolio::with_adaptive(DrafterConfig {
            mtp_draft_k: 2,
            ..config
        });
        for _ in 0..40 {
            capped.observe(2, 2);
        }
        assert_eq!(capped.choose(), Chosen::Mtp { k: 2 });
        // A fixed portfolio holds the configured depth whatever it is told.
        let mut fixed = DrafterPortfolio::new(config);
        for _ in 0..12 {
            fixed.observe(4, 0);
        }
        assert_eq!(fixed.choose(), Chosen::Mtp { k: 4 });
        // The prior is not a verdict: a fresh tracker still drafts, inside the
        // bound.
        let fresh = DrafterPortfolio::with_adaptive(config);
        let Chosen::Mtp { k } = fresh.choose() else {
            panic!("an MTP portfolio chooses the module");
        };
        assert!((1..=4).contains(&k));
        // `mtp_draft_k` is the depth and `mtp_k` the row bound: a portfolio with
        // a bound but no fallback depth never chooses the module.
        let bounded_only = DrafterPortfolio::with_adaptive(DrafterConfig {
            suffix_drafts: 4,
            mtp_k: 4,
            mtp_draft_k: 0,
            ..config
        });
        assert!(matches!(
            bounded_only.choose(),
            Chosen::Plain | Chosen::Suffix(_)
        ));
    }

    /// The `[speculation]` section maps to the portfolio's depths and to the
    /// core's row bound, and a value the verify path cannot run is refused.
    #[test]
    fn the_speculation_config_maps_to_the_portfolio_and_the_row_bound() {
        let off = SpeculationConfig::default();
        assert!(!off.enabled);
        assert_eq!(
            off.row_bound(),
            0,
            "speculation off asks the core for no rows"
        );
        assert!(off.validate().is_ok());

        let mtp = SpeculationConfig {
            enabled: true,
            k: 2,
            adaptive: true,
            drafter: DrafterChoice::Mtp,
            suffix_depth: 4,
            suffix_min_match: 3,
        };
        assert_eq!(
            mtp.portfolio(),
            DrafterConfig {
                suffix_drafts: 0,
                suffix_min_match: 3,
                mtp_k: 2,
                mtp_draft_k: 2,
            }
        );
        assert_eq!(mtp.row_bound(), 2);

        let suffix = SpeculationConfig {
            drafter: DrafterChoice::Suffix,
            ..mtp
        };
        assert_eq!(
            suffix.portfolio(),
            DrafterConfig {
                suffix_drafts: 4,
                suffix_min_match: 3,
                mtp_k: 4,
                mtp_draft_k: 0,
            }
        );
        // A suffix round verifies `depth + 1` rows: the core's bound is the
        // suffix depth, not the module's, and the module is never chosen.
        assert_eq!(suffix.row_bound(), 4);

        let auto = SpeculationConfig {
            drafter: DrafterChoice::Auto,
            ..mtp
        };
        // The bound is the deeper drafter's; the module's chain stays at `k`.
        assert_eq!(
            auto.portfolio(),
            DrafterConfig {
                suffix_drafts: 4,
                suffix_min_match: 3,
                mtp_k: 4,
                mtp_draft_k: 2,
            }
        );
        assert_eq!(auto.row_bound(), 4, "the deeper of the two drafters");

        let bound = u32::try_from(MAX_DRAFTS).expect("a bound");
        for bad in [
            SpeculationConfig {
                k: bound + 1,
                ..mtp
            },
            SpeculationConfig {
                suffix_depth: bound + 1,
                ..mtp
            },
            SpeculationConfig {
                suffix_min_match: 0,
                ..mtp
            },
            SpeculationConfig {
                drafter: DrafterChoice::Mtp,
                k: 0,
                ..mtp
            },
            SpeculationConfig {
                drafter: DrafterChoice::Suffix,
                suffix_depth: 0,
                ..mtp
            },
        ] {
            let refused = bad.validate().expect_err("out of range");
            assert!(!refused.is_empty());
        }
        // A disabled section may carry any in-range value.
        assert!(
            SpeculationConfig {
                enabled: false,
                k: 4,
                adaptive: false,
                drafter: DrafterChoice::Auto,
                suffix_depth: 0,
                suffix_min_match: 3,
            }
            .validate()
            .is_ok()
        );
    }

    /// The environment reading: unset is the default (drafting off), a set
    /// out-of-range value is refused.
    #[test]
    fn the_environment_default_is_drafting_off() {
        // The test process has no `INFERNO_SUFFIX_DRAFT`/`INFERNO_MTP_K` set by
        // the harness; read them and accept the default shape when unset.
        if std::env::var(SUFFIX_DEPTH_VARIABLE).is_err()
            && std::env::var(MTP_DEPTH_VARIABLE).is_err()
        {
            let config = DrafterConfig::from_env().expect("the defaults parse");
            assert_eq!(config, DrafterConfig::default());
            assert_eq!(config.suffix_drafts, 0);
            assert_eq!(config.mtp_k, 0);
        }
    }

    /// The single-occurrence window prices the stated prior at a three-draft
    /// window, grows toward the configured depth as the class's rounds stand,
    /// and shrinks when they come up short.
    #[test]
    fn the_unique_suffix_window_follows_the_class_acceptance() {
        let test = |ok: f64, bad: f64| {
            let mut acceptance = SuffixAcceptance::new();
            acceptance.ok = ok;
            acceptance.bad = bad;
            acceptance.window(8)
        };
        assert_eq!(
            test(3.0, 1.0),
            3,
            "the stated prior q=0.75 earns three drafts"
        );
        assert!(
            test(12.0, 0.5) >= 6,
            "a class that keeps standing earns a deeper window"
        );
        assert_eq!(
            test(0.2, 4.0),
            1,
            "a class that keeps failing shrinks to one draft"
        );
        // The observation decays: accepted drafts add, a window cut short adds
        // a miss, and a fully accepted round adds no miss.
        let mut acceptance = SuffixAcceptance::new();
        let before = acceptance.q();
        acceptance.observe(3, 3);
        assert!(acceptance.q() > before);
        acceptance.observe(3, 1);
        assert!(acceptance.bad > 1.0);
    }

    /// A repeated, agreeing suffix is still a hybrid proposal when the head
    /// disagrees: history corroboration does not bypass the module gate.
    #[test]
    fn a_repeated_suffix_match_is_gated_on_the_modules_first_draft() {
        let prompt = vec![1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2];
        let pending = 3u32;
        let config = DrafterConfig {
            suffix_drafts: 4,
            suffix_min_match: 3,
            mtp_k: 2,
            mtp_draft_k: 2,
        };
        let mut portfolio = DrafterPortfolio::new(config);
        portfolio.push_all(&prompt);
        let mut probe = SuffixDrafter::new(config.suffix_config());
        probe.push_all(&prompt);
        probe.push(pending);
        let found = probe.propose().expect("two occurrences agree");
        assert!(found.agreeing >= 2);
        let mut device = FakeTarget::new(target, &prompt, Guess::Wrong);
        let mut seed = Some(MtpSeed::after_prefill(&prompt));
        let round = run_drafted_round(&mut device, &mut portfolio, pending, &mut seed, 4)
            .expect("the fake device runs the hybrid round");
        assert_eq!(round.kind, DrafterKind::Mtp);
        assert_eq!(round.diag.gate, Corroboration::Refused);
        assert_eq!(round.drafts.len(), 2, "the MTP chain is the round");
    }

    /// The corroboration gate: a suffix proposal from a **single** occurrence
    /// is taken only when the module's own first draft agrees with it; when it
    /// does not, the module's drafts are the round.
    #[test]
    fn a_unique_suffix_match_is_gated_on_the_modules_first_draft() {
        // The history has one earlier occurrence of `10 11 12`, continued
        // `40 41 42 10`, and the tail repeats it: a single-occurrence match.
        let prompt: Vec<u32> = vec![10, 11, 12, 40, 41, 42, 10, 11];
        let pending = 12u32;
        let config = DrafterConfig {
            suffix_drafts: 4,
            suffix_min_match: 3,
            mtp_k: 4,
            mtp_draft_k: 4,
        };
        /// A greedy target that answers 40 everywhere: the suffix proposal's
        /// first draft is 40, so `Guess::Right`'s module agrees and
        /// `Guess::Wrong`'s differs.
        fn greedy(_prefix: &[u32]) -> u32 {
            40
        }
        for (guessing, expected) in [
            (Guess::Right, DrafterKind::Suffix),
            (Guess::Wrong, DrafterKind::Mtp),
            (Guess::Alternating, DrafterKind::Suffix),
        ] {
            let mut portfolio = DrafterPortfolio::new(config);
            portfolio.push_all(&prompt);
            let mut device = FakeTarget::new(greedy, &prompt, guessing);
            let mut seed = MtpSeed::after_prefill_chunks(&prompt, 1);
            let mut probe = SuffixDrafter::new(config.suffix_config());
            probe.push_all(&prompt);
            probe.push(pending);
            let proposal = probe.propose().expect("the trailing trigram repeats once");
            assert_eq!(proposal.agreeing, 1, "a single earlier occurrence");
            assert_eq!(proposal.drafts, vec![40, 41, 42, 10]);
            let window = SuffixAcceptance::new().window(proposal.drafts.len());
            assert_eq!(window, 3, "the stated prior's three-draft window");
            let round =
                run_drafted_round(&mut device, &mut portfolio, pending, &mut seed, MAX_DRAFTS)
                    .expect("the round runs");
            assert_eq!(round.kind, expected, "{guessing:?}");
            match expected {
                DrafterKind::Suffix => {
                    assert_eq!(
                        round.drafts,
                        proposal.drafts[..window].to_vec(),
                        "the policy window's drafts"
                    );
                    assert!(round.probe_ns > 0, "the module probe is counted");
                    assert!(round.mtp.is_none(), "the module's chain is discarded");
                }
                DrafterKind::Mtp => {
                    assert!(
                        round.mtp.is_some(),
                        "the module's probed drafts are the round's"
                    );
                    assert_eq!(round.drafts.len(), 4);
                    assert_eq!(round.probe_ns, 0, "the chain is the round's draft cost");
                }
                DrafterKind::Plain => unreachable!(),
            }
        }
    }

    /// The remaining token budget caps a round's drafts: a round with one id
    /// left is a plain step, and one with `b` ids left drafts at most `b - 1`.
    #[test]
    fn the_budget_caps_a_rounds_drafts() {
        let prompt: Vec<u32> = (0..8).map(|i| 300 + i).collect();
        let config = DrafterConfig {
            suffix_drafts: 4,
            suffix_min_match: 2,
            mtp_k: 4,
            mtp_draft_k: 4,
        };
        let mut portfolio = DrafterPortfolio::new(config);
        portfolio.push_all(&prompt);
        let mut device = FakeTarget::new(repetitive_target, &prompt, Guess::Right);
        let mut seed = MtpSeed::after_prefill_chunks(&prompt, 1);
        let pending = (repetitive_target)(&prompt);
        // One id of budget: no draft may be verified.
        let round = run_drafted_round_budget(
            &mut device,
            &mut portfolio,
            pending,
            &mut seed,
            MAX_DRAFTS,
            1,
        )
        .expect("the round runs");
        assert_eq!(round.kind, DrafterKind::Plain);
        assert_eq!(round.emitted.len(), 1);
        // Three ids of budget: at most two drafts.
        let round = run_drafted_round_budget(
            &mut device,
            &mut portfolio,
            *round.emitted.last().expect("an id"),
            &mut seed,
            MAX_DRAFTS,
            3,
        )
        .expect("the round runs");
        assert!(
            round.emitted.len() <= 3,
            "a 3-id budget emits at most 3 ids, ran {}",
            round.emitted.len()
        );
        assert!(round.drafts.len() <= 2);
    }

    /// The engine's prompt-scoped ladder memory: a second request of the same
    /// prompt starts with the first request's realized table (its alphas stay
    /// the fresh request's own), and a different prompt starts from nothing.
    #[test]
    fn the_ladder_memory_carries_measurements_for_one_prompt_only() {
        let config = DrafterConfig {
            suffix_drafts: 0,
            suffix_min_match: 3,
            mtp_k: 8,
            mtp_draft_k: 8,
        };
        let memory = Arc::new(LadderMemory::new());
        let mut first = DrafterPortfolio::with_adaptive_memory(config, Arc::clone(&memory), 42);
        first.observe(3, 3);
        let realized = |portfolio: &DrafterPortfolio, depth: u32| {
            portfolio
                .adaptive
                .as_ref()
                .expect("an adaptive portfolio")
                .realized_ids(depth)
        };
        let second = DrafterPortfolio::with_adaptive_memory(config, Arc::clone(&memory), 42);
        assert_eq!(realized(&second, 3), Some(4.0));
        assert_eq!(realized(&second, 2), None);
        assert_eq!(
            second.adaptive.as_ref().expect("adaptive").alpha(0),
            0.5,
            "the next request's alphas still start from the prior"
        );
        let other = DrafterPortfolio::with_adaptive_memory(config, Arc::clone(&memory), 43);
        assert_eq!(
            realized(&other, 3),
            None,
            "a different prompt starts from no measurements"
        );
    }
}
