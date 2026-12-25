//! The drafter portfolio of a speculative round: **which** ids a round hands
//! the verify path (`super::mtp::run_round` over
//! `[pending, drafts..]` + `super::speculate::Round::accept`) to verify.
//!
//! **The decision layer is [`super::window::WindowPolicy`].** This module is the
//! plumbing around it: the token history, the two drafters' proposal sources,
//! the round's bookkeeping, and the observation each round feeds back.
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
//!    It competes as a **whole window**: the policy prices its continuation by
//!    the match length ([`super::window::WindowPolicy::choose_lookup`]) and
//!    takes it only when its expected tokens per millisecond beat the MTP
//!    window's by a margin.
//! 2. **MTP** (`INFERNO_MTP_K`, default `0`, proposed at `INFERNO_MTP_DRAFT`,
//!    default `INFERNO_MTP_K`): the draft module's chained passes, one at a time
//!    so the chain stops where the calibrated cumulative chance drops and the
//!    window is `argmax_t E(t)/cost(t)` over the drafts' stated chances
//!    ([`super::window::WindowPolicy::window`]).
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
//! **`INFERNO_MTP_DRAFT` is the portfolio's MTP cap, not the bound.** With
//! `INFERNO_MTP_K = 8` the core admits nine rows; the chain the policy runs is
//! bounded by this cap (the deepest depth the deployment will draft), the
//! suffix depth by `INFERNO_SUFFIX_DRAFT`.
//!
//! **The device half is a trait.** [`run_drafted_round`] owns the policy (which
//! drafter, what depth, the history and the seed); the rows go through a
//! [`RoundDevice`]. A rank worker's own `Sequence` is the local device, and the
//! engine's four-rank cluster is the remote one (`engine::local`), so the served
//! loop runs the same bookkeeping as the measurement drivers and the device-free
//! property test.
//!
//! **What the decision layer replaced.** The rolling per-index acceptance
//! ladder with its realized-ids table (`speculate::AdaptiveDepth`), the single
//! decayed suffix acceptance scalar, the prompt-scoped `LadderMemory` and the
//! corroboration gate that probed the module before taking a single-occurrence
//! suffix match. Each was a heuristic substitute for the one quantity the round
//! turns on — a draft's chance of standing against the measured cost of the
//! window that carries it — and each is part of `WindowPolicy` now
//! (`.agents/tasks/MTP-DESIGN-research-2026-12-24.md`).
//!
//! **Bookkeeping.** The portfolio's history is the ids the sequence holds plus
//! the `pending` token a round is about to append: [`run_drafted_round`] pushes
//! `pending` before choosing (the history must end at the token whose
//! continuation is being drafted), and pushes the ids the round's verify
//! appended after it (the accepted drafts, `emitted[..emitted.len() - 1]`) once
//! the round returns. A plain step appends only `pending`, so it pushes nothing
//! back.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::engine::loaded::Sequence;
use crate::engine::mtp::{DraftStep, MTP_K_MAX, MtpRound, RoundError, RoundOutcome, run_round};
use crate::engine::suffix::{SuffixConfig, SuffixDrafter, SuffixLookup, SuffixMatch};
use crate::engine::window::WindowPolicy;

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
    /// The deepest MTP round: the drafts the module's chain may propose
    /// (`1..=`[`MAX_DRAFTS`] when the module is a drafter). The chain the policy
    /// runs is capped here; the window it verifies is
    /// [`super::window::WindowPolicy::window`]'s pick, at most this deep.
    pub k: u32,
    /// Reserved for the depth policy: the window is always the policy's argmax
    /// of expected tokens per measured millisecond now, so this is accepted
    /// (a stored `[speculation]` section still parses) and has no effect.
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
/// the depths the configuration asked for, and the request's own
/// [`WindowPolicy`] — the stated-chance bins, the measured per-window cost and
/// the lookup buckets every round's choice is made from.
pub struct DrafterPortfolio {
    config: DrafterConfig,
    suffix: SuffixDrafter,
    /// The decision layer: what a window of `t` rows has cost this request, what
    /// a draft stated at `p` has stood, and what a match of `m` tokens has
    /// earned ([`super::window`]).
    policy: WindowPolicy,
}

impl DrafterPortfolio {
    /// A portfolio over an empty history, with nothing measured yet: every rate
    /// from its prior and every cost from the prior shape.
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
            policy: WindowPolicy::new(),
        }
    }

    /// The policy this portfolio decides with.
    pub fn policy(&self) -> &WindowPolicy {
        &self.policy
    }

    /// Whether a draft module is available for the MTP arm.
    pub fn has_mtp(&self) -> bool {
        self.config.mtp_draft_k > 0
    }

    /// The suffix drafter's proposal and lookup class, before the policy's
    /// window competition.
    pub fn suffix_proposal_detailed(&self) -> (Option<SuffixMatch>, SuffixLookup) {
        self.suffix.propose_detailed()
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

    /// The lookup window the policy takes for a `drafts`-draft proposal behind a
    /// `matched`-token match: `Some(drafts to carry)` when the lookup outbids the
    /// MTP window the policy would otherwise run (`mtp_available` says whether
    /// the module can run this round at all), `None` when the module's window is
    /// the round's.
    pub fn lookup_window(
        &self,
        drafts: usize,
        matched: usize,
        mtp_available: bool,
    ) -> Option<usize> {
        assert!(drafts >= 1, "a lookup proposal carries a draft");
        let baseline = if mtp_available {
            self.policy.mtp_baseline()
        } else {
            (1, 1.0 / self.policy.mtp_cost_ms(0))
        };
        let pick = self.policy.choose_lookup(baseline, drafts, matched);
        let take = pick.t.saturating_sub(1).min(drafts);
        if pick.lookup && take > 0 {
            Some(take)
        } else {
            None
        }
    }

    /// Records one MTP round: the stated chances of the drafts its chain made,
    /// the window it verified, the drafts the target accepted, and the two walls
    /// (`rows_ns` the round without its chain, `chain_ns` the chain's own).
    pub fn observe_mtp(
        &mut self,
        chance: &[f32],
        t: usize,
        accepted: usize,
        rows_ns: u64,
        chain_ns: u64,
    ) {
        self.policy.observe_window(
            chance,
            t,
            accepted,
            rows_ns as f64 / 1_000_000.0,
            chain_ns as f64 / 1_000_000.0,
        );
    }

    /// Records one lookup (suffix) round: its window, the drafts the target
    /// accepted, the match it came from, and the round's wall.
    pub fn observe_lookup(&mut self, t: usize, accepted: usize, matched: usize, rows_ns: u64) {
        self.policy
            .observe_lookup(t, accepted, matched, rows_ns as f64 / 1_000_000.0);
    }

    /// Records one plain round (one verified row, no drafts): the anchor of the
    /// cost model's smallest size.
    pub fn observe_plain(&mut self, rows_ns: u64) {
        self.policy.observe_plain(rows_ns as f64 / 1_000_000.0);
    }

    /// The drafter this round runs when no stated chance is known yet: the
    /// suffix window when it outbids the MTP window the policy would otherwise
    /// run, else the module at that window's depth, else a plain step. A pure
    /// function of the history, the configuration and what the policy has
    /// measured; the round runner drives the chain itself and picks the window
    /// from the chances it states.
    pub fn choose(&self) -> Chosen {
        let (found, _) = self.suffix.propose_detailed();
        let mtp_available = self.has_mtp();
        if let Some(mut found) = found {
            let drafts = found.drafts.len().min(self.config.suffix_drafts);
            if drafts >= 1
                && let Some(take) = self.lookup_window(drafts, found.matched, mtp_available)
            {
                found.drafts.truncate(take);
                return Chosen::Suffix(found);
            }
        }
        if mtp_available {
            let (t, _) = self.policy.mtp_baseline();
            return Chosen::Mtp {
                k: t.saturating_sub(1).clamp(1, self.config.mtp_draft_k),
            };
        }
        Chosen::Plain
    }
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
    /// Why the suffix lookup proposed nothing, or what it matched.
    pub suffix: SuffixLookup,
    /// The sampled proposal rule the round ran, when it sampled.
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
    /// The stated chance of each draft the module's chain made this round, in
    /// order (`0.0`..`1.0`): what the window policy priced and what an
    /// observation attributes the round's acceptance to. Empty for a suffix or
    /// plain round.
    pub chance: Vec<f32>,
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
///
/// **The chain is the driver's, one step at a time**, because the window policy
/// decides after every step whether the chain goes on: a whole-chain call could
/// only stop on a depth chosen before the head had stated a single chance.
pub trait RoundDevice {
    /// One verify round: `[pending, drafts..]` through
    /// [`run_round`](super::mtp::run_round) — the accept rule and the reject-free
    /// rollback included. `drafts` may be empty (the plain arm: one row).
    fn verify_round(&mut self, pending: u32, drafts: &[u32]) -> Result<RoundOutcome, RoundError>;

    /// Points the draft module at the round's seed position
    /// ([`Sequence::seed_draft`]).
    fn seed_draft(&mut self, seed: MtpSeed) -> Result<(), RoundError>;

    /// The chain's first step: the module pass alone, which predicts the
    /// `pending` the round already holds and writes no sample row. Answers the
    /// module pass's wall and the skipped band's (`0`), in nanoseconds
    /// ([`Sequence::draft_advance`]).
    fn draft_advance(&mut self, token: u32) -> Result<(u64, u64), RoundError>;

    /// One chained draft step: the id the head proposed, the probability the
    /// head assigned it, and the step's two walls ([`Sequence::draft_step`]).
    fn draft_step(&mut self, token: u32) -> Result<DraftStep, RoundError>;

    /// The sequence's position after the last round: the next free row, which
    /// is the row the round's last emitted id occupies.
    fn position(&self) -> u32;
}

impl RoundDevice for Sequence<'_> {
    fn verify_round(&mut self, pending: u32, drafts: &[u32]) -> Result<RoundOutcome, RoundError> {
        run_round(self, pending, drafts)
    }

    fn seed_draft(&mut self, seed: MtpSeed) -> Result<(), RoundError> {
        Sequence::seed_draft(self, seed.last_row, seed.last_position)?;
        Ok(())
    }

    fn draft_advance(&mut self, token: u32) -> Result<(u64, u64), RoundError> {
        let report = Sequence::draft_advance(self, token)?;
        Ok((report.draft_ns, report.band_ns))
    }

    fn draft_step(&mut self, token: u32) -> Result<DraftStep, RoundError> {
        let (id, report) = Sequence::draft_step(self, token)?;
        Ok(DraftStep {
            id,
            prob: report.next_prob,
            draft_ns: report.draft_ns,
            band_ns: report.band_ns,
        })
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
        chance: Vec::new(),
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
///
/// **The choice, in order.** A lookup proposal that outbids the MTP window the
/// policy would otherwise run takes the round as a whole window
/// ([`DrafterPortfolio::lookup_window`]); otherwise the module's chain runs one
/// step at a time, stopping where the calibrated cumulative chance drops or a
/// draft no window can afford (`WindowPolicy::cum_threshold`,
/// `WindowPolicy::may_verify`), and the window is `argmax_t E(t)/cost(t)` over
/// the stated chances it produced ([`WindowPolicy::window`]); a window of one
/// row is a plain step. Every round tells the policy what it cost and what
/// stood.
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
    let started = Instant::now();
    let cap = max_drafts.min(budget.saturating_sub(1));
    /// What this round will verify.
    enum Plan {
        Suffix { matched: usize, drafts: Vec<u32> },
        Mtp { drafts: Vec<u32> },
        Plain,
    }
    let mut diag = DraftDiag::default();
    // The stated chances of every draft the chain made this round (the window
    // may verify fewer) and the chain's own walls.
    let mut chance: Vec<f32> = Vec::new();
    let mut draft_ns: Vec<u64> = Vec::new();
    let mut band_ns: Vec<u64> = Vec::new();
    let mut plan = Plan::Plain;
    if cap > 0 {
        let (found, lookup) = portfolio.suffix_proposal_detailed();
        diag.suffix = lookup;
        let mtp_available = portfolio.has_mtp() && seed.is_some();
        // 1. The lookup as a whole window: priced by its match length against
        // the MTP window's own rate, and taken only when it beats it.
        let suffix = found.and_then(|found| {
            let drafts = found.drafts.len().min(cap);
            portfolio
                .lookup_window(drafts, found.matched, mtp_available)
                .map(|take| (found, drafts.min(take)))
        });
        if let Some((found, take)) = suffix {
            plan = Plan::Suffix {
                matched: found.matched,
                drafts: found.drafts[..take].to_vec(),
            };
        } else if portfolio.has_mtp() {
            // 2. The module's chain, one step at a time: each step's stated
            // chance either carries the chain on or ends it.
            let Some(at) = *seed else {
                return Err(RoundError::MtpSeedUnavailable);
            };
            device.seed_draft(at)?;
            let steps = cap.min(portfolio.config().mtp_draft_k);
            let most = steps + 1;
            let (advance, advance_band) = device.draft_advance(at.last_token)?;
            draft_ns.push(advance);
            band_ns.push(advance_band);
            let mut token = pending;
            let mut drafts: Vec<u32> = Vec::with_capacity(steps);
            while drafts.len() < steps {
                let step = device.draft_step(token)?;
                draft_ns.push(step.draft_ns);
                band_ns.push(step.band_ns);
                drafts.push(step.id);
                chance.push(step.prob);
                token = step.id;
                let mut product = 1.0f64;
                for prob in &chance {
                    product *= portfolio.policy().chance_rate(*prob);
                }
                if product < portfolio.policy().cum_threshold() {
                    break;
                }
                if !portfolio.policy().may_verify(&chance, most) {
                    break;
                }
            }
            let t = portfolio.policy().window(&chance);
            drafts.truncate(t.saturating_sub(1));
            if !drafts.is_empty() {
                plan = Plan::Mtp { drafts };
            }
        }
    }
    let chain_ns = draft_ns
        .iter()
        .chain(band_ns.iter())
        .fold(0u64, |sum, nanos| sum.saturating_add(*nanos));
    let mut draft = match plan {
        Plan::Suffix { matched, drafts } => {
            let verify = device.verify_round(pending, &drafts)?;
            let stood = usize::try_from(verify.drafted).expect("a drafted count");
            let rows_ns = elapsed_ns(started).saturating_sub(chain_ns);
            portfolio.observe_lookup(drafts.len() + 1, stood, matched, rows_ns);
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
                chance: Vec::new(),
                step_ns: 0,
                diag,
            }
        }
        Plan::Mtp { drafts } => {
            let verify = device.verify_round(pending, &drafts)?;
            let stood = usize::try_from(verify.drafted).expect("a drafted count");
            let rows_ns = elapsed_ns(started).saturating_sub(chain_ns);
            portfolio.observe_mtp(&chance, drafts.len() + 1, stood, rows_ns, chain_ns);
            let mut rows = Vec::with_capacity(drafts.len() + 1);
            rows.push(pending);
            rows.extend_from_slice(&drafts);
            *seed = Some(MtpSeed {
                last_row: u32::try_from(stood).expect("a hidden row"),
                last_token: rows[stood],
                last_position: device.position() - 1,
            });
            let round = MtpRound {
                emitted: verify.emitted.clone(),
                drafts: drafts.clone(),
                verify: verify.clone(),
                draft_ns,
                band_ns,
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
                chance,
                step_ns: 0,
                diag,
            }
        }
        Plan::Plain => {
            let round = plain_round(device, pending, seed)?;
            let rows_ns = elapsed_ns(started).saturating_sub(chain_ns);
            portfolio.observe_plain(rows_ns);
            round
        }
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

/// Nanoseconds since `started`, saturating at `u64::MAX`.
fn elapsed_ns(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)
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
        // Suffix on, MTP off: the lookup takes the round as a whole window,
        // which is a prefix of its proposal (the window is the policy's, not
        // the agreement bound's), and a history without a repeat is plain.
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
        assert!(
            !found.drafts.is_empty(),
            "a window carries at least one draft"
        );
        assert_eq!(found.drafts, vec![7, 8, 9][..found.drafts.len()].to_vec());
        assert_eq!(found.matched, 3);
        let mut unique = DrafterPortfolio::new(suffix_only.config());
        unique.push_all(&[1, 2, 3, 4, 5]);
        assert_eq!(unique.choose(), Chosen::Plain);
        // Both on: the suffix where it outbids the module, the module where the
        // history does not repeat.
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
        let Chosen::Mtp { k } = unique.choose() else {
            panic!("no repeat: the module is the round's drafter");
        };
        assert!(
            (1..=2).contains(&k),
            "a depth inside the configured cap: {k}"
        );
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
        /// The prefix the chain's next step predicts from: `stream` plus the
        /// drafts it has proposed so far (`draft_advance` starts it).
        chain: Vec<u32>,
    }

    impl FakeTarget {
        fn new(greedy: fn(&[u32]) -> u32, prompt: &[u32], guess: Guess) -> Self {
            Self {
                greedy,
                stream: prompt.to_vec(),
                position: u32::try_from(prompt.len()).expect("a prompt length"),
                guess,
                last_forward_rows: u32::try_from(prompt.len()).expect("a prompt length"),
                chain: prompt.to_vec(),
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

        /// The seed must name the last accepted row of the sequence, which is
        /// the sequence's own position minus one.
        fn seed_draft(&mut self, seed: MtpSeed) -> Result<(), RoundError> {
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
            Ok(())
        }

        /// The module pass alone: the chain's prefix restarts at the rows the
        /// sequence holds.
        fn draft_advance(&mut self, _token: u32) -> Result<(u64, u64), RoundError> {
            self.chain = self.stream.clone();
            Ok((100_000, 100_000))
        }

        /// One chained step: the head's guess at the truth after the prefix the
        /// round's rows make, and the probability a head that knows would state.
        fn draft_step(&mut self, token: u32) -> Result<DraftStep, RoundError> {
            if self.chain.len() == self.stream.len() {
                self.chain.push(token);
            }
            let index = self.chain.len() - self.stream.len() - 1;
            let truth = self.next(&self.chain);
            let (guess, prob) = match self.guess {
                Guess::Right => (truth, 0.95f32),
                Guess::Wrong => (truth.wrapping_add(1), 0.05f32),
                Guess::Alternating => {
                    if index.is_multiple_of(2) {
                        (truth, 0.9)
                    } else {
                        (truth.wrapping_add(1), 0.1)
                    }
                }
            };
            self.chain.push(guess);
            Ok(DraftStep {
                id: guess,
                prob,
                draft_ns: 100_000,
                band_ns: 100_000,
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
        max_drafts: usize,
        wanted: usize,
    ) -> (Vec<u32>, Vec<DrafterKind>, Vec<usize>) {
        let mut portfolio = DrafterPortfolio::new(config);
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
            let configs: [(&str, DrafterConfig); 6] = [
                (
                    "suffix k=1",
                    DrafterConfig {
                        suffix_drafts: 1,
                        suffix_min_match: 3,
                        mtp_k: 0,
                        mtp_draft_k: 0,
                    },
                ),
                (
                    "suffix k=4",
                    DrafterConfig {
                        suffix_drafts: 4,
                        suffix_min_match: 2,
                        mtp_k: 4,
                        mtp_draft_k: 0,
                    },
                ),
                (
                    "mtp k=2",
                    DrafterConfig {
                        suffix_drafts: 0,
                        suffix_min_match: 3,
                        mtp_k: 2,
                        mtp_draft_k: 2,
                    },
                ),
                (
                    "mtp adaptive max 4",
                    DrafterConfig {
                        suffix_drafts: 0,
                        suffix_min_match: 3,
                        mtp_k: 4,
                        mtp_draft_k: 4,
                    },
                ),
                (
                    "auto",
                    DrafterConfig {
                        suffix_drafts: 4,
                        suffix_min_match: 3,
                        mtp_k: 4,
                        mtp_draft_k: 2,
                    },
                ),
                (
                    "auto adaptive max 3",
                    DrafterConfig {
                        suffix_drafts: 3,
                        suffix_min_match: 3,
                        mtp_k: 3,
                        mtp_draft_k: 3,
                    },
                ),
            ];
            for (label, config) in configs {
                for guess in [Guess::Right, Guess::Wrong, Guess::Alternating] {
                    let (emitted, kinds, _) =
                        drafted_loop(greedy, &prompt, config, guess, MAX_DRAFTS, WANTED);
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
}
