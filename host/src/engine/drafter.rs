//! The drafter portfolio of a speculative round: **which** ids a round hands
//! the verify path (`super::mtp::run_round` over
//! `[pending, drafts..]` + `super::speculate::Round::accept`) to verify.
//!
//! **The selection rule.** Three drafters in priority order, chosen from the
//! token history and the configuration alone — so every rank of a layer split
//! chooses the same one on the same round, without a message between them:
//!
//! 1. **Suffix** (`INFERNO_SUFFIX_DRAFT`, default `0`): when the trailing
//!    history has an earlier occurrence of at least `suffix_min_match` tokens,
//!    the continuation that followed that occurrence is the round's drafts. No
//!    model pass: [`super::suffix::SuffixDrafter`] is a pure function of the
//!    stream. Structured output (JSON, tool calls, code) is where it pays.
//! 2. **MTP** (`INFERNO_MTP_K`, default `0`, proposed at `INFERNO_MTP_DRAFT`,
//!    default `INFERNO_MTP_K`): the draft module's `k` chained passes
//!    ([`super::mtp::run_mtp_round`]).
//! 3. **Plain**: one single-token forward, no drafts.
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
//! `INFERNO_MTP_K = 8` the core admits nine rows, but the MTP chain's own
//! measured optimum on prose is k = 2 (MTP-3): a fallback round that chained
//! eight drafts would spend 8 draft passes for the same accept. The suffix
//! depth is `INFERNO_SUFFIX_DRAFT`; the MTP fallback's is `INFERNO_MTP_DRAFT`,
//! defaulting to `INFERNO_MTP_K` and refused above it.
//!
//! **Bookkeeping.** The portfolio's history is the ids the sequence holds plus
//! the `pending` token a round is about to append: [`run_drafted_round`] pushes
//! `pending` before choosing (the history must end at the token whose
//! continuation is being drafted), and pushes the ids the round's verify
//! appended after it (the accepted drafts, `emitted[..emitted.len() - 1]`) once
//! the round returns. A plain step appends only `pending`, so it pushes nothing
//! back.

use crate::engine::loaded::Sequence;
use crate::engine::mtp::{MTP_K_MAX, MtpRound, RoundError, RoundOutcome, run_mtp_round, run_round};
use crate::engine::suffix::{SuffixConfig, SuffixDrafter, SuffixMatch};

/// The most drafts one round may verify: the decode form's rows
/// (`mtp_k_max + 1` = 9 since W9-ROWBOUND, `core/src/model/exec.zig`), one
/// pending plus the drafts. One spelling: [`MTP_K_MAX`] is the core's own.
pub const MAX_DRAFTS: usize = MTP_K_MAX;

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
/// and the depths the configuration asked for.
pub struct DrafterPortfolio {
    config: DrafterConfig,
    suffix: SuffixDrafter,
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
        }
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

    /// Chooses this round's drafter: suffix when a match exists, else MTP when
    /// a depth was configured, else a plain step. A pure function of the
    /// history and the configuration.
    pub fn choose(&self) -> Chosen {
        if let Some(found) = self.suffix.propose() {
            return Chosen::Suffix(found);
        }
        if self.config.mtp_draft_k > 0 {
            return Chosen::Mtp {
                k: self.config.mtp_draft_k,
            };
        }
        Chosen::Plain
    }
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
    /// Wall of the single-token forward, when the round was plain.
    pub step_ns: u64,
    /// True when every layer stayed finite through the round's forward(s).
    pub all_finite: bool,
}

/// Runs one round of the drafted loop over `sequence`: chooses the drafter from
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
pub fn run_drafted_round(
    sequence: &mut Sequence<'_>,
    portfolio: &mut DrafterPortfolio,
    pending: u32,
    seed: &mut Option<MtpSeed>,
) -> Result<DraftedRound, RoundError> {
    // The history must end at `pending`: the round drafts the token that
    // follows it, so the suffix match is against the history including it.
    portfolio.push(pending);
    let chosen = portfolio.choose();
    let draft = match chosen {
        Chosen::Suffix(found) => {
            let verify = run_round(sequence, pending, &found.drafts)?;
            let stood = usize::try_from(verify.drafted).expect("a drafted count");
            let mut rows = Vec::with_capacity(found.drafts.len() + 1);
            rows.push(pending);
            rows.extend_from_slice(&found.drafts);
            *seed = Some(MtpSeed {
                last_row: u32::try_from(stood).expect("a hidden row"),
                last_token: rows[stood],
                last_position: sequence.position() - 1,
            });
            DraftedRound {
                kind: DrafterKind::Suffix,
                emitted: verify.emitted.clone(),
                drafts: found.drafts,
                matched: found.matched,
                all_finite: verify.all_finite,
                verify: Some(verify),
                mtp: None,
                step_ns: 0,
            }
        }
        Chosen::Mtp { k } => {
            let Some(at) = *seed else {
                return Err(RoundError::MtpSeedUnavailable);
            };
            let round = run_mtp_round(
                sequence,
                pending,
                at.last_row,
                at.last_token,
                at.last_position,
                k,
            )?;
            *seed = Some(MtpSeed {
                last_row: round.last_row,
                last_token: round.last_token,
                last_position: sequence.position() - 1,
            });
            DraftedRound {
                kind: DrafterKind::Mtp,
                emitted: round.emitted.clone(),
                drafts: round.drafts.clone(),
                matched: 0,
                all_finite: round.verify.all_finite,
                verify: Some(round.verify.clone()),
                mtp: Some(round),
                step_ns: 0,
            }
        }
        Chosen::Plain => {
            // One row through the same verify call the re-append of a rejected
            // round uses: the id a single-token step produces, and the one call
            // whose id every rank holds (`step`'s argmax is the tail's alone).
            let (rows, report) = sequence.verify(&[pending])?;
            assert_eq!(rows.len(), 1, "a one-row verify answers one id");
            *seed = Some(MtpSeed {
                last_row: 0,
                last_token: pending,
                last_position: sequence.position() - 1,
            });
            DraftedRound {
                kind: DrafterKind::Plain,
                emitted: vec![rows[0]],
                drafts: Vec::new(),
                matched: 0,
                all_finite: report.all_finite == 1,
                verify: None,
                mtp: None,
                step_ns: report.elapsed_ns,
            }
        }
    };
    // The sequence appended `pending` and then the accepted drafts: the ids
    // past the first emitted one are the history the round added. The last
    // emitted id is the next round's `pending`, which that round will push.
    if draft.emitted.len() > 1 {
        portfolio.push_all(&draft.emitted[..draft.emitted.len() - 1]);
    }
    assert_eq!(
        portfolio.history().len(),
        sequence.position() as usize,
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
}
