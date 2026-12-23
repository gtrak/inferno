//! The suffix (n-gram) drafter: draft ids from the token history alone, with no
//! model pass (W9-SUFFIX, `.agents/tasks/w9-suffix-drafter-2026-12-17.md`).
//!
//! **What it is.** Structured output repeats itself — a JSON object's keys, a
//! tool call's boilerplate, a code block's indentation. When the trailing
//! history has an earlier occurrence of at least [`SuffixConfig::min_match`]
//! tokens, the tokens that followed that occurrence last time are the round's
//! drafts. The target verifies them exactly as it verifies an MTP draft
//! ([`super::mtp::run_round`] + [`super::speculate::Round::accept`]), so an
//! accepted suffix draft is the unassisted stream's id by the same argument as
//! an accepted MTP draft, and a rejected one costs only the verify rows the
//! engine already prices.
//!
//! **The index.** One n-gram index over the history: the trailing
//! `min_match`-token gram (FNV-1a over its ids) maps to the positions that gram
//! ended at, most recent last and bounded to [`SuffixConfig::candidates`]
//! entries per gram. A proposal scans those candidates most-recent-first,
//! extends each match backwards to the longest suffix it is (capped at
//! [`SuffixConfig::max_match`]), keeps the longest — ties to the more recent
//! occurrence — and takes the continuation that followed it: at most
//! [`SuffixConfig::drafts`] tokens, never past the end of the history.
//!
//! **Both bounds are stated because "the longest suffix match in the history"
//! is not what is computed without them.** The match is the longest among the
//! most recent `candidates` occurrences of the trailing gram, and a gram's
//! occurrence list holds only its `candidates` most recent ends. Everything
//! else is exact: the hash only selects candidates, every candidate's gram is
//! compared token for token, and every extension step compares actual ids.
//!
//! **The drafts are bounded by agreement, not by the winner alone**
//! ([`SuffixDrafter::agreed_prefix`]): a trailing gram that occurs more than
//! once with *different* continuations is a gram the history says is variable,
//! so only the prefix the occurrences agree on is drafted — and when they
//! disagree on the very next id, nothing is proposed and the portfolio falls
//! through to the module or a plain step. Without that bound a round spent
//! `drafts` verify rows on the continuation of a differing field and kept none
//! of them: on the served structured prompt half of the matched rounds did
//! exactly that (`.agents/tasks/w15-structdraft-2026-12-20.md`).
//!
//! **Two key lengths and a long table back the match up.** Beside the
//! `min_match`-gram index the drafter keeps
//! * a **long table** of `LONG_ORDER`-grams (the design of basalt's
//!   `src/spec/suffix_drafter.cpp`): a common short gram's candidate list
//!   fills with its newest repeats, while the longer key still finds an older
//!   source of the text being quoted;
//! * a **fallback** at `short_match` tokens, tried only when the
//!   `min_match`-gram has no occurrence at all in the history — a changed
//!   value token (`- 1 8` where the rows hold `- 1 5`..`- 1 7`) breaks the
//!   trigram while the two tokens before it still repeat with an agreeing
//!   continuation.
//!
//! `agreeing` on a [`SuffixMatch`] is how many occurrences corroborate the
//! first drafted id: `1` is a single uncorroborated occurrence — right for a
//! quoted stretch, wrong for a new value whose prefix happens to match — and
//! the portfolio gates those on the module's own first draft.
//!
//! **Determinism.** A pure function of the history and the config: no clock, no
//! randomness, and no iteration over a hash map's order (the candidate list is
//! a `VecDeque` in insertion order), so every rank of a layer split proposes
//! the same ids on the same round without a message between them.

use std::collections::{HashMap, VecDeque};

/// The FNV-1a offset basis: the same constant the spec tests of
/// [`super::speculate`] hash with.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// The FNV-1a prime.
const FNV_PRIME: u64 = 0x100_0000_01b3;
/// The long-table key length, basalt's `LONG_ORDER` (`suffix_drafter.hpp`): a
/// common short gram's list fills with its newest repeats; the longer key
/// still finds an older source of the quoted stretch.
const LONG_ORDER: usize = 8;

/// How a suffix drafter is configured. [`Default`] is the drafter with the
/// drafts off, the shipped default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SuffixConfig {
    /// Drafts one proposal may carry. `0` disables the drafter: it indexes the
    /// history and proposes nothing.
    pub drafts: usize,
    /// Shortest trailing suffix that earns a proposal, in tokens.
    pub min_match: usize,
    /// Longest match the backward extension walks before it stops.
    pub max_match: usize,
    /// Occurrences of the trailing gram examined per proposal, and the cap on
    /// each gram's occurrence list.
    pub candidates: usize,
    /// A shorter trailing key retried when the `min_match`-gram has **no**
    /// occurrence in the history; `0` disables the fallback. A value that is
    /// not shorter than `min_match` disables it too.
    pub short_match: usize,
}

impl Default for SuffixConfig {
    fn default() -> Self {
        Self {
            drafts: 0,
            min_match: 3,
            max_match: 32,
            candidates: 32,
            short_match: 2,
        }
    }
}

/// Why the suffix lookup produced (or did not produce) this round's proposal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SuffixLookup {
    /// The lookup was not attempted (the round was capped before drafting).
    #[default]
    NotAttempted,
    /// No continuable primary or fallback occurrence proposed an id.
    Miss,
    /// The primary trigram (or configured primary key) produced the proposal.
    Primary {
        /// The selected occurrence was present only in the 8-gram long table.
        long_only: bool,
    },
    /// The shorter fallback key produced the proposal.
    Short,
    /// Occurrences disagreed on the first continuation id.
    Agreement { short: bool },
}

/// A trailing suffix that matched an earlier occurrence, and what followed it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuffixMatch {
    /// Trailing history tokens that matched the earlier occurrence.
    pub matched: usize,
    /// Index of the token the earlier occurrence ended at.
    pub occurrence_end: usize,
    /// The continuation that followed that occurrence, `1..=drafts` tokens.
    pub drafts: Vec<u32>,
    /// Occurrences that reach the first continuation position and hold the
    /// drafted id there (the chosen occurrence included). `1` is a single
    /// uncorroborated occurrence; `2` or more is a gram the history repeats
    /// with the same next id.
    pub agreeing: usize,
}

/// The suffix drafter over one growing token history.
pub struct SuffixDrafter {
    config: SuffixConfig,
    tokens: Vec<u32>,
    /// Occurrences of each trailing `min_match`-gram.
    index: HashMap<u64, VecDeque<u32>>,
    /// Occurrences of each trailing `LONG_ORDER`-gram, the long table.
    long_index: HashMap<u64, VecDeque<u32>>,
    /// Occurrences of each trailing `short_match`-gram, the fallback key.
    short_index: HashMap<u64, VecDeque<u32>>,
}

impl SuffixDrafter {
    /// A drafter over an empty history.
    pub fn new(config: SuffixConfig) -> Self {
        assert!(
            config.min_match >= 1,
            "a suffix match is at least one token"
        );
        assert!(
            config.max_match >= config.min_match,
            "the match cap cannot be below the shortest match"
        );
        assert!(config.candidates >= 1, "a proposal examines a candidate");
        assert!(
            config.short_match == 0 || config.short_match >= 2,
            "a fallback key is at least a bigram"
        );
        Self {
            config,
            tokens: Vec::new(),
            index: HashMap::new(),
            long_index: HashMap::new(),
            short_index: HashMap::new(),
        }
    }

    /// The configuration this drafter was built with.
    pub fn config(&self) -> SuffixConfig {
        self.config
    }

    /// The history, in order.
    pub fn history(&self) -> &[u32] {
        &self.tokens
    }

    /// Appends one token and indexes every gram that now ends at it.
    pub fn push(&mut self, id: u32) {
        self.tokens.push(id);
        let end = self.tokens.len();
        let position = u32::try_from(end - 1).expect("a history position");
        let candidates = self.config.candidates;
        let min_match = self.config.min_match;
        if end >= min_match {
            let key = gram_key(&self.tokens[end - min_match..]);
            push_end(&mut self.index, key, position, candidates);
        }
        if end >= LONG_ORDER {
            let key = gram_key(&self.tokens[end - LONG_ORDER..]);
            push_end(&mut self.long_index, key, position, candidates);
        }
        if self.fallback_enabled() && end >= self.config.short_match {
            let key = gram_key(&self.tokens[end - self.config.short_match..]);
            push_end(&mut self.short_index, key, position, candidates);
        }
    }

    /// Whether the shorter fallback key is configured (shorter than the
    /// primary key and at least a bigram).
    fn fallback_enabled(&self) -> bool {
        self.config.short_match >= 2 && self.config.short_match < self.config.min_match
    }

    /// Appends a slice of history.
    pub fn push_all(&mut self, ids: &[u32]) {
        for id in ids {
            self.push(*id);
        }
    }

    /// Proposes the continuation of the longest trailing suffix that occurs
    /// earlier in the history, or `None` when the drafter is off, the history
    /// is too short, no earlier occurrence of a `min_match`-token suffix (nor,
    /// with the fallback configured, of its `short_match`-token fallback) has a
    /// continuation left inside the history, or the occurrences disagree on
    /// the id that follows ([`Self::agreed_prefix`]).
    pub fn propose(&self) -> Option<SuffixMatch> {
        self.propose_detailed().0
    }

    /// The proposal and the lookup class that produced it. This is the
    /// measurement seam for the portfolio: a miss and an agreement refusal are
    /// different reasons to fall through to the model head.
    pub fn propose_detailed(&self) -> (Option<SuffixMatch>, SuffixLookup) {
        if self.config.drafts == 0 {
            return (None, SuffixLookup::NotAttempted);
        }
        let count = self.tokens.len();
        let min_match = self.config.min_match;
        if count <= min_match {
            return (None, SuffixLookup::Miss);
        }
        let trailing_start = count - min_match;
        let key = gram_key(&self.tokens[trailing_start..]);
        // The long table adds the older occurrences a saturated short list has
        // dropped; the short index holds the newest `candidates` occurrences.
        let mut ends: Vec<u32> = self
            .index
            .get(&key)
            .map(|list| list.iter().copied().collect())
            .unwrap_or_default();
        if count >= LONG_ORDER {
            let long_key = gram_key(&self.tokens[count - LONG_ORDER..]);
            if let Some(long) = self.long_index.get(&long_key) {
                for &position in long {
                    if !ends.contains(&position) {
                        ends.push(position);
                    }
                }
            }
        }
        // Recency is position order: the ranking's ties keep the most recent
        // occurrence, and the loop below walks the candidates newest-first.
        ends.sort_unstable();
        match self.propose_from(min_match, ends) {
            Ok(found) => {
                let occurrence_end =
                    u32::try_from(found.occurrence_end).expect("a history position");
                let long_only = count >= LONG_ORDER
                    && self
                        .long_index
                        .get(&gram_key(&self.tokens[count - LONG_ORDER..]))
                        .is_some_and(|list| list.contains(&occurrence_end))
                    && !self
                        .index
                        .get(&key)
                        .is_some_and(|list| list.contains(&occurrence_end));
                return (Some(found), SuffixLookup::Primary { long_only });
            }
            Err(ProposalMiss::Disagree) => {
                return (None, SuffixLookup::Agreement { short: false });
            }
            Err(ProposalMiss::NoMatch) => {}
        }
        // The fallback only fires when the primary key has **no occurrence at
        // all**: a gram the history shows twice with different continuations
        // also shows those continuations at its shorter suffix, so retrying a
        // shorter key there could only weaken the agreement bound.
        if self.fallback_enabled() {
            let short = self.config.short_match;
            if count <= short {
                return (None, SuffixLookup::Miss);
            }
            let short_key = gram_key(&self.tokens[count - short..]);
            let ends: Vec<u32> = self
                .short_index
                .get(&short_key)
                .map(|list| list.iter().copied().collect())
                .unwrap_or_default();
            if ends.is_empty() {
                return (None, SuffixLookup::Miss);
            }
            let mut ends = ends;
            ends.sort_unstable();
            return match self.propose_from(short, ends) {
                Ok(found) => (Some(found), SuffixLookup::Short),
                Err(ProposalMiss::NoMatch) => (None, SuffixLookup::Miss),
                Err(ProposalMiss::Disagree) => (None, SuffixLookup::Agreement { short: true }),
            };
        }
        (None, SuffixLookup::Miss)
    }

    /// The proposal over one key length's candidate `ends`: the longest
    /// match's continuation, bounded by agreement.
    fn propose_from(&self, key_len: usize, ends: Vec<u32>) -> Result<SuffixMatch, ProposalMiss> {
        let count = self.tokens.len();
        let trailing_start = count - key_len;
        let trailing = &self.tokens[trailing_start..];
        // The hash only selected the candidates; the gram itself is compared
        // token for token so a collision cannot propose anything, and an
        // occurrence with no token after it cannot continue.
        let mut matching: Vec<usize> = Vec::with_capacity(ends.len());
        for position in ends {
            let end = usize::try_from(position).expect("a history position");
            if end + 1 >= count || end + 1 < key_len {
                continue;
            }
            if self.tokens[end + 1 - key_len..=end].eq(trailing) {
                matching.push(end);
            }
        }
        if matching.is_empty() {
            return Err(ProposalMiss::NoMatch);
        }
        // The rank is the drafts a candidate can supply first, then how long
        // its match is: a longer match that ends near the history's end drafts
        // fewer tokens than a shorter one with a full continuation, and the
        // round's value is the ids it verifies. Ties keep the most recent
        // occurrence (the loop runs most-recent-first and replaces only on a
        // strictly better rank), whose continuation is the fresher context.
        let mut best: Option<(usize, usize, usize)> = None;
        for &end in matching.iter().rev() {
            let available = count - (end + 1);
            let take = self.config.drafts.min(available);
            if take == 0 {
                continue;
            }
            let mut matched = key_len;
            while matched < self.config.max_match
                && end >= matched
                && count > matched
                && self.tokens[end - matched] == self.tokens[count - 1 - matched]
            {
                matched += 1;
            }
            if best.is_none_or(|(best_take, best_matched, _)| {
                (take, matched) > (best_take, best_matched)
            }) {
                best = Some((take, matched, end));
            }
        }
        let (take, matched, end) = best.ok_or(ProposalMiss::NoMatch)?;
        // A longer backward match is what distinguishes the selected source
        // from a common short gram. Only occurrences with that same extended
        // match vote on its continuation; a different continuation after a
        // shorter gram must not veto a unique long source.
        let matching: Vec<usize> = matching
            .into_iter()
            .filter(|&other| {
                other + 1 >= matched
                    && self.tokens[other + 1 - matched..=other].eq(&self.tokens[count - matched..])
            })
            .collect();
        let (agreed, agreeing) = self.agreed_prefix(&matching, end, take);
        if agreed == 0 {
            return Err(ProposalMiss::Disagree);
        }
        assert!(matched >= key_len && matched <= self.config.max_match);
        assert!(agreed <= take && agreed <= self.config.drafts);
        Ok(SuffixMatch {
            matched,
            occurrence_end: end,
            drafts: self.tokens[end + 1..end + 1 + agreed].to_vec(),
            agreeing,
        })
    }

    /// How many of the chosen occurrence's `take` drafted tokens the other
    /// occurrences agree with, and how many occurrences corroborate the first
    /// drafted id.
    ///
    /// **The agreement bound.** A gram that occurs more than once with
    /// different continuations is a gram the history says is *variable* — a
    /// JSON field's value, a row's differing cell — and a draft past the point
    /// where the occurrences part is a guess the round pays rows to verify and
    /// cannot keep. So position `j` of the continuation is drafted only when
    /// every occurrence that *reaches* that position holds the same token
    /// there; an occurrence too close to the history's end to reach it does not
    /// vote. The first disagreement ends the proposal, and a disagreement at
    /// position 0 proposes nothing at all: the drafter falls through to the
    /// module (portfolio) or to a plain step instead of spending `drafts`
    /// verify rows on ids the history already contradicts.
    ///
    /// Measured on the served structured prompt (`.agents/tasks/\
    /// w15-structdraft-2026-12-20.md`): of the rounds that matched, half
    /// drafted the continuation of a *differing* field and kept nothing, at 5
    /// verify rows each; they are plain steps now.
    ///
    /// The returned count is the occurrences reaching position 0 that hold the
    /// chosen first token: `1` is a single occurrence with nothing to
    /// corroborate it, `2` or more is a repeat the history shows more than
    /// once.
    fn agreed_prefix(&self, matching: &[usize], end: usize, take: usize) -> (usize, usize) {
        assert!(take >= 1, "a proposal carries a draft");
        let count = self.tokens.len();
        let mut agreed = 0usize;
        let mut agreeing = 0usize;
        while agreed < take {
            let wanted = self.tokens[end + 1 + agreed];
            for &other in matching {
                // An occurrence that ends too near the history's end to reach
                // this position has nothing to say about it.
                if other + 1 + agreed >= count {
                    continue;
                }
                if self.tokens[other + 1 + agreed] != wanted {
                    return (agreed, agreeing);
                }
                if agreed == 0 {
                    agreeing += 1;
                }
            }
            agreed += 1;
        }
        (agreed, agreeing)
    }
}

/// Why one key length's candidate search did not yield a proposal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProposalMiss {
    NoMatch,
    Disagree,
}

/// Appends `position` to the gram `key`'s bounded occurrence list.
fn push_end(index: &mut HashMap<u64, VecDeque<u32>>, key: u64, position: u32, candidates: usize) {
    let ends = index.entry(key).or_default();
    ends.push_back(position);
    while ends.len() > candidates {
        ends.pop_front();
    }
}

/// FNV-1a over a gram's ids: selects candidate occurrences, never decides a
/// match on its own.
fn gram_key(gram: &[u32]) -> u64 {
    assert!(!gram.is_empty(), "a gram has at least one token");
    let mut hash = FNV_OFFSET;
    for id in gram {
        hash = (hash ^ u64::from(*id)).wrapping_mul(FNV_PRIME);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enabled(drafts: usize, min_match: usize) -> SuffixDrafter {
        SuffixDrafter::new(SuffixConfig {
            drafts,
            min_match,
            // The tests below predate the shorter-key fallback and isolate the
            // primary threshold; the fallback has its own tests.
            short_match: 0,
            ..SuffixConfig::default()
        })
    }

    /// A drafter with the shorter-key fallback enabled at two tokens.
    fn with_fallback(drafts: usize, min_match: usize) -> SuffixDrafter {
        SuffixDrafter::new(SuffixConfig {
            drafts,
            min_match,
            short_match: 2,
            ..SuffixConfig::default()
        })
    }

    /// The shipped default is off: it indexes the history and proposes nothing.
    #[test]
    fn the_default_configuration_proposes_nothing() {
        let mut drafter = SuffixDrafter::new(SuffixConfig::default());
        drafter.push_all(&[1, 2, 3, 1, 2, 3, 1, 2]);
        assert_eq!(drafter.propose(), None);
        assert_eq!(drafter.history().len(), 8);
    }

    /// The lever: a repeated block's continuation is proposed verbatim.
    #[test]
    fn a_repeated_block_proposes_the_continuation_that_followed_it_last_time() {
        let mut drafter = enabled(4, 3);
        // Two copies of a six-token block, then the start of a third.
        drafter.push_all(&[10, 11, 12, 13, 14, 15, 10, 11, 12, 13, 14, 15, 10, 11, 12]);
        let found = drafter.propose().expect("a match of three tokens exists");
        // The extension walks back through the second copy and into the first:
        // nine tokens of the tail are a repeat, so the proposal is the
        // continuation of the *earlier* copy's twelve-token block.
        assert_eq!(found.matched, 9);
        assert_eq!(found.occurrence_end, 8);
        assert_eq!(
            found.drafts,
            vec![13, 14, 15, 10],
            "the four-token continuation walks past the earlier block into the next"
        );
    }

    /// The longest trailing match wins even when a shorter one is more recent.
    #[test]
    fn the_longest_suffix_match_wins() {
        let mut drafter = enabled(2, 2);
        // The tail is a verbatim repeat of the earlier block, so the only
        // occurrence of the two-token tail gram that reaches a continuation is
        // the earlier copy: `5 6 7 8` matches and its continuation is drafted.
        drafter.push_all(&[5, 6, 7, 8, 5, 6, 7, 8]);
        let found = drafter.propose().expect("the block repeats");
        assert_eq!(found.matched, 4);
        assert_eq!(found.drafts, vec![5, 6]);
        // A tail whose only repeated suffix is the last two tokens matches two.
        let mut short = enabled(2, 2);
        short.push_all(&[5, 6, 7, 8, 9, 6, 7]);
        let found = short.propose().expect("the two-token suffix repeats");
        assert_eq!(found.matched, 2);
        assert_eq!(found.drafts, vec![8, 9]);
    }

    /// One `min_match`-gram with two *different* continuations is a gram the
    /// history says is variable: the drafter has no evidence for the next id and
    /// proposes nothing, however recent an occurrence is.
    #[test]
    fn occurrences_that_disagree_on_the_next_id_propose_nothing() {
        let mut drafter = enabled(2, 3);
        // `9 8 7` ends at index 2 (continuation `6 5`) and at index 7
        // (continuation `4 3`); the tail ends with `9 8 7`.
        drafter.push_all(&[6, 5, 9, 8, 7, 6, 5, 9, 8, 7, 4, 3, 9, 8, 7]);
        assert_eq!(
            drafter.propose(),
            None,
            "the two occurrences disagree on the id after the gram"
        );
    }

    /// Occurrences that agree keep the most recent one as the occurrence: the
    /// fresher context names the same continuation either way.
    #[test]
    fn agreeing_occurrences_keep_the_most_recent_occurrence() {
        let mut drafter = enabled(2, 3);
        // `9 8 7` ends at index 2 (followed by `4 3 6 5`) and at index 9
        // (followed by `4 3`): both continuations are the same two tokens.
        drafter.push_all(&[9, 8, 7, 4, 3, 6, 5, 9, 8, 7, 4, 3, 9, 8, 7]);
        let found = drafter.propose().expect("both occurrences agree");
        assert_eq!(found.matched, 3);
        assert_eq!(found.occurrence_end, 9, "the more recent occurrence");
        assert_eq!(found.drafts, vec![4, 3]);
    }

    /// A draft stops where two occurrences of the trailing gram part company,
    /// and the occurrence too close to the history's end to reach a later
    /// position does not veto it.
    #[test]
    fn the_drafts_stop_where_the_occurrences_part_company() {
        let mut drafter = enabled(4, 2);
        // `7 8` ends at index 1 (continuation `9 1 2 3`) and at index 7
        // (continuation `9 1 4`): they agree on `9 1` and differ at `4`, and the
        // tail `7 8` itself is the third occurrence with no continuation.
        drafter.push_all(&[7, 8, 9, 1, 2, 3, 7, 8, 9, 1, 4, 7, 8]);
        let found = drafter.propose().expect("the two occurrences agree twice");
        assert_eq!(found.drafts, vec![9, 1], "the agreed prefix only");
        // A repeating block whose earlier occurrence is shorter than `drafts`
        // still drafts the full depth: past its own end an occurrence has no
        // token to vote with.
        let mut cyclic = enabled(4, 2);
        cyclic.push_all(&[1, 2, 3, 1, 2, 3, 1, 2]);
        let found = cyclic.propose().expect("the cycle repeats");
        assert_eq!(
            found.drafts,
            vec![3, 1, 2, 3],
            "a periodic history drafts the whole depth"
        );
    }

    /// No earlier occurrence of a `min_match`-token suffix: no proposal.
    #[test]
    fn a_suffix_with_no_earlier_occurrence_proposes_nothing() {
        let mut drafter = enabled(4, 3);
        drafter.push_all(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2]);
        assert_eq!(drafter.propose(), None);
    }

    /// A match shorter than `min_match` earns nothing, however suggestive.
    #[test]
    fn a_match_shorter_than_the_threshold_proposes_nothing() {
        // `1 2 3` repeats; the trailing four tokens `9 1 2 3` do not.
        let history = [5u32, 1, 2, 3, 9, 1, 2, 3];
        let mut strict = enabled(4, 4);
        strict.push_all(&history);
        assert_eq!(strict.propose(), None, "the four-token suffix is unique");
        let mut loose = enabled(4, 3);
        loose.push_all(&history);
        let found = loose.propose().expect("the three-token suffix repeats");
        assert_eq!(found.matched, 3);
        assert_eq!(found.occurrence_end, 3);
        assert_eq!(
            found.drafts,
            vec![9, 1, 2, 3],
            "what followed the earlier occurrence, up to the draft depth"
        );
    }

    /// The proposal is capped at `drafts` and at the history left after the
    /// occurrence.
    #[test]
    fn the_proposal_is_capped_at_the_draft_depth() {
        let mut drafter = enabled(2, 2);
        drafter.push_all(&[1, 2, 3, 4, 5, 6, 1, 2]);
        let found = drafter.propose().expect("`1 2` repeats");
        assert_eq!(found.drafts, vec![3, 4], "capped at two drafts");

        let mut deeper = enabled(4, 2);
        deeper.push_all(&[1, 2, 3, 4, 5, 6, 1, 2]);
        let found = deeper.propose().expect("`1 2` repeats");
        assert_eq!(found.drafts, vec![3, 4, 5, 6]);

        // A depth deeper than the history left after the earlier occurrence
        // stops at the history's end.
        let mut capped = enabled(6, 2);
        capped.push_all(&[1, 2, 3, 4, 1, 2]);
        let found = capped.propose().expect("`1 2` repeats");
        assert_eq!(
            found.drafts,
            vec![3, 4, 1, 2],
            "never past the history's end"
        );
    }

    /// The trailing gram's own occurrence is never its own continuation: a
    /// history whose trailing gram has no earlier occurrence proposes nothing.
    #[test]
    fn the_trailing_gram_is_never_its_own_continuation() {
        let mut drafter = enabled(4, 2);
        drafter.push_all(&[1, 2, 3, 4, 5]);
        assert_eq!(drafter.propose(), None);
        // `5 1` has no earlier occurrence either.
        drafter.push(1);
        assert_eq!(drafter.propose(), None);
        // Nor does `3 5`, the gram after the next token.
        drafter.push(5);
        assert_eq!(drafter.propose(), None);
    }

    /// Incremental pushes and one bulk push are the same drafter: the index is
    /// maintained per token, so a live sequence and a replayed history agree.
    #[test]
    fn the_drafter_is_incremental() {
        let transcript: Vec<u32> = vec![
            7, 8, 9, 7, 8, 9, 7, 8, 9, 4, 5, 6, 7, 8, 9, 7, 8, 9, 1, 2, 3, 7, 8, 9, 7, 8,
        ];
        let mut bulk = enabled(3, 3);
        bulk.push_all(&transcript);
        let mut live = enabled(3, 3);
        for id in &transcript {
            live.push(*id);
        }
        assert_eq!(live.propose(), bulk.propose());
        // And every prefix agrees: the proposal at step `i` depends only on the
        // history `0..i`.
        for stop in 3..transcript.len() {
            let mut prefix = enabled(3, 3);
            prefix.push_all(&transcript[..stop]);
            let mut stepped = enabled(3, 3);
            for id in &transcript[..stop] {
                stepped.push(*id);
            }
            assert_eq!(stepped.propose(), prefix.propose(), "at prefix {stop}");
        }
    }

    /// A shorter match with a full continuation beats a longer one that ends
    /// too close to the history's end to supply the drafts — and a trailing gram
    /// that repeats itself is two occurrences that disagree on the id after it,
    /// which earns nothing.
    #[test]
    fn more_continuation_beats_a_longer_match_that_runs_out() {
        // `10 11 12` occurs at index 3..=5 (continuation `13 12 10 11`) and at
        // index 8..=10 (continuation `10 11 12` — the gram running into a copy
        // of itself): the two disagree on the id after it, so nothing is
        // proposed.
        let mut ambiguous = enabled(4, 3);
        ambiguous.push_all(&[7, 8, 9, 10, 11, 12, 13, 12, 10, 11, 12, 10, 11, 12]);
        assert_eq!(
            ambiguous.propose(),
            None,
            "the occurrences disagree on the id after `10 11 12`"
        );
        // Two agreeing occurrences whose continuations both span the draft
        // depth: the longer match names the occurrence.
        let mut drafter = enabled(4, 3);
        drafter.push_all(&[1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3]);
        let found = drafter.propose().expect("both occurrences agree");
        assert_eq!(found.matched, 8, "the tail repeats two tokens of the block");
        assert_eq!(found.occurrence_end, 7);
        assert_eq!(found.drafts, vec![4, 5, 1, 2]);
    }

    /// A JSON-shaped transcript: the boilerplate of the previous record is
    /// proposed once its own tokens re-match after a varying field.
    #[test]
    fn a_json_transcript_proposes_the_boilerplate_of_the_previous_record() {
        // Ids stand in for tokens: `{`, `"city"`, `:`, city, `,`, `"unit"`,
        // `:`, `"celsius"`, `}`, then the same record for another city.
        let record = |city: u32| vec![1u32, 2, 3, city, 4, 5, 6, 7, 8];
        let mut drafter = enabled(4, 3);
        drafter.push_all(&record(10));
        drafter.push_all(&record(11));
        // A third record whose city differs: the boilerplate after the city
        // re-matches once three of its tokens stand.
        drafter.push_all(&[1, 2, 3, 12]);
        assert_eq!(drafter.propose(), None, "the new city breaks the suffix");
        drafter.push_all(&[4, 5]);
        assert_eq!(
            drafter.propose(),
            None,
            "two shared tokens are below min_match"
        );
        drafter.push(6);
        let found = drafter.propose().expect("`4 5 6` repeats");
        assert_eq!(found.matched, 3);
        assert_eq!(
            found.drafts,
            vec![7, 8, 1, 2],
            "the boilerplate, then the next record's start"
        );
    }

    /// A hash collision cannot propose anything: the gram is compared token for
    /// token.
    #[test]
    fn a_candidate_whose_gram_differs_is_not_a_match() {
        let mut drafter = enabled(4, 2);
        drafter.push_all(&[1, 2, 3, 4]);
        // Plant a wrong candidate under the trailing gram's key: the proposal
        // must reject it on the token comparison.
        drafter.push_all(&[9, 10]);
        let key = gram_key(&[9, 10]);
        let bogus = u32::try_from(drafter.history().len() - 4).expect("a position");
        drafter
            .index
            .get_mut(&key)
            .expect("the gram is indexed")
            .push_front(bogus);
        assert_eq!(
            drafter.propose(),
            None,
            "the gram at the planted position is `1 2`, not `9 10`"
        );
    }

    /// A changed value token breaks the `min_match`-gram; the fallback key is
    /// the trailing two tokens, which still repeat with an agreeing
    /// continuation.
    #[test]
    fn a_broken_primary_gram_falls_back_to_the_shorter_key() {
        // Two occurrences of `7 8` followed by `9 10`, with the third trigram
        // (`9 7 8`) unique: the trigram has no occurrence at all, so the
        // bigram `7 8` is retried.
        let mut drafter = with_fallback(2, 3);
        drafter.push_all(&[1, 7, 8, 9, 10, 2, 7, 8, 9, 10, 9, 7, 8]);
        let found = drafter
            .propose()
            .expect("the trigram is unique, the trailing bigram repeats");
        assert_eq!(found.matched, 2, "the fallback key is two tokens");
        assert_eq!(found.occurrence_end, 7, "the more recent occurrence");
        assert_eq!(found.drafts, vec![9, 10]);
        assert_eq!(found.agreeing, 2, "both occurrences share the next id");
    }

    /// The fallback's continuation is still bounded by agreement across its
    /// occurrences.
    #[test]
    fn the_fallback_keeps_the_agreement_bound() {
        let mut drafter = with_fallback(4, 3);
        // `7 8` occurs twice with continuations `9 10` and `9 20`; the tail's
        // trigram `5 7 8` is unique, so the bigram `7 8` is retried and its
        // occurrences agree on `9` only.
        drafter.push_all(&[7, 8, 9, 10, 3, 7, 8, 9, 20, 5, 7, 8]);
        let found = drafter.propose().expect("the bigram repeats");
        assert_eq!(found.drafts, vec![9], "the agreed prefix only");
        assert_eq!(found.agreeing, 2);
    }

    /// The long table recovers an older occurrence the short gram's bounded
    /// list has dropped, and its longer match wins the proposal.
    #[test]
    fn the_long_table_finds_an_older_occurrence_the_short_list_dropped() {
        let mut drafter = SuffixDrafter::new(SuffixConfig {
            drafts: 2,
            min_match: 3,
            candidates: 2,
            ..SuffixConfig::default()
        });
        // The old source of the eight-token block `60..67`, then three filler
        // rows ending in the trailing trigram `65 66 67` with the same
        // continuation, saturating the short gram's two-slot list.
        drafter.push_all(&[60, 61, 62, 63, 64, 65, 66, 67, 70, 71]);
        drafter.push_all(&[1, 65, 66, 67, 70, 71]);
        drafter.push_all(&[2, 65, 66, 67, 70, 71]);
        drafter.push_all(&[3, 65, 66, 67, 70, 71]);
        drafter.push_all(&[60, 61, 62, 63, 64, 65, 66, 67]);
        let found = drafter.propose().expect("the block repeats");
        assert_eq!(
            found.matched, 8,
            "only the 8-gram table holds the eight-token source"
        );
        assert_eq!(found.occurrence_end, 7, "the old 8-gram occurrence");
        assert_eq!(found.drafts, vec![70, 71]);
        assert_eq!(
            found.agreeing, 1,
            "only the selected eight-token source votes; shorter trigram rows do not veto it"
        );
    }

    /// `agreeing` counts the occurrences that share the first drafted id.
    #[test]
    fn agreeing_counts_the_occurrences_that_share_the_first_drafted_id() {
        let mut corroborated = enabled(2, 3);
        corroborated.push_all(&[1, 2, 3, 40, 41, 9, 1, 2, 3, 40, 41, 1, 2, 3]);
        let found = corroborated.propose().expect("two rows agree");
        assert_eq!(
            found.agreeing, 2,
            "the two occurrences that reach the next id"
        );
        assert_eq!(found.drafts, vec![40, 41]);
        let mut unique = enabled(2, 3);
        unique.push_all(&[1, 2, 3, 40, 41, 1, 2, 3]);
        let found = unique.propose().expect("one occurrence");
        assert_eq!(
            found.agreeing, 1,
            "a single occurrence corroborates nothing"
        );
    }
}
