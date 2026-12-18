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
}

impl Default for SuffixConfig {
    fn default() -> Self {
        Self {
            drafts: 0,
            min_match: 3,
            max_match: 32,
            candidates: 32,
        }
    }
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
}

/// The suffix drafter over one growing token history.
pub struct SuffixDrafter {
    config: SuffixConfig,
    tokens: Vec<u32>,
    index: HashMap<u64, VecDeque<u32>>,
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
        Self {
            config,
            tokens: Vec::new(),
            index: HashMap::new(),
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

    /// Appends one token and indexes the gram that now ends at it.
    pub fn push(&mut self, id: u32) {
        self.tokens.push(id);
        let end = self.tokens.len();
        if end < self.config.min_match {
            return;
        }
        let key = gram_key(&self.tokens[end - self.config.min_match..]);
        let position = u32::try_from(end - 1).expect("a history position");
        let ends = self.index.entry(key).or_default();
        ends.push_back(position);
        while ends.len() > self.config.candidates {
            ends.pop_front();
        }
    }

    /// Appends a slice of history.
    pub fn push_all(&mut self, ids: &[u32]) {
        for id in ids {
            self.push(*id);
        }
    }

    /// Proposes the continuation of the longest trailing suffix that occurs
    /// earlier in the history, or `None` when the drafter is off, the history
    /// is too short, or no earlier occurrence of a `min_match`-token suffix has
    /// a continuation left inside the history.
    pub fn propose(&self) -> Option<SuffixMatch> {
        if self.config.drafts == 0 {
            return None;
        }
        let count = self.tokens.len();
        let min_match = self.config.min_match;
        if count <= min_match {
            return None;
        }
        let suffix_start = count - min_match;
        let key = gram_key(&self.tokens[suffix_start..]);
        let ends = self.index.get(&key)?;
        let trailing = &self.tokens[suffix_start..];
        // The rank is the drafts a candidate can supply first, then how long
        // its match is: a longer match that ends near the history's end drafts
        // fewer tokens than a shorter one with a full continuation, and the
        // round's value is the ids it verifies. Ties keep the most recent
        // occurrence (the loop runs most-recent-first and replaces only on a
        // strictly better rank), whose continuation is the fresher context.
        let mut best: Option<(usize, usize, usize)> = None;
        for &position in ends.iter().rev() {
            let end = usize::try_from(position).expect("a history position");
            // The continuation must be a token the history already holds. This
            // also skips the trailing gram's own occurrence at the last token.
            if end + 1 >= count {
                continue;
            }
            // The hash only selected the candidates; the gram itself is
            // compared token for token so a collision cannot propose anything.
            if !self.tokens[end + 1 - min_match..=end].eq(trailing) {
                continue;
            }
            let available = count - (end + 1);
            let take = self.config.drafts.min(available);
            if take == 0 {
                continue;
            }
            let mut matched = min_match;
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
        let (take, matched, end) = best?;
        assert!(matched >= min_match && matched <= self.config.max_match);
        assert!(take >= 1 && take <= self.config.drafts);
        Some(SuffixMatch {
            matched,
            occurrence_end: end,
            drafts: self.tokens[end + 1..end + 1 + take].to_vec(),
        })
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
        // `7 8` occurs just before the tail, `5 6 7 8` earlier still; the
        // tail's last four tokens are `5 6 7 8`? No: the tail is `5 6 7 8 5 6 7 8`,
        // so the longest trailing suffix with an earlier occurrence is `5 6 7 8`
        // (the earlier copy), not the one-token-shorter `6 7 8`.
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

    /// Equal-length matches keep the more recent occurrence.
    #[test]
    fn equal_length_matches_keep_the_most_recent_occurrence() {
        let mut drafter = enabled(2, 3);
        // `9 8 7` ends at index 2 (continuation `6 5`) and at index 7
        // (continuation `4 3`); the tail ends with `9 8 7`, and the extension
        // backwards stops at the history's start and the diverging neighbours.
        drafter.push_all(&[6, 5, 9, 8, 7, 6, 5, 9, 8, 7, 4, 3, 9, 8, 7]);
        let found = drafter.propose().expect("two occurrences exist");
        assert_eq!(found.matched, 3);
        assert_eq!(found.occurrence_end, 9, "the more recent occurrence");
        assert_eq!(found.drafts, vec![4, 3]);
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
    /// too close to the history's end to supply the drafts.
    #[test]
    fn more_continuation_beats_a_longer_match_that_runs_out() {
        // The trailing gram `10 11 12` occurs at index 3..=5 (seven tokens of
        // continuation) and at index 8..=10 (three tokens of continuation, and
        // its match extends one token further backwards). The round verifies
        // the ids it gets: four drafts from the earlier occurrence beat three
        // from the longer match.
        let mut drafter = enabled(4, 3);
        drafter.push_all(&[7, 8, 9, 10, 11, 12, 13, 12, 10, 11, 12, 10, 11, 12]);
        let found = drafter.propose().expect("both occurrences are matches");
        assert_eq!(
            found.drafts,
            vec![13, 12, 10, 11],
            "the occurrence with four tokens of continuation wins"
        );
        assert_eq!(found.matched, 3);
        assert_eq!(found.occurrence_end, 5);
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
}
