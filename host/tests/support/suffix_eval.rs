//! The offline suffix-drafter evaluation over a recorded greedy stream.
//!
//! The engine's round emits the target's own id at the first disagreement
//! (`engine::speculate::Round::accept`), so the assisted stream of a recorded
//! unassisted stream is that stream id for id; what a recorded stream can be
//! asked is **how much of it a suffix drafter would have drafted**, which is
//! the accept rate and the ids per round the live round would have measured at
//! that depth. Running the round loop over the recorded ids costs no device, so
//! a depth the core cannot verify yet (`k = 8`: nine rows, past
//! `mtp_k_max + 1 = 5`) can still be quoted as an acceptance number — clearly
//! labelled offline, never as a wall.

use inferno_host::engine::speculate::Round;
use inferno_host::engine::suffix::{SuffixConfig, SuffixDrafter};

use super::stream::RecordedStream;

/// What one `(drafts, min_match)` offline evaluation found.
#[derive(Debug, Clone)]
pub struct EvalReport {
    /// Drafts a round proposed (the depth under test).
    pub drafts: usize,
    /// Shortest suffix match that earned a proposal.
    pub min_match: usize,
    /// Rounds the loop ran over the recorded stream.
    pub rounds: usize,
    /// Emitted ids the loop consumed (`sum` of ids per round).
    pub ids: usize,
    /// Drafts proposed, summed over the rounds.
    pub proposed: usize,
    /// Drafts the target agreed with, summed over the rounds.
    pub accepted: usize,
    /// Rounds where a suffix match existed at all.
    pub matched_rounds: usize,
    /// Hits per draft index (`drafts[i] == verified[i]`).
    pub index_hits: Vec<usize>,
    /// Opportunities per draft index.
    pub index_opportunities: Vec<usize>,
    /// Rounds by ids emitted (`1..=drafts + 1`).
    pub histogram: Vec<usize>,
    /// Trailing tokens matched, one entry a matched round.
    pub matched_lengths: Vec<usize>,
}

impl EvalReport {
    /// Mean ids a round emitted.
    pub fn ids_per_round(&self) -> f64 {
        self.ids as f64 / self.rounds as f64
    }

    /// `α̂` per draft index: the marginal rate `drafts[i] == verified[i]`.
    pub fn alpha(&self, index: usize) -> f64 {
        let opportunities = self.index_opportunities[index];
        if opportunities == 0 {
            f64::NAN
        } else {
            self.index_hits[index] as f64 / opportunities as f64
        }
    }
}

/// Runs the suffix-only drafted round loop over a recorded stream: the same
/// history bookkeeping as `engine::drafter::run_drafted_round`, with the target
/// taken to be the recorded ids.
pub fn evaluate_suffix(stream: &RecordedStream, drafts: usize, min_match: usize) -> EvalReport {
    let emitted = stream.emitted();
    assert!(
        !emitted.is_empty(),
        "a recorded stream emitted at least one id"
    );
    let mut drafter = SuffixDrafter::new(SuffixConfig {
        drafts,
        min_match,
        ..SuffixConfig::default()
    });
    drafter.push_all(stream.prompt());
    let mut report = EvalReport {
        drafts,
        min_match,
        rounds: 0,
        ids: 0,
        proposed: 0,
        accepted: 0,
        matched_rounds: 0,
        index_hits: vec![0; drafts],
        index_opportunities: vec![0; drafts],
        histogram: vec![0; drafts + 2],
        matched_lengths: Vec::new(),
    };
    let mut out = vec![0u32; drafts + 1];
    // `pending` is `emitted[cursor]`; the history is the prompt plus
    // `emitted[..cursor]`, the invariant `run_drafted_round` maintains.
    let mut cursor = 0usize;
    // A round verifies `drafts + 1` ids past the pending one, so the recorded
    // stream's last id is the final pending with no verified row behind it.
    while cursor + 1 < emitted.len() {
        let pending = emitted[cursor];
        drafter.push(pending);
        let mut round_drafts: Vec<u32> = Vec::new();
        let mut matched = 0usize;
        if let Some(found) = drafter.propose() {
            report.matched_rounds += 1;
            report.matched_lengths.push(found.matched);
            round_drafts = found.drafts;
            matched = found.matched;
        }
        // Never draft past the end of the recorded stream: there is no
        // verified row to compare a draft beyond it against.
        let rows_after = emitted.len() - (cursor + 1);
        round_drafts.truncate(rows_after - 1);
        let verified: Vec<u32> = (0..=round_drafts.len())
            .map(|offset| emitted[cursor + 1 + offset])
            .collect();
        let accepted = Round {
            drafts: &round_drafts,
            verified: &verified,
        }
        .accept(&mut out[..round_drafts.len() + 1])
        .expect("a well-shaped round");
        let stood = usize::try_from(accepted.drafted).expect("a count");
        let take = usize::try_from(accepted.emitted).expect("a count");
        for (index, draft) in round_drafts.iter().enumerate() {
            report.index_opportunities[index] += 1;
            if verified[index] == *draft {
                report.index_hits[index] += 1;
            }
        }
        if std::env::var("INFERNO_SUFFIX_TRACE").is_ok_and(|value| value == "1") {
            eprintln!(
                "drafts {drafts} round {} cursor {cursor} pending {pending}: matched {matched}, \
                 {} draft(s) {round_drafts:?} stood {stood} takes {take}",
                report.rounds,
                round_drafts.len()
            );
        }
        report.proposed += round_drafts.len();
        report.accepted += stood;
        report.histogram[take.min(drafts + 1)] += 1;
        report.rounds += 1;
        report.ids += take;
        // The accepted drafts are the history the round added after `pending`.
        if stood > 0 {
            drafter.push_all(&out[..stood]);
        }
        cursor += take;
    }
    assert_eq!(
        report.ids,
        emitted.len() - 1,
        "the loop consumes every id of the stream but the last pending one"
    );
    report
}

/// The suffix drafter's prediction next to the prompt's own continuing tokens:
/// for every position `i` of `ids[from..]`, the drafter is built over
/// `ids[..i]` and its proposal is compared with `ids[i..]`. A prompt whose
/// repeated blocks are token-identical is what a suffix drafter drafts, so this
/// is the prompt-design check — not a measurement of the model's output.
pub fn probe_history(ids: &[u32], drafts: usize, min_match: usize, from: usize) -> EvalReport {
    let mut report = EvalReport {
        drafts,
        min_match,
        rounds: 0,
        ids: 0,
        proposed: 0,
        accepted: 0,
        matched_rounds: 0,
        index_hits: vec![0; drafts],
        index_opportunities: vec![0; drafts],
        histogram: vec![0; drafts + 2],
        matched_lengths: Vec::new(),
    };
    let mut drafter = SuffixDrafter::new(SuffixConfig {
        drafts,
        min_match,
        ..SuffixConfig::default()
    });
    drafter.push_all(&ids[..from.min(ids.len())]);
    let mut out = vec![0u32; drafts + 1];
    let mut cursor = from.min(ids.len());
    while cursor + 1 < ids.len() {
        drafter.push(ids[cursor]);
        let mut round_drafts: Vec<u32> = Vec::new();
        if let Some(found) = drafter.propose() {
            report.matched_rounds += 1;
            report.matched_lengths.push(found.matched);
            round_drafts = found.drafts;
        }
        // One verified id past the drafts is the round's own; never past the end.
        let rows_after = ids.len() - (cursor + 1);
        round_drafts.truncate(rows_after - 1);
        let verified: Vec<u32> = (0..=round_drafts.len())
            .map(|offset| ids[cursor + 1 + offset])
            .collect();
        let accepted = Round {
            drafts: &round_drafts,
            verified: &verified,
        }
        .accept(&mut out[..round_drafts.len() + 1])
        .expect("a well-shaped round");
        let stood = usize::try_from(accepted.drafted).expect("a count");
        let take = usize::try_from(accepted.emitted).expect("a count");
        for (index, draft) in round_drafts.iter().enumerate() {
            report.index_opportunities[index] += 1;
            if verified[index] == *draft {
                report.index_hits[index] += 1;
            }
        }
        report.proposed += round_drafts.len();
        report.accepted += stood;
        report.histogram[take.min(drafts + 1)] += 1;
        report.rounds += 1;
        report.ids += take;
        // The idle history-tracking rule as the recorded-stream evaluator: the
        // round appended `pending` (pushed at the top) and the accepted drafts.
        if stood > 0 {
            drafter.push_all(&out[..stood]);
        }
        cursor += take;
    }
    report
}

/// One line of an `EvalReport`, the shape the offline report prints.
pub fn describe(label: &str, report: &EvalReport) -> String {
    let alpha: Vec<String> = (0..report.drafts)
        .map(|index| format!("{:.3}", report.alpha(index)))
        .collect();
    if report.proposed == 0 {
        return format!(
            "{label}: {} rounds, {} ids, no draft proposed; {:.2} ids/round",
            report.rounds,
            report.ids,
            report.ids_per_round()
        );
    }
    format!(
        "{label}: {} rounds, {} ids, {:.2} ids/round; proposed {} accepted {} ({:.1} %); \
         {}/{} rounds matched; α̂ [{}]; emitted {:?}",
        report.rounds,
        report.ids,
        report.ids_per_round(),
        report.proposed,
        report.accepted,
        100.0 * report.accepted as f64 / report.proposed as f64,
        report.matched_rounds,
        report.rounds,
        alpha.join(", "),
        &report.histogram[1..],
    )
}
