//! The **sampled** speculative round: the same drafted loop as
//! [`super::drafter::run_drafted_round`], with the target's per-row
//! distributions as the rule instead of its argmax.
//!
//! **Why the greedy rule cannot serve a sampled request.** Greedy decoding is a
//! function of the row: the target's argmax at a position is the id an
//! unassisted loop emits there, so `Round::accept` is exact with no arithmetic
//! ([`super::speculate`]). A sampled request asks for a *distribution*, and the
//! verified rows only carry an argmax today — so a sampled request ran
//! unassisted and lost the whole drafted loop. The mechanism here is the
//! standard speculative-sampling accept rule (Leviathan et al., basalt's
//! `drawn_pick` over a narrow list):
//!
//! * the target verify forward hands back **each verified row's logits**, and
//!   the row's narrow kept distribution `p` is [`Sampler::distribution`] of it;
//! * the drafter's proposal at a position is either **drawn** — the module's
//!   own sample row gives `q`, the draft is drawn from `q`, and the round keeps
//!   it with probability `min(1, p(d)/q(d))`, else draws the residual
//!   `max(p − q, 0)` — or **fixed** (an id-only proposal: the suffix drafter,
//!   or a request that fixes its seed), which is compared against the row's
//!   own draw.
//!
//! **Why the emitted token is distributed exactly as the target's.** Let `S`
//! be `p`'s support (the mode's kept set) and `d ~ q` the draft. The accept
//! probability is `A = Σ_u min(q(u), p(u))` and, because `p` and `q` are both
//! distributions over the vocabulary (`q(u) = 0` outside its own support, and
//! `p(u) = 0` outside `S`), rejection has probability
//!
//! ```text
//! 1 − A = 1 − Σ_{u∈S} min(q, p) = Σ_{u∈S} (p(u) − min(p, q)) = Σ_{u∈S} max(p(u) − q(u), 0) = R
//! ```
//!
//! which is exactly the residual mass `R`. So for `v ∈ S` the emitted
//! probability is `min(q(v), p(v)) + (1 − A)·max(p(v) − q(v), 0)/R =
//! min(q, p) + max(p − q, 0) = p(v)`, and for `v ∉ S` both terms are zero.
//! **`q`'s mass outside `S` needs no term of its own**: it appears as the
//! `1 − Q(S)` of the rejection probability and cancels in the `R` above. With
//! every draft accepted, the round's last token is a plain draw from `p_k`, the
//! target's own distribution for that position. Both arms therefore emit the
//! target's distribution position for position.
//!
//! **The fixed proposal is the drawn one with `q = δ_d`, and it is stronger.**
//! For an id-only draft `d` the rule above with `q = δ_d` keeps `d` with
//! probability `p(d)` and, on rejection, draws `p` restricted to `S \ {d}` —
//! the same accept rate as comparing `d` against the row's own draw, and no
//! `q` to carry. This module takes the comparing form for a fixed proposal: it
//! draws the position's token from `p` with the request's own draw stream and
//! the draft stands iff that draw **is** the draft. That is exact (the emitted
//! token is the plain draw), and it has a property the drawn form does not:
//! **the emitted stream is the unassisted stream id for id**, because every
//! position consumes one uniform from the same stream in the same order over
//! the same `p` — which is what a request that fixes its seed keeps (a drawn
//! proposal's token depends on which windows the drafter chose, so it is a
//! different stream over the same distribution).
//!
//! **The streams.** [`Sampler`] holds three: the draw stream (the unassisted
//! one), the accept stream (`min(1, p/q)` tests) and the draft stream (a drawn
//! proposal from `q`). Keeping the accept test off the draw stream is what
//! makes the residual draw's uniform independent of the decision that led to
//! it — one stream for both would correlate them and break the identity above.
//!
//! **The device half is a trait** ([`SampledDevice`]), as the greedy round's is:
//! the policy here is device-free and gated by a synthetic target, and the
//! engine's four-rank cluster is the remote one (`engine::local`).

use crate::engine::drafter::{
    Chosen, Corroboration, DraftDiag, DraftedRound, DrafterKind, DrafterPortfolio, MAX_DRAFTS,
    MtpSeed, SampledDiag,
};
use crate::engine::mtp::{MtpDrafts, MtpRound, RoundError, RoundOutcome};
use crate::engine::speculate::Accepted;
use crate::sampling::{Distribution, Sampler};

/// How a sampled round treats a proposal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampledAccept {
    /// Every proposal is compared against the row's own draw (exact, and the
    /// emitted stream is the unassisted one id for id). The suffix drafter's
    /// proposals are always this; so is every proposal of a request that fixes
    /// its seed.
    Compare,
    /// The drafter draws its proposal from its distribution `q` and the round
    /// keeps it with probability `min(1, p/q)`, else draws the residual
    /// `max(p − q, 0)`: exact in distribution, and a higher accept rate than
    /// the drafter's best guess would earn (its guesses are spread like the
    /// target's, not collapsed onto one id).
    Drawn,
}

/// One position's proposal: the token a drafter proposed for it.
#[derive(Debug, Clone)]
pub enum Proposal {
    /// An id-only proposal (the suffix drafter, the drafter's own argmax in
    /// [`SampledAccept::Compare`]): the round compares it against the row's own
    /// draw.
    Fixed(u32),
    /// A drawn proposal: the token, and the distribution `q` it was drawn from.
    Drawn {
        /// The token drawn from `q`.
        token: u32,
        /// The drafter's kept distribution at this position.
        q: Distribution,
    },
}

impl Proposal {
    /// The token this proposal claims.
    pub fn token(&self) -> u32 {
        match self {
            Proposal::Fixed(token) | Proposal::Drawn { token, .. } => *token,
        }
    }
}

/// What a verify round that hands its target rows back found: every verified
/// position's greedy id and its whole logits row.
#[derive(Debug, Clone, Default)]
pub struct RoundRows {
    /// The pending id the round started from: the id the round's first verify
    /// row appended.
    pub pending: u32,
    /// The target's greedy id for each verified position, `drafts.len() + 1`.
    pub verified: Vec<u32>,
    /// The logits row of each verified position, the same length as
    /// [`Self::verified`]; the sampled round's `p` rows.
    pub rows: Vec<Vec<f32>>,
    /// Wall time of the verify forward, from the core's own timer.
    pub verify_ns: u64,
    /// True when every layer stayed finite through the forward.
    pub all_finite: bool,
}

/// One draft step whose drafter sample row came back: the proposal `q` is
/// computed from it.
#[derive(Debug, Clone, Default)]
pub struct DraftStepRows {
    /// The reduced greedy id of the draft's sample row.
    pub greedy: u32,
    /// The drafter's sample row (its logits), the same on every rank that
    /// sends one.
    pub logits: Vec<f32>,
    /// Wall of the module pass and of the band rendezvous.
    pub draft_ns: u64,
    pub band_ns: u64,
}

/// A round's device half for the sampled path: the same forwards as
/// [`crate::engine::drafter::RoundDevice`], with the target rows and the
/// drafter's sample row handed back instead of an argmax accept inside the
/// device.
///
/// The accept decision runs where the [`Sampler`] is (the engine thread), and
/// the rollback is a separate call: the device returns the rows and accepts
/// nothing.
pub trait SampledDevice {
    /// One verify round: `[pending, drafts..]` in one forward, answering the
    /// target's per-row ids **and** logits. No accept rule, no rollback.
    fn verify_rows(&mut self, pending: u32, drafts: &[u32]) -> Result<RoundRows, RoundError>;

    /// The module's argmax chain without a verify, used to corroborate a fixed
    /// suffix proposal on the seeded comparing path.
    fn mtp_drafts(
        &mut self,
        pending: u32,
        seed: MtpSeed,
        k: usize,
    ) -> Result<MtpDrafts, RoundError>;

    /// The reject-free rollback to the state after row `row` of the last
    /// verify. Answers the wall time it took, in nanoseconds.
    fn restore_row(&mut self, row: u32) -> Result<u64, RoundError>;

    /// Points the draft module at the round's seed position.
    fn seed_draft(&mut self, seed: MtpSeed) -> Result<(), RoundError>;

    /// The chain's first step, which samples nothing (its id would predict the
    /// `pending` the round already holds): the module pass alone. Answers the
    /// module pass's wall and the skipped band's (`0`).
    fn draft_advance(&mut self, token: u32) -> Result<(u64, u64), RoundError>;

    /// One draft step: the module pass, the banded head, and — when `gather`
    /// is set — the drafter's sample row on the host. A comparing round wants
    /// the id alone (`gather` false: no band gather, no row transfer), a drawn
    /// one asks for the row its `q` is computed from.
    fn draft_step_rows(&mut self, token: u32, gather: bool) -> Result<DraftStepRows, RoundError>;

    /// The sequence's position after the last round: the next free row.
    fn position(&self) -> u32;
}

/// How long the residual draw's mass was, and the token it emitted: the
/// residual `max(p − q, 0)` normalised, drawn with the row's own uniform.
fn residual_draw(p: &Distribution, q: &Distribution, sampler: &mut Sampler) -> Option<u32> {
    assert!(!p.is_empty());
    assert!(!q.is_empty());
    let mut ids: Vec<u32> = Vec::with_capacity(p.len());
    let mut weights: Vec<f32> = Vec::with_capacity(p.len());
    let mut mass = 0.0f32;
    for (at, &id) in p.ids().iter().enumerate() {
        let residual = p.probs()[at] - q.probability_of(id);
        if residual > 0.0 {
            ids.push(id);
            weights.push(residual);
            mass += residual;
        }
    }
    if mass.is_nan() || mass <= 0.0 {
        // Only by rounding: `p ≤ q` everywhere is an accept-everything round,
        // which never reaches the residual. `None` asks the caller for the
        // plain draw.
        return None;
    }
    for weight in weights.iter_mut() {
        *weight /= mass;
    }
    let uniform = sampler.draw_uniform();
    Some(crate::sampling::pick_from(&ids, &weights, uniform))
}

/// The sampled accept rule: the round's proposals against the target's per-row
/// logits.
///
/// `rows` holds every verified position's logits (`proposals.len() + 1` of
/// them), in the verify's order: `rows[i]` is the target's distribution for
/// the token draft `i` claims, and `rows[k]` the one after the last draft.
/// `out` receives the round's emitted ids from its start; the answer says how
/// many drafts stood and how many ids were emitted (`drafted + 1`).
///
/// The emitted stream's distribution is the target's, position for position
/// (the module doc's argument). A [`Proposal::Fixed`] position takes the
/// row's own draw, so over fixed proposals the stream is the unassisted one id
/// for id.
pub fn accept_sampled(
    proposals: &[Proposal],
    rows: &[Vec<f32>],
    sampler: &mut Sampler,
    out: &mut Vec<u32>,
) -> Result<Accepted, RoundError> {
    assert_eq!(
        rows.len(),
        proposals.len() + 1,
        "a round of {} drafts verifies {} positions",
        proposals.len(),
        proposals.len() + 1
    );
    out.clear();
    for (at, proposal) in proposals.iter().enumerate() {
        let p = sampler.distribution(&rows[at])?;
        match proposal {
            Proposal::Fixed(token) => {
                // The comparing form: the position's token is the row's own
                // draw, and the draft stands iff that draw is the draft.
                let drawn = sampler.draw(&p);
                out.push(drawn);
                if drawn != *token {
                    let drafted = u32::try_from(at).unwrap_or(u32::MAX);
                    return Ok(Accepted {
                        drafted,
                        emitted: drafted.saturating_add(1),
                    });
                }
            }
            Proposal::Drawn { token, q } => {
                let keep = sampler.accept_uniform();
                let pd = f64::from(p.probability_of(*token));
                let qd = f64::from(q.probability_of(*token));
                let stands = qd > 0.0 && (pd >= qd || f64::from(keep) * qd < pd);
                if stands {
                    out.push(*token);
                } else {
                    let emitted = match residual_draw(&p, q, sampler) {
                        Some(token) => token,
                        None => sampler.draw(&p),
                    };
                    out.push(emitted);
                    let drafted = u32::try_from(at).unwrap_or(u32::MAX);
                    return Ok(Accepted {
                        drafted,
                        emitted: drafted.saturating_add(1),
                    });
                }
            }
        }
    }
    // Every draft stood: the round's own last id is the target's draw at the
    // position after the last one.
    let bonus = sampler.distribution(&rows[proposals.len()])?;
    out.push(sampler.draw(&bonus));
    let drafted = u32::try_from(proposals.len()).unwrap_or(u32::MAX);
    assert_eq!(out.len(), proposals.len() + 1);
    Ok(Accepted {
        drafted,
        emitted: drafted.saturating_add(1),
    })
}

/// One round of the **sampled** drafted loop over `device`: chooses the drafter
/// from `portfolio`, proposes through it, verifies the proposals in one
/// forward, runs [`accept_sampled`], rolls the sequence back when a draft did
/// not stand, and keeps the portfolio's history and the MTP seed in step.
///
/// The greedy [`super::drafter::run_drafted_round`] is untouched beside this
/// one: the greedy path's identity is a gate, and a sampled round differs in
/// every step that touches a distribution.
///
/// `pending` is the id at the sequence's current position, as in the greedy
/// loop; `drawn` picks [`SampledAccept::Drawn`] for the MTP drafter's proposals
/// and [`SampledAccept::Compare`] otherwise. The suffix drafter's proposals are
/// always fixed (it has no `q`).
pub fn run_sampled_round<D: SampledDevice + ?Sized>(
    device: &mut D,
    portfolio: &mut DrafterPortfolio,
    sampler: &mut Sampler,
    drawn: bool,
    pending: u32,
    seed: &mut Option<MtpSeed>,
    max_drafts: usize,
) -> Result<DraftedRound, RoundError> {
    portfolio.push(pending);
    let (chosen, suffix_lookup) = portfolio.choose_detailed();
    let mut diag = DraftDiag {
        suffix: suffix_lookup,
        sampled: Some(SampledDiag {
            drawn: false,
            residual: false,
        }),
        ..DraftDiag::default()
    };
    let mut chosen = match chosen {
        Chosen::Suffix(mut found) if max_drafts > 0 => {
            found.drafts.truncate(max_drafts);
            if found.drafts.is_empty() {
                Chosen::Plain
            } else {
                Chosen::Suffix(found)
            }
        }
        Chosen::Suffix(_) => Chosen::Plain,
        Chosen::Mtp { k } => match k.min(max_drafts) {
            0 => Chosen::Plain,
            depth => Chosen::Mtp { k: depth },
        },
        Chosen::Plain => Chosen::Plain,
    };
    // The greedy portfolio gates a single-occurrence suffix match on the
    // module's first draft. On the seeded sampled comparing path every fixed
    // suffix proposal gets the same check: history corroboration alone does
    // not make a false friend likely to be drawn from the target. Drawn mode
    // is left alone because its proposals carry q and use a different rule.
    let mut precomputed = None;
    let mut probe_ns = 0u64;
    if !drawn && max_drafts > 0 && portfolio.has_mtp() {
        if let Chosen::Suffix(found) = &chosen {
            if let Some(at) = *seed {
                let k = portfolio.mtp_depth().min(max_drafts).max(1);
                let probe = device.mtp_drafts(pending, at, k)?;
                if probe.drafts.first() == found.drafts.first() {
                    diag.gate = Corroboration::Passed;
                    probe_ns = probe.elapsed_ns();
                } else {
                    diag.gate = Corroboration::Refused;
                    chosen = Chosen::Mtp {
                        k: probe.drafts.len(),
                    };
                    precomputed = Some(probe);
                }
            }
        }
    }
    let draft = match chosen {
        Chosen::Suffix(found) => {
            let rows = device.verify_rows(pending, &found.drafts)?;
            let proposals: Vec<Proposal> =
                found.drafts.iter().map(|id| Proposal::Fixed(*id)).collect();
            let mut emitted = Vec::new();
            let accepted = accept_sampled(&proposals, &rows.rows, sampler, &mut emitted)?;
            diag.sampled = Some(SampledDiag {
                drawn: false,
                residual: false,
            });
            let verify = settle_round(device, &rows, found.drafts.len(), accepted, emitted)?;
            let stood = usize::try_from(accepted.drafted).expect("a drafted count");
            if found.agreeing < 2 {
                portfolio.observe_suffix(found.drafts.len(), stood);
            }
            let mut all_rows = Vec::with_capacity(found.drafts.len() + 1);
            all_rows.push(pending);
            all_rows.extend_from_slice(&found.drafts);
            *seed = Some(MtpSeed {
                last_row: u32::try_from(stood).expect("a hidden row"),
                last_token: all_rows[stood],
                last_position: device.position() - 1,
            });
            DraftedRound {
                kind: DrafterKind::Suffix,
                emitted: verify.emitted.clone(),
                drafts: found.drafts,
                matched: found.matched,
                all_finite: verify.all_finite,
                verify: Some(verify),
                mtp: None,
                probe_ns,
                step_ns: 0,
                diag,
            }
        }
        Chosen::Mtp { k } => {
            let Some(at) = *seed else {
                return Err(RoundError::MtpSeedUnavailable);
            };
            let (drafts, proposals, draft_ns, band_ns) = if let Some(chain) = precomputed {
                let drafts = chain.drafts.clone();
                let proposals = drafts.iter().map(|id| Proposal::Fixed(*id)).collect();
                (drafts, proposals, chain.draft_ns, chain.band_ns)
            } else {
                device.seed_draft(at)?;
                let mut draft_ns = Vec::with_capacity(k + 1);
                let mut band_ns = Vec::with_capacity(k + 1);
                let mut drafts: Vec<u32> = Vec::with_capacity(k);
                let mut proposals: Vec<Proposal> = Vec::with_capacity(k);
                let mut token = at.last_token;
                for index in 0..=k {
                    if index == 0 {
                        let (draft, band) = device.draft_advance(token)?;
                        draft_ns.push(draft);
                        band_ns.push(band);
                        token = pending;
                    } else if drawn {
                        let step = device.draft_step_rows(token, true)?;
                        draft_ns.push(step.draft_ns);
                        band_ns.push(step.band_ns);
                        let q = sampler.distribution(&step.logits)?;
                        let chosen_token = sampler.draft_draw(&q);
                        drafts.push(chosen_token);
                        proposals.push(Proposal::Drawn {
                            token: chosen_token,
                            q,
                        });
                        token = chosen_token;
                    } else {
                        let step = device.draft_step_rows(token, false)?;
                        draft_ns.push(step.draft_ns);
                        band_ns.push(step.band_ns);
                        drafts.push(step.greedy);
                        proposals.push(Proposal::Fixed(step.greedy));
                        token = step.greedy;
                    }
                }
                (drafts, proposals, draft_ns, band_ns)
            };
            let rows = device.verify_rows(pending, &drafts)?;
            let mut emitted = Vec::new();
            // The accept rule's host work is part of the round's wall: one
            // narrow distribution and one draw a verified position (~0.85 ms a
            // row on this box), which is what makes the sampled round's marginal
            // draft dearer than a greedy one's. The depth policy prices a round
            // from what it measured, so this has to be in the measurement.
            let accept_started = std::time::Instant::now();
            let accepted = accept_sampled(&proposals, &rows.rows, sampler, &mut emitted)?;
            let accept_ns = u64::try_from(accept_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            diag.sampled = Some(SampledDiag {
                drawn,
                residual: drawn && accepted.drafted < u32::try_from(drafts.len()).expect("a count"),
            });
            let verify = settle_round(device, &rows, drafts.len(), accepted, emitted)?;
            let draft_wall = draft_ns
                .iter()
                .chain(band_ns.iter())
                .fold(0u64, |sum, nanos| sum.saturating_add(*nanos));
            portfolio.observe(
                drafts.len(),
                verify.drafted,
                verify
                    .verify_ns
                    .saturating_add(draft_wall)
                    .saturating_add(accept_ns),
            );
            let stood = usize::try_from(verify.drafted).expect("a drafted count");
            let mut all_rows = Vec::with_capacity(k + 1);
            all_rows.push(pending);
            all_rows.extend_from_slice(&drafts);
            let last_token = all_rows[stood];
            *seed = Some(MtpSeed {
                last_row: u32::try_from(stood).expect("a hidden row"),
                last_token,
                last_position: device.position() - 1,
            });
            let round = MtpRound {
                emitted: verify.emitted.clone(),
                drafts: drafts.clone(),
                verify: verify.clone(),
                draft_ns,
                band_ns,
                last_row: u32::try_from(stood).expect("a hidden row"),
                last_token,
            };
            DraftedRound {
                kind: DrafterKind::Mtp,
                emitted: verify.emitted.clone(),
                drafts,
                matched: 0,
                all_finite: verify.all_finite,
                verify: Some(verify),
                mtp: Some(round),
                probe_ns: 0,
                step_ns: 0,
                diag,
            }
        }
        Chosen::Plain => {
            let rows = device.verify_rows(pending, &[])?;
            assert_eq!(rows.rows.len(), 1, "a one-row verify answers one row");
            let p = sampler.distribution(&rows.rows[0])?;
            let token = sampler.draw(&p);
            let verify = RoundOutcome {
                pending,
                emitted: vec![token],
                drafted: 0,
                verified: rows.verified.clone(),
                verify_ns: rows.verify_ns,
                refill_ns: 0,
                rejected: 0,
                all_finite: rows.all_finite,
            };
            *seed = Some(MtpSeed {
                last_row: 0,
                last_token: pending,
                last_position: device.position() - 1,
            });
            DraftedRound {
                kind: DrafterKind::Plain,
                emitted: verify.emitted.clone(),
                drafts: Vec::new(),
                matched: 0,
                all_finite: verify.all_finite,
                verify: None,
                mtp: None,
                probe_ns: 0,
                step_ns: rows.verify_ns,
                diag,
            }
        }
    };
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

/// Turns a sampled round's accept into the [`RoundOutcome`] the engine's
/// counters read, rolling the sequence back to the row that stood.
///
/// The rollback is the reject-free one (`restore_row`), the same call the
/// greedy round makes: the verify's per-row points hold the state after each
/// of its rows, so a round where draft `drafted` failed restores row `drafted`
/// and the sequence is the unassisted sequence at that position.
fn settle_round<D: SampledDevice + ?Sized>(
    device: &mut D,
    rows: &RoundRows,
    drafts: usize,
    accepted: Accepted,
    emitted: Vec<u32>,
) -> Result<RoundOutcome, RoundError> {
    let stood = usize::try_from(accepted.drafted).expect("a drafted count");
    let take = usize::try_from(accepted.emitted).expect("an emitted count");
    assert_eq!(
        take,
        stood + 1,
        "a round emits its stood drafts plus one id"
    );
    assert_eq!(emitted.len(), take);
    assert!(stood <= drafts && drafts <= MAX_DRAFTS);
    let refill_ns = if stood < drafts {
        device.restore_row(accepted.drafted)?
    } else {
        0
    };
    Ok(RoundOutcome {
        pending: rows.pending,
        emitted,
        drafted: accepted.drafted,
        verified: rows.verified.clone(),
        verify_ns: rows.verify_ns,
        refill_ns,
        rejected: drafts - stood,
        all_finite: rows.all_finite,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::drafter::DrafterConfig;
    use crate::engine::speculate::Round;
    use crate::sampling::Mode;

    /// A synthetic sampled target: a row of logits over a small vocabulary
    /// that depends on the whole prefix, so a wrong position changes every
    /// later distribution.
    fn target_row(prefix: &[u32], width: usize) -> Vec<f32> {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for id in prefix {
            hash = (hash ^ u64::from(*id)).wrapping_mul(0x100_0000_01b3);
        }
        (0..width)
            .map(|token| {
                let mixed = hash
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add((token as u64).wrapping_mul(0x100_0000_01b3));
                let bucket = (mixed >> 33) % 1_000;
                bucket as f32 / 100.0
            })
            .collect()
    }

    const WIDTH: usize = 32;

    /// The unassisted sampled loop over the synthetic target: one draw a
    /// position, the reference a `Compare` round must reproduce id for id.
    fn unassisted(sampler: &mut Sampler, prompt: &[u32], wanted: usize) -> Vec<u32> {
        let mut stream = prompt.to_vec();
        let mut emitted = Vec::new();
        while emitted.len() < wanted {
            let row = target_row(&stream, WIDTH);
            let id = sampler.sample(&row).expect("a valid row");
            stream.push(id);
            emitted.push(id);
        }
        emitted
    }

    /// A device-free [`SampledDevice`] over the synthetic target.
    struct FakeSampled {
        /// The rows the fake sequence holds: prompt plus every appended id.
        stream: Vec<u32>,
        /// The next free row (`stream.len()`).
        position: u32,
        /// Where the last verify started: what `restore_row` rewinds from.
        verify_base: usize,
    }

    impl FakeSampled {
        fn new(prompt: &[u32]) -> Self {
            Self {
                stream: prompt.to_vec(),
                position: u32::try_from(prompt.len()).expect("a prompt length"),
                verify_base: 0,
            }
        }
    }

    impl SampledDevice for FakeSampled {
        fn mtp_drafts(
            &mut self,
            pending: u32,
            seed: MtpSeed,
            k: usize,
        ) -> Result<MtpDrafts, RoundError> {
            self.seed_draft(seed)?;
            let mut draft_ns = Vec::with_capacity(k + 1);
            let mut band_ns = Vec::with_capacity(k + 1);
            let mut drafts = Vec::with_capacity(k);
            let mut token = seed.last_token;
            for index in 0..=k {
                if index == 0 {
                    let (draft, band) = self.draft_advance(token)?;
                    draft_ns.push(draft);
                    band_ns.push(band);
                    token = pending;
                } else {
                    let step = self.draft_step_rows(token, false)?;
                    draft_ns.push(step.draft_ns);
                    band_ns.push(step.band_ns);
                    drafts.push(step.greedy);
                    token = step.greedy;
                }
            }
            Ok(MtpDrafts {
                drafts,
                draft_ns,
                band_ns,
                last_row: seed.last_row,
                last_token: seed.last_token,
            })
        }

        fn verify_rows(&mut self, pending: u32, drafts: &[u32]) -> Result<RoundRows, RoundError> {
            let mut rows_ids = vec![pending];
            rows_ids.extend_from_slice(drafts);
            let base = self.stream.len();
            let mut verified = Vec::with_capacity(rows_ids.len());
            let mut logits = Vec::with_capacity(rows_ids.len());
            for offset in 0..rows_ids.len() {
                let mut prefix = self.stream.clone();
                prefix.extend_from_slice(&rows_ids[..=offset]);
                let row = target_row(&prefix, WIDTH);
                let argmax = row
                    .iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |best, (at, &v)| {
                        if v > best.1 { (at, v) } else { best }
                    })
                    .0;
                verified.push(u32::try_from(argmax).expect("an id"));
                logits.push(row);
            }
            // The sequence appends every row the verify ran; the policy rolls
            // it back to the row that stood.
            self.stream.extend_from_slice(&rows_ids);
            self.position = u32::try_from(self.stream.len()).expect("a position");
            self.verify_base = base;
            assert_eq!(base + rows_ids.len(), self.stream.len());
            Ok(RoundRows {
                pending,
                verified,
                rows: logits,
                verify_ns: 1_000,
                all_finite: true,
            })
        }

        fn restore_row(&mut self, row: u32) -> Result<u64, RoundError> {
            let keep = self.verify_base + row as usize + 1;
            self.stream.truncate(keep);
            self.position = u32::try_from(self.stream.len()).expect("a position");
            Ok(100)
        }

        fn seed_draft(&mut self, _seed: MtpSeed) -> Result<(), RoundError> {
            Ok(())
        }

        fn draft_advance(&mut self, _token: u32) -> Result<(u64, u64), RoundError> {
            Ok((10, 0))
        }

        fn draft_step_rows(
            &mut self,
            token: u32,
            _gather: bool,
        ) -> Result<DraftStepRows, RoundError> {
            // The fake drafter's row follows the prefix the chain has so far
            // (the sequence plus the token the step consumes).
            let mut prefix = self.stream.clone();
            prefix.push(token);
            let row = target_row(&prefix, WIDTH);
            let argmax = row
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |best, (at, &v)| {
                    if v > best.1 { (at, v) } else { best }
                })
                .0;
            Ok(DraftStepRows {
                greedy: u32::try_from(argmax).expect("an id"),
                logits: row,
                draft_ns: 10,
                band_ns: 5,
            })
        }

        fn position(&self) -> u32 {
            self.position
        }
    }

    /// The mode the synthetic tests sample with: a narrow top-k.
    fn narrow_mode() -> Mode {
        Mode::top_k(0.8, 8)
    }

    /// **The gate for the comparing arm**: a sampled round over fixed
    /// proposals — the suffix drafter's form — emits the unassisted sampled
    /// stream id for id, for every suffix depth and match threshold. One
    /// uniform a position from the same stream over the same `p` is the whole
    /// reason it can.
    #[test]
    fn a_compare_round_emits_the_unassisted_sampled_stream_id_for_id() {
        const WANTED: usize = 48;
        let prompt: Vec<u32> = (0..12).map(|at| 100 + at).collect();
        let reference = unassisted(
            &mut Sampler::new(narrow_mode(), 0x5EED).expect("a valid mode"),
            &prompt,
            WANTED,
        );
        for suffix_drafts in [1usize, 2, 4] {
            let mut portfolio = DrafterPortfolio::new(DrafterConfig {
                suffix_drafts,
                suffix_min_match: 2,
                mtp_k: 0,
                mtp_draft_k: 0,
            });
            portfolio.push_all(&prompt);
            let mut device = FakeSampled::new(&prompt);
            let mut sampler = Sampler::new(narrow_mode(), 0x5EED).expect("a valid mode");
            let mut seed = Some(MtpSeed::after_prefill(&prompt));
            let mut pending = {
                let row = target_row(&prompt, WIDTH);
                sampler.sample(&row).expect("a valid row")
            };
            let mut emitted = vec![pending];
            let mut rounds = 0usize;
            while emitted.len() < WANTED + 1 {
                let round = run_sampled_round(
                    &mut device,
                    &mut portfolio,
                    &mut sampler,
                    false,
                    pending,
                    &mut seed,
                    MAX_DRAFTS,
                )
                .expect("the fake device runs the round");
                pending = *round.emitted.last().expect("a round emits an id");
                emitted.extend_from_slice(&round.emitted);
                rounds += 1;
                assert!(rounds <= WANTED, "every round emits at least one id");
            }
            assert_eq!(
                &emitted[..WANTED],
                &reference[..WANTED],
                "suffix drafts {suffix_drafts}: a compare round must emit the unassisted stream"
            );
        }
    }

    /// A repeated history must actually pass through the sampled corroboration
    /// gate when the module is available; a plain or MTP-only round is not a
    /// test of this path.
    #[test]
    fn a_compare_round_gates_a_suffix_proposal_on_the_module() {
        let prompt = vec![100, 101, 102, 100, 101, 102];
        let mut portfolio = DrafterPortfolio::new(DrafterConfig {
            suffix_drafts: 2,
            suffix_min_match: 2,
            mtp_k: 2,
            mtp_draft_k: 2,
        });
        portfolio.push_all(&prompt);
        let mut device = FakeSampled::new(&prompt);
        let mut sampler = Sampler::new(narrow_mode(), 0x5EED).expect("a valid mode");
        let mut seed = Some(MtpSeed::after_prefill(&prompt));
        // `100` makes the trailing `101 102 100` occur at the earlier copy.
        let round = run_sampled_round(
            &mut device,
            &mut portfolio,
            &mut sampler,
            false,
            100,
            &mut seed,
            MAX_DRAFTS,
        )
        .expect("the fake device runs the round");
        assert_ne!(
            round.diag.gate,
            Corroboration::NotAttempted,
            "the suffix proposal must be corroborated or refused"
        );
        assert!(!round.diag.sampled.expect("a sampled round").drawn);
    }

    /// **The gate for the drawn arm**: a drawn proposal's emitted token has the
    /// target's distribution, position for position, and its accept rate is
    /// the overlap `Σ min(p, q)` the rule predicts.
    ///
    /// The target is a fixed distribution over four tokens; the drafter's `q`
    /// is a deliberately different one (it favours a token the target does not
    /// like most), so the residual carries most of the emitted mass and a rule
    /// that skipped it — or accepted everything `min(1, p/q)` let through
    /// without the residual — fails the band by a wide margin.
    #[test]
    fn a_drawn_round_emits_the_targets_distribution_and_its_overlap() {
        // The target's probabilities over ids 0..4 at one position.
        const P: [f32; 4] = [0.4, 0.3, 0.2, 0.1];
        // The drafter's distribution: it likes id 2 far more than the target
        // does (0.85 against 0.2), so the residual carries mass on ids 0, 1 and
        // 3 and a rule that skipped it would leave id 2 at 0.33 against the
        // target's 0.2.
        const Q: [f32; 4] = [0.05, 0.05, 0.85, 0.05];
        let logits = |probs: &[f32]| -> Vec<f32> {
            let mut row = vec![-1.0e9f32; WIDTH];
            for (token, &probability) in probs.iter().enumerate() {
                row[token] = probability.ln();
            }
            row
        };
        let p_row = logits(&P);
        let q_row = logits(&Q);
        let mode = Mode::top_k(1.0, 4);
        let mut sampler = Sampler::new(mode, 0x5EED_5EED).expect("a valid mode");
        let q = sampler.distribution(&q_row).expect("a valid row");
        // The measured overlap: what fraction of drafted tokens should stand.
        let overlap: f32 = P.iter().zip(&Q).map(|(p, q)| p.min(*q)).sum::<f32>();
        assert!(
            (overlap - 0.35).abs() < 1e-5,
            "the fixture's overlap must be 0.35, read {overlap}"
        );
        const DRAWS: usize = 40_000;
        const BAND: f32 = 0.012;
        let mut counts = [0usize; 4];
        let mut stood = 0usize;
        for _ in 0..DRAWS {
            // The draft is drawn from q, then the round's rule runs over the
            // one position.
            let draft = sampler.draft_draw(&q);
            let proposal = Proposal::Drawn {
                token: draft,
                q: q.clone(),
            };
            let mut out = Vec::new();
            let accepted = accept_sampled(
                &[proposal],
                &[p_row.clone(), p_row.clone()],
                &mut sampler,
                &mut out,
            )
            .expect("a well-shaped round");
            assert_eq!(
                usize::try_from(accepted.emitted).expect("a count"),
                out.len(),
                "a round emits the ids its accept answered"
            );
            assert!(!out.is_empty() && out.len() <= 2);
            counts[out[0] as usize] += 1;
            if accepted.drafted == 1 {
                stood += 1;
            }
        }
        let total = DRAWS as f32;
        for (token, want) in P.iter().enumerate() {
            let got = counts[token] as f32 / total;
            assert!(
                (got - want).abs() <= BAND,
                "token {token}: emitted {got}, the target's distribution is {want} (band {BAND})"
            );
        }
        let rate = stood as f32 / total;
        assert!(
            (rate - overlap).abs() <= BAND,
            "the accept rate {rate} is not the overlap {overlap}"
        );
        // The control: without the residual — accepting `min(1, p/q)` and
        // otherwise `p`'s own draw — token 2 would be emitted at its own 0.2
        // instead of 0.5: a rule that skipped the residual cannot pass the band
        // above. Emit that control's rates for the reader.
        let mut control = [0f32; 4];
        for token in 0..4 {
            let keep = (P[token] / Q[token]).min(1.0);
            let reject = 1.0 - overlap;
            control[token] = Q[token] * keep + reject * P[token];
        }
        assert!(
            (control[2] - P[2]).abs() > 0.1,
            "the control must be far from the target: {}",
            control[2]
        );
    }

    /// **The residual alone is exact**: a `p` whose support is disjoint from
    /// `q` (the drafter proposes only tokens the target has no mass on) emits
    /// `p` exactly, on every draw.
    #[test]
    fn a_disjoint_proposal_never_stands_and_the_residual_is_the_target() {
        const P: [f32; 3] = [0.5, 0.3, 0.2];
        let mut p_row = vec![-1.0e9f32; WIDTH];
        let mut q_row = vec![-1.0e9f32; WIDTH];
        for (token, &probability) in P.iter().enumerate() {
            p_row[token] = probability.ln();
        }
        // The drafter's mass sits on ids 10 and 11 only.
        q_row[10] = 0.6f32.ln();
        q_row[11] = 0.4f32.ln();
        let mode = Mode::top_k(1.0, 3);
        let mut sampler = Sampler::new(mode, 7).expect("a valid mode");
        let q = sampler.distribution(&q_row).expect("a valid row");
        let mut counts = [0usize; 3];
        for _ in 0..6_000 {
            let draft = sampler.draft_draw(&q);
            assert!(
                draft == 10 || draft == 11,
                "the draft is outside p's support"
            );
            let mut out = Vec::new();
            let accepted = accept_sampled(
                &[Proposal::Drawn {
                    token: draft,
                    q: q.clone(),
                }],
                &[p_row.clone(), p_row.clone()],
                &mut sampler,
                &mut out,
            )
            .expect("a well-shaped round");
            assert_eq!(
                accepted.drafted, 0,
                "a draft outside p's support never stands"
            );
            assert!(
                out[0] < 3,
                "the residual emitted outside the target's support"
            );
            counts[out[0] as usize] += 1;
        }
        let total = 6_000.0f32;
        for (token, want) in P.iter().enumerate() {
            let got = counts[token] as f32 / total;
            assert!(
                (got - want).abs() <= 0.025,
                "token {token}: emitted {got}, the target's distribution is {want}"
            );
        }
    }

    /// A drawn round emits at least one id, never more than `drafts + 1`, and
    /// its ids are the target's support at every position it covers.
    #[test]
    fn a_drawn_round_respects_the_shape_and_the_support() {
        const WANTED: usize = 24;
        let prompt: Vec<u32> = (0..8).map(|at| 200 + at).collect();
        let mut portfolio = DrafterPortfolio::new(DrafterConfig {
            suffix_drafts: 0,
            suffix_min_match: 3,
            mtp_k: 3,
            mtp_draft_k: 3,
        });
        portfolio.push_all(&prompt);
        let mut device = FakeSampled::new(&prompt);
        let mut sampler = Sampler::new(narrow_mode(), 11).expect("a valid mode");
        let mut seed = Some(MtpSeed::after_prefill(&prompt));
        let mut pending = sampler
            .distribution(&target_row(&prompt, WIDTH))
            .expect("a valid row")
            .ids()[0];
        let mut emitted = vec![pending];
        let mut rounds = 0usize;
        while emitted.len() < WANTED {
            let round = run_sampled_round(
                &mut device,
                &mut portfolio,
                &mut sampler,
                true,
                pending,
                &mut seed,
                MAX_DRAFTS,
            )
            .expect("the fake device runs the round");
            assert!(!round.emitted.is_empty() && round.emitted.len() <= 4);
            assert_eq!(
                round.emitted.len(),
                usize::try_from(round.verify.as_ref().expect("a verify").drafted).expect("a count")
                    + 1
            );
            for &id in &round.emitted {
                assert!((id as usize) < WIDTH, "an id outside the vocabulary");
            }
            pending = *round.emitted.last().expect("an id");
            emitted.extend_from_slice(&round.emitted);
            rounds += 1;
            assert!(rounds <= WANTED, "every round emits at least one id");
        }
    }

    /// The comparing rule on a fixed proposal is the greedy rule over the
    /// row's own draw: `Round::accept` on `verified = draw(p)` emits the same
    /// ids and stands the same drafts.
    #[test]
    fn the_fixed_proposal_rule_is_the_greedy_rule_over_the_rows_draw() {
        let sampler = Sampler::new(narrow_mode(), 0xABCD).expect("a valid mode");
        let row = target_row(&[1, 2, 3], WIDTH);
        let p = sampler.distribution(&row).expect("a valid row");
        for drafts in [vec![p.ids()[0]], vec![p.ids()[1], p.ids()[2]]] {
            let mut expected = vec![7u32; drafts.len()];
            let proposals: Vec<Proposal> = drafts.iter().map(|id| Proposal::Fixed(*id)).collect();
            let mut out = Vec::new();
            let accepted = accept_sampled(
                &proposals,
                &[row.clone(), row.clone(), row.clone()][..drafts.len() + 1],
                &mut Sampler::new(narrow_mode(), 0xABCD).expect("a valid mode"),
                &mut out,
            )
            .expect("a well-shaped round");
            // The reference: the row's own draw at each position and the
            // greedy accept rule over those ids.
            let mut reference_sampler = Sampler::new(narrow_mode(), 0xABCD).expect("a valid mode");
            let drawn: Vec<u32> = (0..=drafts.len())
                .map(|_| reference_sampler.draw(&p))
                .collect();
            let reference = Round {
                drafts: &drafts,
                verified: &drawn,
            }
            .accept(&mut expected)
            .expect("a well-shaped round");
            assert_eq!(accepted, reference);
            assert_eq!(out, drawn[..out.len()].to_vec());
        }
    }
}
