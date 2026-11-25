//! The decode loop and the stop surface (issue I-037).
//!
//! The loop that decides *when* a sequence stops used to be
//! `core/src/model/generate.zig`'s `Sequence.run`. It moves here because the
//! stop surface is policy — it reads one id per step and decides, with no
//! arithmetic, no device memory and no launch. The forward stays in Zig and is
//! reached through [`Stepper`], one call per token.
//!
//! The surface is a type, not a set of flags: EOS is an `Option<u32>`, the
//! ceiling is a `u32`, and a caller predicate is a [`StopTest`] implementation
//! (so "no predicate" is [`NoPredicate`] rather than an `Option` a caller can
//! fill with a test that always says no). The precedence is the one the Zig
//! loop documented and its tests pinned: EOS, then the ceiling, then the
//! predicate, so an id that is both EOS and the ceiling reports EOS.
//!
//! The loop takes a [`Stepper`] rather than a `Sequence` because that is what
//! lets the stop surface be tested exhaustively — every reason, at its exact
//! boundary — without a device. The GPU half is asserted through the C ABI
//! from `host/tests/decode_loop.rs`, which is the layer that owns the
//! behaviour.

use crate::engine::handles::{Code, HandleError, Sequence, Step};

/// Why a run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The generated id equalled the surface's EOS id.
    Eos,
    /// The run produced the surface's ceiling worth of ids.
    Ceiling,
    /// The caller's [`StopTest`] accepted a generated id.
    Predicate,
    /// The sequence reached the end of the model's arena before the next
    /// forward.
    ContextLimit,
    /// The caller's output slice filled before any other stop condition.
    OutputFull,
}

/// How many ids a run produced, and why it stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Run {
    /// Ids written to the output slice, from its start.
    pub count: usize,
    /// The condition that ended the run.
    pub reason: StopReason,
}

/// A caller's stop test over a generated id.
///
/// `index` is zero-based within the run, so a test can stop on the second id
/// (`index == 1`) rather than on a particular token value.
pub trait StopTest {
    /// True when `id` at `index` stops the run.
    fn stops(&mut self, id: u32, index: u32) -> bool;
}

/// The absent caller predicate.
///
/// A type rather than `None` so that "there is no predicate" cannot be spelled
/// as a predicate that happens to return false, and so the loop keeps its
/// three stop conditions in one place.
pub struct NoPredicate;

impl StopTest for NoPredicate {
    fn stops(&mut self, _id: u32, _index: u32) -> bool {
        false
    }
}

impl<F: FnMut(u32, u32) -> bool> StopTest for F {
    fn stops(&mut self, id: u32, index: u32) -> bool {
        self(id, index)
    }
}

/// The stop surface: EOS id, token ceiling, and a caller test.
///
/// Sampling policy is deliberately absent: the id is the device's argmax, and
/// the surface only decides whether the run continues after it.
pub struct StopSurface<T: StopTest = NoPredicate> {
    eos: Option<u32>,
    ceiling: u32,
    test: T,
}

impl StopSurface<NoPredicate> {
    /// A ceiling-only surface: the run stops after `ceiling` ids.
    pub fn new(ceiling: u32) -> StopSurface<NoPredicate> {
        assert!(ceiling > 0, "a run of zero tokens is not a run");
        StopSurface {
            eos: None,
            ceiling,
            test: NoPredicate,
        }
    }
}

impl<T: StopTest> StopSurface<T> {
    /// Also stops when the generated id equals `eos`.
    pub fn with_eos(mut self, eos: u32) -> Self {
        assert!(eos < u32::MAX, "u32::MAX is the sentinel, not an id");
        self.eos = Some(eos);
        self
    }

    /// Also stops when `test` returns true; replaces any earlier test.
    pub fn with_test<U: StopTest>(self, test: U) -> StopSurface<U> {
        StopSurface {
            eos: self.eos,
            ceiling: self.ceiling,
            test,
        }
    }

    /// The reason `id` at `index` stops the run, or `None` to continue.
    fn check(&mut self, id: u32, index: u32) -> Option<StopReason> {
        assert!(
            index < self.ceiling,
            "the loop must not step past the ceiling"
        );

        if self.eos == Some(id) {
            return Some(StopReason::Eos);
        }
        if index + 1 == self.ceiling {
            return Some(StopReason::Ceiling);
        }
        if self.test.stops(id, index) {
            return Some(StopReason::Predicate);
        }
        None
    }
}

/// One decode position, as the loop needs it: one id per call.
///
/// [`Sequence`] is the production implementation; a scripted implementation is
/// how the stop surface's boundaries are tested without a device.
pub trait Stepper {
    /// Produces the next id, extending the caches by one token.
    fn step(&mut self) -> Result<Step, HandleError>;
}

impl Stepper for Sequence<'_> {
    fn step(&mut self) -> Result<Step, HandleError> {
        Sequence::step(self)
    }
}

/// Runs until `stop` fires, the arena ends, or `out` fills.
///
/// On [`StopReason::ContextLimit`] the sequence is exhausted and
/// `out[0..run.count]` holds every id produced before the limit. The caller's
/// slice is the only storage: the loop allocates nothing.
pub fn decode<S: Stepper, T: StopTest>(
    stepper: &mut S,
    stop: &mut StopSurface<T>,
    out: &mut [u32],
) -> Result<Run, HandleError> {
    assert!(!out.is_empty(), "an empty output slice cannot hold a run");

    let mut count: usize = 0;
    while count < out.len() && (count as u32) < stop.ceiling {
        let step = match stepper.step() {
            Ok(step) => step,
            Err(HandleError::Code(Code::ContextFull)) => {
                return Ok(Run {
                    count,
                    reason: StopReason::ContextLimit,
                });
            }
            Err(other) => return Err(other),
        };
        out[count] = step.token;
        count += 1;
        let index = u32::try_from(count - 1).expect("a step index fits in u32");
        if let Some(reason) = stop.check(step.token, index) {
            return Ok(Run { count, reason });
        }
    }
    // A ceiling is one of `check`'s conditions, so the loop only leaves here
    // through `out` filling: `count == out.len`, and `count < ceiling`.
    assert!(
        count == out.len(),
        "a ceiling stops the loop inside `check`"
    );
    Ok(Run {
        count,
        reason: StopReason::OutputFull,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::handles::Stats;

    /// A stepper that hands out scripted results, one per call.
    struct Scripted {
        script: Vec<Result<u32, HandleError>>,
        at: usize,
    }

    impl Scripted {
        fn ids(ids: &[u32]) -> Scripted {
            assert!(!ids.is_empty());
            Scripted {
                script: ids.iter().map(|id| Ok(*id)).collect(),
                at: 0,
            }
        }
    }

    impl Stepper for Scripted {
        fn step(&mut self) -> Result<Step, HandleError> {
            let scripted = self
                .script
                .get(self.at)
                .copied()
                .expect("the loop read past the script");
            self.at += 1;
            scripted.map(|token| Step {
                token,
                stats: Stats {
                    generated: u32::try_from(self.at).expect("a short script"),
                    cached: 0,
                    step_micros: 0.0,
                },
            })
        }
    }

    #[test]
    fn eos_stops_exactly_on_its_own_id_and_is_part_of_the_output() {
        let mut stepper = Scripted::ids(&[7, 11, 13, 11]);
        let mut stop = StopSurface::new(16).with_eos(13);
        let mut out = [0u32; 16];
        let run = decode(&mut stepper, &mut stop, &mut out).expect("the script runs out");
        assert_eq!(
            Run {
                count: 3,
                reason: StopReason::Eos
            },
            run
        );
        assert_eq!([7, 11, 13], out[0..3]);
        assert_eq!(3, stepper.at, "the loop read no id past the EOS one");
    }

    #[test]
    fn eos_outranks_the_ceiling_when_one_id_is_both() {
        let mut stepper = Scripted::ids(&[7, 11, 13]);
        let mut stop = StopSurface::new(2).with_eos(11);
        let mut out = [0u32; 8];
        let run = decode(&mut stepper, &mut stop, &mut out).expect("runs");
        assert_eq!(StopReason::Eos, run.reason);
        assert_eq!(2, run.count);
    }

    #[test]
    fn the_ceiling_stops_the_run_on_its_last_permitted_id() {
        let mut stepper = Scripted::ids(&[1, 2, 3, 4, 5]);
        let mut stop = StopSurface::new(5);
        let mut out = [0u32; 16];
        let run = decode(&mut stepper, &mut stop, &mut out).expect("runs");
        assert_eq!(
            Run {
                count: 5,
                reason: StopReason::Ceiling
            },
            run
        );
        assert_eq!(5, stepper.at);
    }

    #[test]
    fn the_predicate_sees_every_index_it_is_offered() {
        let mut stepper = Scripted::ids(&[1, 2, 3, 4, 5, 6]);
        let mut calls: Vec<u32> = Vec::new();
        let mut out = [0u32; 16];
        let run = {
            let mut stop = StopSurface::new(16).with_test(|_id: u32, index: u32| {
                calls.push(index);
                index == 1
            });
            decode(&mut stepper, &mut stop, &mut out).expect("runs")
        };
        assert_eq!(
            Run {
                count: 2,
                reason: StopReason::Predicate
            },
            run
        );
        assert_eq!(vec![0, 1], calls);
    }

    #[test]
    fn a_full_output_slice_is_reported_distinctly_from_the_ceiling() {
        let mut stepper = Scripted::ids(&[1, 2, 3, 4]);
        let mut stop = StopSurface::new(16);
        let mut out = [0u32; 2];
        let run = decode(&mut stepper, &mut stop, &mut out).expect("runs");
        assert_eq!(
            Run {
                count: 2,
                reason: StopReason::OutputFull
            },
            run
        );
    }

    #[test]
    fn an_exhausted_arena_ends_the_run_with_what_it_produced() {
        let mut scripted = Scripted::ids(&[1, 2]);
        scripted
            .script
            .push(Err(HandleError::Code(Code::ContextFull)));
        let mut stop = StopSurface::new(16);
        let mut out = [0u32; 16];
        let run = decode(&mut scripted, &mut stop, &mut out).expect("a limit is not a failure");
        assert_eq!(
            Run {
                count: 2,
                reason: StopReason::ContextLimit
            },
            run
        );
    }

    #[test]
    fn any_other_refusal_is_an_error_and_not_a_stop_reason() {
        let mut scripted = Scripted::ids(&[1]);
        scripted
            .script
            .push(Err(HandleError::Code(Code::StaleHandle)));
        let mut stop = StopSurface::new(16);
        let mut out = [0u32; 16];
        assert_eq!(
            Err(HandleError::Code(Code::StaleHandle)),
            decode(&mut scripted, &mut stop, &mut out)
        );
    }
}
