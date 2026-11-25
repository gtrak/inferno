//! The decode loop, owned by the host (issue I-037).
//!
//! Every assertion here goes through the C ABI: the loop is
//! [`inferno_host::engine::decode`], the step is `inferno_seq_step`, and the
//! restore point is `inferno_seq_snapshot`/`inferno_seq_restore`. Nothing in
//! this file reaches into the core's internals, which is the point — the
//! behaviour moved, so the test moved with it.
//!
//! These are the `model/runtime_check.zig` behaviours that the host can see:
//! the golden ids one step at a time, reset equivalence (a replay produces the
//! same prefix for every length), the four stop conditions at their exact
//! boundaries, and a rejected draft round that restores the recurrent state
//! bit-identically and then continues like a run that never diverged.
//!
//! Device rule: the tiny fixture opens one CUDA context, and two contexts on one
//! device is the measured flake, so every test holds [`device`] for its whole
//! body.

use std::sync::{Mutex, MutexGuard};

use inferno_host::engine::decode::{Run, StopReason, StopSurface, decode};
use inferno_host::engine::handles::Model;

/// The committed prompt (`tests/golden/tiny/greedy_ids.json`).
const PROMPT: [u32; 12] = [13, 4, 199, 42, 7, 88, 211, 30, 96, 155, 61, 240];

/// The architecture gate: 16 greedy ids, exact and in order.
const GOLDEN: [u32; 16] = [
    169, 252, 39, 151, 132, 239, 223, 20, 198, 120, 47, 121, 121, 144, 96, 19,
];

/// The single-context device. Held for the whole body of every test; a poisoned
/// lock is recovered because one failed test must not poison every later one.
fn device() -> MutexGuard<'static, ()> {
    static DEVICE: Mutex<()> = Mutex::new(());
    DEVICE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The architecture gate, produced by the host's loop one ABI call per token.
#[test]
fn the_architecture_gate_ids_come_out_of_the_rust_decode_loop() {
    let _device = device();
    let mut model = Model::open_tiny().expect("the tiny fixture opens");
    let mut sequence = model.sequence(&PROMPT).expect("the prompt prefills");
    let mut out = [0u32; 16];
    let run =
        decode(&mut sequence, &mut StopSurface::new(16), &mut out).expect("the tiny forward runs");
    assert_eq!(
        Run {
            count: 16,
            reason: StopReason::Ceiling
        },
        run
    );
    assert_eq!(GOLDEN, out, "the 16 gate ids, through the host's loop");
}

/// EOS stops on its own id, and that id is part of the output — the boundary
/// the Zig check pinned, asserted from the consuming side.
#[test]
fn eos_stops_on_the_third_golden_id() {
    let _device = device();
    let mut model = Model::open_tiny().expect("the tiny fixture opens");
    let mut sequence = model.sequence(&PROMPT).expect("the prompt prefills");
    let mut stop = StopSurface::new(16).with_eos(GOLDEN[2]);
    let mut out = [0u32; 16];
    let run = decode(&mut sequence, &mut stop, &mut out).expect("the tiny forward runs");
    assert_eq!(
        Run {
            count: 3,
            reason: StopReason::Eos
        },
        run
    );
    assert_eq!(GOLDEN[0..3], out[0..3]);
}

/// A caller predicate stops the run and sees each index exactly once.
#[test]
fn a_predicate_stops_on_the_second_id() {
    let _device = device();
    let mut model = Model::open_tiny().expect("the tiny fixture opens");
    let mut sequence = model.sequence(&PROMPT).expect("the prompt prefills");
    let mut calls = 0u32;
    let mut out = [0u32; 16];
    let run = {
        let mut stop = StopSurface::new(16).with_test(|_id: u32, index: u32| {
            calls += 1;
            index == 1
        });
        decode(&mut sequence, &mut stop, &mut out).expect("the tiny forward runs")
    };
    assert_eq!(
        Run {
            count: 2,
            reason: StopReason::Predicate
        },
        run
    );
    assert_eq!(GOLDEN[0..2], out[0..2]);
    assert_eq!(2, calls, "the predicate saw indices 0 and 1, and stopped");
}

/// The caller's slice is a bound of its own, and it is reported as such.
#[test]
fn a_full_output_slice_is_reported_as_output_full() {
    let _device = device();
    let mut model = Model::open_tiny().expect("the tiny fixture opens");
    let mut sequence = model.sequence(&PROMPT).expect("the prompt prefills");
    let mut out = [0u32; 4];
    let run =
        decode(&mut sequence, &mut StopSurface::new(16), &mut out).expect("the tiny forward runs");
    assert_eq!(
        Run {
            count: 4,
            reason: StopReason::OutputFull
        },
        run
    );
    assert_eq!(GOLDEN[0..4], out[0..4]);
}

/// Reset equivalence, as far as the ABI can see it: a reset replays the prompt,
/// so a run of *every* length reproduces the golden prefix exactly.
///
/// This is the strongest form of the cached-versus-scratch comparison the core's
/// own check made: each iteration starts from a fresh cache state written by the
/// same code path a new request takes, and the prefix must agree bit for bit.
#[test]
fn every_reset_replays_the_golden_prefix() {
    let _device = device();
    let mut model = Model::open_tiny().expect("the tiny fixture opens");
    let mut sequence = model.sequence(&PROMPT).expect("the prompt prefills");
    for length in 1..=GOLDEN.len() {
        sequence.reset().expect("a reset replays the prompt");
        let mut out = [0u32; 16];
        let run = decode(
            &mut sequence,
            &mut StopSurface::new(length as u32),
            &mut out[0..length],
        )
        .expect("the tiny forward runs");
        assert_eq!(length, run.count);
        assert_eq!(
            GOLDEN[0..length],
            out[0..length],
            "the replay produced a different prefix at length {length}"
        );
    }
}

/// A rejected draft round rewinds every recurrent buffer and then continues
/// exactly like a run that never diverged.
///
/// The digest is what makes "bit-identically" a claim instead of a hope: it
/// covers the GDN conv rings, the recurrent states, the PLE conv ring and the
/// logical position. The control at the end is the non-vacuity measure — a
/// digest that ignored the state would pass the restore and fail the control.
#[test]
fn a_rejected_draft_round_restores_the_recurrent_state_bit_identically() {
    let _device = device();
    let mut model = Model::open_tiny().expect("the tiny fixture opens");
    let mut sequence = model.sequence(&PROMPT).expect("the prompt prefills");
    // A restore point needs a pending id: the first step after a rewind
    // re-derives the argmax by forwarding it, which is what makes the restore
    // complete without copying the argmax. See `Sequence::arm`.
    let first = sequence.step().expect("the first golden id").token;
    assert_eq!(GOLDEN[0], first);
    let captured = sequence.state_digest().expect("the digest is a diagnostic");

    let mut drafted = [0u32; 3];
    {
        let mut armed = sequence.arm().expect("a restore point is captured");
        for (index, slot) in drafted.iter_mut().enumerate() {
            let step = armed.draft().expect("a draft token");
            assert_eq!(
                GOLDEN[index + 1],
                step.token,
                "the draft is the greedy continuation"
            );
            *slot = step.token;
        }
        // Non-vacuity: three drafted tokens moved the recurrent state, so the
        // equality below is not two constants agreeing.
        let advanced = armed.state_digest().expect("the digest of the draft");
        assert_ne!(
            captured, advanced,
            "the draft round moved the recurrent state"
        );
        let restored = armed.reject().expect("the rewind restores");
        assert_eq!(
            captured,
            restored
                .state_digest()
                .expect("the digest after the rewind"),
            "a rejected round restored the recurrent state bit-identically"
        );
    }

    // The restored sequence continues like the run that never drafted.
    let mut out = [0u32; 6];
    let run =
        decode(&mut sequence, &mut StopSurface::new(6), &mut out).expect("the tiny forward runs");
    assert_eq!(
        Run {
            count: 6,
            reason: StopReason::Ceiling
        },
        run
    );
    assert_eq!(GOLDEN[1..7], out[0..6]);
}

/// An accepted draft round keeps its ids and continues from there.
#[test]
fn an_accepted_draft_round_keeps_its_ids() {
    let _device = device();
    let mut model = Model::open_tiny().expect("the tiny fixture opens");
    let mut sequence = model.sequence(&PROMPT).expect("the prompt prefills");
    // As in the rollback test: a restore point needs a pending id.
    let first = sequence.step().expect("the first golden id").token;
    assert_eq!(GOLDEN[0], first);
    let captured = sequence.state_digest().expect("the digest is a diagnostic");
    let mut drafted = [0u32; 2];
    {
        let mut armed = sequence.arm().expect("a restore point is captured");
        for (index, slot) in drafted.iter_mut().enumerate() {
            let step = armed.draft().expect("a draft token");
            assert_eq!(GOLDEN[index + 1], step.token);
            *slot = step.token;
        }
        // Accepted: the caches stay where the drafts put them.
    }
    let continued = sequence.state_digest().expect("the digest is a diagnostic");
    assert_ne!(captured, continued, "an accepted round advanced the state");

    let mut out = [0u32; 4];
    let run =
        decode(&mut sequence, &mut StopSurface::new(4), &mut out).expect("the tiny forward runs");
    assert_eq!(4, run.count);
    assert_eq!(
        GOLDEN[3..7],
        out[0..4],
        "the round continues at the id after the accepted draft"
    );
}
