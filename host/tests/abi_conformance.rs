//! The handle C ABI as a client surface (issue I-040).
//!
//! Every call here goes through the symbols `core/src/c_api.zig` exports, not
//! through `engine::handles::{Model, Sequence}`: the point of a conformance
//! suite is to be the client that notices a missing export, a changed
//! signature, a changed code or a handle that survives its close. The one
//! public item it borrows is [`Code`], because naming the returned numbers is
//! the contract this file checks in both directions.
//!
//! The Zig side owns the numerics. This file owns the gateway into them:
//! lifecycle, refusals, determinism, the exact 16 architecture-gate ids, and
//! the error-code mapping.
//!
//! Device rule: the tiny model opens one CUDA context on device 0, and two
//! contexts on one device is the measured 2-of-5 flake. `cargo test` runs the
//! tests of one binary on several threads, so every test that opens a model
//! holds [`device`] for its whole body. Tests that only drive refusals take no
//! device at all (they may take the same lock, but never open a model).

use std::ffi::c_char;
use std::sync::{Mutex, MutexGuard};

use inferno_host::engine::handles::{Code, HandleCounts};

/// The committed tiny fixture manifest: the only model this build can open.
const TINY_MANIFEST: &[u8] = b"{\"model\":\"tiny\"}";

/// The committed prompt (`tests/golden/tiny/greedy_ids.json`).
const PROMPT: [u32; 12] = [13, 4, 199, 42, 7, 88, 211, 30, 96, 155, 61, 240];

/// The architecture gate: 16 greedy ids, exact and in order.
const GOLDEN: [u32; 16] = [
    169, 252, 39, 151, 132, 239, 223, 20, 198, 120, 47, 121, 121, 144, 96, 19,
];

/// Floats `inferno_seq_step` writes into `out_stats` (`handles.stats_len`).
const STATS_LEN: usize = 3;

/// The C ABI exactly as `core/src/c_api.zig` exports it.
///
/// Declared here instead of reusing `engine::handles`' declarations on purpose:
/// a conformance suite that links through the same Rust declarations it is
/// meant to validate would miss a signature change in either file. The linker
/// binds these names to `libinferno_core.a`, and the symbol test below takes a
/// typed function pointer per export, so a missing definition is a link error
/// and never a skipped test.
mod abi {
    use std::ffi::c_char;

    #[repr(C)]
    pub struct Model {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct Sequence {
        _private: [u8; 0],
    }

    /// `Counts` in `core/src/model/handles.zig`: six `u32` fields, in order.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Counts {
        pub models_live: u32,
        pub models_opened: u32,
        pub sequences_live: u32,
        pub sequences_opened: u32,
        pub sequences_orphaned: u32,
        pub leaked_models: u32,
    }

    unsafe extern "C" {
        pub fn inferno_model_open(manifest_json: *const c_char, length: u32) -> *mut Model;
        pub fn inferno_model_close(model: *mut Model);
        pub fn inferno_seq_open(model: *const Model, ids: *const u32, count: u32) -> *mut Sequence;
        pub fn inferno_seq_close(sequence: *mut Sequence);
        pub fn inferno_seq_reset(sequence: *const Sequence) -> i32;
        pub fn inferno_seq_step(
            sequence: *const Sequence,
            out_token: *mut u32,
            out_stats: *mut f32,
            stats_cap: u32,
        ) -> i32;
        pub fn inferno_handle_counts(out: *mut Counts) -> i32;
        pub fn inferno_seq_snapshot(sequence: *const Sequence) -> i32;
        pub fn inferno_seq_restore(sequence: *const Sequence) -> i32;
        pub fn inferno_seq_state_digest(sequence: *const Sequence, out: *mut u64) -> i32;
    }
}

/// A cell-shaped value the core never issued, used to forge a handle. Kept
/// outside the core's static pool, which is what the address test checks.
#[repr(C)]
struct Cell {
    slot: u32,
    generation: u32,
}

/// The single-context device. Held for the whole body of every test that opens
/// a model; a poisoned lock is recovered because one failed test must not turn
/// every later test into a poisoned-lock panic.
fn device() -> MutexGuard<'static, ()> {
    static DEVICE: Mutex<()> = Mutex::new(());
    DEVICE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The core's handle-table counters.
fn counts() -> abi::Counts {
    let mut counters = abi::Counts::default();
    // SAFETY: `counters` is a live, correctly sized `Counts` out-parameter.
    let code = unsafe { abi::inferno_handle_counts(&mut counters) };
    assert_eq!(Code::Ok as i32, code, "the core answered its counters");
    counters
}

/// Opens the committed tiny manifest, or panics saying it did not.
fn open_tiny() -> *mut abi::Model {
    // SAFETY: the document is alive for the call, and its length is exact.
    let model = unsafe {
        abi::inferno_model_open(TINY_MANIFEST.as_ptr().cast(), TINY_MANIFEST.len() as u32)
    };
    assert!(!model.is_null(), "the committed tiny fixture must open");
    model
}

/// Opens a sequence without asserting: the refusal tests want the null.
fn try_open_sequence(model: *const abi::Model, ids: *const u32, count: u32) -> *mut abi::Sequence {
    // SAFETY: `model` is live for the call; `ids` is null or valid for `count`.
    unsafe { abi::inferno_seq_open(model, ids, count) }
}

/// Opens a sequence over `ids`, or panics saying it did not.
fn open_sequence(model: *mut abi::Model, ids: &[u32]) -> *mut abi::Sequence {
    assert!(!ids.is_empty());
    let sequence = try_open_sequence(model, ids.as_ptr(), ids.len() as u32);
    assert!(!sequence.is_null(), "the committed prompt must prefill");
    sequence
}

/// One step: the id and the core's three counters, or the refusal code.
fn step(sequence: *const abi::Sequence) -> Result<(u32, [f32; STATS_LEN]), i32> {
    let mut token = u32::MAX;
    let mut stats = [-1.0f32; STATS_LEN];
    // SAFETY: `sequence` is a handle the caller keeps alive; both out-params
    // are valid for the call and `stats` has `STATS_LEN` floats.
    let code = unsafe {
        abi::inferno_seq_step(sequence, &mut token, stats.as_mut_ptr(), STATS_LEN as u32)
    };
    if code == Code::Ok as i32 {
        Ok((token, stats))
    } else {
        Err(code)
    }
}

/// The code a step was refused with. A success is a test failure: the point of
/// these calls is that the refusal happened at all.
fn refusal(sequence: *const abi::Sequence) -> i32 {
    match step(sequence) {
        Ok((token, _stats)) => panic!("the step produced id {token}, but was meant to be refused"),
        Err(code) => code,
    }
}

/// Closes a sequence; null and already-closed handles are defined no-ops.
fn close_sequence(sequence: *mut abi::Sequence) {
    // SAFETY: `sequence` came from `inferno_seq_open` and is closed once.
    unsafe { abi::inferno_seq_close(sequence) };
}

/// Closes a model; null and already-closed handles are defined no-ops.
fn close_model(model: *mut abi::Model) {
    // SAFETY: `model` came from `inferno_model_open` and is closed once.
    unsafe { abi::inferno_model_close(model) };
}

/// Steps `count` ids and returns them.
fn step_ids(sequence: *mut abi::Sequence, count: usize) -> Vec<u32> {
    let mut ids = Vec::with_capacity(count);
    for index in 0..count {
        let (token, _stats) = step(sequence)
            .unwrap_or_else(|code| panic!("step {index} of {count} was refused with code {code}"));
        ids.push(token);
    }
    ids
}

/// Every handle export is linked, with the declared signature, and the counters
/// struct has the layout the Zig side writes.
///
/// This is the hard-failure replacement for a cfg-gated "ABI absent" skip: one
/// typed function pointer per symbol makes the linker pull each definition in
/// individually. A missing symbol fails this whole binary with its name; a
/// changed signature fails the compile. `black_box` keeps the references from
/// being optimised away.
#[test]
fn every_handle_symbol_is_defined_with_the_declared_signature() {
    let open_model: unsafe extern "C" fn(*const c_char, u32) -> *mut abi::Model =
        abi::inferno_model_open;
    let close_model: unsafe extern "C" fn(*mut abi::Model) = abi::inferno_model_close;
    let open_sequence: unsafe extern "C" fn(
        *const abi::Model,
        *const u32,
        u32,
    ) -> *mut abi::Sequence = abi::inferno_seq_open;
    let close_sequence: unsafe extern "C" fn(*mut abi::Sequence) = abi::inferno_seq_close;
    let reset: unsafe extern "C" fn(*const abi::Sequence) -> i32 = abi::inferno_seq_reset;
    let step: unsafe extern "C" fn(*const abi::Sequence, *mut u32, *mut f32, u32) -> i32 =
        abi::inferno_seq_step;
    let handle_counts: unsafe extern "C" fn(*mut abi::Counts) -> i32 = abi::inferno_handle_counts;
    let snapshot: unsafe extern "C" fn(*const abi::Sequence) -> i32 = abi::inferno_seq_snapshot;
    let restore: unsafe extern "C" fn(*const abi::Sequence) -> i32 = abi::inferno_seq_restore;
    let state_digest: unsafe extern "C" fn(*const abi::Sequence, *mut u64) -> i32 =
        abi::inferno_seq_state_digest;
    std::hint::black_box((
        open_model,
        close_model,
        open_sequence,
        close_sequence,
        reset,
        step,
        handle_counts,
        snapshot,
        restore,
        state_digest,
    ));

    // The C layout is part of the contract: `Counts` is what the Zig table
    // writes, so a field added or reordered on either side has to fail here
    // (the Zig side pins the same 24 bytes).
    assert_eq!(24, std::mem::size_of::<abi::Counts>());
    assert_eq!(
        std::mem::size_of::<HandleCounts>(),
        std::mem::size_of::<abi::Counts>()
    );
    assert_eq!(
        std::mem::align_of::<HandleCounts>(),
        std::mem::align_of::<abi::Counts>()
    );
}

/// A restore point is refused when it does not exist, and a capture does not
/// change the state it copies.
///
/// The type machine makes "restore without a capture" unreachable from safe
/// Rust, so the refusal is asserted here, where the raw symbol is reachable:
/// the core must answer with a code and leave the state alone.
#[test]
fn a_restore_without_a_capture_is_refused_with_the_snapshot_code() {
    let _device = device();
    let model = open_tiny();
    let sequence = open_sequence(model, &PROMPT);

    let mut digest = 0u64;
    // SAFETY: the handle is live and `digest` is a valid out-parameter.
    assert_eq!(Code::Ok as i32, unsafe {
        abi::inferno_seq_state_digest(sequence, &mut digest)
    });
    assert_ne!(0, digest, "the digest describes the prefilled state");

    // No capture yet: there is no restore point, and this is its own code.
    assert_eq!(Code::SnapshotUnusable as i32, unsafe {
        abi::inferno_seq_restore(sequence)
    });

    // A prefill-only sequence has nothing to rewind to: the first step after a
    // rewind re-derives the argmax from the pending id, and there is none yet.
    assert_eq!(Code::SnapshotUnusable as i32, unsafe {
        abi::inferno_seq_snapshot(sequence)
    });
    let (first, _stats) = step(sequence).expect("the first golden id");
    assert_eq!(GOLDEN[0], first);

    // A capture copies the state and leaves it where it found it.
    assert_eq!(Code::Ok as i32, unsafe {
        abi::inferno_seq_snapshot(sequence)
    });
    let mut captured = 0u64;
    assert_eq!(Code::Ok as i32, unsafe {
        abi::inferno_seq_state_digest(sequence, &mut captured)
    });
    assert_eq!(digest, captured, "capturing does not disturb the state");
    assert_eq!(Code::Ok as i32, unsafe {
        abi::inferno_seq_restore(sequence)
    });
    let mut restored = 0u64;
    assert_eq!(Code::Ok as i32, unsafe {
        abi::inferno_seq_state_digest(sequence, &mut restored)
    });
    assert_eq!(digest, restored, "a restore to the capture is a no-op");

    // The refusals, all of them codes.
    assert_eq!(Code::InvalidArgument as i32, unsafe {
        abi::inferno_seq_snapshot(std::ptr::null())
    });
    assert_eq!(Code::InvalidArgument as i32, unsafe {
        abi::inferno_seq_restore(std::ptr::null())
    });
    assert_eq!(Code::InvalidArgument as i32, unsafe {
        abi::inferno_seq_state_digest(sequence, std::ptr::null_mut())
    });

    close_sequence(sequence);
    close_model(model);
}

/// The error-code contract, both ways.
///
/// The numbers are the literals of `handles.Code` in
/// `core/src/model/handles.zig`; that file has a test pinning the same list.
/// Here the enum must equal each number (Rust -> Zig) and `from_raw` must map
/// each number back to the same variant (Zig -> Rust), with no extra values
/// between them, so a change on either side turns one suite red.
#[test]
fn the_codes_equal_the_zig_numbers_in_both_directions() {
    let contract: [(Code, i32); 12] = [
        (Code::Ok, 0),
        (Code::InvalidArgument, -1),
        (Code::OutOfHandles, -2),
        (Code::StaleHandle, -3),
        (Code::ModelClosed, -4),
        (Code::ModelUnavailable, -5),
        (Code::UnsupportedModel, -6),
        (Code::EmptyPrompt, -7),
        (Code::PromptTooLong, -8),
        (Code::ContextFull, -9),
        (Code::StepFailed, -10),
        (Code::SnapshotUnusable, -11),
    ];

    for (variant, number) in contract {
        assert_eq!(number, variant as i32, "{variant:?} changed its C number");
        assert_eq!(
            Some(variant),
            Code::from_raw(number),
            "the core's {number} no longer maps back to {variant:?}"
        );
    }
    for number in -12..=1 {
        let expected = contract.iter().any(|(_variant, value)| *value == number);
        assert_eq!(
            expected,
            Code::from_raw(number).is_some(),
            "from_raw({number}) disagrees with the declared table"
        );
    }
}

/// Null and forged handles are refused by documented codes, never by a crash.
///
/// The test binary reaching its end is half the assertion: every call below
/// returned instead of aborting the process across the FFI boundary.
#[test]
fn null_and_forged_handles_are_refused_not_dereferenced() {
    let _device = device();
    let before = counts();
    let mut token = 0u32;

    // Absent out-parameters and null handles are invalid arguments (-1).
    // SAFETY: null is explicitly the value under test; the non-null out-param
    // is live for the call.
    assert_eq!(Code::InvalidArgument as i32, unsafe {
        abi::inferno_seq_step(std::ptr::null(), &mut token, std::ptr::null_mut(), 0)
    });
    assert_eq!(Code::InvalidArgument as i32, unsafe {
        abi::inferno_seq_reset(std::ptr::null())
    });
    assert!(
        unsafe { abi::inferno_seq_open(std::ptr::null(), PROMPT.as_ptr(), PROMPT.len() as u32) }
            .is_null()
    );
    assert!(unsafe { abi::inferno_model_open(std::ptr::null(), 0) }.is_null());
    assert_eq!(Code::InvalidArgument as i32, unsafe {
        abi::inferno_handle_counts(std::ptr::null_mut())
    });
    close_sequence(std::ptr::null_mut());
    close_model(std::ptr::null_mut());

    // A pointer the core never issued is refused by its address test, before
    // anything is loaded through it: stale handle (-3), distinct from the null
    // argument above and from a closed model (-4) below.
    let forged = Cell {
        slot: 0,
        generation: 1,
    };
    let forged_handle = &forged as *const Cell as *const abi::Sequence;
    assert_eq!(Code::StaleHandle as i32, unsafe {
        abi::inferno_seq_step(forged_handle, &mut token, std::ptr::null_mut(), 0)
    });
    assert_eq!(Code::StaleHandle as i32, unsafe {
        abi::inferno_seq_reset(forged_handle)
    });
    // Closing either kind of forged handle frees nothing foreign.
    // SAFETY: the close entry points are defined no-ops for a handle outside
    // their pools; they do not dereference it.
    unsafe {
        abi::inferno_seq_close(forged_handle.cast_mut());
        abi::inferno_model_close(forged_handle.cast_mut().cast());
    }

    // None of the refusals created or freed a handle or leaked an allocation.
    let after = counts();
    assert_eq!(before.models_live, after.models_live);
    assert_eq!(before.sequences_live, after.sequences_live);
    assert_eq!(before.leaked_models, after.leaked_models);
}

/// Open/close in a loop is stable: no live handle and no allocation survives.
/// This is the Rust-side leak check, through the core's own counters.
#[test]
fn open_and_close_in_a_loop_leaves_no_live_handle() {
    let _device = device();
    let before = counts();
    // The safe wrapper and the raw call are two views of the same table; a
    // conformance run must not let them disagree.
    let safe = inferno_host::engine::handles::handle_counts()
        .expect("the safe wrapper reads the counters");
    assert_eq!(safe.models_live, before.models_live);
    assert_eq!(safe.models_opened, before.models_opened);
    assert_eq!(safe.sequences_live, before.sequences_live);
    assert_eq!(safe.sequences_opened, before.sequences_opened);
    assert_eq!(safe.sequences_orphaned, before.sequences_orphaned);
    assert_eq!(safe.leaked_models, before.leaked_models);
    let iterations = 6;

    for iteration in 0..iterations {
        let model = open_tiny();
        assert_eq!(
            before.models_live + 1,
            counts().models_live,
            "iteration {iteration}: one model is live"
        );
        let sequence = open_sequence(model, &PROMPT);
        let (token, stats) = step(sequence).expect("a live sequence steps");
        assert_eq!(GOLDEN[0], token);
        assert_eq!(1.0, stats[0], "one id generated");
        assert_eq!(PROMPT.len() as f32, stats[1], "the prompt is cached");
        close_sequence(sequence);
        close_model(model);

        let now = counts();
        assert_eq!(before.models_live, now.models_live, "iteration {iteration}");
        assert_eq!(
            before.sequences_live, now.sequences_live,
            "iteration {iteration}"
        );
        assert_eq!(0, now.sequences_orphaned, "iteration {iteration}");
    }

    let after = counts();
    assert_eq!(
        before.models_opened + iterations,
        after.models_opened,
        "every iteration opened exactly one model"
    );
    assert_eq!(
        before.sequences_opened + iterations,
        after.sequences_opened,
        "every iteration opened exactly one sequence"
    );
    assert_eq!(
        before.leaked_models, after.leaked_models,
        "the core's allocator returned every allocation"
    );
}

/// A closed sequence refuses a step, and a reissued slot refuses the old
/// handle with the same stale code while the new one keeps working (the ABA
/// case: same slot, same table entry, different generation).
#[test]
fn a_closed_or_reissued_sequence_is_refused_with_the_stale_code() {
    let _device = device();
    let model = open_tiny();
    let sequence = open_sequence(model, &PROMPT);
    assert_eq!(GOLDEN[0], step(sequence).expect("the first id").0);

    close_sequence(sequence);
    assert_eq!(Code::StaleHandle as i32, refusal(sequence));
    assert_eq!(Code::StaleHandle as i32, unsafe {
        abi::inferno_seq_reset(sequence)
    });
    // A second close is a no-op, not a second free.
    close_sequence(sequence);

    let replacement = open_sequence(model, &PROMPT);
    assert!(
        !std::ptr::eq(sequence, replacement),
        "the freed slot must be reissued as a different cell"
    );
    // The stale handle cannot drive the sequence that took its slot, and the
    // live handle is unaffected: the stale step consumed nothing.
    assert_eq!(Code::StaleHandle as i32, refusal(sequence));
    assert_eq!(Code::StaleHandle as i32, unsafe {
        abi::inferno_seq_reset(sequence)
    });
    assert_eq!(
        GOLDEN[0],
        step(replacement).expect("the replacement steps").0
    );

    close_sequence(replacement);
    let after = counts();
    assert_eq!(0, after.sequences_live);
    close_model(model);
}

/// Closing a model with a live sequence is defined: the sequence is orphaned
/// and answers `ModelClosed` (-4), a code distinct from stale (-3) and invalid
/// argument (-1). The slot is reclaimable and the process is alive.
#[test]
fn closing_a_model_orphans_its_live_sequence_with_a_defined_code() {
    let _device = device();
    let model = open_tiny();
    let sequence = open_sequence(model, &PROMPT);
    assert_eq!(GOLDEN[0], step(sequence).expect("the first id").0);
    let before_close = counts();

    close_model(model);
    let orphaned = counts();
    assert_eq!(
        before_close.models_live - 1,
        orphaned.models_live,
        "the model slot is free"
    );
    assert_eq!(
        0, orphaned.sequences_live,
        "no sequence is live over a dead model"
    );
    assert_eq!(1, orphaned.sequences_orphaned);

    assert_eq!(Code::ModelClosed as i32, refusal(sequence));
    assert_eq!(Code::ModelClosed as i32, unsafe {
        abi::inferno_seq_reset(sequence)
    });

    // The orphan is closeable, and the table is reusable afterwards.
    close_sequence(sequence);
    assert_eq!(0, counts().sequences_orphaned);
    let reopened = open_tiny();
    let again = open_sequence(reopened, &PROMPT);
    assert_eq!(GOLDEN[0], step(again).expect("the table is reusable").0);
    close_sequence(again);
    close_model(reopened);
}

/// Open refusals are null, not a half-built handle, and they leave the table
/// exactly as they found it. The model here is open throughout, so the
/// sequence refusals are the ones under test.
#[test]
fn open_refusals_answer_null_and_leave_the_table_unchanged() {
    let _device = device();

    // Manifest refusals happen before a device context exists.
    let unsupported = "{\"model\":\"qwen3.8-flash-next-nvfp4\"}";
    assert!(
        unsafe { abi::inferno_model_open(unsupported.as_ptr().cast(), unsupported.len() as u32) }
            .is_null(),
        "a model this build cannot run must not open"
    );
    let truncated = "{\"model\":";
    assert!(
        unsafe { abi::inferno_model_open(truncated.as_ptr().cast(), truncated.len() as u32) }
            .is_null(),
        "a document that does not parse must not open"
    );
    let nameless = "{\"path\":\"tiny\"}";
    assert!(
        unsafe { abi::inferno_model_open(nameless.as_ptr().cast(), nameless.len() as u32) }
            .is_null(),
        "a document without a model key must not open"
    );

    let model = open_tiny();
    let before = counts();
    assert!(
        try_open_sequence(model, std::ptr::null(), 0).is_null(),
        "an empty prompt is refused"
    );
    let too_many = vec![0u32; 513];
    assert!(
        try_open_sequence(model, too_many.as_ptr(), too_many.len() as u32).is_null(),
        "a prompt over prompt_ids_max is refused"
    );
    let bad_ids = [0u32, u32::MAX];
    assert!(
        try_open_sequence(model, bad_ids.as_ptr(), bad_ids.len() as u32).is_null(),
        "an id outside the vocabulary is refused"
    );
    assert!(
        try_open_sequence(model, std::ptr::null(), 2).is_null(),
        "a missing id buffer is refused"
    );

    let after = counts();
    assert_eq!(before.models_opened, after.models_opened);
    assert_eq!(before.sequences_opened, after.sequences_opened);
    assert_eq!(before.sequences_live, after.sequences_live);

    // A live sequence refuses a missing output too, and stays usable: the
    // refusal is an argument check before any state is touched.
    let sequence = open_sequence(model, &PROMPT);
    let mut token = u32::MAX;
    assert_eq!(Code::InvalidArgument as i32, unsafe {
        abi::inferno_seq_step(sequence, std::ptr::null_mut(), std::ptr::null_mut(), 0)
    });
    // A null stats buffer is legal; only the id is required.
    // SAFETY: `sequence` is live and `token` is a valid one-element out-param.
    let code = unsafe { abi::inferno_seq_step(sequence, &mut token, std::ptr::null_mut(), 0) };
    assert_eq!(Code::Ok as i32, code);
    assert_eq!(GOLDEN[0], token);
    close_sequence(sequence);
    close_model(model);
}

/// The architecture gate, through the ABI: open the tiny fixture, step it 16
/// times, assert the exact ids. The value is not re-derived here; the Zig
/// numerics suite owns that comparison, and this test owns the claim that the
/// boundary carries those exact ids to its client.
#[test]
fn the_architecture_gate_produces_the_sixteen_golden_ids_through_the_abi() {
    let _device = device();
    let model = open_tiny();
    let sequence = open_sequence(model, &PROMPT);

    let mut produced = Vec::with_capacity(GOLDEN.len());
    for index in 0..GOLDEN.len() {
        let (token, stats) = step(sequence)
            .unwrap_or_else(|code| panic!("step {index} of the gate was refused with {code}"));
        assert_eq!(index as f32 + 1.0, stats[0], "generated after step {index}");
        assert_eq!(
            (PROMPT.len() + index) as f32,
            stats[1],
            "cached after step {index}"
        );
        assert!(stats[2] >= 0.0, "step {index} reports a non-negative time");
        produced.push(token);
    }
    assert_eq!(
        GOLDEN.to_vec(),
        produced,
        "the 16 greedy ids, exact and in order, through the C ABI"
    );

    close_sequence(sequence);
    let after = counts();
    assert_eq!(0, after.sequences_live);
    close_model(model);
}

/// Determinism in one process: the same sequence, reset to the same state,
/// produces the same 16 ids on both runs.
#[test]
fn the_same_state_replayed_yields_the_same_ids_in_one_process() {
    let _device = device();
    let model = open_tiny();
    let sequence = open_sequence(model, &PROMPT);

    let first = step_ids(sequence, GOLDEN.len());
    // SAFETY: `sequence` is a live handle.
    assert_eq!(
        Code::Ok as i32,
        unsafe { abi::inferno_seq_reset(sequence) },
        "reset replays the prompt"
    );
    let second = step_ids(sequence, GOLDEN.len());

    assert_eq!(
        first, second,
        "a reset replay is bit-identical at the id level"
    );
    assert_eq!(
        GOLDEN.to_vec(),
        first,
        "the replayed run is the committed gate run"
    );

    close_sequence(sequence);
    close_model(model);
}
