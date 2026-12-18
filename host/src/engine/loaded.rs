//! The loaded path's sequence: one token per step over the real checkpoint
//! (issue I-045).
//!
//! `engine::handles::Sequence` drives the committed tiny fixture through a
//! handle table the core owns. This type is the same contract over the real
//! weights: [`LoadedModel::sequence`] resets the model's caches, prefills the
//! prompt through the one forward, and returns a [`Sequence`] that owns the KV
//! rows `[0, p)`, the Gated DeltaNet recurrence, the mRoPE position and `p`.
//! [`Sequence::step`] appends one token at `p`, attends over `[0, p]`, and
//! returns the logits of that row — a chunk of one, not a second chain.
//!
//! **Ownership is the type.** A sequence borrows the model for `'m`, so a
//! model-level forward, reset or `Drop` cannot run while it is live (those
//! methods take `&mut self`). The core refuses the same shapes by code
//! (`sequence_open`, `model_closed`, `stale_sequence`) because the C ABI cannot
//! rely on Rust's borrow checker; here they are unreachable.
//!
//! **`!Send` and `!Sync`.** The core's CUDA context is one thread's at a time
//! and the sequence drives it. The raw handle makes both auto-traits absent, so
//! moving a sequence across a thread is a compile error rather than a race the
//! core may or may not catch:
//!
//! ```compile_fail
//! use inferno_host::engine::loaded::Sequence;
//! fn require_send<T: Send>() {}
//! require_send::<Sequence<'static>>(); // error[E0277]: `*mut inferno_loaded_sequence` cannot be sent
//! ```
//!
//! ```compile_fail
//! use inferno_host::engine::loaded::Sequence;
//! fn require_sync<T: Sync>() {}
//! require_sync::<Sequence<'static>>(); // error[E0277]: `*mut inferno_loaded_sequence` cannot be shared
//! ```
//!
//! **`Drop` closes.** Every open handle is closed on the way out, and `close`
//! consumes `self`, so a closed sequence is not in scope to step:
//!
//! ```compile_fail
//! use inferno_host::engine::loaded::Sequence;
//! use inferno_host::load::LoadedModel;
//! fn close_then_step(model: &mut LoadedModel) {
//!     let mut sequence: Sequence<'_> = model.sequence(&[1]).expect("open");
//!     sequence.close();
//!     let _ = sequence.step(1); // error[E0382]: use of moved value
//! }
//! ```

use std::marker::PhantomData;
use std::mem::size_of_val;

use crate::load::ffi::{check, inferno_loaded_model};
use crate::load::{LoadError, LoadedModel};

/// An open loaded sequence, owned by the core. Opaque: Rust only holds the
/// pointer and passes it back.
#[repr(C)]
#[allow(non_camel_case_types)]
pub struct inferno_loaded_sequence {
    _private: [u8; 0],
}

/// What opening a sequence did. The mirror of `SequenceOpenReport` in
/// `core/src/model/loaded.zig`.
///
/// `position` is the number of KV rows the sequence owns (`[0, position)`), and
/// `next_token` is the device's argmax of the prompt's last row — the first
/// token a greedy loop would append.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OpenReport {
    /// Wall time the prompt's prefill took, over every chunk.
    pub elapsed_ns: u64,
    /// Bit `i` set when layer `i`'s residual was entirely finite.
    pub layer_finite: u64,
    /// Prompt ids prefilled.
    pub tokens: u32,
    /// Forwards the prompt needed: `ceil(tokens / chunk_tokens)`.
    pub chunks: u32,
    /// The prompt's length: the sequence's first free KV row.
    pub position: u32,
    /// The argmax of the prompt's last logits row.
    pub next_token: u32,
    /// 1 when every layer this rank walked stayed finite in every chunk (the
    /// rank's own scope mask: on a layer split that is its 14/12/10/12 layers).
    pub all_finite: u32,
    /// That argmax's logit value.
    pub next_value: f32,
}

/// What one step did. The mirror of `SequenceStepReport` in
/// `core/src/model/loaded.zig`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StepReport {
    /// Wall time of the one-token forward.
    pub elapsed_ns: u64,
    /// Bit `i` set when layer `i`'s residual was entirely finite.
    pub layer_finite: u64,
    /// The absolute position the token was appended at; the logits are its row.
    pub position: u32,
    /// `position + 1`: the next token's row.
    pub next_position: u32,
    /// The device's argmax of the row, not a host re-reduction.
    pub next_token: u32,
    /// 1 when every layer stayed finite.
    pub all_finite: u32,
    /// That argmax's logit value.
    pub next_value: f32,
    /// Explicit padding, so the record is the core's size exactly.
    pub padding: u32,
    /// Slabs the tier fetched for this step, the bytes they moved, the host
    /// assembly inside their wall time, and the MoE laps that time sits in.
    pub cold_fetches: u32,
    /// Explicit padding after `cold_fetches`.
    pub padding2: u32,
    pub cold_fetch_ns: u64,
    pub cold_fetch_bytes: u64,
    pub assemble_ns: u64,
    pub moe_ns: u64,
    /// Device time the fetch pipeline was in flight, the part of it the compute
    /// stream waited for, and the difference (fetch hidden behind compute).
    pub fetch_span_ns: u64,
    pub fetch_exposed_ns: u64,
    pub fetch_overlapped_ns: u64,
}

/// What one **verify** forward did: `rows` ids (1..=`k + 1`: 2..5 in a round,
/// 1 for the re-append of a rejected round) were appended at `position`, and
/// the target's own greedy id for each of those rows is the `out_tokens` array
/// the call fills. The mirror of
/// `SequenceVerifyReport` in `core/src/model/loaded.zig`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VerifyReport {
    /// Wall time of the `k + 1`-row forward.
    pub elapsed_ns: u64,
    /// Bit `i` set when layer `i`'s residual was entirely finite.
    pub layer_finite: u64,
    /// The absolute position the first row was appended at.
    pub position: u32,
    /// `position + rows`: the next token's row.
    pub next_position: u32,
    /// Rows verified; the caller's id array holds this many.
    pub rows: u32,
    /// 1 when every layer stayed finite.
    pub all_finite: u32,
    /// The argmax of the first row, which the id array also holds.
    pub next_token: u32,
    /// That argmax's logit value.
    pub next_value: f32,
    /// Slabs the tier fetched for this forward and the host assembly inside
    /// their wall time, as a step's report carries them.
    pub cold_fetches: u32,
    /// Explicit padding after `cold_fetches`.
    pub padding: u32,
    pub cold_fetch_ns: u64,
    pub cold_fetch_bytes: u64,
    pub assemble_ns: u64,
    pub moe_ns: u64,
    pub fetch_span_ns: u64,
    pub fetch_exposed_ns: u64,
    pub fetch_overlapped_ns: u64,
}

/// What one **draft** step did. One draft step is a collective command: the
/// rank that holds the module (the tail of a layer split) runs the module's
/// arithmetic, then every rank runs the banded head's rendezvous over its
/// sample row, and only the reduced id crosses to the host. The mirror of
/// `SequenceDraftReport` in `core/src/model/loaded.zig`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DraftReport {
    /// Wall time of this rank's whole draft step: module (tail only) + band.
    pub elapsed_ns: u64,
    /// The tail's module pass; zero on a rank that holds no module.
    pub draft_ns: u64,
    /// The band rendezvous: the sample row pulled to every rank, four band
    /// argmaxes and the reduce.
    pub band_ns: u64,
    /// The reduced greedy id of the draft's sample row, the same on every rank.
    pub next_token: u32,
    /// The draft KV row this step wrote.
    pub position: u32,
    /// `position + 1`: the next draft step's row.
    pub next_position: u32,
}

unsafe extern "C" {
    fn inferno_model_sequence_draft_seed_loaded(
        sequence: *mut inferno_loaded_sequence,
        hidden_row: u32,
        draft_position: u32,
    ) -> i32;
    fn inferno_model_sequence_draft_loaded(
        sequence: *mut inferno_loaded_sequence,
        token: u32,
        out_token: *mut u32,
        report: *mut DraftReport,
    ) -> i32;
    fn inferno_model_sequence_verify_loaded(
        sequence: *mut inferno_loaded_sequence,
        ids: *const u32,
        count: u32,
        out_tokens: *mut u32,
        report: *mut VerifyReport,
    ) -> i32;
    fn inferno_model_sequence_snapshot_loaded(sequence: *mut inferno_loaded_sequence) -> i32;
    fn inferno_model_sequence_restore_loaded(sequence: *mut inferno_loaded_sequence) -> i32;
    fn inferno_model_sequence_digest_loaded(
        sequence: *mut inferno_loaded_sequence,
        out: *mut u64,
    ) -> i32;
    fn inferno_model_sequence_open_loaded(
        model: *mut inferno_loaded_model,
        ids: *const u32,
        count: u32,
        out_logits: *mut f32,
        capacity: u64,
        report: *mut OpenReport,
        out: *mut *mut inferno_loaded_sequence,
    ) -> i32;
    fn inferno_model_sequence_step_loaded(
        sequence: *mut inferno_loaded_sequence,
        token: u32,
        out_logits: *mut f32,
        capacity: u64,
        report: *mut StepReport,
    ) -> i32;
    fn inferno_model_sequence_close_loaded(sequence: *mut inferno_loaded_sequence) -> i32;
}

impl LoadedModel {
    /// Opens a sequence over this model: resets the caches, prefills `ids`
    /// through the one forward (one chunk per the plan's token bound), and
    /// returns the sequence with the logits of the prompt's last position.
    ///
    /// The prompt's logits are copied into the sequence (`vocab` f32), because
    /// they are the first sampling row and a step overwrites the scratch they
    /// live in. `id` rows are refused by the core with [`LoadError::OutOfRange`]
    /// and an empty prompt with [`LoadError::EmptyPrompt`].
    pub fn sequence(&mut self, ids: &[u32]) -> Result<Sequence<'_>, LoadError> {
        let vocab =
            usize::try_from(self.prefill_limits()?.vocab).map_err(|_| LoadError::OutOfRange)?;
        let count = u32::try_from(ids.len()).map_err(|_| LoadError::OutOfRange)?;
        let mut prompt_logits = vec![0.0f32; vocab];
        let mut report = OpenReport::default();
        let mut handle: *mut inferno_loaded_sequence = std::ptr::null_mut();
        // SAFETY: the model handle is live (`self` is borrowed mutably and no
        // sequence can exist yet: the borrow checker is the policy, the core
        // refuses a second one by code), `ids` holds `count` ids,
        // `prompt_logits` holds `vocab` writable floats, and both out-parameters
        // are valid for the call.
        check(unsafe {
            inferno_model_sequence_open_loaded(
                self.raw(),
                ids.as_ptr(),
                count,
                prompt_logits.as_mut_ptr(),
                u64::try_from(size_of_val(prompt_logits.as_slice()))
                    .map_err(|_| LoadError::OutOfRange)?,
                &mut report,
                &mut handle,
            )
        })?;
        if handle.is_null() {
            return Err(LoadError::Refused);
        }
        Ok(Sequence {
            raw: handle,
            open: report,
            position: report.position,
            prompt_logits,
            snapshot_position: None,
            model: PhantomData,
        })
    }
}

/// A loaded sequence: the model's KV rows `[0, p)`, its GDN recurrence, its
/// mRoPE position and `p`, all owned until `close` or `Drop`.
///
/// The methods take `&mut self` and `close` consumes `self`, so a closed
/// sequence is not in scope to step; a step that fails inside the graph
/// invalidates the core's handle, and the next call reports
/// [`LoadError::StaleSequence`] (the core's own rule: a retry could replay a
/// token the caches already hold).
pub struct Sequence<'m> {
    raw: *mut inferno_loaded_sequence,
    /// What the open did: the prompt's length, chunk count, argmax and
    /// finiteness mask. `position` shadows one field because it moves with
    /// every step.
    open: OpenReport,
    /// The next free KV row, mirrored from the core's `p` so `position()` reads
    /// it without a call.
    position: u32,
    /// The prompt's last logits row: the first sampling row.
    prompt_logits: Vec<f32>,
    /// The position a `snapshot` captured, so `restore` and `position()` agree
    /// with the core without a second call.
    snapshot_position: Option<u32>,
    model: PhantomData<&'m mut LoadedModel>,
}

impl Sequence<'_> {
    /// What the open did: prompt tokens, chunks, the prompt's argmax and the
    /// per-layer finiteness mask.
    pub fn open_report(&self) -> OpenReport {
        self.open
    }

    /// The next free KV row: every row below it belongs to this sequence.
    pub fn position(&self) -> u32 {
        self.position
    }

    /// The logits of the prompt's last position, copied when the sequence
    /// opened. A step overwrites the device scratch they came from, not this.
    pub fn prompt_logits(&self) -> &[f32] {
        &self.prompt_logits
    }

    /// Appends `token` at `position`, attends over `[0, position]`, and returns
    /// the row's argmax and metadata. The logits stay on the device; use
    /// [`Self::step_logits`] when the caller needs the whole row.
    pub fn step(&mut self, token: u32) -> Result<StepReport, LoadError> {
        self.forward(token, std::ptr::null_mut(), 0)
    }

    /// Appends `token` at `position` and copies the logits of that row into
    /// `out` (`vocab` floats). A short buffer is refused by the core with
    /// [`LoadError::OutOfRange`], never truncated.
    pub fn step_logits(&mut self, token: u32, out: &mut [f32]) -> Result<StepReport, LoadError> {
        let capacity = u64::try_from(size_of_val(out)).map_err(|_| LoadError::OutOfRange)?;
        self.forward(token, out.as_mut_ptr(), capacity)
    }

    /// One step, with the two shapes the ABI has: a null logits buffer or a
    /// sized one. One implementation, so the argmax cannot come from a
    /// different pass than the logits.
    fn forward(
        &mut self,
        token: u32,
        out_logits: *mut f32,
        capacity: u64,
    ) -> Result<StepReport, LoadError> {
        let mut report = StepReport::default();
        // SAFETY: the handle is live (only `close`/`Drop` clear it, and both
        // take `self`), and when `out_logits` is non-null `capacity` is the
        // byte length of the buffer the caller passed to `step_logits`.
        check(unsafe {
            inferno_model_sequence_step_loaded(self.raw, token, out_logits, capacity, &mut report)
        })?;
        self.position = report.next_position;
        Ok(report)
    }

    /// Verifies `ids` (`1`..=`k + 1`: 2..5 in a round, 1 for the re-append of
    /// a rejected round) in **one** forward and returns the target's own greedy
    /// id for each row.
    ///
    /// The verify half of a speculative round. The accept rule that turns the
    /// ids and the drafts into the round's output is
    /// [`crate::engine::speculate::Round::accept`]; a rejection is undone with
    /// [`Self::restore`] and the accepted rows re-appended.
    pub fn verify(&mut self, ids: &[u32]) -> Result<(Vec<u32>, VerifyReport), LoadError> {
        let mut rows = vec![0u32; ids.len()];
        let mut report = VerifyReport::default();
        let count = u32::try_from(ids.len()).map_err(|_| LoadError::OutOfRange)?;
        // SAFETY: the handle is live (`&mut self`), `ids` holds `count` ids and
        // `rows` holds `count` writable words; the core refuses a count outside
        // the decode form's row bound by code.
        check(unsafe {
            inferno_model_sequence_verify_loaded(
                self.raw,
                ids.as_ptr(),
                count,
                rows.as_mut_ptr(),
                &mut report,
            )
        })?;
        self.position = report.next_position;
        Ok((rows, report))
    }

    /// Points the draft module at row `hidden_row` of this rank's
    /// `state.hyper` from the last forward and puts its KV cursor one row
    /// before the sequence's position. Only the rank that holds the module
    /// acts; the call is a no-op on the others.
    pub fn seed_draft(
        &mut self,
        hidden_row: u32,
        draft_position: u32,
    ) -> Result<(), LoadError> {
        check(unsafe {
            inferno_model_sequence_draft_seed_loaded(self.raw, hidden_row, draft_position)
        })?;
        Ok(())
    }

    /// One MTP draft step: the module's arithmetic on the tail and the
    /// four-rank band rendezvous over its sample row. Every rank calls it with
    /// the same `token` and every rank receives the same reduced id.
    pub fn draft_step(&mut self, token: u32) -> Result<(u32, DraftReport), LoadError> {
        let mut id = 0u32;
        let mut report = DraftReport::default();
        // SAFETY: the handle is live (`&mut self`) and the core writes the id
        // and the report through the pointers it is handed.
        check(unsafe {
            inferno_model_sequence_draft_loaded(self.raw, token, &mut id, &mut report)
        })?;
        Ok((id, report))
    }

    /// Captures a restore point for this sequence: its recurrent state and its
    /// logical position (`core/src/model/snapshot.zig`).
    pub fn snapshot(&mut self) -> Result<(), LoadError> {
        check(unsafe { inferno_model_sequence_snapshot_loaded(self.raw) })?;
        self.snapshot_position = Some(self.position);
        Ok(())
    }

    /// Rewinds to the last captured restore point. The KV and indexer rows a
    /// diverged verify wrote past it stay in the arena and are unread until the
    /// ordinary append overwrites them.
    pub fn restore(&mut self) -> Result<(), LoadError> {
        check(unsafe { inferno_model_sequence_restore_loaded(self.raw) })?;
        if let Some(position) = self.snapshot_position {
            self.position = position;
        }
        Ok(())
    }

    /// The rollback gate's instrument: a 64-bit digest of the recurrent state
    /// and the logical position. Not a hot path: it copies to the host.
    pub fn state_digest(&mut self) -> Result<u64, LoadError> {
        let mut digest = 0u64;
        check(unsafe { inferno_model_sequence_digest_loaded(self.raw, &mut digest) })?;
        Ok(digest)
    }

    /// Closes the sequence and returns the model to its start-of-sequence
    /// state. Consumes `self`, so it cannot be stepped afterwards.
    pub fn close(mut self) {
        self.release();
    }

    /// Calls the core's close once; `Drop` and `close` both land here.
    fn release(&mut self) {
        let raw = std::mem::replace(&mut self.raw, std::ptr::null_mut());
        if raw.is_null() {
            // Already closed: nothing to do.
        } else {
            // SAFETY: `raw` came from `inferno_model_sequence_open_loaded` and
            // is closed exactly once. A close that fails inside the graph still
            // invalidated the handle in the core, so dropping the code here
            // loses no retry.
            unsafe { inferno_model_sequence_close_loaded(raw) };
        }
    }
}

impl Drop for Sequence<'_> {
    fn drop(&mut self) {
        self.release();
    }
}

// The sequence ABI's Rust-side pins (I-079 part 2): the three sequence calls'
// `extern "C"` signatures, generated from the Zig exports by `zig build abi`.
// Included rather than written as a module because the pins must see the
// private `extern "C"` items they pin.
include!("loaded_abi_generated.rs");
