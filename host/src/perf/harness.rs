//! The run orchestrator: lock, fingerprint, samples, watchdog, verdict, ledger.
//!
//! This is the only place the order is decided, so every scenario gets the same
//! treatment:
//!
//! ```text
//! lock -> prepare -> warm-up -> before fingerprint -> samples (watchdog)
//!      -> after fingerprint -> verdict -> ledger line
//! ```
//!
//! The order is the contract. In particular the before-fingerprint is taken
//! *after* preparation and warm-up: the model's own VRAM is part of the run's
//! steady state, not an environment change, and a cold GPU's clocks are not a
//! measurement environment. A fingerprint difference then means something.
//!
//! The scenario is a [`SampleSource`], not a closure, because preparation is
//! GPU-touching and must happen while the lock is held. A source that cannot
//! prepare produces `outcome: "failed"`; a source that cannot sample produces
//! the same, with the samples it had already given.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use super::efficiency::{SampleFacts, SampleMeter, WindowStart};
use super::fingerprint::{Fingerprint, GitFingerprint};
use super::ledger::{self, LedgerError, LedgerRecord, Outcome, now_unix_s};
use super::lock::{GpuLock, LockError};
use super::summary::{self, SummaryError};
use super::watchdog::{Breach, MemoryCaps, MemoryUsage, WatchReport, Watchdog};
use super::{ConfigError, PerfPaths, RunConfig};

/// Reads the environment around a run.
pub trait EnvironmentProbe {
    /// The source revisions. Capturable even when a full fingerprint is not.
    fn git(&self) -> Result<GitFingerprint, String>;

    /// Every field the run compares before and after.
    fn capture(&self) -> Result<Fingerprint, String>;
}

/// Polls memory for the watchdog from another thread.
pub trait MemoryProbe: Send + Sync {
    /// One reading of RSS and per-device VRAM.
    fn sample(&self) -> Result<MemoryUsage, String>;
}

/// One named scenario.
pub trait SampleSource {
    /// The ledger's scenario name, e.g. `forward`.
    fn name(&self) -> &str;

    /// The GPU-touching setup, under the lock and before any fingerprint.
    fn prepare(&mut self) -> Result<(), String>;

    /// One timed sample. The source owns the timer; the harness only summarises
    /// what it returns and never re-times an operation around a lock.
    ///
    /// `meter` is the efficiency panel's seam: the source brackets its own
    /// stopwatch with [`SampleMeter::begin`] and [`SampleMeter::end`], so the
    /// energy window is the timed region and not the reset or setup around it.
    /// A source that does not call the meter produces timings and no panel; the
    /// harness never invents one.
    fn sample(&mut self, meter: &dyn SampleMeter) -> Result<Duration, String>;

    /// Releases every GPU-owned resource. The harness calls this **while the
    /// lock is still held**, before dropping the lock: freeing an arena is a
    /// driver call, and a second lane must not start while this process still
    /// owns the VRAM. The default is for CPU-only test sources.
    fn release(&mut self) {}

    /// The scenario's own counters for the run just measured, rendered as one
    /// line for the ledger. The timing alone cannot say what the transport did;
    /// a source that measures that returns it here. The default is silence, so
    /// a scenario that has nothing to add writes no field.
    fn notes(&self) -> Option<String> {
        None
    }

    /// The id list this source measured, with its hash — the campaign rule that
    /// every wall number carries its study. The default writes no field.
    fn study(&self) -> Option<ledger::Study> {
        None
    }

    /// The time expectation this source declares for the run (the
    /// time-blindness skill): the harness judges the measured median against it
    /// and records the verdict. The default writes no budget, which the ledger
    /// states as `no-budget` rather than leaving a reader to assume.
    fn budget(&self) -> Option<ledger::Budget> {
        None
    }

    /// What this scenario's plan needs on the device it drives, in bytes, once
    /// [`SampleSource::prepare`] has run — and `None` for a scenario that opens
    /// no plan.
    ///
    /// It exists so the VRAM cap can be derived instead of guessed: the plan
    /// fills the card to within the driver's own residency, so a literal cap
    /// below the plan kills a legitimate run. The harness consents to this
    /// number (plus [`crate::perf::PLAN_VRAM_ALLOWANCE_BYTES`]) when no explicit
    /// cap was given, and refuses a run whose explicit cap is below it.
    fn vram_requirement_bytes(&self) -> Option<u64> {
        None
    }
}

/// What a run produced, including the ledger line it appended.
#[derive(Debug, Clone)]
pub struct RunReport {
    /// The line as written.
    pub record: LedgerRecord,
    /// Where it was appended.
    pub ledger_path: PathBuf,
}

impl RunReport {
    /// The quotable median/p10/p90, or `None` when the outcome is not reported.
    pub fn timing(&self) -> Option<(f64, f64, f64)> {
        self.record.timing()
    }

    /// The process status this outcome calls for.
    ///
    /// Only the outcome decides it, and the outcome is decided by the samples,
    /// the fingerprints, the watchdog and the caps. The efficiency panel never
    /// enters it: a telemetry column the box cannot answer is `n/a`, not a
    /// refusal (see [`crate::perf::efficiency`]).
    pub fn exit_code(&self) -> u8 {
        match self.record.outcome {
            Outcome::Reported => super::EXIT_REPORTED,
            Outcome::Killed => super::EXIT_KILLED,
            Outcome::Void | Outcome::Refused | Outcome::Failed => super::EXIT_NOT_REPORTED,
        }
    }
}

/// A run that could not even write its ledger.
#[derive(Debug, thiserror::Error)]
pub enum HarnessError {
    /// The configuration cannot produce a reportable run.
    #[error("{0}")]
    Config(#[from] ConfigError),
    /// The ledger could not be appended.
    #[error("{0}")]
    Ledger(#[from] LedgerError),
    /// A lock I/O failure that is not the named busy refusal.
    #[error("{0}")]
    Lock(#[from] LockError),
    /// The watchdog thread panicked.
    #[error("the watchdog thread panicked: {0}")]
    Watchdog(String),
}

/// The harness, configured once and run for one scenario.
pub struct Harness {
    paths: PerfPaths,
    config: RunConfig,
    environment: Box<dyn EnvironmentProbe>,
    memory: Arc<dyn MemoryProbe>,
    meter: Arc<dyn SampleMeter>,
}

/// The meter a harness without one uses: it brackets nothing and summarises
/// nothing, so a CPU-only run records `efficiency: null` rather than a panel of
/// invented zeros.
struct NoopMeter;

impl SampleMeter for NoopMeter {
    fn begin(&self) -> WindowStart {
        WindowStart::unbracketed()
    }

    fn end(&self, _start: WindowStart, _elapsed: Duration, _facts: SampleFacts) {}
}

impl Harness {
    /// A harness over `paths`, with the clock and the machine injected.
    pub fn new(
        paths: PerfPaths,
        config: RunConfig,
        environment: Box<dyn EnvironmentProbe>,
        memory: Arc<dyn MemoryProbe>,
    ) -> Harness {
        Harness {
            paths,
            config,
            environment,
            memory,
            meter: Arc::new(NoopMeter),
        }
    }

    /// Attaches the efficiency panel's meter. Without this call the harness
    /// records timings only.
    pub fn with_meter(mut self, meter: Arc<dyn SampleMeter>) -> Harness {
        self.meter = meter;
        self
    }

    /// The paths this harness writes.
    pub fn paths(&self) -> &PerfPaths {
        &self.paths
    }

    /// Runs one scenario and appends exactly one ledger line.
    pub fn run(&self, source: &mut dyn SampleSource) -> Result<RunReport, HarnessError> {
        self.config.validate()?;
        let ledger_path = self.paths.ledger_path();

        let lock = match GpuLock::acquire(self.paths.lock_path()) {
            Ok(lock) => lock,
            Err(LockError::Held { code, path }) => {
                let mut record = self.base_record(source.name());
                record.outcome = Outcome::Refused;
                record.code = Some(code.to_owned());
                record.void_reason = Some(format!("GPU lock is already held: {}", path.display()));
                return self.finish(record, &ledger_path);
            }
            Err(error) => return Err(HarnessError::Lock(error)),
        };

        if let Err(error) = source.prepare() {
            let mut record = self.base_record(source.name());
            record.outcome = Outcome::Failed;
            record.code = Some("prepare-failed".to_owned());
            record.void_reason = Some(error);
            return self.finish_locked(source, lock, record, &ledger_path);
        }

        // The cap is decided here, after the plan exists and before the first
        // warm-up pass: the plan's own number is the only one that can be right
        // for a chunk of any size, and a cap below it is a refusal, not a kill.
        let caps = match self.resolve_caps(source) {
            Ok(caps) => caps,
            Err(refusal) => {
                let mut record = self.base_record(source.name());
                record.outcome = Outcome::Refused;
                record.code = Some(refusal.code.to_owned());
                record.void_reason = Some(refusal.reason);
                return self.finish_locked(source, lock, record, &ledger_path);
            }
        };

        for _ in 0..self.config.warmup {
            // Warm-up passes are GPU work but not measurements: they run through
            // the no-op meter so they cannot leak into the panel's samples.
            let noop = NoopMeter;
            if let Err(error) = source.sample(&noop) {
                let mut record = self.base_record(source.name());
                record.outcome = Outcome::Failed;
                record.code = Some("warmup-failed".to_owned());
                record.void_reason = Some(error);
                return self.finish_locked(source, lock, record, &ledger_path);
            }
        }

        let before = match self.environment.capture() {
            Ok(fingerprint) => fingerprint,
            Err(error) => {
                let mut record = self.base_record(source.name());
                record.outcome = Outcome::Failed;
                record.code = Some("fingerprint-failed".to_owned());
                record.void_reason = Some(error);
                return self.finish_locked(source, lock, record, &ledger_path);
            }
        };
        let mut record = self.base_record(source.name());
        record.git = before.git.clone();
        record.engine_version = before.engine_version.clone();
        // The ledger's before/after pair is the **compared** hash: the digest of
        // the fields `diff` walks, so a run that reports carries two equal
        // hashes by construction (I-100). The whole-struct hash is the run's
        // identity and is recorded beside them, because the clock and load a
        // capture sees are part of that identity and legitimately differ.
        record.fingerprint_before = Some(before.compared_hash_hex());
        record.fingerprint_identity = Some(before.hash_hex());

        if let Some(tenant) = before.foreign_tenant() {
            record.outcome = Outcome::Void;
            record.code = Some("foreign-tenant".to_owned());
            record.void_reason = Some(format!("foreign compute app on {tenant}"));
            return self.finish_locked(source, lock, record, &ledger_path);
        }

        let stop = Arc::new(AtomicBool::new(false));
        let breach_slot: Arc<Mutex<Option<Breach>>> = Arc::new(Mutex::new(None));
        let report_slot: Arc<Mutex<Option<WatchReport>>> = Arc::new(Mutex::new(None));
        let watchdog = Watchdog::new(caps);
        let interval = self.config.poll_interval;
        let exit_on_breach = self.config.exit_on_breach;
        let memory = Arc::clone(&self.memory);
        let stop_thread = Arc::clone(&stop);
        let kill_slot = Arc::clone(&breach_slot);
        let report_target = Arc::clone(&report_slot);
        let killed_record = record.clone();
        let killed_ledger = ledger_path.clone();
        let watchdog_thread = thread::spawn(move || {
            let report = watchdog.watch(
                stop_thread.as_ref(),
                interval,
                || memory.sample(),
                |breach| {
                    if exit_on_breach {
                        // The main thread may be inside a sample and cannot
                        // append; the kill path writes its own line first.
                        let mut killed = killed_record.clone();
                        killed.outcome = Outcome::Killed;
                        killed.code = Some("memory-cap".to_owned());
                        killed.void_reason = Some(breach.to_string());
                        if let Err(error) = ledger::append(&killed_ledger, &killed) {
                            eprintln!("perfbench: cannot append the killed ledger line: {error}");
                        }
                        std::process::exit(i32::from(super::EXIT_KILLED));
                    }
                    if let Ok(mut slot) = kill_slot.lock() {
                        *slot = Some(breach);
                    }
                },
            );
            if let Ok(mut slot) = report_target.lock() {
                *slot = Some(report);
            }
        });

        let mut samples_ms = Vec::with_capacity(self.config.samples);
        let mut killed = None;
        let mut failure = None;
        self.meter.begin_run();
        for _ in 0..self.config.samples {
            match source.sample(self.meter.as_ref()) {
                Ok(duration) => samples_ms.push(duration.as_secs_f64() * 1000.0),
                Err(error) => {
                    failure = Some(error);
                    break;
                }
            }
            if let Ok(slot) = breach_slot.lock()
                && let Some(breach) = slot.as_ref()
            {
                killed = Some(breach.clone());
                break;
            }
        }

        stop.store(true, Ordering::Release);
        self.meter.end_run();
        if let Err(panic) = watchdog_thread.join() {
            source.release();
            drop(lock);
            return Err(HarnessError::Watchdog(format!("{panic:?}")));
        }
        let watch_report = report_slot
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
            .unwrap_or_default();
        record.samples_ms = samples_ms;
        record.peak_rss_bytes = Some(watch_report.peak_rss_bytes);
        record.peak_vram_bytes = Some(watch_report.peak_vram_bytes);
        record.probe_errors = Some(watch_report.probe_errors);
        // Read before `release`: the scenario's counters describe the samples,
        // and a source frees the state it would read them from.
        record.notes = source.notes();
        record.study = source.study();
        // Judge against the median when there is one, else the total elapsed:
        // a killed or failed attempt still has a duration worth recording.
        if let Some(declared) = source.budget() {
            let measured = record.median_ms.unwrap_or(f64::from(0));
            record.budget = Some(ledger::Budget::judge(
                declared.expected_ms,
                declared.cap_ms,
                &declared.source,
                measured,
            ));
        }
        record.efficiency = self.meter.summary();
        // The panel stops here. Everything below decides the outcome, and not
        // one term of it comes from the meter: a wall measured with the
        // requested samples is reportable on a box whose RAPL package counter
        // is root-only (kernel 7.0.0-48), on a card without an energy counter,
        // or with no NVML at all. The missing columns print as `n/a` and are
        // recorded in the ledger; they are not a reason to withhold a number
        // the samples already produced.

        if killed.is_none() {
            killed = watch_report.breach.clone();
        }
        if let Some(breach) = killed {
            record.outcome = Outcome::Killed;
            record.code = Some("memory-cap".to_owned());
            record.void_reason = Some(breach.to_string());
            return self.finish_locked(source, lock, record, &ledger_path);
        }
        if let Some(error) = failure {
            record.outcome = Outcome::Failed;
            record.code = Some("sample-failed".to_owned());
            record.void_reason = Some(error);
            return self.finish_locked(source, lock, record, &ledger_path);
        }

        let after = match self.environment.capture() {
            Ok(fingerprint) => fingerprint,
            Err(error) => {
                record.outcome = Outcome::Void;
                record.code = Some("fingerprint-failed".to_owned());
                record.void_reason = Some(format!("after fingerprint failed: {error}"));
                return self.finish_locked(source, lock, record, &ledger_path);
            }
        };
        record.fingerprint_after = Some(after.compared_hash_hex());
        if let Some(change) = before.diff(&after) {
            record.outcome = Outcome::Void;
            record.code = Some("fingerprint-changed".to_owned());
            record.void_reason = Some(format!("fingerprint changed: {change}"));
            return self.finish_locked(source, lock, record, &ledger_path);
        }

        match summary::summarize(&record.samples_ms) {
            Ok(percentiles) => {
                record.outcome = Outcome::Reported;
                record.median_ms = Some(percentiles.median_ms);
                record.p10_ms = Some(percentiles.p10_ms);
                record.p90_ms = Some(percentiles.p90_ms);
            }
            Err(error) => {
                record.outcome = Outcome::Void;
                record.code = Some(summary_code(&error).to_owned());
                record.void_reason = Some(error.to_string());
            }
        }
        self.finish_locked(source, lock, record, &ledger_path)
    }

    /// The caps this run is watched against.
    ///
    /// An explicit `--vram-cap-gib` is the operator's number and wins; without
    /// one the per-device cap is the plan's own budget plus
    /// [`crate::perf::PLAN_VRAM_ALLOWANCE_BYTES`], which is what a chunk of any
    /// size actually needs. A source with no plan keeps
    /// [`crate::perf::DEFAULT_VRAM_CAP_BYTES`].
    ///
    /// A cap that is below the plan is refused here, before a warm-up pass, so
    /// the ledger records `outcome: "refused"` with both numbers instead of
    /// killing a run inside its first sample — which is what the literal 15.5
    /// GiB did to every 448-token chunk: 16,642,998,272 B against the
    /// 17,051,484,160 B a 448-token chunk needs (I-082).
    fn resolve_caps(&self, source: &dyn SampleSource) -> Result<MemoryCaps, CapRefusal> {
        assert!(self.config.samples >= crate::perf::MIN_SAMPLES);
        assert!(self.config.caps.rss_bytes > 0);

        let requirement = source
            .vram_requirement_bytes()
            .map(|planned| planned.saturating_add(crate::perf::PLAN_VRAM_ALLOWANCE_BYTES));
        let vram_bytes = match (self.config.vram_cap, requirement) {
            (Some(explicit), _) => explicit,
            (None, Some(required)) => required,
            (None, None) => self.config.caps.vram_bytes,
        };
        if let Some(required) = requirement
            && vram_bytes < required
        {
            return Err(CapRefusal {
                code: CAP_BELOW_PLAN_CODE,
                reason: format!(
                    "the plan needs {required} B of VRAM on this device (the plan's own \
                     budget plus {} B of driver allowance) and the cap is {vram_bytes} B; \
                     raise --vram-cap-gib or drop it so the cap follows the plan",
                    crate::perf::PLAN_VRAM_ALLOWANCE_BYTES
                ),
            });
        }
        if self.config.vram_cap.is_none()
            && let Some(required) = requirement
        {
            // The ledger has no field for the caps, so the derived one is said
            // out loud: a number the harness chose must be quotable.
            eprintln!("perfbench: vram cap derived from the plan: {required} B");
        }
        Ok(MemoryCaps {
            rss_bytes: self.config.caps.rss_bytes,
            vram_bytes,
        })
    }

    /// Releases the source's GPU resources, then the lock, then writes the
    /// ledger line. The order is the lock's whole point: freeing the model is a
    /// driver call and belongs inside the same critical section as the timing.
    fn finish_locked(
        &self,
        source: &mut dyn SampleSource,
        lock: GpuLock,
        record: LedgerRecord,
        ledger_path: &std::path::Path,
    ) -> Result<RunReport, HarnessError> {
        source.release();
        drop(lock);
        self.finish(record, ledger_path)
    }

    /// A record with the fields available before any GPU call.
    fn base_record(&self, scenario: &str) -> LedgerRecord {
        LedgerRecord {
            schema: ledger::LEDGER_SCHEMA,
            timestamp_unix_s: now_unix_s(),
            scenario: scenario.to_owned(),
            engine_version: crate::engine::probe::version(),
            host_version: env!("CARGO_PKG_VERSION").to_owned(),
            git: self
                .environment
                .git()
                .unwrap_or_else(|_| GitFingerprint::unknown()),
            fingerprint_before: None,
            fingerprint_after: None,
            fingerprint_identity: None,
            samples_requested: self.config.samples,
            warmup: self.config.warmup,
            samples_ms: Vec::new(),
            median_ms: None,
            p10_ms: None,
            p90_ms: None,
            outcome: Outcome::Failed,
            void_reason: None,
            code: None,
            peak_rss_bytes: None,
            peak_vram_bytes: None,
            probe_errors: None,
            notes: None,
            // A number from a stale binary is a wrong number (I-086), so every
            // line names the core it was measured with.
            core_stamp: Some(crate::perf::freshness::BUILT_STAMP.to_owned()),
            // The scenario fills these once it knows what it measured; every
            // attempt carries the stamp and a budget verdict, reported or not.
            study: None,
            budget: None,
            // Every attempt carries what the panel knew: a prepare failure or a
            // lost lock has no windows, and its line says so through the
            // summary's own `unavailable_fields`. The completed run replaces
            // this with the summary taken after the samples.
            efficiency: self.meter.summary(),
        }
    }

    /// Appends the line and returns it.
    fn finish(
        &self,
        record: LedgerRecord,
        ledger_path: &std::path::Path,
    ) -> Result<RunReport, HarnessError> {
        ledger::append(ledger_path, &record)?;
        Ok(RunReport {
            record,
            ledger_path: ledger_path.to_path_buf(),
        })
    }
}

/// The named code of a summary refusal.
fn summary_code(error: &SummaryError) -> &'static str {
    match error {
        SummaryError::TooFewSamples { .. } => "too-few-samples",
        SummaryError::InvalidSample { .. } => "invalid-sample",
    }
}

/// The ledger code of a run whose VRAM cap is below what its plan needs.
pub const CAP_BELOW_PLAN_CODE: &str = "vram-cap-below-plan";

/// A run the harness will not start because its cap cannot hold its plan.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CapRefusal {
    /// The ledger's `code`.
    code: &'static str,
    /// The ledger's `void_reason`, naming both numbers.
    reason: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perf::fingerprint::Fingerprint;
    use crate::perf::lock::LOCK_REFUSAL_CODE;
    use crate::perf::summary::MIN_SAMPLES;
    use crate::perf::test_support::{TempDirectory, sample_fingerprint};
    use crate::perf::watchdog::MemoryUsage;
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Mutex, mpsc};

    struct FakeEnvironment {
        git: GitFingerprint,
        captures: Mutex<VecDeque<Fingerprint>>,
    }

    impl FakeEnvironment {
        fn new(captures: Vec<Fingerprint>) -> FakeEnvironment {
            let git = captures
                .first()
                .map_or_else(GitFingerprint::unknown, |fingerprint| {
                    fingerprint.git.clone()
                });
            FakeEnvironment {
                git,
                captures: Mutex::new(captures.into()),
            }
        }
    }

    impl EnvironmentProbe for FakeEnvironment {
        fn git(&self) -> Result<GitFingerprint, String> {
            Ok(self.git.clone())
        }

        fn capture(&self) -> Result<Fingerprint, String> {
            let mut captures = self.captures.lock().expect("the captures lock");
            if captures.len() > 1 {
                captures
                    .pop_front()
                    .ok_or_else(|| "no fingerprint".to_owned())
            } else {
                captures
                    .front()
                    .cloned()
                    .ok_or_else(|| "no fingerprint".to_owned())
            }
        }
    }

    struct FakeMemory {
        usage: MemoryUsage,
    }

    impl MemoryProbe for FakeMemory {
        fn sample(&self) -> Result<MemoryUsage, String> {
            Ok(self.usage.clone())
        }
    }

    struct FakeSource {
        durations: VecDeque<Duration>,
        delay: Duration,
        lock_to_observe: Option<std::path::PathBuf>,
        vram_requirement: Option<u64>,
        fail_at: Option<usize>,
        prepare_calls: AtomicUsize,
        sample_calls: AtomicUsize,
        release_calls: AtomicUsize,
    }

    impl FakeSource {
        fn new(durations: Vec<Duration>) -> FakeSource {
            FakeSource {
                durations: durations.into(),
                delay: Duration::ZERO,
                lock_to_observe: None,
                vram_requirement: None,
                fail_at: None,
                prepare_calls: AtomicUsize::new(0),
                sample_calls: AtomicUsize::new(0),
                release_calls: AtomicUsize::new(0),
            }
        }

        /// A source that returns an error on its `n`th sample, the way a
        /// scenario whose forward is refused does: the run has no wall.
        fn failing_on_sample(mut self, n: usize) -> FakeSource {
            self.fail_at = Some(n);
            self
        }

        fn with_delay(durations: Vec<Duration>, delay: Duration) -> FakeSource {
            let mut source = FakeSource::new(durations);
            source.delay = delay;
            source
        }

        fn observing_lock(mut self, path: std::path::PathBuf) -> FakeSource {
            self.lock_to_observe = Some(path);
            self
        }

        /// A source whose prepared plan needs `bytes` on the device, the way a
        /// real-checkpoint scenario reports the placement's own budget.
        fn planning(mut self, bytes: u64) -> FakeSource {
            self.vram_requirement = Some(bytes);
            self
        }
    }

    impl SampleSource for FakeSource {
        fn name(&self) -> &str {
            "forward"
        }

        fn prepare(&mut self) -> Result<(), String> {
            self.prepare_calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        fn release(&mut self) {
            self.release_calls.fetch_add(1, Ordering::Relaxed);
            if let Some(path) = self.lock_to_observe.as_ref() {
                match GpuLock::acquire(path) {
                    Err(LockError::Held { .. }) => {}
                    Ok(lock) => {
                        drop(lock);
                        panic!("release ran after the GPU lock was dropped");
                    }
                    Err(other) => panic!("the observed lock failed unexpectedly: {other}"),
                }
            }
        }

        fn sample(&mut self, meter: &dyn SampleMeter) -> Result<Duration, String> {
            let call = self.sample_calls.fetch_add(1, Ordering::Relaxed) + 1;
            if self.fail_at == Some(call) {
                return Err("the forward was refused".to_owned());
            }
            let start = meter.begin();
            let started = std::time::Instant::now();
            if !self.delay.is_zero() {
                thread::sleep(self.delay);
            }
            let elapsed = started.elapsed();
            let duration = self
                .durations
                .pop_front()
                .unwrap_or(Duration::from_millis(1));
            meter.end(start, elapsed, SampleFacts::default());
            Ok(duration)
        }

        fn vram_requirement_bytes(&self) -> Option<u64> {
            self.vram_requirement
        }
    }

    fn config(samples: usize) -> RunConfig {
        RunConfig {
            samples,
            warmup: 0,
            caps: crate::perf::MemoryCaps {
                rss_bytes: u64::MAX,
                vram_bytes: u64::MAX,
            },
            vram_cap: None,
            poll_interval: Duration::from_millis(1),
            exit_on_breach: false,
        }
    }

    fn harness(
        directory: &TempDirectory,
        config: RunConfig,
        before: Fingerprint,
        after: Fingerprint,
    ) -> Harness {
        harness_with_memory(directory, config, before, after, MemoryUsage::default())
    }

    fn harness_with_memory(
        directory: &TempDirectory,
        config: RunConfig,
        before: Fingerprint,
        after: Fingerprint,
        usage: MemoryUsage,
    ) -> Harness {
        Harness::new(
            directory.perf_paths(),
            config,
            Box::new(FakeEnvironment::new(vec![before, after])),
            Arc::new(FakeMemory { usage }),
        )
    }

    /// A meter that counts the windows it is asked to bracket and returns a
    /// fixed panel, so the harness's wiring is testable without a GPU.
    struct RecordingMeter {
        begins: AtomicUsize,
        ends: AtomicUsize,
        summary: crate::perf::EfficiencySummary,
    }

    impl RecordingMeter {
        fn new(summary: crate::perf::EfficiencySummary) -> RecordingMeter {
            RecordingMeter {
                begins: AtomicUsize::new(0),
                ends: AtomicUsize::new(0),
                summary,
            }
        }
    }

    impl crate::perf::SampleMeter for RecordingMeter {
        fn begin(&self) -> crate::perf::WindowStart {
            self.begins.fetch_add(1, Ordering::Relaxed);
            crate::perf::WindowStart::unbracketed()
        }

        fn end(
            &self,
            _start: crate::perf::WindowStart,
            _elapsed: Duration,
            _facts: crate::perf::SampleFacts,
        ) {
            self.ends.fetch_add(1, Ordering::Relaxed);
        }

        fn summary(&self) -> Option<crate::perf::EfficiencySummary> {
            Some(self.summary.clone())
        }
    }

    #[test]
    fn six_samples_are_reported_and_the_ledger_line_parses() {
        let directory = TempDirectory::new("reported");
        let fingerprint = sample_fingerprint();
        let harness = harness(
            &directory,
            config(MIN_SAMPLES),
            fingerprint.clone(),
            fingerprint,
        );
        let mut source = FakeSource::new((1..=6).map(Duration::from_millis).collect())
            .observing_lock(directory.perf_paths().lock_path());
        let report = harness.run(&mut source).expect("the run is recorded");
        assert_eq!(Outcome::Reported, report.record.outcome);
        assert_eq!(Some((3.5, 1.5, 5.5)), report.timing());
        assert_eq!(6, report.record.samples_ms.len());
        assert_eq!(1, source.release_calls.load(Ordering::Relaxed));
        assert!(report.record.fingerprint_before.is_some());
        assert!(report.record.fingerprint_after.is_some());

        let records = ledger::read(&report.ledger_path).expect("the ledger reads back");
        assert_eq!(1, records.len());
        assert_eq!(report.record, records[0]);
        let line = serde_json::to_string(&records[0]).expect("the record serialises");
        eprintln!("ledger sample: {line}");
    }

    /// The I-100 acceptance: a run that **reported** carries two equal compared
    /// hashes. The two captures differ only in the fields that are recorded
    /// rather than compared — an idle GPU's decaying clock and a load move
    /// inside the tolerance — which is the case that used to print two different
    /// digests beside `outcome: reported`, reading as a guard that never fired.
    /// The identity hash is recorded separately and does differ, by design.
    #[test]
    fn a_reported_run_records_equal_compared_hashes() {
        let directory = TempDirectory::new("compared-hashes");
        let before = sample_fingerprint();
        let mut after = before.clone();
        after.devices[1].clock_khz = 495_000;
        after.devices[1].memory_clock_khz = 405_000;
        after.load_average.one += crate::perf::fingerprint::LOAD_AVERAGE_TOLERANCE * 0.5;
        assert!(before.diff(&after).is_none(), "the captures must agree");
        let harness = harness(&directory, config(MIN_SAMPLES), before.clone(), after);
        let mut source = FakeSource::new((1..=6).map(Duration::from_millis).collect());
        let report = harness.run(&mut source).expect("the run is recorded");

        assert_eq!(Outcome::Reported, report.record.outcome);
        assert_eq!(
            report.record.fingerprint_before, report.record.fingerprint_after,
            "a reported run's before/after compared hashes must be equal"
        );
        assert_eq!(
            Some(before.hash_hex()),
            report.record.fingerprint_identity,
            "the identity hash is the whole-struct hash of the before capture"
        );
        assert_ne!(
            report.record.fingerprint_before, report.record.fingerprint_identity,
            "compared and identity are different values over different fields"
        );
    }

    #[test]
    fn fewer_than_six_samples_never_reaches_the_device() {
        let directory = TempDirectory::new("too-few");
        let fingerprint = sample_fingerprint();
        let harness = harness(
            &directory,
            config(MIN_SAMPLES - 1),
            fingerprint.clone(),
            fingerprint,
        );
        let mut source = FakeSource::new(Vec::new());
        let error = harness
            .run(&mut source)
            .expect_err("a five-sample run is refused before the lock");
        assert!(matches!(
            error,
            HarnessError::Config(ConfigError::TooFewSamples { .. })
        ));
        assert_eq!(0, source.prepare_calls.load(Ordering::Relaxed));
    }

    #[test]
    fn a_changed_fingerprint_voids_the_run_and_names_the_field() {
        let directory = TempDirectory::new("changed");
        let before = sample_fingerprint();
        let mut after = before.clone();
        after.devices[0].throttle_reasons |= 0x1;
        let harness = harness(&directory, config(MIN_SAMPLES), before, after);
        let mut source = FakeSource::new((1..=6).map(Duration::from_millis).collect());
        let report = harness.run(&mut source).expect("the run is recorded");
        assert_eq!(Outcome::Void, report.record.outcome);
        assert!(report.timing().is_none(), "a void run has no median");
        assert_eq!(6, report.record.samples_ms.len(), "the samples are kept");
        let reason = report.record.void_reason.expect("a void reason");
        assert!(
            reason.contains("devices[0].throttle_reasons"),
            "the reason names the field: {reason}"
        );
        assert_eq!(Some("fingerprint-changed".to_owned()), report.record.code);
    }

    #[test]
    fn the_efficiency_panel_reaches_the_ledger_line() {
        let directory = TempDirectory::new("panel");
        let fingerprint = sample_fingerprint();
        let unavailable = crate::perf::EfficiencySampler::unavailable(
            2,
            "no NVML in this CPU-only test".to_owned(),
        );
        let panel = unavailable.summary().expect("an unavailable summary");
        let meter = Arc::new(RecordingMeter::new(panel));
        let mut config = config(MIN_SAMPLES);
        config.warmup = 2;
        let harness = harness(&directory, config, fingerprint.clone(), fingerprint)
            .with_meter(Arc::clone(&meter) as Arc<dyn crate::perf::SampleMeter>);
        // Eight durations for two warm-up passes and six measured samples.
        let mut source = FakeSource::new((1..=8).map(Duration::from_millis).collect());
        let report = harness.run(&mut source).expect("the run is recorded");
        assert_eq!(Outcome::Reported, report.record.outcome);
        // Two warm-up passes plus six measured samples; only the measured ones
        // reach the real meter.
        assert_eq!(MIN_SAMPLES + 2, source.sample_calls.load(Ordering::Relaxed));
        assert_eq!(MIN_SAMPLES, meter.begins.load(Ordering::Relaxed));
        assert_eq!(MIN_SAMPLES, meter.ends.load(Ordering::Relaxed));
        // The timing is the source's own stopwatch, not the meter's: the medians
        // are those of the measured durations 3..=8 ms, exactly as an unmetered
        // run of the same source would report them.
        assert_eq!(Some((5.5, 3.5, 7.5)), report.timing());
        let panel = report.record.efficiency.expect("the panel is recorded");
        assert_eq!(2, panel.device_index);
        assert_eq!(
            Some("no NVML in this CPU-only test".to_owned()),
            panel.unavailable
        );

        let records = ledger::read(&report.ledger_path).expect("the ledger reads back");
        assert_eq!(1, records.len());
        assert_eq!(
            Some("no NVML in this CPU-only test".to_owned()),
            records[0]
                .efficiency
                .as_ref()
                .and_then(|panel| panel.unavailable.clone())
        );
    }

    /// An efficiency source on a card whose GPU counter answers and whose CPU
    /// package counter does not - this box since kernel 7.0.0-48 made RAPL's
    /// `energy_uj` root-only. CPU-only: it reads no device.
    struct NoPackageCounter {
        energy_mj: u64,
    }

    impl crate::perf::EfficiencySource for NoPackageCounter {
        fn device_index(&self) -> u32 {
            0
        }

        fn device_name(&self) -> &str {
            "no-package-counter"
        }

        fn read(&mut self) -> Result<crate::perf::EfficiencyReading, String> {
            Ok(crate::perf::EfficiencyReading {
                at: std::time::Instant::now(),
                power_mw: 70_000,
                sm_util_pct: 99,
                mem_util_pct: 61,
                sm_clock_mhz: 3_007,
                mem_clock_mhz: 15_501,
                pstate: 0,
                throttle_reasons: 0,
                vram_used_bytes: 16_766_140_416,
                cpu_energy_uj: None,
                cpu_wrap_uj: None,
            })
        }

        fn energy_mj(&mut self) -> Result<u64, String> {
            self.energy_mj = self.energy_mj.saturating_add(100);
            Ok(self.energy_mj)
        }

        fn cpu_energy_unavailable(&self) -> Option<String> {
            Some(
                "cannot read /sys/class/powercap/intel-rapl:0/energy_uj: Permission denied \
                 (os error 13)"
                    .to_owned(),
            )
        }

        fn duplicate(&mut self) -> Result<Box<dyn crate::perf::EfficiencySource>, String> {
            Ok(Box::new(NoPackageCounter {
                energy_mj: self.energy_mj,
            }))
        }
    }

    /// The tolerance, at the run level: an efficiency column the box cannot
    /// answer is `n/a` in the printed block and in the ledger line, and the run
    /// still reports its wall with exit 0. Nothing about the meter may decide
    /// the outcome - the campaign lost a full four-GPU arm to a root-only sysfs
    /// counter reading as `cpu_energy_j: 0 finite value(s)` beside a measured
    /// eighteen-second wall.
    #[test]
    fn a_missing_efficiency_field_is_n_a_and_the_wall_still_reports() {
        let directory = TempDirectory::new("partial-panel");
        let fingerprint = sample_fingerprint();
        let meter = Arc::new(crate::perf::EfficiencySampler::start(
            Box::new(NoPackageCounter { energy_mj: 1_000 }),
            Duration::from_millis(10),
        ));
        let harness = harness(
            &directory,
            config(MIN_SAMPLES),
            fingerprint.clone(),
            fingerprint,
        )
        .with_meter(Arc::clone(&meter) as Arc<dyn crate::perf::SampleMeter>);
        let mut source = FakeSource::new((1..=6).map(Duration::from_millis).collect());
        let report = harness.run(&mut source).expect("the run is recorded");

        assert_eq!(Outcome::Reported, report.record.outcome);
        assert_eq!(
            crate::perf::EXIT_REPORTED,
            report.exit_code(),
            "a missing telemetry field is not a refusal"
        );
        assert_eq!(
            Some((3.5, 1.5, 5.5)),
            report.timing(),
            "the wall is the measurement and it is still reported"
        );
        let panel = report.record.efficiency.expect("the panel is recorded");
        assert_eq!(MIN_SAMPLES, panel.windows);
        assert!(
            panel.cpu_energy_j.is_none() && panel.total_energy_j.is_none(),
            "the package-counter columns must be absent, not zero"
        );
        assert!(
            panel.duration_s.is_some() && panel.gpu_energy_j.is_some(),
            "the wall and the GPU counter are unaffected"
        );
        let unavailable = panel.unavailable_columns();
        for column in [
            "cpu_energy_j",
            "total_energy_j",
            "cpu_j_per_token",
            "total_j_per_token",
        ] {
            assert!(
                unavailable.contains(&column),
                "the block names {column}: {unavailable:?}"
            );
        }
        for column in ["duration_s", "gpu_energy_j", "avg_power_w"] {
            assert!(
                !unavailable.contains(&column),
                "{column} does not need the package counter: {unavailable:?}"
            );
        }
        // The ledger line carries the same partial panel, so the number and the
        // columns it lacks are quotable together.
        let records = ledger::read(&report.ledger_path).expect("the ledger reads back");
        assert_eq!(1, records.len());
        assert_eq!(Outcome::Reported, records[0].outcome);
        assert_eq!(Some(3.5), records[0].median_ms);
        let recorded = records[0]
            .efficiency
            .as_ref()
            .expect("the ledger carries the panel");
        assert!(recorded.cpu_energy_j.is_none());
        assert_eq!(panel.unavailable_columns(), recorded.unavailable_columns());
    }

    /// The mirror: the tolerance is about *fields*, not about the wall. The same
    /// partial panel with the samples cut short is still a failure with exit 2
    /// and no timing - the refusal that keeps a number quotable stays loud.
    #[test]
    fn a_missing_wall_still_fails_the_run_with_the_panel_recorded() {
        let directory = TempDirectory::new("partial-panel-no-wall");
        let fingerprint = sample_fingerprint();
        let meter = Arc::new(crate::perf::EfficiencySampler::start(
            Box::new(NoPackageCounter { energy_mj: 1_000 }),
            Duration::from_millis(10),
        ));
        let harness = harness(
            &directory,
            config(MIN_SAMPLES),
            fingerprint.clone(),
            fingerprint,
        )
        .with_meter(Arc::clone(&meter) as Arc<dyn crate::perf::SampleMeter>);
        // Three good samples, then a refused forward: three of the six asked for.
        let mut source =
            FakeSource::new((1..=6).map(Duration::from_millis).collect()).failing_on_sample(4);
        let report = harness.run(&mut source).expect("the failure is recorded");

        assert_eq!(Outcome::Failed, report.record.outcome);
        assert_eq!(Some("sample-failed".to_owned()), report.record.code);
        assert_eq!(
            crate::perf::EXIT_NOT_REPORTED,
            report.exit_code(),
            "a missing wall is a refusal and must stay one"
        );
        assert!(report.timing().is_none(), "three samples are not a median");
        assert_eq!(3, report.record.samples_ms.len());
        let panel = report
            .record
            .efficiency
            .expect("the panel is still recorded");
        assert_eq!(3, panel.windows);
        assert!(panel.cpu_energy_j.is_none());
    }

    #[test]
    fn a_watchdog_breach_stops_the_loop_and_records_killed() {
        let directory = TempDirectory::new("watchdog-kill");
        let fingerprint = sample_fingerprint();
        let mut config = config(MIN_SAMPLES);
        config.caps.rss_bytes = 1;
        let harness = Harness::new(
            directory.perf_paths(),
            config,
            Box::new(FakeEnvironment::new(vec![fingerprint.clone(), fingerprint])),
            Arc::new(FakeMemory {
                usage: MemoryUsage {
                    rss_bytes: 2,
                    devices: Vec::new(),
                },
            }),
        );
        let mut source = FakeSource::with_delay(
            (1..=6).map(Duration::from_millis).collect(),
            Duration::from_millis(100),
        );
        let report = harness
            .run(&mut source)
            .expect("the killed run is recorded");
        assert_eq!(Outcome::Killed, report.record.outcome);
        assert_eq!(Some("memory-cap".to_owned()), report.record.code);
        assert!(report.timing().is_none(), "a killed run has no median");
        let samples = source.sample_calls.load(Ordering::Relaxed);
        assert!(
            samples > 0 && samples < MIN_SAMPLES,
            "the loop stopped at {samples} samples"
        );
        assert_eq!(samples, report.record.samples_ms.len());
        let records = ledger::read(&report.ledger_path).expect("the ledger reads back");
        assert_eq!(1, records.len());
        assert_eq!(Outcome::Killed, records[0].outcome);
    }

    #[test]
    fn a_killed_record_exits_non_zero_and_has_no_timing() {
        let directory = TempDirectory::new("killed");
        let mut record = LedgerRecord {
            schema: ledger::LEDGER_SCHEMA,
            timestamp_unix_s: 0,
            scenario: "forward".to_owned(),
            engine_version: "inferno test".to_owned(),
            host_version: "0.1.0".to_owned(),
            git: GitFingerprint::unknown(),
            fingerprint_before: Some("1111111111111111".to_owned()),
            fingerprint_after: None,
            fingerprint_identity: Some("2222222222222222".to_owned()),
            samples_requested: MIN_SAMPLES,
            warmup: 0,
            samples_ms: Vec::new(),
            median_ms: None,
            p10_ms: None,
            p90_ms: None,
            outcome: Outcome::Killed,
            void_reason: Some("rss_bytes".to_owned()),
            code: Some("memory-cap".to_owned()),
            peak_rss_bytes: None,
            peak_vram_bytes: None,
            probe_errors: None,
            notes: None,
            core_stamp: None,
            study: None,
            budget: None,
            efficiency: None,
        };
        let report = RunReport {
            record: record.clone(),
            ledger_path: directory.path().join("ledger.jsonl"),
        };
        assert_eq!(crate::perf::EXIT_KILLED, report.exit_code());
        assert!(report.timing().is_none());
        let line = serde_json::to_string(&record).expect("the record serialises");
        assert!(line.contains("\"outcome\":\"killed\""));
        record.outcome = Outcome::Reported;
        record.median_ms = Some(1.0);
        record.p10_ms = Some(1.0);
        record.p90_ms = Some(1.0);
        let reported = RunReport {
            record,
            ledger_path: directory.path().join("ledger.jsonl"),
        };
        assert_eq!(crate::perf::EXIT_REPORTED, reported.exit_code());
    }

    #[test]
    fn a_foreign_tenant_voids_the_run_before_the_first_sample() {
        let directory = TempDirectory::new("tenant");
        let mut before = sample_fingerprint();
        before.devices[1]
            .tenants
            .push(crate::perf::TenantFingerprint {
                pid: 99,
                process_name: "foreign".to_owned(),
                used_memory_bytes: 1,
            });
        let harness = harness(&directory, config(MIN_SAMPLES), before.clone(), before);
        let mut source = FakeSource::new(Vec::new());
        let report = harness.run(&mut source).expect("the run is recorded");
        assert_eq!(Outcome::Void, report.record.outcome);
        assert_eq!(Some("foreign-tenant".to_owned()), report.record.code);
        assert_eq!(0, source.sample_calls.load(Ordering::Relaxed));
        assert!(report.timing().is_none());
    }

    #[test]
    fn an_explicit_vram_cap_below_the_plan_is_refused_before_the_first_sample() {
        // I-082: 15.5 GiB against a 448-token chunk's 16,659,775,488 B killed a
        // legitimate run inside its first sample. A cap below the plan is now a
        // refusal with both numbers in the ledger.
        let directory = TempDirectory::new("cap-below-plan");
        let fingerprint = sample_fingerprint();
        let mut configuration = config(MIN_SAMPLES);
        configuration.vram_cap = Some(1_000);
        let harness = harness(&directory, configuration, fingerprint.clone(), fingerprint);
        let mut source = FakeSource::new(Vec::new()).planning(2_000);
        let report = harness.run(&mut source).expect("the refusal is recorded");

        assert_eq!(Outcome::Refused, report.record.outcome);
        assert_eq!(Some(CAP_BELOW_PLAN_CODE.to_owned()), report.record.code);
        let reason = report
            .record
            .void_reason
            .as_ref()
            .expect("a refusal reason");
        let needed = 2_000 + crate::perf::PLAN_VRAM_ALLOWANCE_BYTES;
        assert!(
            reason.contains(&needed.to_string()),
            "the reason names what the plan needs: {reason}"
        );
        assert!(
            reason.contains("1000 B"),
            "the reason names the cap: {reason}"
        );
        assert_eq!(0, source.sample_calls.load(Ordering::Relaxed));
        assert_eq!(1, source.release_calls.load(Ordering::Relaxed));
        assert!(report.timing().is_none(), "a refusal emits no timing");
        assert!(report.record.samples_ms.is_empty());
    }

    #[test]
    fn the_vram_cap_follows_the_plan_when_none_is_given() {
        // The plan fills the card, so its own number plus the allowance is the
        // only cap that consents to a legitimate run. The old 15.5 GiB literal
        // is below it, and this usage figure is above that literal.
        let directory = TempDirectory::new("cap-from-plan");
        let fingerprint = sample_fingerprint();
        let plan_bytes = 16_514_613_248_u64;
        let usage = MemoryUsage {
            rss_bytes: 1,
            devices: vec![crate::perf::watchdog::DeviceMemory {
                index: 0,
                used_bytes: plan_bytes + crate::perf::PLAN_VRAM_ALLOWANCE_BYTES - 1,
            }],
        };
        let harness = harness_with_memory(
            &directory,
            config(MIN_SAMPLES),
            fingerprint.clone(),
            fingerprint,
            usage,
        );
        let mut source =
            FakeSource::new((1..=6).map(Duration::from_millis).collect()).planning(plan_bytes);
        let report = harness.run(&mut source).expect("the run is recorded");

        assert_eq!(Outcome::Reported, report.record.outcome);
        assert_eq!(6, report.record.samples_ms.len());
        assert!(
            plan_bytes + crate::perf::PLAN_VRAM_ALLOWANCE_BYTES
                > crate::perf::DEFAULT_VRAM_CAP_BYTES,
            "the derived cap must sit above the literal this fix removes"
        );
    }

    #[test]
    fn a_run_that_grows_past_the_plan_derived_cap_is_still_killed() {
        // The mutation: the same plan, one byte past the allowance. The cap
        // consents to the plan and to nothing beyond it.
        let directory = TempDirectory::new("cap-derived-breach");
        let fingerprint = sample_fingerprint();
        let plan_bytes = 16_514_613_248_u64;
        let usage = MemoryUsage {
            rss_bytes: 1,
            devices: vec![crate::perf::watchdog::DeviceMemory {
                index: 0,
                used_bytes: plan_bytes + crate::perf::PLAN_VRAM_ALLOWANCE_BYTES + 1,
            }],
        };
        let harness = harness_with_memory(
            &directory,
            config(MIN_SAMPLES),
            fingerprint.clone(),
            fingerprint,
            usage,
        );
        let mut source = FakeSource::with_delay(
            (1..=6).map(Duration::from_millis).collect(),
            Duration::from_millis(100),
        )
        .planning(plan_bytes);
        let report = harness.run(&mut source).expect("the kill is recorded");

        assert_eq!(Outcome::Killed, report.record.outcome);
        assert_eq!(Some("memory-cap".to_owned()), report.record.code);
        let reason = report.record.void_reason.as_ref().expect("a breach reason");
        assert!(
            reason.contains(&(plan_bytes + crate::perf::PLAN_VRAM_ALLOWANCE_BYTES).to_string()),
            "the breach names the derived cap: {reason}"
        );
    }

    #[test]
    fn the_lock_refuses_a_second_holder_without_timing() {
        let directory = TempDirectory::new("second-holder");
        let fingerprint = sample_fingerprint();
        let harness = harness(
            &directory,
            config(MIN_SAMPLES),
            fingerprint.clone(),
            fingerprint,
        );
        let lock_path = directory.perf_paths().lock_path();
        let (ready_sender, ready_receiver) = mpsc::channel();
        let (release_sender, release_receiver) = mpsc::channel();
        let holder = thread::spawn(move || {
            let _lock = GpuLock::acquire(&lock_path).expect("the holder takes the lock");
            ready_sender.send(()).expect("the holder signals");
            release_receiver.recv().expect("the holder waits");
        });
        ready_receiver.recv().expect("the holder is ready");

        let mut source = FakeSource::new(Vec::new());
        let report = harness.run(&mut source).expect("the refusal is recorded");
        release_sender.send(()).expect("the holder releases");
        holder.join().expect("the holder thread finishes");

        assert_eq!(Outcome::Refused, report.record.outcome);
        assert_eq!(Some(LOCK_REFUSAL_CODE.to_owned()), report.record.code);
        assert!(report.timing().is_none(), "a refusal emits no timing");
        assert!(report.record.samples_ms.is_empty());
        assert_eq!(0, source.prepare_calls.load(Ordering::Relaxed));
        assert_eq!(0, source.sample_calls.load(Ordering::Relaxed));

        let records = ledger::read(&report.ledger_path).expect("the ledger reads back");
        assert_eq!(1, records.len());
        assert_eq!(Outcome::Refused, records[0].outcome);
        assert!(records[0].median_ms.is_none());
        assert_eq!(Some(LOCK_REFUSAL_CODE.to_owned()), records[0].code);
    }
}
