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
use super::watchdog::{Breach, MemoryUsage, WatchReport, Watchdog};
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
        record.fingerprint_before = Some(before.hash_hex());

        if let Some(tenant) = before.foreign_tenant() {
            record.outcome = Outcome::Void;
            record.code = Some("foreign-tenant".to_owned());
            record.void_reason = Some(format!("foreign compute app on {tenant}"));
            return self.finish_locked(source, lock, record, &ledger_path);
        }

        let stop = Arc::new(AtomicBool::new(false));
        let breach_slot: Arc<Mutex<Option<Breach>>> = Arc::new(Mutex::new(None));
        let report_slot: Arc<Mutex<Option<WatchReport>>> = Arc::new(Mutex::new(None));
        let watchdog = Watchdog::new(self.config.caps);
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
        record.efficiency = self.meter.summary();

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
        record.fingerprint_after = Some(after.hash_hex());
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
                prepare_calls: AtomicUsize::new(0),
                sample_calls: AtomicUsize::new(0),
                release_calls: AtomicUsize::new(0),
            }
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
            self.sample_calls.fetch_add(1, Ordering::Relaxed);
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
    }

    fn config(samples: usize) -> RunConfig {
        RunConfig {
            samples,
            warmup: 0,
            caps: crate::perf::MemoryCaps {
                rss_bytes: u64::MAX,
                vram_bytes: u64::MAX,
            },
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
        Harness::new(
            directory.perf_paths(),
            config,
            Box::new(FakeEnvironment::new(vec![before, after])),
            Arc::new(FakeMemory {
                usage: MemoryUsage::default(),
            }),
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
