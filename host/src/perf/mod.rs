//! The measurement harness: samples, environment fingerprint, watchdog, lock
//! and ledger (I-047).
//!
//! Every performance number in this repository before this module was a single
//! run. A single run cannot distinguish a change in the engine from a change in
//! the machine, so the harness makes the measurement's conditions part of the
//! measurement:
//!
//! * **Six samples, not one.** [`summary::summarize`] refuses a median from
//!   fewer than [`MIN_SAMPLES`] durations, and the same function returns
//!   median/p10/p90 at six. There is no path that reports one sample as a
//!   measurement.
//! * **The environment is an input.** A [`Fingerprint`] is captured before the
//!   first sample and after the last one. A change voids the run instead of
//!   reporting it. The fingerprint records git tree revisions for `core/` and
//!   `host/`, the load average, and every GPU's clocks, memory and compute-app
//!   set. A foreign compute app makes the run void before it starts.
//! * **A cap kills the run.** [`watchdog::Watchdog`] polls RSS and per-device
//!   VRAM while the measured samples run; a breach stops the sample loop and the
//!   ledger records `outcome: "killed"`. The checkpoint load sits before the
//!   before-fingerprint and has its own arena/OOM refusals; it is deliberately
//!   not inside the sample bracket, because its VRAM growth is the model, not a
//!   leak.
//! * **One GPU job at a time.** [`lock::GpuLock`] takes one non-blocking
//!   exclusive `flock` on `.agents/perf/gpu.lock`. A second holder gets the
//!   named refusal `gpu-busy`, never a silent wait.
//! * **Every attempt is a ledger line.** [`ledger::LedgerRecord`] is appended to
//!   `.agents/perf/ledger.jsonl` (git-ignored) whether the run reported, was
//!   voided, was killed, was refused or failed.
//! * **Wall time is not the whole measurement.** [`efficiency`] reads the GPU's
//!   cumulative energy counter, a 10 Hz sample of power, SM/memory utilisation,
//!   clocks and throttle reasons, and the CPU package counter, integrates them
//!   over exactly each sample's timed window, and reports medians of ≥6 with
//!   p10/p90 beside the timing. It is the instrument for "flat wall, less
//!   energy": a change that moves fewer bytes or joules per token is a win the
//!   stopwatch alone cannot see.
//!
//! The terms that need a reason in the record, rather than a comment:
//!
//! * Fingerprints bracket the **measured samples**, not the model load. The
//!   load changes GPU memory used by design; a fingerprint taken before it
//!   would void every run. [`harness::SampleSource::prepare`] runs first, then
//!   the warm-up passes, then the before-fingerprint, then the samples.
//! * Load average is a moving average and the harness's own CPU work moves it.
//!   It is compared with [`fingerprint::LOAD_AVERAGE_TOLERANCE`]; every other
//!   field is exact.
//! * Compute apps owned by this process are excluded from the tenant set.
//!   Anything else on a GPU is foreign and voids the run.

pub mod efficiency;
pub mod fingerprint;
pub mod freshness;
pub mod harness;
pub mod ledger;
pub mod local;
pub mod lock;
pub mod summary;
pub mod watchdog;

pub use efficiency::{
    EfficiencyReading, EfficiencySample, EfficiencySampler, EfficiencySource, EfficiencySummary,
    EnergyAudit, HBM_ROOFLINE_BYTES_PER_SECOND, NvmlSource, PCIE_LINK_BYTES_PER_SECOND,
    SAMPLE_INTERVAL, SampleFacts, SampleMeter, WindowStart,
};
pub use fingerprint::{
    DeviceFingerprint, Fingerprint, GitFingerprint, LoadAverage, TenantFingerprint,
};
pub use harness::{EnvironmentProbe, Harness, HarnessError, MemoryProbe, RunReport, SampleSource};
pub use ledger::{LedgerError, LedgerRecord, Outcome};
pub use lock::{GpuLock, LOCK_REFUSAL_CODE, LockError};
pub use summary::{MIN_SAMPLES, Percentiles, Spread, SummaryError, spread, summarize};
pub use watchdog::{Breach, MemoryCaps, MemoryUsage, WatchReport, Watchdog};

use std::path::{Path, PathBuf};
use std::time::Duration;

/// Exit status of a run whose median was reported.
pub const EXIT_REPORTED: u8 = 0;
/// Exit status of a run that was refused, voided or failed: no timing exists.
pub const EXIT_NOT_REPORTED: u8 = 2;
/// Exit status of a run the watchdog killed.
pub const EXIT_KILLED: u8 = 3;

/// Default RSS cap: 56 GiB on this 60 GiB machine. The measured peak of a real
/// load is 40.67 GB, and the checkpoint's 132 GB mapping is demand-paged, so
/// resident growth past this is runaway rather than a legitimate load.
pub const DEFAULT_RSS_CAP_BYTES: u64 = 56 * 1024 * 1024 * 1024;

/// Default per-device VRAM cap, in bytes: 15.5 GiB. It is the fallback the
/// watchdog uses for a scenario with no plan to derive from; a scenario that
/// drives the checkpoint derives its cap instead (see [`RunConfig::vram_cap`]).
pub const DEFAULT_VRAM_CAP_BYTES: u64 = 16_642_867_200;

/// What the plan-derived VRAM cap adds above the plan's own budget.
///
/// The plan's `vram_bytes` is the pre-module free VRAM the placement planned
/// against, and what a run then uses is that plus the driver's own residency
/// (the CUDA context and allocator slack the budget never saw). Measured at a
/// 448-token chunk: 16,659,775,488 B used against a 16,514,613,248 B plan, so
/// 145,162,240 B of it. The allowance is that with room beside it, and it is a
/// *slack*: the plan's own number is what makes the cap consent to the run.
pub const PLAN_VRAM_ALLOWANCE_BYTES: u64 = 512 * 1024 * 1024;

/// Default poll interval of the memory watchdog.
pub const DEFAULT_POLL_INTERVAL: Duration = Duration::from_secs(1);

/// Where the lock and the ledger live.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PerfPaths {
    directory: PathBuf,
}

impl PerfPaths {
    /// The default working directory, relative to the process's current
    /// directory: `.agents/perf`.
    pub fn default_relative() -> PerfPaths {
        PerfPaths {
            directory: PathBuf::from(".agents/perf"),
        }
    }

    /// A harness state directory.
    pub fn new(directory: impl Into<PathBuf>) -> PerfPaths {
        PerfPaths {
            directory: directory.into(),
        }
    }

    /// The directory both files live in.
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// The one GPU lock.
    pub fn lock_path(&self) -> PathBuf {
        self.directory.join("gpu.lock")
    }

    /// The one JSONL ledger.
    pub fn ledger_path(&self) -> PathBuf {
        self.directory.join("ledger.jsonl")
    }
}

/// How one run is configured. Validated before a device is touched.
#[derive(Debug, Clone, PartialEq)]
pub struct RunConfig {
    /// Timed samples. Below [`MIN_SAMPLES`] the run is refused.
    pub samples: usize,
    /// Passes before the before-fingerprint. They are not recorded.
    pub warmup: usize,
    /// The memory caps the watchdog enforces. `vram_bytes` is the fallback for
    /// a scenario that reports no plan requirement; a real-checkpoint run
    /// replaces it with [`RunConfig::vram_cap`] or the plan's own budget.
    pub caps: MemoryCaps,
    /// The operator's per-device VRAM cap, when one was given.
    ///
    /// `None` means the cap is derived from the plan the run prepares, because
    /// a literal cannot be right for every chunk: at a 448-token chunk the plan
    /// fills the card (16,659,775,488 B used) and the 15.5 GiB literal killed a
    /// legitimate run for doing what it was told to do. An explicit value is
    /// still enforced as given, and a run whose plan needs more than it is
    /// refused before the first sample instead of killed inside it.
    pub vram_cap: Option<u64>,
    /// How often the watchdog polls.
    pub poll_interval: Duration,
    /// When the watchdog breaches, write its killed ledger line and exit the
    /// process with [`EXIT_KILLED`] from the watchdog thread. The alternative
    /// (false) lets the harness finish the in-flight sample first and is what
    /// the CPU-only tests use.
    pub exit_on_breach: bool,
}

impl Default for RunConfig {
    fn default() -> RunConfig {
        RunConfig {
            samples: MIN_SAMPLES,
            warmup: 1,
            caps: MemoryCaps {
                rss_bytes: DEFAULT_RSS_CAP_BYTES,
                vram_bytes: DEFAULT_VRAM_CAP_BYTES,
            },
            vram_cap: None,
            poll_interval: DEFAULT_POLL_INTERVAL,
            exit_on_breach: true,
        }
    }
}

impl RunConfig {
    /// Refuses a configuration that cannot produce a reportable median.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.samples < MIN_SAMPLES {
            return Err(ConfigError::TooFewSamples {
                samples: self.samples,
                minimum: MIN_SAMPLES,
            });
        }
        if self.caps.rss_bytes == 0 {
            return Err(ConfigError::ZeroCap { field: "rss_bytes" });
        }
        if self.caps.vram_bytes == 0 {
            return Err(ConfigError::ZeroCap {
                field: "vram_bytes",
            });
        }
        if self.vram_cap == Some(0) {
            return Err(ConfigError::ZeroCap { field: "vram_cap" });
        }
        Ok(())
    }
}

/// A configuration the harness will not run.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    /// The sample count cannot support a median.
    #[error("refusing a run with {samples} samples; at least {minimum} are required")]
    TooFewSamples {
        /// Samples the caller asked for.
        samples: usize,
        /// The harness minimum.
        minimum: usize,
    },
    /// A zero cap would kill immediately and is not a policy.
    #[error("the {field} watchdog cap must be greater than zero")]
    ZeroCap {
        /// The cap that was zero.
        field: &'static str,
    },
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    /// A directory removed when the test ends, so the suite leaves no state.
    pub(crate) struct TempDirectory {
        path: PathBuf,
    }

    impl TempDirectory {
        pub(crate) fn new(label: &str) -> TempDirectory {
            let unique = NEXT.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |elapsed| elapsed.as_nanos());
            let path = std::env::temp_dir().join(format!(
                "inferno-perf-{label}-{}-{nanos}-{unique}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).expect("the test directory is created");
            TempDirectory { path }
        }

        pub(crate) fn path(&self) -> &Path {
            &self.path
        }

        pub(crate) fn perf_paths(&self) -> super::PerfPaths {
            super::PerfPaths::new(self.path.join("perf"))
        }
    }

    impl Drop for TempDirectory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    /// A four-GPU fingerprint with no tenants, for the CPU-only tests.
    pub(crate) fn sample_fingerprint() -> super::Fingerprint {
        use super::{DeviceFingerprint, Fingerprint, GitFingerprint, LoadAverage};

        let devices = (0..4)
            .map(|index| DeviceFingerprint {
                index,
                uuid: format!("GPU-{index}"),
                name: "NVIDIA GeForce RTX 5060 Ti".to_owned(),
                clock_khz: 2_602_000,
                memory_clock_khz: 15_501_000,
                throttle_reasons: 0,
                memory_used_bytes: 512 * 1024 * 1024,
                memory_total_bytes: 16_660_430_848,
                tenants: Vec::new(),
            })
            .collect();
        Fingerprint {
            git: GitFingerprint {
                head: "0123456789abcdef".to_owned(),
                engine: "engine-tree".to_owned(),
                host: "host-tree".to_owned(),
            },
            engine_version: "inferno test".to_owned(),
            load_average: LoadAverage {
                one: 0.10,
                five: 0.20,
                fifteen: 0.30,
            },
            devices,
        }
    }
}
