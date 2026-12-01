//! The memory watchdog: RSS and per-device VRAM against a cap.
//!
//! The cap is a kill decision, not a warning. A run that reaches it has already
//! exceeded the machine's safe envelope, so the sample loop stops, the ledger
//! records `outcome: "killed"`, and the process exits non-zero. The poll is a
//! thread, not a check between samples, because the interesting breach happens
//! inside one sample. The bracket is the measured sample loop; the model load's
//! VRAM growth is its own planned allocation and is checked by the load path.
//!
//! The kill hook is deliberately a callback. The production runner can exit the
//! process after writing its killed ledger line; the unit tests can assert the
//! hook fired without killing the test binary.

use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

/// The caps the watchdog enforces, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryCaps {
    /// Resident set size of the harness process.
    pub rss_bytes: u64,
    /// Used device memory on any one GPU.
    pub vram_bytes: u64,
}

/// Used memory on one device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceMemory {
    /// CUDA device index.
    pub index: u32,
    /// Used device memory, in bytes.
    pub used_bytes: u64,
}

/// One watchdog sample.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemoryUsage {
    /// The harness process's resident set size.
    pub rss_bytes: u64,
    /// Every visible GPU.
    pub devices: Vec<DeviceMemory>,
}

/// A cap that was exceeded.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("watchdog breach: {field} = {used} B exceeds cap {cap} B")]
pub struct Breach {
    /// Dotted field path, e.g. `rss_bytes` or `devices[2].used_bytes`.
    pub field: String,
    /// Measured value.
    pub used: u64,
    /// The configured cap.
    pub cap: u64,
}

/// What one watch interval observed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WatchReport {
    /// The breach that killed the run, if any.
    pub breach: Option<Breach>,
    /// Largest RSS seen.
    pub peak_rss_bytes: u64,
    /// Largest single-device VRAM use seen.
    pub peak_vram_bytes: u64,
    /// Polls whose probe failed. The watchdog cannot decide without a reading;
    /// a non-zero count is visible in the ledger rather than silent.
    pub probe_errors: u64,
}

/// The cap policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Watchdog {
    caps: MemoryCaps,
}

impl Watchdog {
    /// A watchdog with `caps`.
    pub fn new(caps: MemoryCaps) -> Watchdog {
        Watchdog { caps }
    }

    /// The configured caps.
    pub fn caps(&self) -> MemoryCaps {
        self.caps
    }

    /// The first cap `usage` breaches, RSS before VRAM and devices in index
    /// order, so the reason is deterministic.
    pub fn poll(&self, usage: &MemoryUsage) -> Option<Breach> {
        if usage.rss_bytes > self.caps.rss_bytes {
            return Some(Breach {
                field: "rss_bytes".to_owned(),
                used: usage.rss_bytes,
                cap: self.caps.rss_bytes,
            });
        }
        for device in &usage.devices {
            if device.used_bytes > self.caps.vram_bytes {
                return Some(Breach {
                    field: format!("devices[{}].used_bytes", device.index),
                    used: device.used_bytes,
                    cap: self.caps.vram_bytes,
                });
            }
        }
        None
    }

    /// Polls `sample` until `stop` is set or a cap is breached.
    ///
    /// On a breach `kill` runs exactly once before the function returns, so the
    /// caller decides whether killing means exiting the process or recording
    /// the verdict. A failed probe increments [`WatchReport::probe_errors`] and
    /// the poll continues: one transient `nvidia-smi` failure is not a number
    /// to measure against, and it is not a breach either.
    pub fn watch<P, K>(
        &self,
        stop: &AtomicBool,
        interval: Duration,
        mut sample: P,
        kill: K,
    ) -> WatchReport
    where
        P: FnMut() -> Result<MemoryUsage, String>,
        K: FnOnce(Breach),
    {
        let mut report = WatchReport::default();
        loop {
            if stop.load(Ordering::Acquire) {
                break;
            }
            match sample() {
                Ok(usage) => {
                    report.peak_rss_bytes = report.peak_rss_bytes.max(usage.rss_bytes);
                    for device in &usage.devices {
                        report.peak_vram_bytes = report.peak_vram_bytes.max(device.used_bytes);
                    }
                    if let Some(breach) = self.poll(&usage) {
                        report.breach = Some(breach.clone());
                        kill(breach);
                        break;
                    }
                }
                Err(_) => report.probe_errors = report.probe_errors.saturating_add(1),
            }
            if stop.load(Ordering::Acquire) {
                break;
            }
            thread::sleep(interval);
        }
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CAPS: MemoryCaps = MemoryCaps {
        rss_bytes: 1_000,
        vram_bytes: 2_000,
    };

    #[test]
    fn the_watchdog_kills_on_an_injected_rss_cap() {
        let watchdog = Watchdog::new(CAPS);
        let stop = AtomicBool::new(false);
        let killed = AtomicBool::new(false);
        let usage = MemoryUsage {
            rss_bytes: CAPS.rss_bytes + 1,
            devices: vec![DeviceMemory {
                index: 0,
                used_bytes: 1,
            }],
        };
        let report = watchdog.watch(
            &stop,
            Duration::ZERO,
            || Ok(usage.clone()),
            |breach| {
                assert_eq!("rss_bytes", breach.field);
                killed.store(true, Ordering::Release);
            },
        );
        assert!(killed.load(Ordering::Acquire), "the kill hook must run");
        let breach = report.breach.expect("a breach is recorded");
        assert_eq!("rss_bytes", breach.field);
        assert_eq!(CAPS.rss_bytes + 1, breach.used);
        assert_eq!(CAPS.rss_bytes, breach.cap);
    }

    #[test]
    fn the_watchdog_kills_on_an_injected_per_device_cap() {
        let watchdog = Watchdog::new(CAPS);
        let stop = AtomicBool::new(false);
        let killed = AtomicBool::new(false);
        let usage = MemoryUsage {
            rss_bytes: 1,
            devices: vec![
                DeviceMemory {
                    index: 0,
                    used_bytes: 1,
                },
                DeviceMemory {
                    index: 3,
                    used_bytes: CAPS.vram_bytes + 1,
                },
            ],
        };
        let report = watchdog.watch(
            &stop,
            Duration::ZERO,
            || Ok(usage.clone()),
            |breach| {
                assert_eq!("devices[3].used_bytes", breach.field);
                killed.store(true, Ordering::Release);
            },
        );
        assert!(killed.load(Ordering::Acquire));
        assert_eq!(
            "devices[3].used_bytes",
            report.breach.expect("a breach is recorded").field
        );
        assert_eq!(CAPS.vram_bytes + 1, report.peak_vram_bytes);
    }

    #[test]
    fn a_reading_at_the_cap_is_not_a_breach() {
        let watchdog = Watchdog::new(CAPS);
        let at_cap = MemoryUsage {
            rss_bytes: CAPS.rss_bytes,
            devices: vec![DeviceMemory {
                index: 0,
                used_bytes: CAPS.vram_bytes,
            }],
        };
        assert!(watchdog.poll(&at_cap).is_none());
    }
}
