//! The environment fingerprint: what the machine looked like around a run.
//!
//! A timing is only comparable with another timing when the conditions match.
//! This module makes those conditions a value, records it before and after the
//! measured samples, and names the first field that moved. The caller voids the
//! run; it never reports a median whose environment changed underneath it.
//!
//! The fields are deliberately the ones a competing load changes: the git tree
//! revisions of the two halves of the tree, the load average, and per GPU its
//! throttle state, memory use and compute-app set. A foreign compute app is not
//! a fingerprint *change* if it was there the whole time, so [`Fingerprint::foreign_tenant`]
//! is a separate pre-run refusal.
//!
//! **The clock fields are recorded, not compared** (deliberate widening,
//! I-060). This box has no locked clocks and no root to lock them, so
//! `clocks.current.graphics` is a function of *when the capture lands*, not of
//! the measurement environment: a capture right after the model load sees
//! 2,685 MHz on an idle GPU that has not decayed yet, and one 3 s later sees
//! 495 MHz on the same idle GPU. Measured on the first I-060 decode run:
//! `fingerprint changed: devices[1].clock_khz changed: 2685000 -> 495000`, with
//! no foreign tenant and no memory movement — the run was voided by idle decay
//! on a card it never used. What the field is for is whether the GPU *throttled*
//! during the run, so that is what is compared: `clocks_throttle_reasons.active`
//! exactly, with the clock values kept in the record for a reader. A run whose
//! clocks genuinely moved under load still shows it in the sample spread
//! (p10/p90) that every ledger line carries.

use serde::{Deserialize, Serialize};

/// Load average is a moving average, and the measured process's own CPU work
/// moves it. A difference above this is attributable to another workload, not
/// to the run being measured. Every other fingerprint field is exact.
pub const LOAD_AVERAGE_TOLERANCE: f64 = 0.5;

/// One commit and the two tree objects that say which engine and host ran.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitFingerprint {
    /// `git rev-parse HEAD`.
    pub head: String,
    /// `git rev-parse HEAD:core` — the engine's tree.
    pub engine: String,
    /// `git rev-parse HEAD:host` — the host's tree.
    pub host: String,
}

impl GitFingerprint {
    /// The value to record when git could not be read. It never compares equal
    /// to a real fingerprint and the reason says so.
    pub fn unknown() -> GitFingerprint {
        GitFingerprint {
            head: "unknown".to_owned(),
            engine: "unknown".to_owned(),
            host: "unknown".to_owned(),
        }
    }
}

/// The kernel's three load-average windows.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LoadAverage {
    /// One minute.
    pub one: f64,
    /// Five minutes.
    pub five: f64,
    /// Fifteen minutes.
    pub fifteen: f64,
}

/// One compute app on one GPU. PIDs are excluded for the harness's own
/// process, so every record here is foreign by construction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TenantFingerprint {
    /// Process id, or 0 when the driver did not report one.
    pub pid: u32,
    /// Executable or process name.
    pub process_name: String,
    /// Device memory the app holds, in bytes.
    pub used_memory_bytes: u64,
}

/// One GPU's state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceFingerprint {
    /// CUDA device index.
    pub index: u32,
    /// `GPU-...` UUID.
    pub uuid: String,
    /// Marketing name.
    pub name: String,
    /// Current graphics clock, in kHz. Recorded for the ledger, **not compared**:
    /// see the module note on unlocked clocks.
    pub clock_khz: u64,
    /// Current memory clock, in kHz. Recorded, not compared.
    pub memory_clock_khz: u64,
    /// `clocks_throttle_reasons.active`, the driver's own bitmask of active
    /// throttle reasons. This *is* compared: a GPU that started or stopped
    /// throttling during the run is an environment change.
    pub throttle_reasons: u64,
    /// Used device memory, in bytes.
    pub memory_used_bytes: u64,
    /// Total device memory, in bytes.
    pub memory_total_bytes: u64,
    /// Foreign compute apps on this device, sorted by `(pid, process_name)`.
    pub tenants: Vec<TenantFingerprint>,
}

/// The whole environment around one run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fingerprint {
    /// Source revisions.
    pub git: GitFingerprint,
    /// The linked core's version string.
    pub engine_version: String,
    /// Load average at capture.
    pub load_average: LoadAverage,
    /// Every visible GPU, sorted by index.
    pub devices: Vec<DeviceFingerprint>,
}

/// The first field that differs between two fingerprints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FingerprintChange {
    /// Dotted field path, e.g. `devices[0].clock_khz`.
    pub field: String,
    /// The before value, rendered.
    pub before: String,
    /// The after value, rendered.
    pub after: String,
}

impl std::fmt::Display for FingerprintChange {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "{} changed: {} -> {}",
            self.field, self.before, self.after
        )
    }
}

impl Fingerprint {
    /// A stable FNV-1a 64 over the fingerprint's canonical JSON.
    ///
    /// The ledger records this, not the full values, so a later reader can ask
    /// whether two runs measured the same machine without parsing the
    /// environment back out of every line.
    pub fn hash(&self) -> u64 {
        let bytes = serde_json::to_vec(self).expect("a fingerprint serialises");
        fnv1a64(&bytes)
    }

    /// The hash as the ledger's 16-hex-digit string.
    pub fn hash_hex(&self) -> String {
        format!("{:016x}", self.hash())
    }

    /// The first foreign compute app, as a field path and its record.
    ///
    /// The harness captures this after preparation and before any sample: a
    /// foreign context already present does not show up as a before/after
    /// difference, and it still invalidates the numbers.
    pub fn foreign_tenant(&self) -> Option<String> {
        for (device_index, device) in self.devices.iter().enumerate() {
            if let Some(tenant) = device.tenants.first() {
                return Some(format!(
                    "devices[{device_index}].tenants pid={} process={} memory={}B",
                    tenant.pid, tenant.process_name, tenant.used_memory_bytes
                ));
            }
        }
        None
    }

    /// The first difference from `after`, or `None` when the environment held.
    pub fn diff(&self, after: &Fingerprint) -> Option<FingerprintChange> {
        let mut change = None;
        note(&mut change, "git.head", &self.git.head, &after.git.head);
        note(
            &mut change,
            "git.engine",
            &self.git.engine,
            &after.git.engine,
        );
        note(&mut change, "git.host", &self.git.host, &after.git.host);
        note(
            &mut change,
            "engine_version",
            &self.engine_version,
            &after.engine_version,
        );
        note_load_average(
            &mut change,
            "load_average.one",
            self.load_average.one,
            after.load_average.one,
        );
        note_load_average(
            &mut change,
            "load_average.five",
            self.load_average.five,
            after.load_average.five,
        );
        note_load_average(
            &mut change,
            "load_average.fifteen",
            self.load_average.fifteen,
            after.load_average.fifteen,
        );
        if self.devices.len() != after.devices.len() {
            note(
                &mut change,
                "devices",
                &self.devices.len().to_string(),
                &after.devices.len().to_string(),
            );
            return change;
        }
        for (index, (before, later)) in self.devices.iter().zip(&after.devices).enumerate() {
            let prefix = format!("devices[{index}]");
            note(
                &mut change,
                &format!("{prefix}.index"),
                &before.index,
                &later.index,
            );
            note(
                &mut change,
                &format!("{prefix}.uuid"),
                &before.uuid,
                &later.uuid,
            );
            note(
                &mut change,
                &format!("{prefix}.name"),
                &before.name,
                &later.name,
            );
            note(
                &mut change,
                &format!("{prefix}.throttle_reasons"),
                &format!("{:#x}", before.throttle_reasons),
                &format!("{:#x}", later.throttle_reasons),
            );
            note(
                &mut change,
                &format!("{prefix}.memory_used_bytes"),
                &before.memory_used_bytes,
                &later.memory_used_bytes,
            );
            note(
                &mut change,
                &format!("{prefix}.memory_total_bytes"),
                &before.memory_total_bytes,
                &later.memory_total_bytes,
            );
            if before.tenants.len() != later.tenants.len() {
                note(
                    &mut change,
                    &format!("{prefix}.tenants"),
                    &describe_tenants(&before.tenants),
                    &describe_tenants(&later.tenants),
                );
                continue;
            }
            for (tenant_index, (first, second)) in
                before.tenants.iter().zip(&later.tenants).enumerate()
            {
                let tenant_prefix = format!("{prefix}.tenants[{tenant_index}]");
                note(
                    &mut change,
                    &format!("{tenant_prefix}.pid"),
                    &first.pid,
                    &second.pid,
                );
                note(
                    &mut change,
                    &format!("{tenant_prefix}.process_name"),
                    &first.process_name,
                    &second.process_name,
                );
                note(
                    &mut change,
                    &format!("{tenant_prefix}.used_memory_bytes"),
                    &first.used_memory_bytes,
                    &second.used_memory_bytes,
                );
            }
        }
        change
    }

    /// Refuses a structurally impossible capture before it is compared.
    pub fn validate(&self) -> Result<(), String> {
        if self.git.head.is_empty() {
            return Err("git.head is empty".to_owned());
        }
        for (name, value) in [
            ("load_average.one", self.load_average.one),
            ("load_average.five", self.load_average.five),
            ("load_average.fifteen", self.load_average.fifteen),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(format!("{name} is not a finite load: {value}"));
            }
        }
        if self.devices.is_empty() {
            return Err("no GPUs were captured".to_owned());
        }
        let mut indices = std::collections::BTreeSet::new();
        for device in &self.devices {
            if !indices.insert(device.index) {
                return Err(format!("device index {} appears twice", device.index));
            }
            if device.clock_khz == 0 || device.memory_clock_khz == 0 {
                return Err(format!("device {} reported a zero clock", device.index));
            }
            if device.memory_used_bytes > device.memory_total_bytes {
                return Err(format!(
                    "device {} uses {} B of {} B",
                    device.index, device.memory_used_bytes, device.memory_total_bytes
                ));
            }
        }
        Ok(())
    }
}

/// FNV-1a 64 over `bytes`, so a fingerprint hash is stable across processes and
/// toolchains (unlike `DefaultHasher`).
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Records `field`'s change only if no earlier field already did.
fn note<T: ToString>(change: &mut Option<FingerprintChange>, field: &str, before: &T, after: &T) {
    let (before, after) = (before.to_string(), after.to_string());
    if before != after && change.is_none() {
        *change = Some(FingerprintChange {
            field: field.to_owned(),
            before,
            after,
        });
    }
}

/// Load averages compare with a tolerance; a smaller move is the harness's own
/// noise, not an environment change.
fn note_load_average(change: &mut Option<FingerprintChange>, field: &str, before: f64, after: f64) {
    if (before - after).abs() <= LOAD_AVERAGE_TOLERANCE || change.is_some() {
        return;
    }
    *change = Some(FingerprintChange {
        field: field.to_owned(),
        before: format!("{before:.3}"),
        after: format!("{after:.3}"),
    });
}

/// The tenant list as one comparable string, for a count change.
fn describe_tenants(tenants: &[TenantFingerprint]) -> String {
    tenants
        .iter()
        .map(|tenant| {
            format!(
                "{}:{}:{}B",
                tenant.pid, tenant.process_name, tenant.used_memory_bytes
            )
        })
        .collect::<Vec<_>>()
        .join(",")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perf::test_support::sample_fingerprint;

    #[test]
    fn a_changed_device_field_names_itself() {
        let before = sample_fingerprint();
        let mut after = before.clone();
        after.devices[0].throttle_reasons |= 0x1;
        let change = before.diff(&after).expect("the throttle state moved");
        assert_eq!("devices[0].throttle_reasons", change.field);
        assert!(change.to_string().contains("devices[0].throttle_reasons"));
    }

    /// The measured case: an idle GPU's clock decays between the two captures
    /// and that alone must not void a run. What would void it is a throttle
    /// change, which the next test covers.
    #[test]
    fn an_idle_clock_decay_is_not_an_environment_change() {
        let before = sample_fingerprint();
        let mut after = before.clone();
        after.devices[1].clock_khz = 495_000;
        after.devices[1].memory_clock_khz = 405_000;
        assert_eq!(None, before.diff(&after));
    }

    #[test]
    fn a_changed_tenant_names_the_tenant_list() {
        let before = sample_fingerprint();
        let mut after = before.clone();
        after.devices[2].tenants.push(TenantFingerprint {
            pid: 4242,
            process_name: "foreign".to_owned(),
            used_memory_bytes: 1 << 20,
        });
        let change = before.diff(&after).expect("the tenant set moved");
        assert_eq!("devices[2].tenants", change.field);
    }

    #[test]
    fn a_foreign_tenant_is_reported_even_without_a_change() {
        let mut fingerprint = sample_fingerprint();
        assert!(fingerprint.foreign_tenant().is_none());
        fingerprint.devices[1].tenants.push(TenantFingerprint {
            pid: 7,
            process_name: "other".to_owned(),
            used_memory_bytes: 0,
        });
        let tenant = fingerprint
            .foreign_tenant()
            .expect("a foreign tenant is named");
        assert!(tenant.contains("devices[1].tenants"));
    }

    #[test]
    fn load_average_moves_below_the_tolerance_are_not_a_change() {
        let before = sample_fingerprint();
        let mut after = before.clone();
        after.load_average.one += LOAD_AVERAGE_TOLERANCE / 2.0;
        assert!(before.diff(&after).is_none());
        after.load_average.one += LOAD_AVERAGE_TOLERANCE * 2.0;
        assert_eq!(
            "load_average.one",
            before
                .diff(&after)
                .expect("a real load change is named")
                .field
        );
    }

    #[test]
    fn equal_fingerprints_hash_equal_and_a_change_hashes_differently() {
        let before = sample_fingerprint();
        let mut after = before.clone();
        assert_eq!(before.hash_hex(), after.hash_hex());
        assert_eq!(16, before.hash_hex().len());
        after.devices[3].memory_used_bytes += 4096;
        assert_ne!(before.hash(), after.hash());
    }

    #[test]
    fn a_capture_with_a_zero_clock_is_refused() {
        let mut fingerprint = sample_fingerprint();
        fingerprint.devices[0].clock_khz = 0;
        assert!(fingerprint.validate().is_err());
    }
}
