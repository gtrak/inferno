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
//!
//! **There are two hashes and they mean different things** (I-100).
//! [`Fingerprint::hash`] is the *identity* of a capture: FNV over the whole
//! struct, clocks and load included, so two captures of one machine at two
//! moments are two different identities. [`Fingerprint::compared_hash`] is the
//! digest of [`ComparedFingerprint`], the fields [`Fingerprint::diff`] compares
//! *exactly*, and it is what the ledger's `fingerprint_before`/`_after` record:
//! hashing the whole struct there made a correctly reported run print two
//! different hashes whenever an idle clock decayed, which reads as a guard that
//! failed to fire. One definition serves both — `diff` walks the same projection
//! the hash is taken over — so a comparison and a hash cannot disagree about
//! what is compared.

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

/// The fields [`Fingerprint::diff`] compares **exactly**, as a value.
///
/// One definition serves both sides: [`Fingerprint::compared_hash`] hashes this
/// value and [`Fingerprint::diff`] walks it field by field, so a comparison and
/// a hash cannot disagree about what is compared. What it deliberately leaves
/// out, and why:
///
/// * `devices[].clock_khz` / `memory_clock_khz` are *recorded, not compared*
///   (the module note on unlocked clocks), so a decaying idle clock cannot be a
///   change here either.
/// * `load_average` is compared against [`LOAD_AVERAGE_TOLERANCE`], and a
///   tolerance is not an equivalence: a load move smaller than it leaves `diff`
///   reporting nothing, so hashing the values would put two different hashes on
///   a run that correctly reported — exactly the trap this projection closes.
///   The load is still in the ledger, through the identity hash.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComparedFingerprint {
    /// Source revisions, compared field by field.
    pub git: GitFingerprint,
    /// The linked core's version string.
    pub engine_version: String,
    /// Every visible GPU's compared state, sorted by index.
    pub devices: Vec<ComparedDevice>,
}

/// One GPU's compared state: everything in [`DeviceFingerprint`] except the two
/// clock values the module note says are recorded rather than compared.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComparedDevice {
    /// CUDA device index.
    pub index: u32,
    /// `GPU-...` UUID.
    pub uuid: String,
    /// Marketing name.
    pub name: String,
    /// `clocks_throttle_reasons.active`.
    pub throttle_reasons: u64,
    /// Used device memory, in bytes.
    pub memory_used_bytes: u64,
    /// Total device memory, in bytes.
    pub memory_total_bytes: u64,
    /// Foreign compute apps on this device.
    pub tenants: Vec<TenantFingerprint>,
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
    /// A stable FNV-1a 64 over the **whole** fingerprint's canonical JSON: the
    /// identity of one capture.
    ///
    /// Two captures of one machine at two moments have different identities by
    /// construction, because the clock and load values they record are part of
    /// them — so this is *not* the value a reported run's before/after pair is
    /// expected to agree on. It is the ledger's `fingerprint_identity`: which
    /// machine, and around when, a line was measured on.
    pub fn hash(&self) -> u64 {
        let bytes = serde_json::to_vec(self).expect("a fingerprint serialises");
        fnv1a64(&bytes)
    }

    /// The identity hash as the ledger's 16-hex-digit string.
    pub fn hash_hex(&self) -> String {
        format!("{:016x}", self.hash())
    }

    /// The fields [`Fingerprint::diff`] compares exactly, as a value.
    pub fn compared(&self) -> ComparedFingerprint {
        ComparedFingerprint {
            git: self.git.clone(),
            engine_version: self.engine_version.clone(),
            devices: self
                .devices
                .iter()
                .map(|device| ComparedDevice {
                    index: device.index,
                    uuid: device.uuid.clone(),
                    name: device.name.clone(),
                    throttle_reasons: device.throttle_reasons,
                    memory_used_bytes: device.memory_used_bytes,
                    memory_total_bytes: device.memory_total_bytes,
                    tenants: device.tenants.clone(),
                })
                .collect(),
        }
    }

    /// A stable FNV-1a 64 over [`ComparedFingerprint`]: the digest a **reported**
    /// run's `fingerprint_before` and `fingerprint_after` must agree on.
    ///
    /// Equal digests mean `diff` found nothing, because the digest is taken over
    /// the same projection `diff` walks; a run that reported with two different
    /// digests would be the guard contradicting itself.
    pub fn compared_hash(&self) -> u64 {
        let bytes = serde_json::to_vec(&self.compared()).expect("a fingerprint serialises");
        fnv1a64(&bytes)
    }

    /// The compared hash as the ledger's 16-hex-digit string.
    pub fn compared_hash_hex(&self) -> String {
        format!("{:016x}", self.compared_hash())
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
    ///
    /// The exact comparisons walk [`ComparedFingerprint`], the same value
    /// [`Fingerprint::compared_hash`] hashes, so what is compared and what is
    /// hashed are one definition. `load_average` is the one field compared
    /// within a tolerance and it is therefore not part of that projection: a
    /// load move below [`LOAD_AVERAGE_TOLERANCE`] is not a change here and does
    /// not move the compared hash.
    pub fn diff(&self, after: &Fingerprint) -> Option<FingerprintChange> {
        let before = self.compared();
        let later = after.compared();
        let mut change = None;
        note(&mut change, "git.head", &before.git.head, &later.git.head);
        note(
            &mut change,
            "git.engine",
            &before.git.engine,
            &later.git.engine,
        );
        note(&mut change, "git.host", &before.git.host, &later.git.host);
        note(
            &mut change,
            "engine_version",
            &before.engine_version,
            &later.engine_version,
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
        if before.devices.len() != later.devices.len() {
            note(
                &mut change,
                "devices",
                &before.devices.len().to_string(),
                &later.devices.len().to_string(),
            );
            return change;
        }
        for (index, (before, later)) in before.devices.iter().zip(&later.devices).enumerate() {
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

    /// The I-100 trap: `fingerprint_before`/`_after` are the *compared* hash, and
    /// a reported run's two hashes are equal by construction. The two fields that
    /// are recorded rather than compared — the clocks — move the identity hash
    /// and must not move this one, because a run that voided on nothing else
    /// would then print two different digests next to `outcome: reported`.
    #[test]
    fn a_recorded_clock_decay_moves_the_identity_hash_and_not_the_compared_one() {
        let before = sample_fingerprint();
        let mut after = before.clone();
        after.devices[1].clock_khz = 495_000;
        after.devices[1].memory_clock_khz = 405_000;
        assert!(before.diff(&after).is_none());
        assert_eq!(before.compared_hash_hex(), after.compared_hash_hex());
        assert_ne!(before.hash_hex(), after.hash_hex());
    }

    /// Load average is compared against a tolerance, so it is not in the
    /// compared projection: a move inside the tolerance is no change and no
    /// digest change. A move past it is a change `diff` names — the digests may
    /// then differ, and the run is void.
    #[test]
    fn a_load_move_inside_the_tolerance_does_not_move_the_compared_hash() {
        let before = sample_fingerprint();
        let mut after = before.clone();
        after.load_average.one += LOAD_AVERAGE_TOLERANCE * 0.9;
        assert!(before.diff(&after).is_none());
        assert_eq!(before.compared_hash_hex(), after.compared_hash_hex());

        after.load_average.one = before.load_average.one + LOAD_AVERAGE_TOLERANCE * 4.0;
        assert_eq!(
            "load_average.one",
            before.diff(&after).expect("a real move is named").field
        );
    }

    /// One compared field, its dotted path, and the edit that moves it. A named
    /// type rather than a tuple because the tuple's type is complex enough that
    /// `clippy::type_complexity` refuses it.
    type Mutation<T> = (&'static str, fn(&mut T));

    /// Every field `diff` compares exactly, one mutation at a time: the field is
    /// named **and** the compared hash moves. This is the drift guard on the
    /// projection — a field added to the hash without being compared (or the
    /// reverse) fails here, because the two must agree on every one of them.
    #[test]
    fn every_compared_field_moves_the_compared_hash_and_is_named_by_diff() {
        let before = sample_fingerprint();
        let mutations: [Mutation<Fingerprint>; 12] = [
            ("git.head", |f| f.git.head = "beef".to_owned()),
            ("git.engine", |f| f.git.engine = "beef".to_owned()),
            ("git.host", |f| f.git.host = "beef".to_owned()),
            ("engine_version", |f| f.engine_version = "other".to_owned()),
            ("devices[0].index", |f| f.devices[0].index = 9),
            ("devices[0].uuid", |f| {
                f.devices[0].uuid = "GPU-x".to_owned()
            }),
            ("devices[0].name", |f| {
                f.devices[0].name = "other".to_owned()
            }),
            ("devices[0].throttle_reasons", |f| {
                f.devices[0].throttle_reasons = 0x4
            }),
            ("devices[0].memory_used_bytes", |f| {
                f.devices[0].memory_used_bytes += 1
            }),
            ("devices[0].memory_total_bytes", |f| {
                f.devices[0].memory_total_bytes += 1
            }),
            // A tenant appearing is one extra entry, which the projection
            // carries as data rather than as a count.
            ("devices[2].tenants", |f| {
                f.devices[2].tenants.push(TenantFingerprint {
                    pid: 4242,
                    process_name: "foreign".to_owned(),
                    used_memory_bytes: 1 << 20,
                })
            }),
            ("devices", |f| f.devices.pop().map(|_| ()).unwrap()),
        ];
        for (path, mutate) in mutations {
            let mut after = before.clone();
            mutate(&mut after);
            let change = before
                .diff(&after)
                .unwrap_or_else(|| panic!("{path}: diff reported nothing"));
            assert_eq!(path, change.field, "{path}: diff named another field");
            assert_ne!(
                before.compared_hash_hex(),
                after.compared_hash_hex(),
                "{path}: the compared hash did not move"
            );
        }
    }

    /// The three fields inside one tenant record, each named and hashed. They
    /// need both sides populated: a tenant *appearing* is the count change the
    /// test above covers, not this one.
    #[test]
    fn every_tenant_field_moves_the_compared_hash_and_is_named_by_diff() {
        let tenant = TenantFingerprint {
            pid: 7,
            process_name: "other".to_owned(),
            used_memory_bytes: 4096,
        };
        let mut before = sample_fingerprint();
        before.devices[1].tenants = vec![tenant.clone()];
        let mutations: [Mutation<TenantFingerprint>; 3] = [
            ("devices[1].tenants[0].pid", |t| t.pid = 8),
            ("devices[1].tenants[0].process_name", |t| {
                t.process_name = "third".to_owned()
            }),
            ("devices[1].tenants[0].used_memory_bytes", |t| {
                t.used_memory_bytes += 1
            }),
        ];
        for (path, mutate) in mutations {
            let mut after = before.clone();
            mutate(&mut after.devices[1].tenants[0]);
            let change = before
                .diff(&after)
                .unwrap_or_else(|| panic!("{path}: diff reported nothing"));
            assert_eq!(path, change.field, "{path}: diff named another field");
            assert_ne!(
                before.compared_hash_hex(),
                after.compared_hash_hex(),
                "{path}: the compared hash did not move"
            );
        }
    }

    #[test]
    fn a_capture_with_a_zero_clock_is_refused() {
        let mut fingerprint = sample_fingerprint();
        fingerprint.devices[0].clock_khz = 0;
        assert!(fingerprint.validate().is_err());
    }
}
