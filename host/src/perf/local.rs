//! The real machine: git revisions, `/proc`, and `nvidia-smi`.
//!
//! Everything here is a probe, not a decision. It reads the state the
//! fingerprint and the watchdog compare; it never allocates GPU memory and it
//! never runs a kernel. `nvidia-smi` is a management query, not a compute job.
//!
//! The four-GPU expectation is deliberate on this machine: a plan that names
//! four ranks cannot be measured on three visible devices. A missing card is a
//! capture error, never a silently smaller fingerprint.

use std::path::{Path, PathBuf};
use std::process::Command;

use super::fingerprint::{
    DeviceFingerprint, Fingerprint, GitFingerprint, LoadAverage, TenantFingerprint,
};
use super::harness::{EnvironmentProbe, MemoryProbe};
use super::watchdog::{DeviceMemory, MemoryUsage};

/// The number of GPUs this machine has and the harness requires.
pub const REQUIRED_DEVICES: usize = 4;

/// A local probe rooted at the workspace.
#[derive(Debug, Clone)]
pub struct LocalEnvironment {
    root: PathBuf,
    self_pid: u32,
}

impl LocalEnvironment {
    /// Discovers the workspace from the current directory.
    pub fn discover() -> Result<LocalEnvironment, String> {
        let cwd = std::env::current_dir()
            .map_err(|error| format!("cannot read the current directory: {error}"))?;
        let root = discover_root(&cwd).ok_or_else(|| {
            format!(
                "cannot find the workspace root above {}: expected Cargo.toml, core/ and host/",
                cwd.display()
            )
        })?;
        Ok(LocalEnvironment::new(root))
    }

    /// A probe rooted at `root`.
    pub fn new(root: impl Into<PathBuf>) -> LocalEnvironment {
        LocalEnvironment {
            root: root.into(),
            self_pid: std::process::id(),
        }
    }

    /// The workspace root.
    pub fn root(&self) -> &Path {
        &self.root
    }
}

impl EnvironmentProbe for LocalEnvironment {
    fn git(&self) -> Result<GitFingerprint, String> {
        Ok(GitFingerprint {
            head: git_revision(&self.root, "HEAD")?,
            engine: git_revision(&self.root, "HEAD:core")?,
            host: git_revision(&self.root, "HEAD:host")?,
        })
    }

    fn capture(&self) -> Result<Fingerprint, String> {
        let git = self.git()?;
        let load_average = read_load_average()?;
        let devices = read_devices(self.self_pid)?;
        if devices.len() != REQUIRED_DEVICES {
            return Err(format!(
                "expected {REQUIRED_DEVICES} GPUs, nvidia-smi reports {}",
                devices.len()
            ));
        }
        let fingerprint = Fingerprint {
            git,
            engine_version: crate::engine::probe::version(),
            load_average,
            devices,
        };
        fingerprint.validate()?;
        Ok(fingerprint)
    }
}

impl MemoryProbe for LocalEnvironment {
    fn sample(&self) -> Result<MemoryUsage, String> {
        let rss_bytes = read_rss_bytes()?;
        let output = run_nvidia_smi(&[
            "--query-gpu=index,memory.used",
            "--format=csv,noheader,nounits",
        ])?;
        let mut devices = Vec::new();
        for line in output.lines().filter(|line| !line.trim().is_empty()) {
            let (index, used) = parse_memory_line(line)?;
            devices.push(DeviceMemory {
                index,
                used_bytes: used,
            });
        }
        devices.sort_by_key(|device| device.index);
        Ok(MemoryUsage { rss_bytes, devices })
    }
}

/// Walks up from `start` to the first directory that has the two crate
/// directories and a workspace manifest.
pub fn discover_root(start: &Path) -> Option<PathBuf> {
    for candidate in start.ancestors() {
        if candidate.join("Cargo.toml").is_file()
            && candidate.join("core").is_dir()
            && candidate.join("host").is_dir()
        {
            return Some(candidate.to_path_buf());
        }
    }
    None
}

/// One `git rev-parse` value.
fn git_revision(root: &Path, spec: &str) -> Result<String, String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["rev-parse", spec])
        .output()
        .map_err(|error| format!("cannot run git rev-parse {spec}: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "git rev-parse {spec} failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let revision = String::from_utf8(output.stdout)
        .map_err(|error| format!("git rev-parse {spec} is not UTF-8: {error}"))?
        .trim()
        .to_owned();
    if revision.is_empty() {
        return Err(format!("git rev-parse {spec} returned nothing"));
    }
    Ok(revision)
}

/// The kernel's three load-average windows.
fn read_load_average() -> Result<LoadAverage, String> {
    let text = std::fs::read_to_string("/proc/loadavg")
        .map_err(|error| format!("cannot read /proc/loadavg: {error}"))?;
    parse_load_average(&text)
}

/// Parses `/proc/loadavg`'s first three fields.
fn parse_load_average(text: &str) -> Result<LoadAverage, String> {
    let mut fields = text.split_whitespace();
    let mut next = |name: &str| -> Result<f64, String> {
        let field = fields
            .next()
            .ok_or_else(|| format!("/proc/loadavg has no {name} value"))?;
        let value: f64 = field
            .parse()
            .map_err(|error| format!("/proc/loadavg {name} is not a number: {error}"))?;
        if !value.is_finite() || value < 0.0 {
            return Err(format!("/proc/loadavg {name} is not a load: {value}"));
        }
        Ok(value)
    };
    Ok(LoadAverage {
        one: next("one-minute")?,
        five: next("five-minute")?,
        fifteen: next("fifteen-minute")?,
    })
}

/// The harness process's resident set size.
fn read_rss_bytes() -> Result<u64, String> {
    let status = std::fs::read_to_string("/proc/self/status")
        .map_err(|error| format!("cannot read /proc/self/status: {error}"))?;
    parse_rss_bytes(&status)
}

/// Parses the `VmRSS:` line of `/proc/self/status`.
fn parse_rss_bytes(status: &str) -> Result<u64, String> {
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kib: u64 = rest
                .split_whitespace()
                .next()
                .ok_or("VmRSS has no value")?
                .parse()
                .map_err(|error| format!("VmRSS is not a number: {error}"))?;
            return kib
                .checked_mul(1024)
                .ok_or_else(|| "VmRSS overflows u64 bytes".to_owned());
        }
    }
    Err("/proc/self/status has no VmRSS line".to_owned())
}

/// Runs one `nvidia-smi` query.
fn run_nvidia_smi(arguments: &[&str]) -> Result<String, String> {
    let output = Command::new("nvidia-smi")
        .args(arguments)
        .output()
        .map_err(|error| format!("cannot run nvidia-smi: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "nvidia-smi {} failed: {}",
            arguments.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    String::from_utf8(output.stdout)
        .map_err(|error| format!("nvidia-smi output is not UTF-8: {error}"))
}

/// Reads every GPU and every foreign compute app.
fn read_devices(self_pid: u32) -> Result<Vec<DeviceFingerprint>, String> {
    let output = run_nvidia_smi(&[
        "--query-gpu=index,uuid,name,clocks.current.graphics,clocks.current.memory,clocks_throttle_reasons.active,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ])?;
    let mut devices = Vec::new();
    for line in output.lines().filter(|line| !line.trim().is_empty()) {
        devices.push(parse_gpu_line(line)?);
    }

    let applications = run_nvidia_smi(&[
        "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ])?;
    for line in applications.lines().filter(|line| !line.trim().is_empty()) {
        let Some((uuid, tenant)) = parse_tenant_line(line, self_pid)? else {
            continue;
        };
        let device = devices
            .iter_mut()
            .find(|device| device.uuid == uuid)
            .ok_or_else(|| format!("compute app names unknown GPU {uuid}"))?;
        device.tenants.push(tenant);
    }

    devices.sort_by_key(|device| device.index);
    for device in &mut devices {
        device.tenants.sort_by(|first, second| {
            (first.pid, &first.process_name).cmp(&(second.pid, &second.process_name))
        });
    }
    Ok(devices)
}

/// Parses one `--query-gpu` CSV line. Clocks are MHz on the command line and
/// kHz in the fingerprint; memory is MiB on the command line and bytes in the
/// fingerprint.
fn parse_gpu_line(line: &str) -> Result<DeviceFingerprint, String> {
    let fields: Vec<&str> = line.split(',').map(str::trim).collect();
    if fields.len() != 8 {
        return Err(format!(
            "GPU line has {} fields, expected 8: {line}",
            fields.len()
        ));
    }
    let index = parse_u32(fields[0], "GPU index")?;
    let clock_khz = mhz_to_khz(fields[3])?;
    let memory_clock_khz = mhz_to_khz(fields[4])?;
    let throttle_reasons = parse_hex_u64(fields[5], "clocks_throttle_reasons.active")?;
    let memory_used_bytes = mib_to_bytes(fields[6], "memory.used")?;
    let memory_total_bytes = mib_to_bytes(fields[7], "memory.total")?;
    Ok(DeviceFingerprint {
        index,
        uuid: fields[1].to_owned(),
        name: fields[2].to_owned(),
        clock_khz,
        memory_clock_khz,
        throttle_reasons,
        memory_used_bytes,
        memory_total_bytes,
        tenants: Vec::new(),
    })
}

/// Parses one `--query-compute-apps` line. The harness's own process is
/// excluded; every returned tenant is foreign.
fn parse_tenant_line(
    line: &str,
    self_pid: u32,
) -> Result<Option<(String, TenantFingerprint)>, String> {
    let (uuid, rest) = line
        .split_once(',')
        .ok_or_else(|| format!("compute-app line has no GPU UUID: {line}"))?;
    let (pid_text, rest) = rest
        .split_once(',')
        .ok_or_else(|| format!("compute-app line has no PID: {line}"))?;
    let (name, used_text) = rest
        .rsplit_once(',')
        .ok_or_else(|| format!("compute-app line has no memory value: {line}"))?;
    let pid = pid_text.trim().parse::<u32>().unwrap_or(0);
    if pid != 0 && pid == self_pid {
        return Ok(None);
    }
    if pid == 0 && name.trim().starts_with("nvidia-smi") {
        return Ok(None);
    }
    let used_memory_bytes = mib_to_bytes(used_text.trim(), "compute-app memory")?;
    Ok(Some((
        uuid.trim().to_owned(),
        TenantFingerprint {
            pid,
            process_name: name.trim().to_owned(),
            used_memory_bytes,
        },
    )))
}

/// One `--query-gpu=index,memory.used` line.
fn parse_memory_line(line: &str) -> Result<(u32, u64), String> {
    let (index, used) = line
        .split_once(',')
        .ok_or_else(|| format!("memory line has no separator: {line}"))?;
    Ok((
        parse_u32(index.trim(), "GPU index")?,
        mib_to_bytes(used.trim(), "memory.used")?,
    ))
}

/// A tiny integer field.
fn parse_u32(text: &str, field: &str) -> Result<u32, String> {
    text.parse()
        .map_err(|error| format!("{field} is not an integer ({text}): {error}"))
}

/// A `0x`-prefixed driver bitmask.
fn parse_hex_u64(text: &str, field: &str) -> Result<u64, String> {
    let digits = text
        .strip_prefix("0x")
        .or_else(|| text.strip_prefix("0X"))
        .unwrap_or(text);
    u64::from_str_radix(digits, 16).map_err(|error| format!("{field} is not hex ({text}): {error}"))
}

/// A clock in MHz (possibly fractional) to kHz.
fn mhz_to_khz(text: &str) -> Result<u64, String> {
    let mhz: f64 = text
        .parse()
        .map_err(|error| format!("clock is not a number ({text}): {error}"))?;
    if !mhz.is_finite() || mhz <= 0.0 {
        return Err(format!("clock is not positive: {text}"));
    }
    Ok((mhz * 1000.0).round() as u64)
}

/// A memory value in MiB to bytes.
fn mib_to_bytes(text: &str, field: &str) -> Result<u64, String> {
    let mib: u64 = text
        .parse()
        .map_err(|error| format!("{field} is not an integer in MiB ({text}): {error}"))?;
    mib.checked_mul(1024 * 1024)
        .ok_or_else(|| format!("{field} overflows u64 bytes: {text}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perf::test_support::TempDirectory;

    #[test]
    fn the_workspace_root_is_found_by_walking_up() {
        let directory = TempDirectory::new("root");
        let root = directory.path();
        std::fs::create_dir_all(root.join("core")).expect("core");
        std::fs::create_dir_all(root.join("host")).expect("host");
        std::fs::write(root.join("Cargo.toml"), "[workspace]\n").expect("manifest");
        let nested = root.join("host").join("src").join("bin");
        std::fs::create_dir_all(&nested).expect("nested");
        assert_eq!(Some(root.to_path_buf()), discover_root(&nested));
    }

    #[test]
    fn a_gpu_line_becomes_khz_and_bytes() {
        let device = parse_gpu_line(
            "2, GPU-abc, NVIDIA GeForce RTX 5060 Ti, 2602, 15501, 0x0000000000000004, 13, 15878",
        )
        .expect("the line parses");
        assert_eq!(2, device.index);
        assert_eq!("GPU-abc", device.uuid);
        assert_eq!(2_602_000, device.clock_khz);
        assert_eq!(15_501_000, device.memory_clock_khz);
        assert_eq!(4, device.throttle_reasons);
        assert_eq!(13 * 1024 * 1024, device.memory_used_bytes);
        assert_eq!(15878 * 1024 * 1024, device.memory_total_bytes);
        assert!(device.tenants.is_empty());
    }

    #[test]
    fn the_harness_process_is_not_a_foreign_tenant() {
        let line = "GPU-abc, 4242, python3, 100";
        assert!(parse_tenant_line(line, 4242).expect("parses").is_none());
        let (uuid, tenant) = parse_tenant_line(line, 1)
            .expect("parses")
            .expect("another process is foreign");
        assert_eq!("GPU-abc", uuid);
        assert_eq!(4242, tenant.pid);
        assert_eq!("python3", tenant.process_name);
        assert_eq!(100 * 1024 * 1024, tenant.used_memory_bytes);
    }

    #[test]
    fn the_load_average_is_three_finite_numbers() {
        let load = parse_load_average("0.15 0.10 0.05 1/234 5678\n").expect("parses");
        assert_eq!(0.15, load.one);
        assert_eq!(0.10, load.five);
        assert_eq!(0.05, load.fifteen);
    }

    #[test]
    fn the_rss_line_is_kibibytes() {
        let status = "Name:\tinferno\nVmRSS:\t  4096 kB\n";
        assert_eq!(4096 * 1024, parse_rss_bytes(status).expect("parses"));
    }
}
