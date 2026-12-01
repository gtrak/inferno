//! One exclusive GPU lock, held for the whole of a GPU-touching run.
//!
//! The campaign's rule is one GPU job at a time. A convention did not hold;
//! several lanes overlapped by accident. This is the mechanism: every run takes
//! a single non-blocking exclusive `flock` on `.agents/perf/gpu.lock`, and a
//! second holder is refused with the named code [`LOCK_REFUSAL_CODE`]. It never
//! waits, because a queue that silently blocks looks like a slow run.

use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};

/// The named refusal a second holder gets.
pub const LOCK_REFUSAL_CODE: &str = "gpu-busy";

/// Why the GPU lock could not be taken.
#[derive(Debug, thiserror::Error)]
pub enum LockError {
    /// Another process (or another open file description) holds the lock.
    #[error("GPU lock is already held ({code}): {path}")]
    Held {
        /// The named refusal code, [`LOCK_REFUSAL_CODE`].
        code: &'static str,
        /// The lock file.
        path: PathBuf,
    },
    /// The lock file could not be created or opened.
    #[error("cannot open the GPU lock {path}: {source}")]
    Io {
        /// The lock file.
        path: PathBuf,
        /// The OS error.
        source: io::Error,
    },
}

/// The held lock. Dropping it releases the lock by closing the descriptor, with
/// an explicit `LOCK_UN` first so the release is immediate.
#[derive(Debug)]
pub struct GpuLock {
    file: File,
    path: PathBuf,
}

impl GpuLock {
    /// Takes the one exclusive lock without waiting.
    pub fn acquire(path: impl AsRef<Path>) -> Result<GpuLock, LockError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|source| LockError::Io {
                path: path.clone(),
                source,
            })?;
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|source| LockError::Io {
                path: path.clone(),
                source,
            })?;

        // SAFETY: `file` owns a valid descriptor for the duration of the call.
        let result = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if result != 0 {
            let source = io::Error::last_os_error();
            if source.raw_os_error() == Some(libc::EWOULDBLOCK) {
                return Err(LockError::Held {
                    code: LOCK_REFUSAL_CODE,
                    path,
                });
            }
            return Err(LockError::Io { path, source });
        }
        Ok(GpuLock { file, path })
    }

    /// The lock file this handle holds.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for GpuLock {
    fn drop(&mut self) {
        // SAFETY: the descriptor is still open and exclusively locked by us.
        let _ = unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_UN) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perf::test_support::TempDirectory;

    #[test]
    fn the_lock_refuses_a_second_open_description() {
        let directory = TempDirectory::new("lock");
        let path = directory.path().join("gpu.lock");

        let first = GpuLock::acquire(&path).expect("the first holder takes the lock");
        match GpuLock::acquire(&path) {
            Err(LockError::Held { code, .. }) => assert_eq!(LOCK_REFUSAL_CODE, code),
            other => panic!("a second holder must be refused, got {other:?}"),
        }
        drop(first);
        GpuLock::acquire(&path).expect("the lock is free again after the holder drops it");
    }
}
