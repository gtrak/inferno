//! The CPU thread pool the vision encode runs on.
//!
//! One pool per tower, shared with nothing else: the spec's "a worker pool
//! shared with nothing else — the GPU ranks are separate threads". Its size is
//! `vision_threads`, whose default is `nproc - 1` so the encode leaves a core
//! for the request path (23 threads on this 24-thread box).

use rayon::ThreadPool;
use rayon::ThreadPoolBuilder;

use crate::vision::VisionError;

/// Default worker threads: every logical CPU but one, at least one.
pub fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(1).max(1))
        .unwrap_or(1)
}

/// Builds a dedicated pool of `threads` workers (0 means [`default_threads`]).
pub fn build(threads: usize) -> Result<ThreadPool, VisionError> {
    let threads = if threads == 0 {
        default_threads()
    } else {
        threads
    };
    ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|index| format!("vision-{index}"))
        .build()
        .map_err(|error| VisionError::Checkpoint(format!("the vision thread pool: {error}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pool_runs_work_on_its_own_threads() {
        let pool = build(2).expect("two threads");
        let names: Vec<String> = pool.install(|| {
            (0..8)
                .map(|_| std::thread::current().name().unwrap_or("").to_owned())
                .collect()
        });
        assert!(
            names.iter().all(|name| name.starts_with("vision-")),
            "{names:?}"
        );
    }

    #[test]
    fn the_default_leaves_a_core_for_the_request_path() {
        let total = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let default = default_threads();
        if total > 1 {
            assert_eq!(default, total - 1);
        } else {
            assert_eq!(default, 1);
        }
    }
}
