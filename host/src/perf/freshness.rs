//! Whether the binary still matches the Zig core it statically links (I-086).
//!
//! `build.rs` bakes a content stamp of `core/src` into the binary as
//! `INFERNO_CORE_STAMP` and asks cargo to rerun when those sources change, which
//! keeps a **cargo-driven** build honest. Nothing protects a binary that is run
//! directly, and three lanes were lost that way: I-079 read "the tiling did not
//! land" from a binary that predated the change, I-082's audit looked dead for
//! the same reason, and I-085 was opened by a `perfbench` built before I-084.
//!
//! So the check is a **refusal**, not a warning: a measurement from a stale
//! binary is a wrong number, and a wrong number that looks right costs more than
//! a failed run.

use std::path::{Path, PathBuf};

/// The stamp `build.rs` baked in.
pub const BUILT_STAMP: &str = env!("INFERNO_CORE_STAMP");

/// Escape hatch for a deliberate run against a stale binary (never for a number
/// that will be reported).
pub const ALLOW_STALE_VARIABLE: &str = "INFERNO_ALLOW_STALE";

/// A content stamp over `core/src`, computed exactly as `build.rs` does.
pub fn core_stamp(core_directory: &Path) -> u64 {
    fn walk(directory: &Path, hash: &mut u64) {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(directory)
            .expect("the core source directory is readable")
            .map(|entry| entry.expect("a readable entry").path())
            .collect();
        entries.sort();
        for path in entries {
            if path.is_dir() {
                walk(&path, hash);
            } else {
                let bytes = std::fs::read(&path).expect("a readable core source file");
                for byte in &bytes {
                    *hash = (*hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3);
                }
                for byte in path.to_string_lossy().bytes() {
                    *hash = (*hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
                }
            }
        }
    }

    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    walk(&core_directory.join("src"), &mut hash);
    hash
}

/// The core directory as this crate sees it.
pub fn core_directory() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("this crate always sits inside the workspace root")
        .join("core")
}

/// `Err(stale)` when the sources beside this binary no longer match it.
pub fn check() -> Result<(), String> {
    if std::env::var(ALLOW_STALE_VARIABLE).as_deref() == Ok("1") {
        return Ok(());
    }
    let current = core_stamp(&core_directory());
    let built = u64::from_str_radix(BUILT_STAMP, 16).expect("build.rs wrote a hex stamp");
    if current == built {
        Ok(())
    } else {
        Err(format!(
            "stale-binary: this binary was built from core stamp {built:016x}, but core/src is now \
             {current:016x}. Rebuild (`cargo build --release`) before measuring; a number from a \
             stale binary is a wrong number. Set {ALLOW_STALE_VARIABLE}=1 only to run code you are \
             not measuring."
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stamp_is_stable_and_matches_the_baked_one() {
        let first = core_stamp(&core_directory());
        let second = core_stamp(&core_directory());
        assert_eq!(first, second, "the stamp must not depend on walk order");
        assert_eq!(
            format!("{first:016x}"),
            BUILT_STAMP,
            "the baked stamp must match the sources beside this binary; if this fails the \
             binary is stale, which is exactly what I-086 exists to catch"
        );
    }
}
