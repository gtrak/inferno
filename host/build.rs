//! Build script for `inferno-host`.
//!
//! The hot path is Zig. `zig build` produces the static library
//! `libinferno_core.a` (with the CUDA cubins embedded) and this script points
//! the Rust linker at it, so `cargo build` alone rebuilds the whole engine.
//! This is the crate that links the archive; `inferno-server` depends on this
//! one and never links the Zig core directly.
//!
//! The engine C ABI (`inferno_core_init`, `inferno_core_submit`, ...) lands in
//! issue I-15. Until the archive defines those symbols the crate cannot link
//! against them, so this script reports what it found as a `cfg` and
//! `src/engine/ffi.rs` swaps in the "core ABI not linked" fallbacks. The switch
//! is derived from the archive itself, never from a hand-maintained flag: the
//! day I-15 exports the ABI the fallbacks disappear without an edit here.

use std::collections::BTreeSet;
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Optimization mode of the Zig library. The gate builds the Rust side with
/// `--release`; the core keeps its safety checks in both profiles.
const ZIG_OPTIMIZE: &str = "ReleaseSafe";

/// Every symbol of the model/sequence handle ABI (I-036, I-037) that
/// `src/engine/handles.rs` declares.
///
/// Unlike the engine ABI below, this one is not optional: the Rust handle module
/// has no fallback, so the archive must define all of it. The last three are the
/// restore point a speculative round drafts against and the diagnostic digest a
/// rollback test compares.
const HANDLE_ABI_SYMBOLS: [&str; 10] = [
    "inferno_model_open",
    "inferno_model_close",
    "inferno_seq_open",
    "inferno_seq_close",
    "inferno_seq_reset",
    "inferno_seq_step",
    "inferno_handle_counts",
    "inferno_seq_snapshot",
    "inferno_seq_restore",
    "inferno_seq_state_digest",
];

/// Every symbol of the load pipeline's seam (I-038) that `src/load/ffi.rs`
/// declares. Like the handle ABI, this one has no fallback: the load module is
/// a client of the core, so the archive must define all of it.
const LOAD_ABI_SYMBOLS: [&str; 23] = [
    "inferno_plan_rank_count",
    "inferno_plan_open",
    "inferno_plan_close",
    "inferno_plan_file_count",
    "inferno_plan_file_at",
    "inferno_plan_build",
    "inferno_plan_rank",
    "inferno_plan_totals",
    "inferno_plan_extents",
    // Pass 1b: the device session that owns the arena and executes the copy.
    "inferno_load_open",
    "inferno_load_free_vram",
    "inferno_load_arena",
    "inferno_load_extents",
    "inferno_load_witness",
    // I-091: the converted bytes' own comparison. `read_back` hands the caller
    // the device bytes a fold cannot name, and `verify_fp8` reads the whole
    // converted set back and compares it with the quantiser on every rank.
    "inferno_load_read_back",
    "inferno_dense_fp8_quantise_rows",
    "inferno_load_verify_fp8",
    "inferno_load_close",
    // The bridge (I-017c): the real checkpoint's weights opened as a model from
    // the session the load filled, and the head run over those bytes.
    "inferno_model_open_loaded",
    "inferno_model_close_loaded",
    "inferno_model_logits_loaded",
    "inferno_model_layer_probe_loaded",
    // The chunked prefill's one query: the plan's chunk bound, the KV arena's
    // context and the vocabulary, so a longer prompt is walked a chunk at a
    // time instead of sized by a literal in the host.
    "inferno_model_prefill_limits_loaded",
];

/// Every symbol of the engine C ABI that `src/engine/ffi.rs` declares.
const ENGINE_ABI_SYMBOLS: [&str; 7] = [
    "inferno_core_init",
    "inferno_core_shutdown",
    "inferno_core_version",
    "inferno_core_submit",
    "inferno_core_cancel",
    "inferno_core_set_token_cb",
    "inferno_core_metrics",
];

/// A content stamp over `core/src`, so a binary can tell whether the Zig core it
/// statically links still matches the sources beside it.
///
/// `cargo:rerun-if-changed=core/src` (emitted below) makes *cargo-driven* builds
/// correct, but nothing protects a binary that is **run directly**: three lanes
/// were lost to that — I-079 read "the tiling did not land" from a binary that
/// predated the change, I-082's audit looked dead for the same reason, and I-085
/// was opened by a `perfbench` built before I-084. So the stamp is baked into
/// the binary here and compared at startup (I-086).
fn core_stamp(core_directory: &Path) -> u64 {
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

/// Every `INFERNO_*` name the Zig core reads, with the file that reads it.
///
/// The pattern is the accessor call, not a comment or a string constant: the
/// core spells every one of these as `getenv("INFERNO_<NAME>")` or
/// `std.posix.getenv("INFERNO_<NAME>")`, and the mapped key the server sees is
/// the name below `INFERNO_` with `__` as the nesting level.
fn write_core_variables(core_directory: &Path, output_directory: &Path) {
    let mut found: BTreeSet<(String, String)> = BTreeSet::new();
    let mut pending = vec![core_directory.join("src")];
    while let Some(directory) = pending.pop() {
        let entries = std::fs::read_dir(&directory).expect("core/src is a directory");
        for entry in entries {
            let path = entry.expect("a directory entry").path();
            if path.is_dir() {
                pending.push(path);
                continue;
            }
            if path.extension().and_then(|extension| extension.to_str()) != Some("zig") {
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("a Zig source file");
            let owner = path
                .strip_prefix(core_directory)
                .expect("a path under core/")
                .display()
                .to_string();
            for name in inferno_variables(&text) {
                found.insert((name, owner.clone()));
            }
        }
    }
    assert!(
        !found.is_empty(),
        "no INFERNO_* variable was found in core/src; the scan's pattern is wrong"
    );
    let mut generated = String::from(
        "// Generated by `host/build.rs` from the `getenv` calls in `core/src`.\n         //\n         // Do not edit. Every `INFERNO_*` the Zig core reads is here with the file\n         // that reads it, so a variant cannot land in the core and be refused by\n         // the server: `config.rs` adds this list to the ones the host reads.\n\n",
    );
    generated.push_str(&format!(
        "pub const CORE_VARIABLES: [(&str, &str); {}] = [\n",
        found.len()
    ));
    for (name, owner) in &found {
        generated.push_str(&format!("    ({name:?}, {owner:?}),\n"));
    }
    generated.push_str("];\n");
    let path = output_directory.join("core_variables.rs");
    std::fs::write(&path, generated).expect("writing core_variables.rs");
    println!("cargo:rerun-if-changed={}", path.display());
}

/// The `INFERNO_*` names one Zig source file reads.
fn inferno_variables(text: &str) -> Vec<String> {
    let mut names = Vec::new();
    for rest in text.split("getenv(\"INFERNO_").skip(1) {
        let Some(end) = rest.find('"') else { continue };
        let name = &rest[..end];
        if !name.is_empty() {
            names.push(name.to_ascii_lowercase());
        }
    }
    names
}

fn main() {
    let manifest_directory =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    let core_directory = manifest_directory
        .parent()
        .expect("this crate always sits inside the workspace root")
        .join("core");
    let output_directory = PathBuf::from(env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    let zig_prefix = output_directory.join("zig");

    let status = Command::new("zig")
        .current_dir(&core_directory)
        .arg("build")
        .arg(format!("-Doptimize={ZIG_OPTIMIZE}"))
        .arg("--prefix")
        .arg(&zig_prefix)
        .status()
        .expect("failed to run `zig`; Zig 0.14.1 must be on PATH");
    assert!(
        status.success(),
        "zig build of the inference core failed with {status}"
    );

    let library = zig_prefix.join("lib").join("libinferno_core.a");
    assert!(
        library.is_file(),
        "zig build did not produce {}",
        library.display()
    );
    println!(
        "cargo:rustc-link-search=native={}",
        zig_prefix.join("lib").display()
    );
    println!("cargo:rustc-link-lib=static=inferno_core");

    // The checks below read definitions, not the archive's bytes: a name that
    // survives only as a string (or as a prefix of a longer symbol) must not
    // satisfy a linker contract. `nm` is the portable-enough source of truth;
    // see `SymbolTable` for the documented fallback.
    let symbols = SymbolTable::load(&library);

    println!("cargo::rustc-check-cfg=cfg(inferno_core_abi_absent)");
    if !defines_engine_abi(&symbols) {
        println!("cargo:rustc-cfg=inferno_core_abi_absent");
        println!(
            "cargo:warning=libinferno_core.a does not export the engine C ABI yet (issue I-15); \
             building with the not-implemented fallbacks, so only `--engine mock` will serve"
        );
    }

    assert_handle_abi(&symbols);
    assert_load_abi(&symbols);

    // **The core's `INFERNO_*` variables, derived from the core's own source.**
    // The server refuses a key nobody declared, and the keys the core reads are
    // not the server's to list: a variant that lands in `core/src` and not in
    // `host/src/config.rs` used to be refused at startup, which is the half-land
    // this removes. `core_variables.rs` is generated from the `getenv` calls
    // themselves, so the Rust side cannot fall behind the Zig side.
    write_core_variables(&core_directory, &output_directory);

    // The cubins are part of the archive, so kernel sources and the Zig build
    // graph are inputs of this crate as well.
    println!(
        "cargo:rerun-if-changed={}",
        core_directory.join("build.zig").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        core_directory.join("build.zig.zon").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        core_directory.join("src").display()
    );
    println!("cargo:rerun-if-env-changed=CUDA_HOME");

    // The stamp a directly-run binary compares against at startup (I-086).
    println!(
        "cargo:rustc-env=INFERNO_CORE_STAMP={:016x}",
        core_stamp(&core_directory)
    );
}

/// True when the archive defines every engine ABI name.
///
/// The engine ABI is still optional (issue I-15), so this chooses between the
/// real declarations and the not-implemented fallbacks; it must not mistake a
/// string in `.rodata` for a definition, or the crate would stop using the
/// fallback and then fail to link.
fn defines_engine_abi(symbols: &SymbolTable) -> bool {
    assert!(!ENGINE_ABI_SYMBOLS.is_empty());
    ENGINE_ABI_SYMBOLS
        .iter()
        .all(|symbol| symbols.defines(symbol))
}

/// Fails the build with a sentence, not a linker error, when the archive is
/// missing part of the handle ABI that `src/engine/handles.rs` links against.
///
/// One assertion per symbol: a partial export has to name the symbol that is
/// missing, because "some of the ABI is absent" is the state that can go
/// unnoticed.
fn assert_handle_abi(symbols: &SymbolTable) {
    assert!(!HANDLE_ABI_SYMBOLS.is_empty());
    for symbol in HANDLE_ABI_SYMBOLS {
        assert!(
            symbols.defines(symbol),
            "libinferno_core.a does not define the handle C ABI symbol `{symbol}`; \
             core/src/c_api.zig must `export` it"
        );
    }
}

/// Fails the build with a sentence when the archive is missing part of the
/// load ABI that `src/load/ffi.rs` links against.
fn assert_load_abi(symbols: &SymbolTable) {
    assert!(!LOAD_ABI_SYMBOLS.is_empty());
    for symbol in LOAD_ABI_SYMBOLS {
        assert!(
            symbols.defines(symbol),
            "libinferno_core.a does not define the load C ABI symbol `{symbol}`; \
             core/src/weights/load_api.zig must `pub export` it"
        );
    }
}

/// The archive's defined symbol names, with a documented weaker fallback.
///
/// The primary path runs `nm -g --defined-only` and keeps the *text* symbols
/// only. That answers the question the linker will ask: is this name defined
/// as a function? A byte scan of the archive cannot tell a definition from a
/// string literal or from a longer symbol with the name as its prefix, so it
/// can only false-pass.
///
/// The fallback is for a machine without GNU `nm` (or with an `nm` that does
/// not understand Zig's archive format): it scans the archive bytes, which is
/// what this script used to do unconditionally. It cannot false-fail, but a
/// machine on that path gets the old false-pass risk back, so it prints a
/// warning naming the limitation.
struct SymbolTable {
    /// `Some` when `nm` answered: exactly the global text symbols it defined.
    defined: Option<BTreeSet<String>>,
    /// The archive bytes; read only when the fallback is in use.
    archive: Vec<u8>,
}

impl SymbolTable {
    /// Reads the definitions in `archive`.
    fn load(archive: &Path) -> SymbolTable {
        assert!(!archive.as_os_str().is_empty());
        if let Some(defined) = defined_symbols(archive) {
            SymbolTable {
                defined: Some(defined),
                archive: Vec::new(),
            }
        } else {
            println!(
                "cargo:warning=`nm -g --defined-only` is unavailable; checking ABI symbols by \
                 scanning the archive bytes. That cannot false-fail but can false-pass when a \
                 name appears without a definition, so install binutils for a strict check"
            );
            SymbolTable {
                defined: None,
                archive: std::fs::read(archive).expect("the Zig static library is readable"),
            }
        }
    }

    /// True when `symbol` is defined in the archive.
    fn defines(&self, symbol: &str) -> bool {
        assert!(!symbol.is_empty());
        match &self.defined {
            Some(defined) => defined.contains(symbol),
            None => contains(&self.archive, symbol.as_bytes()),
        }
    }
}

/// Every defined global text symbol `nm` reports for `archive`, or `None` when
/// `nm` cannot be run or does not understand the archive.
///
/// `nm -g --defined-only` prints one `<address> <type> <name>` line per
/// definition and omits undefined references. The `T` filter keeps the check to
/// functions: a data object with a function's name would satisfy the linker but
/// not a call. Symbol names are compared exactly (`BTreeSet` lookup), never by
/// substring.
fn defined_symbols(archive: &Path) -> Option<BTreeSet<String>> {
    assert!(!archive.as_os_str().is_empty());
    let output = Command::new("nm")
        .arg("-g")
        .arg("--defined-only")
        .arg(archive)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let mut defined = BTreeSet::new();
    for line in text.lines() {
        // Archive member headers (`/path/member.o:`) and blank lines have no
        // symbol fields; skipping them without an assertion also tolerates any
        // future `nm` decoration that does not look like a symbol line.
        let mut fields = line.split_whitespace();
        let (Some(address), Some(kind), Some(name)) = (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        if !address
            .chars()
            .all(|character| character.is_ascii_hexdigit())
        {
            continue;
        }
        if kind == "T" {
            defined.insert(name.to_owned());
        }
    }
    Some(defined)
}

/// Reports whether `haystack` contains `needle`.
///
/// Only the fallback path uses this; the primary `nm` path compares exact
/// symbol names and never scans bytes.
fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    assert!(!needle.is_empty());
    if needle.len() > haystack.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}
