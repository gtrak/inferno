//! Guards for the `[profile.test]` settings.
//!
//! `Cargo.toml` sets `[profile.test] debug = 0` because test binaries were 108 MB
//! and cost ~54 s each to link, which made `cargo test --workspace` a multi-minute
//! wall-clock tax on every verification. `debug = 0` removes debuginfo only: the
//! test profile keeps `opt-level = 0`, and assertions and overflow checks follow
//! from that, not from debuginfo.
//!
//! That reasoning is the kind that quietly stops being true: someone later adds
//! `opt-level = 2` for speed and both checks disappear without a word. These tests
//! make the loss loud instead of silent.

/// A debug build must keep `debug_assert!`. Everything in this tree that uses it
/// is a cheap invariant, and an invariant that vanishes in the suite's own build is
/// the silence-as-pass class.
#[test]
fn the_test_profile_keeps_debug_assertions() {
    assert!(
        cfg!(debug_assertions),
        "the test profile lost debug_assertions: check [profile.test] in Cargo.toml"
    );
}

/// A debug build must keep overflow checks, so an arithmetic bug panics at its
/// source instead of wrapping into a plausible wrong number.
///
/// The maximum is passed through `black_box` so the addition is a runtime operation:
/// written as `u8::MAX + 1` directly, rustc's `arithmetic_overflow` lint rejects the
/// file at compile time and the check being *tested* never runs.
#[test]
fn the_test_profile_keeps_overflow_checks() {
    let overflowed = std::panic::catch_unwind(|| {
        let maximum: u8 = std::hint::black_box(u8::MAX);
        std::hint::black_box(maximum + 1)
    });
    assert!(
        overflowed.is_err(),
        "the test profile lost overflow checks: check [profile.test] in Cargo.toml"
    );
}
