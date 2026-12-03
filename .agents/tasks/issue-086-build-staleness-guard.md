# I-086 — a stale binary has now cost three lanes; make staleness impossible to miss

## The incidents
1. **I-079 stage A**: `perfbench` is a Rust binary that **statically links the Zig core**. A run before the rebuild read `moe lap 7,987,679 µs` and I
   concluded "the tiling did not land" — it had never run.
2. **I-082**: the audit looked dead because the harness killed the run before the dump, and the binary under test predated the fix.
3. **I-085**: the 32,768 `StateArenaFull` that opened the whole issue came from a `perfbench` built **before I-084 was merged** — its reservation
   (1,900,720,128 B) is byte-for-byte the **pre-I-084 formula**. On current main the same context carves exactly.

Three lanes, three wrong conclusions, all from the same mechanism: **a build artifact older than the source it is supposed to represent**, in a repo where
one language's binary statically embeds the other language's code.

## Scope
1. **Detect it, loudly.** A stale artifact must refuse to run, or must say so in its first line. Options, cheapest first:
   - the harness prints the **core's build stamp** (a comptime hash/commit + timestamp) and the **binary's own** build time, and refuses when the core
     sources are newer than the binary;
   - a `--require-fresh` default in `perfbench` that compares the newest mtime under `core/src` against the binary's mtime and exits with a named
     refusal (`stale-binary`) rather than measuring;
   - the ledger records the core stamp per run, so a later reader can tell which tree produced a number.
2. **Make the common path correct**: whatever the mechanism, `cargo build --release` + `perfbench` must produce a run whose recorded stamp matches the
   tree, without a human remembering anything.
3. **Prove it non-vacuously**: touch a core source, run `perfbench` without rebuilding, and show the refusal (paste); rebuild and show it run.

## Acceptance
1. The mechanism, its refusal code, and the proof above.
2. The ledger (or the run's first line) carries the stamp, and a test asserts it is present and matches.
3. Both gates; no engine numerics change.
4. A note in `.agents/run-log.md` listing the three incidents this prevents.

## Do not
Do not silence the check to make a run pass, and do not make it a warning that scrolls — this trap has produced three wrong conclusions and a false
revert; it earns a refusal.
