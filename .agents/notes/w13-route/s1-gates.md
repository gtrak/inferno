# W13-ROUTE S1 (stage A1) — gate record

Lane slot-16, branch `lane/w13-route-4x`, tree `77f3114` (+ the two test call
site fixes below). One `tools/gpu-lock.sh` acquisition, 2026-12-19 03:47–04:01
(`/tmp/w13-route/batch-outer.log`).

## Gate results

| gate | result |
|---|---|
| `zig build` (core, ReleaseSafe) under the lock | ok (exit 0) |
| `zig build test-moe` (device 0) | **exit 0** — the four `moe_route_resolve` tests in `kernels.moe.` pass, plus the router / grouped-GEMM suites |
| `cargo build --release --bin perfbench` | ok (exit 0) |
| **64-step decode burst ×3** (fresh process each, `INFERNO_DECODE_IDS=1`, 6 samples + 1 warm-up) | median **1,278.016 / 1,278.556 / 1,278.497 ms** per 64 steps (p10/p90 1,277.308/1,279.105, 1,277.575/1,278.828, 1,278.031/1,279.862) = **19.969 / 19.977 / 19.977 ms/token**, i.e. **19.97 ms/token** |
| **prefill digest ×2** (`real_determinism`, 16,384 tokens) | **PASS — `ROW-DIGEST 0fbd2d6b82aea526`** on both forwards (55.475 s, 44.826 s), device top-1 279, 0 of 248,320 logits differ; `test result: ok. 1 passed` |
| `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo build --workspace --release` | ok |
| `tools/lane-gate.sh` (fast) | **FAILED** on the quad-rank group — see below |

## The A1 wall read

**19.97 ms/token (1,278.0–1,278.6 ms / 64 steps), no same-session control;
neutral as predicted.** A1 keeps the one host barrier per layer (that is what
A2 removes), so `moe_route_resolve` and the device directory are not expected
to move the wall yet. The batch had no control burst on the same lock, so this
is a level read (within the ledger's 19.94–20.10 ms/token band), not a paired Δ.

## Lane-gate failure and the fix

`tools/lane-gate.sh` reached 28/32 build steps (291/296 tests passed, 5 skipped)
and failed on `zig build test-multi-ranks` — test-code compile errors only:

```
src/kernels/gdn.zig:3603:13: error: expected 7 argument(s), found 6
src/model/glue.zig:2146:9: error: expected 12 argument(s), found 11
```

The two test call sites — `decodeRowsTestRun`'s `launchDecodeRows` call
(`core/src/kernels/gdn.zig:3603`) and the `the row-batched decode prologue is
bit-identical to one launch a row` test's `launchGdnDecodePrologueRows` call
(`core/src/model/glue.zig:2146`) — were missing the per-row shadow argument
(`RowStateShadow` / `RowShadow`) that the production signatures carry (MTP-3).
Both predate S1 and are the same two sites W12-BUYBACK fixed on main at
`7d9b27d`. Fixed by passing the default inactive shadow `.{}` at both test call
sites; no production code changed.

Verification (compile only, no GPU): the same `zig test` invocation the build
runner issued, with `--test-no-exec`, exits **0**; `zig fmt --check
core/src/kernels/gdn.zig core/src/model/glue.zig` exits **0**.

## Provenance

| item | source |
|---|---|
| batch outer log (timestamps, step exits) | `/tmp/w13-route/batch-outer.log` |
| decode bursts | `/tmp/w13-route/decode-{1,2,3}.log` |
| digest ×2 | `/tmp/w13-route/det.log` |
| MoE shard | `/tmp/w13-route/test-moe.log` |
| lane gate | `/tmp/w13-route/lane-gate.log` |
| compile-only after the fix | `/tmp/w13-route/compile-only.log` |
