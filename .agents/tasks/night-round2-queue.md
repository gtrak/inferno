# Night round 2 — the performance queue (2026-12-07)

Directive from the user before bed: **chase performance, whatever it takes.**
No quality default flips without a KLD arm; nothing commits without a measured wall and a `tier FULL` gate.

Base: `main` = `bc6b874`. Shipped default **46,357.701 ms / 11.318 ms/token / 88.35 t/s, KLD 0.05457**
(int8 dense). The e4m3 tree (43,085.280 / 95.06) is not the baseline.

## Correction that reframes the board (lane B, 2026-12-07)

**The 19,221 ms device board in `regime-change.md` is the e4m3 board and HEAD no longer runs it.**
`INFERNO_DENSE_INT8` defaults ON (`dense_int8.zig:98,114-121`) and wins the one whitelist
(`shard.zig:718-724`), so no dense tensor carries `.fp8`, `projectBlock`'s `.e4m3` branch
(`exec.zig:7887`) is never taken, and **`gemv_fp8_rows_tiled_f32x` launches zero times** on the
shipped default. The live family at those shapes is `gemv_q8_rows_tiled_f32x` — six FFMA int8 entry
points with **no tensor-core arm** (`exec.zig:6986`), i.e. `issue-147` — lane DV's work.

Consequences carried forward:
- The f32x→HMMA row is **withdrawn**: `gemv_fp8_rows_hmma_f32x` already exists (`gemv.cu:1594/1733`),
  is wired (`gemv.zig:1256` → `exec.zig:7045`) and oracle-gated, and was delivered at stage 98 at
  **4.28×** (4,528.66 → 1,057.15 ms). It sits **default-off on a quality decision** — stage 101d
  long-context KL **3.2295e-1 vs 2.9998e-1 (+7.7 %)** for 8.0 % speed, measured twice, spread 0.
  That flip is the orchestrator's to price, not a lane's to take.
- **Every per-family ms figure quoted from here must be re-derived on the shipped default** by a
  kernel audit (`INFERNO_KERNEL_AUDIT=1`, chunk 4,096 pinned, ids `925e9008f57ca325`). Lanes C, DV
  and the route-wait lane all start there.

## LANDED on main

**`477a382` — hyper connections become a real GEMM.** 5,058 -> 1,156 ms a chunk (4.38x);
wall **46,357.701 -> 42,364.104 ms (11.318 -> 10.343 ms/token, 88.36 -> 96.69 t/s), -8.61 %**.
Oracle 5.124e-7 rel rms, 12x inside the 1e-5 gate. `tier FULL` green except `real_logits`,
which fails identically on unmodified main on this box (pre-existing).

Two side-fixes it carried: the `hg_tile_k` 128 straddle (out-of-bounds staging against
`hc_lowrank` 320) and the two-tile dispatch rule for the tensor-core form, because its 8.5e-7
drift flips a sub-noise top-1 in `real_decode`'s chunk-vs-step invariance at 16 tokens.

## Measured so far tonight (all numbers measured, none projected)

| item | result | state |
|---|---|---|
| **int8 prefill arm-32 KLD** | **0.05604 vs bar 0.05568 — 0.00036 outside**; top-1 92.19 % vs 92.26 %; ln(PPL/base) 0.00222 vs 0.00491 | **does not ship** |
| arm-16 KLD (activation grid halved) | running; lane A predicts **0.05550-0.05566** (inside by ~0.0002, a hair) from the same-seeded W4A8 error 9.3e-3 -> 7.387e-3 | decides the 2.19x |
| **hyper MMA form** (hi/lo split both phases) | **18.59 ms/launch, 2.91 TFLOP/s, 2.80x tiled, 1.80x FFMA**; rel rms 5.12e-7, 12x inside the 1e-5 gate, 12/12 hyper tests; chunk 5,058 -> **1,803 ms** | patch ready, wall queued |
| hyper FFMA GEMM (interim, banked) | bit-identical (0 of 10.5M), 33.19 ms/launch, 1.61x, chunk -> 3,220 ms | selectable A/B arm |
| **int8 dense inline MMA** | **bit-identical, deviation exactly 0.0** (0/40,960; 0/181,760; 0/17,664); 10.15-10.49 TFLOP/s, **6.0-7.2x** the FFMA tile | patch ready, wall queued |
| int8 dense **staged** MMA (Q8_1 plane) | 30.6-31.6 TFLOP/s, **3.0x the inline tile**, 112-114 % of the expert path; arena +2,949,120 B | **arm only, default off: Q8_1 activations are the term that put arm-32 outside the bar. Owes a KLD before it can default** |
| grouped expert launch | call site + switch + kernels written, **no oracle test** | oracle owed |
| gdn_prefill | SIMULATION FAIL, parked | parked |




## The correctness find that reframes the int8-prefill arm (lanes B + A, 07:40-08:15)

**The shipped `expert_int8_mma_gate_up` is wrong for `rows > 64`, and the arm we were about to ship runs it that way.**

- `expert_int8_mma.cu:323`: with `destination_rows == nullptr` the store used **tile-local** rows into an
  **unoffset** `out`, while `launchGateUp` sets `grid.x = rowTiles(rows)`. Correct only for `rows <= 64`.
- `rows` is not capped: `planRoutedPairs` counts every pair of the chunk (`exec.zig:5101`) and reaches the
  launch unmodified (`exec.zig:6177`), so a 4,096-token chunk gives ~80-4,096 rows per expert.
- **Why every existing gate was green**: `qualitygate` scores 66-token chunks, where an expert has 1-2 rows;
  and the bench compared only `sampled_slots = 2`, capped at `min(rows, kRowsPerTile)`.
- Measured on the widest slot (88 rows, two tiles), every row compared:
  **old kernel: gate/up 204,800 of 204,800 differ, down 320,000 of 409,600. Fixed kernel: 0 of 204,800 and 0 of 409,600.**
- The fix needed **two** parts: `row_origin` in the store (lane B) **and** in the shared-tile load (lane A) —
  the first half alone mismatched exactly the 32 rows of the second tile.
- Consequence for the flip: **lane A's KLD arms (0.05457 / 0.05604 / 0.05577) are honest measurements of a
  path that is only correct at 66 tokens.** The flip is blocked on a 4,096-token A/B (int8 arm vs GEMV),
  not on another KLD arm. `prefill_limits().chunk_tokens = 66` is the chunked-logits window, not the
  one-forward bound — which is exactly why `qualitygate` could never have seen this.

**Lesson for the commit messages:** the 2.19x was measured on a kernel that computed the wrong rows.
The performance figure stands (the same stores happened, to the wrong addresses), but it is not shippable
until the 4,096 A/B is green.

## Hyper MMA, tuned (lane DU) — measured per launch, wall pending

| form | ms/launch | TFLOP/s (block/mma) | shared | x tiled |
|---|---:|---|---:|---:|
| tiled (original) | 52.214 | 1.03 / - | 60,580 B | - |
| FFMA GEMM | 33.527 | 1.61 / - | 35,108 B | 1.56x |
| shipped MMA | 18.687 | 2.89 / 5.8 | 74,020 B | 2.80x |
| + 4 n-tiles/warp | 13.795 | 3.92 / 7.8 | 82,212 B | 3.78x |
| **+ register prefetch (candidate)** | **11.920** | **4.53 / 9.1** | 82,212 B | **4.38x** |

Chunk 97 launches: 5,058 -> **1,156 ms**. Tail: a 15-token tail cost **2.710 ms/launch x 96-97 launches
= ~260 ms per prompt** that the 4.38x never touched (the form switched itself off below 16 tokens); now
masked at 1.315 ms. Candidate patch: **/tmp/laneDU-hyper-mma-combined.patch** (supersedes both earlier
DU patches; the three `*-gemm*.patch` files are the FFMA-only iteration and must not be walled).

## Build freeze rule (learned the hard way tonight)
`perfbench` fingerprints the host and **voids a whole 46-minute run** when `load_average.five` moves
(`Void: fingerprint-changed: 2.290 -> 1.660`, twice). So: **no builds, tests or benches on any lane while a
wall runs**, and the engine shards across **all four cards** — one engine process on the box at a time, ever.

### arm-16 verdict: 0.05577, outside by 0.00009 — and the model held
```
KLD mean 0.05577  median 0.01177  p99 0.6541  max 16.0327
same top-1 92.26 % (bar 92.26 %, now exact)   ln(PPL/base) 0.00467 vs their 0.00491
BELOW THE BAR by 0.00009
```
Path: 0.05604 (block 32) -> **0.05577 (block 16)** -> block 8 predicted ~0.0551 by lane A's own
linear-residual rule ("if it lands 0.0557-0.0558 the residual is scaling linearly, next run is
block 8, not a repeat"). Cost of the grid halving, measured: 0.6698 -> 0.6843 ms/token (+2.2 % of
the expert family, +59 ms/chunk) for 26 % lower W4A8 error. **Block 8 is built in slot-6 and next
in the GPU queue.**

### Contract finding (lane B's oracle, red for a real reason)
`expert_int8_mma.cu:323` stores at **tile-local** rows when `destination_rows == nullptr`, and
`launchGateUp` passes `out` unoffset with `grid.x = rowTiles(rows)`. So the shipped gate/up kernel
has a **latent `rows <= 64` assumption**: safe only because the MoE block runs on 64-token tiles
(capacity = top_k = 10). The grouped kernel is the only one of the three carrying the absolute
offset, which is why they disagree exactly on rows 64 and 129-135. Lane B is charged with (1)
proving the invariant on a real forward, (2) re-gating against `expert_int8.dotInt8Row` instead of
a kernel with no defined answer above 64 rows, (3) then giving the shipped store a row origin.

### Activation-16 cost A/B (measured on card 1, `expert_int8_grouped`, real layer-0 weights)
| activation block | expert family ms/token | TFLOP/s | W4A8 rel rms | bit-identity |
|---|---:|---:|---:|---|
| 32 (shipped) | **0.6698** | 8.29 | 9.979e-3 | 0/153,600 gate/up, 0/307,200 down |
| **16** | **0.6843** | 8.11 | **7.387e-3** | same, 0 differ |

**The finer grid costs +59 ms/chunk (+2.2 % of the expert family) and buys 26 % lower W4A8 error.**
That is the price of the 2.19x: cheap, and it lands in the family the flip already makes 10x cheaper.

### Measurement infrastructure learned tonight
- **Four RTX 5060 Tis.** An engine run reserves ~7.8 GiB on *every* visible card, so `gpu-lock.sh`
  (which refuses on total memory in use) blocks four idle cards. Benches: `CUDA_VISIBLE_DEVICES=N`.
- An engine run needs ~16 GiB on its card, so walls **cannot** overlap a reservation: they serialise
  while another lane's engine run is live, and run **in parallel across cards** when the box is clean.
- `perfbench` takes `--ids` as a comma-separated list built from `.agents/perf/ids-4096-canonical.txt`;
  `/tmp/walls.sh <card> <worktree> <name>` is the wrapper written for tonight's parallel walls.

## The queue, ranked (device shares pending re-derivation)

| # | lever | ms/chunk | evidence | lane / state |
|---|---|---:|---|---|
| 0 | **int8 prefill default flip** | **−25,190** (46.4 → 21.2 s) | measured 21,167.479 / 5.168 / **193.6 t/s**, 2.03×, landed default-**off** at `exec.zig:5238` | **A** (slot-2) — one KLD arm stands in front of it |
| 1 | **route readback wait** | **−10,680** | 50 % of the 21.17 s wall, 222 µs/layer; did not shrink when the expert kernel went 10.6× | **B** (slot-3) — device-initiated fetch (C) vs expert grouped launch |
| 2 | hyper mix → GEMM | −5,266 (device) | 27.4 % of device at 1.00 TFLOP/s vs `gemm_bf16` 18.1 | **DU** (slot-1, running) |
| 3 | `gdn_prefill` | TBD — re-derive | was 17.6 % of the **e4m3** board; 48 launches, grid 48×1 | **C** (slot-5) — steered to re-derive its own share first |
| 4 | int8 dense tensor-core arm | −3,500 | the 7.59 % we paid for the bar (`issue-147`) | DV parked in slot-4, 593 lines intact |
| 5 | expert grouped launch | −2,300 | 15,665 launches, 4.1 µs/block vs 0.55 grouped; `moe_grouped_tables` present | B's contained fallback for #1 |
| ~~—~~ | ~~f32x → HMMA~~ | ~~−3,600~~ | **withdrawn — already shipped, default-off on quality** | lane B's finding |

## Rules of the night

- **One GPU.** Measurements are serialised through the orchestrator; lanes hand back a patch and stop
  before measuring. `tools/gpu-lock.sh` refuses rather than queues — a refusal is not a result, and a
  number measured under someone else's lock is thrown away.
- **Nothing lands on a projection.** Family time from the kernel audit + wall from `perfbench`,
  `--warmup 12`, 6 samples, chunk 4,096, ids `925e9008f57ca325`, and the id hash quoted.
- **No quality default flips by a lane.** KLD-bar trades are the orchestrator's call, priced against
  the shipped default's 0.05457 / bar 0.05568.
- Lanes do not touch: expert path kernels, arena, chunk default, `exec.zig` outside their named seam,
  `core/build.zig.zon` dependencies.
- DV's uncommitted work is preserved as patches: `/tmp/laneDV-slot2-plumbing.patch`,
  `/tmp/laneDV-slot3-layout.patch`, kernel work still live in `slot-4`.

## Measurement queue (strict order)

1. A: qualitygate KLD on `INFERNO_INT8_PREFILL=1` (bar 0.05568) → flip default if inside.
2. B: the `issue-147` discriminating audit (`INFERNO_DENSE_INT8=0` vs default) — feeds DV.
3. DU: hyper family time + wall + one `tier FULL`.
4. A: re-measure the wall with the flip in place (that becomes the new baseline).
5. B/C/DV by lane completion.
