# W21-ATTNDECCTX — the decode step's context term: the single query row's attention over its selection

Lane W21-ATTNDECCTX (slot-16), branch `lane/w21-attndecctx` off trunk `c11f93c`,
2026-12-22. Operator directive (night ledger 11:15): when the like-for-like
comparison returns, **fix what it exposes** and continue the campaign.

## 0. The finding this lane is fixing (W21-LIKEFORLIKE, 2026-12-22)

Fed basalt's own `data/bench/{conv,prose,struct}.ids` to our served engine, our
decode is **23.7–28.2 t/s** against their 60.3–61.3 raw and 104.5 / 161.1 / 102.7
spec-8, and the cause is not the serve path or the expert tier: the 1-row decode
step **grows with context**. Perfbench on conv's own ids reads 18.2 ms/token at
`past` 38 → 102; the harness averages **38.96 ms/token** over 38 → 1,092 and
**39.01** over 98 → 7,327. W3-E (2026-12-17) measured the curve and put 98 % of
its delta in the decode attention at `rows == 1`.

## 1. What the term is made of, on this tree

`attendRow` → `attention.prefill(rows = 1)` → `prefillScalar` → `attn_prefill_row`:
**one warp a query head**, 24 warps in 6 blocks of 4 on a 36-SM card, streaming
online softmax **serially** over the row's QSA selection (~2,049 keys at a
history past 2,048; the selection is already compacted — `gather_index` holds the
selected slots and the gathered K/V are exactly those rows, so there is no masked
union to waste arithmetic on at `rows == 1`).

W3-E's pipelined form (`fe694bd`) took the launch 1,881.8 → 809.1 µs and the
`past` 4,000 step 45.26 → 32.85 ms/token. The remainder was priced by W4-A:
`attn_decode_row` (split-K, 32 warps a head) is **37.3 µs — 21.9×** — but it is a
different summation order (10 of 6,144 bf16 outputs differ, worst 3.8e-6 = 1 ulp),
so it is an arithmetic change behind `INFERNO_ATTN_DECODE_SPLIT` (default off),
and its quality cost is not measurable by the T=66 gate at all (a chunk is one
`tokens > 1` forward; the 1-row kernel never launches there).

## 2. The mechanism this lane builds: the same arithmetic, scored by the block

`attn_prefill_row_fold` (`core/src/kernels/attention.cu`): one block a head of
`row_fold_warps` (32) warps.

* **Phase one** — every warp scores residue classes of the selection into shared
  memory (`scores[selected_slots_max]`) with **the streaming kernel's dot
  product**: the same per-pass `float2` pairs at the same `lane_dim`s in the same
  pass order, summed by the same `warp_sum` tree and scaled once.
* **Phase two** — warps `0 .. decode_row_passes - 1` (4, one per 64-dim
  `lane_dim` pass) fold that score list **in slot order** with the streaming
  kernel's own sequence: the same `-inf` skip, the same
  `if (score > running_max) { correction; running_sum *= correction;
  accumulator *= correction; }`, the same `weight`, the same accumulate, the same
  `1 / running_sum` and the same `store_bf16_pair`.

So the output is **byte-identical** to `attn_prefill_row`'s — no KLD arm, no
default-flip decision — and what the fan-out removes from the serial chain is the
score's warp reduction and its memory round trip: at 2,049 keys a single warp
cannot hide them (the two-slot arm W3-E measured was *worse*, 838 µs).

`attention.zig`: `prefillScalarFold` (grid `heads`, block `row_fold_warps * 32`),
the dispatch in `prefillScalar` at `rows == 1 && head_dim == 256 &&
selection_mask == null` (the same guard the streaming row took), with
`INFERNO_ATTN_DECODE_SPLIT` still selecting the split-K form when the arm is on.
`prefillScalarRow` stays as the streaming reference the tests hold the new
kernel to.

`tools/bench/attention_decode_row.cu`: the fold arm timed and diffed against the
streaming reference on the plain 2,049-key list and on the masked list (`-1`
slots and slots past the position), with the violation count checked.

## 3. Prediction (written before the first GPU run — rule 14)

* **Bench** (2,049 keys, 24 heads, 2 kv heads, head_dim 256): `attn_prefill_row`
  809 µs → **fold 30–120 µs**, **0 of 6,144 bytes differ** on both lists,
  violations equal (0 plain, 2 masked). If the bytes differ, the fold is not the
  change that ships: the streaming row stays the default.
* **Attribution**: at `past` ~4,000 the largest context-scaling family is the
  decode attention, and its per-launch time is 0.81 ms (the shipped row) — 12
  launches on four ranks ≈ 9.7 ms/token. If the audit instead reads ~1.8 ms a
  launch, the general `attn_prefill` is running and the dispatch guard is the
  finding, not the kernel.
* **Wall** (`past` 4,000, base → arm, four ranks, 64 steps, `--samples 6`):
  32.3 ms/token → **≈ 23 ms/token** (the term minus 9.7 ms), `past` ~1,000
  unchanged to within the sample spread if the selection there is already below
  the budget. The 64-step decode ids of both binaries identical.

## 4. Measurements

(Filled in from the lock sessions; see `### 4.1` onward.)

## 4. Measurements — window 1 (13:46:45Z → 14:53:50Z, slot-16 held the box)

### 4.1 The kernel bench (`tools/bench/attention_decode_row.cu 50`, card 0)

Production shape: 24 query heads, 2 KV heads, head_dim 256, one query row, a
2,049-key gathered working set (the selection at a 4,000-token history, where the
shipped launch costs 1.89 ms), position 4,000.

| arm | µs a launch | digest | output vs the streaming reference |
|---|---:|---|---|
| shipped `attn_prefill` (grid 6 × 128) | 1,880.8 | `04834a56b6e72dc1` | — |
| pipelined, 4-warp / 8-warp blocks | 1,448.8 / 1,503.8 | `04834a56b6e72dc1` | 0 of 6,144 |
| fixed 4-warp blocks (W3-E's `attn_prefill_row`) | 815.9 | `04834a56b6e72dc1` | 0 of 6,144 |
| fixed 1-warp / 2-warp blocks | 808.8 / 808.3 | `04834a56b6e72dc1` | 0 of 6,144 |
| fixed two-slot, 4-warp / 1-warp | 837.4 / 830.8 | `04834a56b6e72dc1` | 0 of 6,144 |
| split-K `attn_decode` (32 warps a head) | 49.4 | `5f15d2b9a2a232d9` | **10 of 6,144**, worst 3.815e-6 |
| split-K `attn_decode_row` (the arm) | 37.2 | — | **10 of 6,144**, worst 3.815e-6 |
| **`attn_prefill_row_fold` (this lane)** | **312.2** | **`04834a56b6e72dc1`** | **0 of 6,144** |
| `attn_prefill_row_fold`, masked list | — | — | **0 of 6,144**, violations 2 (expected 2) |
| `attn_decode_row`, masked list | — | — | 14 of 6,144, worst 7.629e-6, violations 2 |

**The fold is 2.61× the shipped row kernel (815.9 → 312.2 µs) and byte-identical
on both lists** — the digest is the streaming kernel's own and the violation
counter matches. The split-K form is 22× faster and is the arithmetic arm this
lane does not need.

### 4.2 Attribution — the forward, base binary (trunk + the fixture-harness file)

`INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_SKIP=40 INFERNO_KERNEL_AUDIT_TOKENS=1`,
`perfbench --scenario decode --dense-mode layer-split --context 8320 --steps 16
--samples 6 --warmup 1`, ids = basalt's `conv.ids` cycled to 1,000 and to 4,000.

| `past` | clean wall | audited device sum | `attn_prefill_row` | share |
|---|---:|---:|---:|---:|
| ~1,049 | **23.182 ms/token** (1,483.655 / 64 steps) | 24.4 ms a forward (2 forwards, 2,136 launches, 100 %) | 0.4038 ms a launch × 12 = **4.85 ms/token** | 19.85 % |
| ~4,000 | **28.225 ms/token** (1,806.394 / 64 steps) | 29.57 ms (1 forward, 1,071 launches, 100 %) | 0.8174 ms a launch × 12 = **9.81 ms/token** | 33.17 % |

The rest of the past-1,049 step, per token (half the recorded sum, which covers
two forwards): `gemv_q8_rows_f16` 5.44, `gemv_nvfp4_f32_split_grouped_gate_up`
2.21, `ew_hyper_down_bf16` 1.82, `ew_hyper_up_bf16_streams4` 1.82,
`gemv_nvfp4_f32_split_grouped` 1.15, `gemv_q8_qsplit_f32x_f16` 0.97,
`gemv_q8_rows_f32x_f16` 0.94, `gemv_q8_pair_f32x_f16` 0.81,
`moe_router_row_topk` 0.71, `gdn_decode_reg_state` 0.57,
`ew_hyper_norm_bf16` 0.48, `model_moe_combine` 0.34,
`model_gather_key_value_bf16` 0.12, `indexer_group_topk` 0.15,
`indexer_block_scores_tc` 0.15.

* **The shipped forward is the W3-E/W4-A model to the digit**: the row kernel is
  linear in the selection (0.404 ms at ~1,049 keys, 0.817 at 2,049), and at
  `past` 4,000 the +10.0 ms/token context term is 9.81 ms of it. **There is no
  second term inside the forward**, and no `attn_prefill` general-launch family
  appears in either table (the `prefillScalar` guard is taken on this geometry).
* **The fixture harness's 38.96 ms/token is therefore NOT the forward.** At the
  fixtures' mean past (565) the forward is ~20.9 ms; the served step pays
  ~15-18 ms that `perfbench` does not and that does not grow with the selection
  (conv 38.96 at mean past 565, prose 35.96 at 574, struct 39.01 at a mean
  selection of 1,785). §5 takes that term's attribution.

### 4.3 Engine walls — base against the fold, four ranks, layer-split

`perfbench --scenario decode --dense-mode layer-split --context 8320 --steps 64
--samples 6 --warmup 1`. Base = trunk `c11f93c` + the fixture-harness file in its
own worktree (`/tmp/w21-attndecctx/wt-base`, `3e3379c`); arm = this branch.

| `past` | base ms / 64 | ms/token | fold ms / 64 | ms/token | Δ |
|---|---:|---:|---:|---:|---:|
| 16 (16 ids) | 1,167.212 | 18.238 | 1,159.901 | 18.123 | −0.115 (inside the spread) |
| ~1,049 (1,000 ids) | 1,483.655 | 23.182 | 1,287.819 | **20.122** | **−3.060 (−13.2 %)** |
| ~4,000 (4,000 ids) | 1,806.394 | 28.225 | 1,415.387 | **22.115** | **−6.110 (−21.6 %)** |

* **The pricing held to 5 %**: 12 launches × (0.404 − 0.160) = 2.93 ms and
  12 × (0.817 − 0.312) = 6.06 ms against −3.06 and −6.11 measured.
* **What is left of the context term after the fold is the fold itself**: at
  `past` 4,000 the term is +3.88 ms/token over `past` 16 and 12 × 0.312 = 3.74
  ms of it is the fold kernel; at `past` ~1,049 it is +1.88 and 12 × 0.16 = 1.9
  ms is the fold kernel.

### 4.4 The like-for-like fixture cells (served engine, basalt's own ids)

`INFERNO_FIXTURE_ARMS` / `INFERNO_FIXTURE_ONLY`, one arm a process: 1 warm-up +
6 timed samples (struct: 2 full generations, the harness's own protocol).

| cell | base (W21-LIKEFORLIKE / this window) | fold | Δ |
|---|---:|---:|---:|
| conv off/raw, window control | **39.013 ms/token, 25.63 t/s** (recorded 38.959 / 25.67, +0.14 %) | **35.928 ms/token, 27.83 t/s** | **−3.085 ms/token (−7.9 %), +8.6 % t/s** |
| struct off/raw | recorded 39.010 / 25.68 | **32.292 ms/token, 31.11 t/s** | **−6.718 ms/token (−17.2 %), +21.1 % t/s** |
| struct auto (T 3.755) | recorded 39.177 / 25.56, round 147.02 ms, verify 143.45 | **27.209 ms/token, 36.85 t/s, round 102.11 ms, verify 99.41** | **−11.97 ms/token (−30.5 %), +44.2 % t/s** |

* **Every cell produced the recorded stream id for id** (`conv`
  `0f2370ab54744dad`, `struct` `9a04593e660a148f`), which is the end-to-end
  identity control: the fold changes no arithmetic anywhere.
* The `auto` cell's counters are unchanged (rounds 3,852, T 3.755, accept .8456,
  depth 3.26, refills 1,036, suffix 2,086/3,852) and its round wall fell 45 ms:
  **the verify amortises again** (1.19× at T 3.755 against 1.06× before), because
  the marginal verify row was paying the same ~6 ms of row-kernel context term.
* `prose` was not re-run (W21-LIKEFORLIKE's 35.960 stands as its base; the fold's
  Δ on it is bracketed by conv's −3.09 and struct's −6.72).

### 4.5 Gates

| gate | result |
|---|---|
| `core && zig build test-attn-ew` | **exit 0.** `decode row vs warp-scalar prefill, list 0: 0 of 12288 bytes differ; the fold vs the streaming row: 0 differ`; list 1 the same; the split-K row still 4 of 6,144 off the streaming row (unchanged) |
| `INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test real_determinism` | **`ROW-DIGEST dc85c99fe0092e4d` ×2** (0 of 248,320 logits differ), 1 passed, 570 s |
| `INFERNO_MTP_K=3 cargo test --release --test mtp_verify` | **1 passed** (156 s, control 48 ids, 12 rounds an arm, 16.3 s wall) |
| 64-step decode ids, `INFERNO_DECODE_IDS=1` at `past` 16 | **identical, 65 of 65**, the 65th unconsumed id included |
| fixture streams | conv / struct / auto-struct all the recorded fingerprints |

## 5. Window 2 (15:06:17Z → , slot-16 holds the box) — the served path's own term

### 5.1 What the served step pays that the forward does not

**The served step records exactly perfbench's forwards.** `INFERNO_KERNEL_AUDIT=1
INFERNO_KERNEL_AUDIT_SKIP=400 INFERNO_KERNEL_AUDIT_TOKENS=1` inside the fixture
harness (base binary, conv off/raw, 2,163 launches, 100 % coverage): every family
matches perfbench's table to three digits (`gemv_q8_rows_f16` 0.0503 ms a launch
in both, `ew_hyper_down_bf16` 0.0188 both, `moe_router_row_topk` 0.0146 / 0.0148),
and the only family that differs is `attn_prefill_row` — **0.0564 ms a launch**
against 0.4038 at past ~1,049 and 0.8174 at 2,049, i.e. the served audit's recorded
step sat at a **~140-key selection** (the kernel is linear in the selection). The
same run's clean wall is 38.7–39.2 ms/token.

**The eager route readback alone is not the gap in perfbench.** Same binary, same ids, `past`
~1,049, one arm a process:

| arm | median ms / 64 steps | ms/token |
|---|---:|---:|
| `INFERNO_ROUTE_SPECULATIVE=1` (armed device route) | 1,484.055 | 23.188 |
| `INFERNO_ROUTE_SPECULATIVE=0` (eager per-layer readback) | 1,511.442 | 23.616 |

**+0.43 ms/token**, against a served gap of ~15–19 ms. The 20–27 `route_ids`
readbacks a step the served harness log prints are not the term by themselves.
This was a perfbench comparison; it did not exercise the served fixture's A2
snapshot/retry, which §8.3 tests directly.

**The step is a plateau, not stalls.** An instrumented copy of the fixture harness
(the only tree change in this window; reverted after the run) prints the
inter-arrival distribution of a whole conv off/raw generation:

| run | p50 | p90 | p99 | max | mean |
|---|---:|---:|---:|---:|---:|
| 2–7 (timed) | 39.33–39.62 | 41.9–43.9 | 45.3–52.1 | 50.0–59.7 | 35.57–36.57 |

So every steady step is ~39.4 ms, and the mean below the p50 says the first
~25–30 % of the steps are much faster. Combined with the audit (a ~140-key step's
device is 19.9 ms a forward) the served step rotates from ~20 ms at a small
selection to a ~39.4 ms plateau and stays there.

**Ruled out, from the same logs** (all flat where the gap grows): the expert tier
(2.26 slabs / 0.006 GB a forward, deciles 3.4 → 4.6 → 4.6, no trend), the
host-blocked copy waits (7.3 ms a step, deciles 7.7 → 5.9 ms, no growth), and
the forward's own device work (the families above are identical to perfbench's).

**Where that leaves the term:** it is served-path only, ~0 at a ~140-key
selection and ~+16 ms on the plateau, and neither the row kernel, the tier nor
the copies. The route-readback-only result above was perfbench-only. Window 3's
script (`/tmp/w21-attndecctx/window3.sh`) takes the step mean **by position
decile** (where it grows) and a served kernel audit at `SKIP=1200/2000`; §8.3
then corrects the skip mapping and names the A2 retry term.

### 5.2 The fixture cells, second window (replication)

| cell | base | fold |
|---|---:|---:|
| conv off/raw | **38.870 ms/token, 25.73 t/s** (window 1: 39.013 / 25.63) | **35.843 ms/token, 27.90 t/s** (window 1: 35.928 / 27.83) |
| struct off/raw | recorded 39.010 / 25.68 | **32.326 ms/token, 31.10 t/s** (window 1: 32.292 / 31.11) |
| struct auto | recorded 39.177 / 25.56 | (window 1: **27.209 ms/token, 36.85 t/s**) |

Both fold cells reproduce to 0.25 % across windows and the base control to 0.4 %,
so the Δ is a measurement and not a window artefact.

## 6. What landed, and what is open

**Landed, default on, bit-identical** (`b123761`): `attn_prefill_row_fold` is the
launch `prefillScalar` takes at `rows == 1`, `head_dim == 256`, no selection mask
(`prefillScalarRow` stays as the streaming reference the test holds it to;
`INFERNO_ATTN_DECODE_SPLIT=on` still selects the split-K form, which is left off
as the arithmetic arm it is). 312.2 µs against 815.9 µs at 2,049 keys, 0 of 6,144
bytes differ on both lists, and every identity gate §4.5 and §5 name is green:
- `past` 4,000: 28.225 → **22.115 ms/token** (−6.11, −21.6 %), term left +3.88 ms
- `past` ~1,049: 23.182 → **20.122 ms/token** (−3.06, −13.2 %), term left +1.88 ms
- fixture cells (served): conv 39.0 → **35.9 ms/token (27.8 t/s, +8.6 %)**,
  struct 39.0 → **32.3 (31.1 t/s, +21.1 %)**, struct auto 39.2 → **27.2 (36.9 t/s,
  +44.2 %, round 147.0 → 102.1 ms)**, all streams identical to the recorded ones.

**What is left of the attention term** is the fold kernel itself: 312.2 µs a
launch is ~250 cycles a key at one warp a scheduler, and the price is the V load
round trip exposed behind the `-inf` skip branch (`continue` blocks load
hoisting; the same reason the streaming kernel's two-slot arm measured 838 µs).
A prefetch-ahead fold (the next slot's score and V row loaded before the current
fold, clamped so no masked slot reads out of bounds) is arithmetic-neutral and is
the next arm; the projection at `past` 4,000 is +3.88 → ~+1.0 ms/token.

**The bigger open term is the served path, not attention.** §5.1 prices it at
~+16 ms a step on the plateau, served-only, absent from perfbench's forward,
and refutes the row-kernel and tier mechanisms; route readback alone was only
refuted in perfbench. Window 3 §8.3 names it: the default A2 route-speculative path
takes a full eager retry after a route miss, doubling the audited walk;
`INFERNO_ROUTE_SPECULATIVE=0` removes the ~16 ms term on the fixture. It remains
the largest single term in the like-for-like number: with the fold landed, conv
is 35.9 ms/token against basalt's 16.3–21.3 raw, i.e. ~15 ms of the remaining
gap is *this*, and ~20 ms is the forward itself.

## 7. Files, reproduction

```
# build (before a lock)
cargo build --release --bin perfbench
env INFERNO_SHARD_LOAD=1 cargo test --release -p inferno-server \
    --test mtp_fixture_throughput --no-run
/usr/local/cuda/bin/nvcc -gencode arch=compute_120a,code=sm_120a -O3 \
    -o /tmp/w21-attndecctx/attention_decode_row tools/bench/attention_decode_row.cu

# the windows, one lock each
tools/gpu-lock.sh bash /tmp/w21-attndecctx/window.sh      # bench, audits, walls, gates, cells
tools/gpu-lock.sh bash /tmp/w21-attndecctx/window2.sh     # served audit, step distribution, cells, gates
tools/gpu-lock.sh bash /tmp/w21-attndecctx/window3.sh     # corrected plateau audits; §8.3 names the term
```

Evidence: `/tmp/w21-attndecctx/logs*` (machine-local), the per-window scripts and
`mtp_fixture_throughput.step{,2}.rs` (the instrumented harness copies) beside them.
Control tree: `/tmp/w21-attndecctx/wt-base` at `3e3379c` (trunk `c11f93c` + the
fixture-harness file, no kernel change) — delete it with
`git worktree remove --force /tmp/w21-attndecctx/wt-base` once the lane is done.
Slot caches cleared: `rm -rf target core/.zig-cache core/zig-out` in slot-16.

## 8. Window 3 — final attribution: A2 route-spec miss/retry

The first window-3 lock session (19:20:13–19:43:13Z) completed the step curve and
both requested audit invocations, but did **not** reach the intended plateau. The
script is preserved as `tools/w21-attndecctx-window3.sh`; machine-local logs are
`/tmp/w21-attndecctx/logs3/`.

### 8.1 Step curve (instrumented fold arm, conv off/raw)

Each row is one timed run; entries are decile mean/peak ms, first 10 % first.
The discarded warm-up had p50 46.926 ms and mean 55.066 ms; the six timed runs
had p50 39.364–39.649 ms and mean 35.575–36.348 ms, with the same stream id
`0f2370ab54744dad`.

| run | p50 / mean | [0] | [1] | [2] | [3] | [4] | [5] | [6] | [7] | [8] | [9] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 39.649 / 36.348 | 31.25/45.2 | 33.66/48.6 | 37.08/49.1 | 37.31/49.7 | 36.51/48.9 | 35.97/49.8 | 38.31/52.6 | 36.58/53.7 | 36.03/57.4 | 40.74/60.5 |
| 2 | 39.478 / 35.957 | 29.81/48.0 | 33.53/48.1 | 36.50/55.1 | 36.91/48.8 | 38.07/51.5 | 34.98/50.4 | 38.13/50.7 | 35.65/51.3 | 35.53/49.9 | 40.40/58.9 |
| 3 | 39.364 / 35.938 | 29.54/48.6 | 34.40/48.1 | 35.58/47.0 | 36.67/47.4 | 37.73/54.5 | 35.16/44.7 | 37.74/49.8 | 35.79/47.5 | 35.75/54.0 | 40.95/52.9 |
| 4 | 39.420 / 35.641 | 29.23/40.7 | 33.58/48.3 | 35.58/46.8 | 36.66/44.2 | 36.57/45.6 | 34.52/43.9 | 37.76/42.4 | 35.90/47.2 | 35.77/50.7 | 40.78/52.3 |
| 5 | 39.374 / 35.575 | 28.72/41.0 | 33.84/48.3 | 35.85/46.5 | 36.67/43.6 | 35.99/45.7 | 35.08/44.5 | 37.62/42.9 | 36.07/50.1 | 35.15/45.3 | 40.70/49.9 |
| 6 | 39.437 / 35.705 | 29.38/46.6 | 34.22/48.0 | 35.07/45.4 | 36.65/44.0 | 36.67/46.0 | 34.74/44.3 | 37.68/42.8 | 36.06/47.3 | 35.62/45.8 | 40.90/50.0 |

The curve grows from the first decile to the last (about 29 → 41 ms in runs
2–6), rather than being flat. This partial curve is retained as position
evidence; §8.3 gives the final kernel/host-seam attribution.

### 8.2 Partial audits and why they are not the plateau

Both audit dumps appear before the first `FIXTURE` warm-up line in their logs.
`INFERNO_KERNEL_AUDIT_SKIP` counts matching one-token forwards globally across
the four ranks (about four per token), so `SKIP=1200/2000` maps to past about
300/500, not past 1200/2000. The row-kernel times independently support that
mapping (0.1376 and 0.2177 ms a launch, versus 0.0564 ms at the window-2
~140-key step).

| audit | launches / coverage | sampled device sum | audited forward wall | residual wall − sum | `attn_prefill_row` |
|---|---:|---:|---:|---:|---:|
| `SKIP=1200` | 2,154 / 100 % | 42.2546 ms | 61.4809 ms (68.7 %) | **19.2263 ms** | 24 launches, 3.3029 ms, 0.1376 ms each |
| `SKIP=2000` | 2,139 / 100 % | 44.2709 ms | 49.7350 ms (89.0 %) | **5.4641 ms** | 24 launches, 5.2238 ms, 0.2177 ms each |

The other large families are the same dense/hyper/GDN families as perfbench's
forward table; no family in these partial tables accounts for the served-only
~16 ms term. The `INFERNO_HOST_GAP=1` invocation produced partial host tables
but aborted with `thread ... panic: reached unreachable code` (exit 134), so it
is not a completed control. **No term is named by this partial run; the corrected
plateau audit is still required.**

### 8.3 Corrected plateau audits and the named term

The corrected run used `SKIP=3800` and `SKIP=4100` (the four-rank counter maps
these to past about 950 and 1,025), and both overshoot guards passed: each audit
has a later `FIXTURE` line. The raw logs are
`/tmp/w21-attndecctx/logs3/served-skip3800.log` and
`served-skip4100.log`. The residual below is literally audited forward wall
minus sampled device time; it is **not** automatically host work (the audit
document excludes exposed fetch, route readback, hop and host wait).

| audit | launches / coverage | device ms | forward wall ms | wall − device ms | `attn_prefill_row` |
|---|---:|---:|---:|---:|---:|
| default, `SKIP=3800` | 2,160 / 100 % | 48.3925 | 54.0964 | **5.7039** | 24 × 0.3983 = 9.5596 ms (19.75 %) |
| default, `SKIP=4100` | 2,139 / 100 % | 49.1180 | 59.3548 | **10.2368** | 24 × 0.4285 = 10.2846 ms (20.94 %) |
| `INFERNO_ROUTE_SPECULATIVE=0`, `SKIP=3800` | 1,086 / 100 % | 24.4621 | 31.6817 | **7.2196** | 12 × 0.3982 = 4.7786 ms (19.53 %) |

The decisive control is the same fixture binary, same ids and same audit point,
only with A2 route speculation off (`served-routeoff-audit-skip3800.log`). The
default audit contains **two full walks**: `attn_prefill_row` is 24 launches
against 12, `gemv_q8_rows_f16` 216 against 108, `moe_router_row_topk` 96 against
48, and `gdn_decode_reg_state` 72 against 36. The per-launch family times are
the perfbench §5.1/§4.2 families, not a new kernel family. The extra walk is the
A2 speculative attempt followed by `retryRouteSpec` after a route-status miss;
the host/route seam is `routeSpecArmed`/`routeTermsHold`, the end-of-step status
read in `finishFiniteness`/`readRouteSpecStatus`, and the cross-rank retry in
`forwardHeadBandSplit` (`core/src/model/exec.zig`). Tier logs around the audit
show only 6.4–10.0 % of selections resident, consistent with the speculative
walk missing and then rerunning eagerly.

The fixture wall control agrees with the launch audit. In the paired audited
runs, conv off/raw went from **38.811 ms/token, 25.77 t/s** (default) to
**22.622 ms/token, 44.21 t/s** (`INFERNO_ROUTE_SPECULATIVE=0`), a **16.189
ms/token** reduction; the uninstrumented routeoff control was **22.662 ms/token,
44.13 t/s**, so this is not an audit-instrument artifact. All runs retained
`streams_agree=true` and ids `0f2370ab54744dad`. The default snapshot audit's
capture copies were only **71–442 µs per rank (mean 104 µs)**, so the snapshot
copy itself is not the 16 ms term; the retry is.

For the perfbench comparison, `logs/audit1k-base.log` records 2,136 launches,
48.8110 ms device in a 56.5972 ms audited forward (residual 7.7862 ms), with
24 row launches at 0.4038 ms; `logs/audit4k-base.log` records one walk, 1,071
launches, 29.5740 ms device in 33.4965 ms (residual 3.9225 ms), with 12 row
launches at 0.8174 ms. Thus the served default has the same two-walk kernel
shape as the ~1k perfbench audit, while the served routeoff control has the
one-walk shape. The earlier +0.43 ms route-readback comparison was a perfbench
comparison, not a served-fixture A2 retry control, and does not refute this term.

The standalone `INFERNO_HOST_GAP=1` debug run also completed (status 0) and gave
one walk, 1,023 launches, 24.2670 ms device in 31.1695 ms (residual 6.9025 ms),
and 22.853 ms/token. `routeTermsHold` excludes `host_gap`, so this arm disables
A2 as well; it corroborates the route-spec attribution but is not used as the
primary control. The original host-gap panic was not reproduced in that debug
run; its `.maps` capture is retained, and no unproven symbol attribution is made.

**Fixability:** this is a host/route-policy defect, not an attention-kernel
arithmetic defect. `INFERNO_ROUTE_SPECULATIVE=0` is an immediate measured
workaround on this fixture. A proper fix belongs at the A2 arming/miss-fallback
seam (for example, do not commit to a speculative full walk when the tier cannot
hold the selection, or avoid a full-token retry after a known miss); it requires
a source change and the normal identity/KLD gates and was deliberately not
landed in this measurement-only lane.
