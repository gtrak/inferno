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
