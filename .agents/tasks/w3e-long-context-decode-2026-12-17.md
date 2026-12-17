# W3-E — long-context decode: the step at `past` 4,000, and the context-scaling term

Slot-19, 2026-12-17, from main `050ff9f`. Question (campaign `DECODE-CAMPAIGN-2026-12-17.md`
§D3, and IND-1 finding 4): the decode step is measured at `past = 16`; at a 4,000-token
history the Dec-16 tree paid **+22.4 ms/token** (`decode-mtp-2026-12-16.md` §1.2). Re-measure
it on today's tree, decompose it by family, attack the largest term.

## 1. The step at `past` 4,000 on today's tree — **45.256 ms/token = 22.10 t/s**

`perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6
--warmup 1`, four ranks under `tools/gpu-lock.sh`, prompt = the first 4,000 ids of
`.agents/perf/ids-4096-canonical.txt` (**fnv1a64 `4871e42b3cf18425`**, the same study hash as
Dec-16 §1.2, so the two are the same arm).

| arm (main `050ff9f`, before this lane) | median ms / 64 steps | ms/token | t/s | per-rank lines (0/1/2/3) |
|---|---:|---:|---:|---|
| `past` 16 (control) | 1,460.9 | **22.826** | 43.81 | 6.271 / 11.476 / 15.901 / 21.144 |
| `past` 4,000 | 2,896.4 | **45.256** | 22.10 | 11.965 / 22.579 / 32.681 / 43.595 |

- The control reproduces the recorded **1,458.695 ms / 22.792 ms/token / 43.87 t/s** to 0.15 %.
  Both arms were **voided** on `load_average.one` drift (other lanes building/measuring); the
  six sample walls are recorded and are tight (4k: 2,896.0–2,898.4, ±0.04 %; 16: ±1.3 %).
- **Δ = +22.46 ms/token** — the Dec-16 tree read +22.4. The day's decode work (−9.71 ms/token,
  W2-A/B/C/D + wave 1) is all in the context-independent part of the step: it did not touch
  this delta at all. Per-rank increments 11.965 / 10.614 / 10.102 / 10.914 and relay 1.66
  (past 16: 6.271 / 5.205 / 4.425 / 5.243), i.e. **the delta lands ~5.6 ms on each of the four
  stages** — it is per-layer work on all four ranks, not a hop.

## 2. Where the +22.5 ms/token is — **one kernel: the decode attention over the selection**

`INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_SKIP=40 INFERNO_KERNEL_AUDIT_TOKENS=1`, same
decode scenario, rank 0 (14 layers, 3 of them indexed), 403 launches, 100 % coverage:

| family | `past` 16 | `past` 4,000 | delta | share of the delta |
|---|---:|---:|---:|---:|
| **`attn_prefill`** (rows == 1, 3 launches) | 0.0900 ms | **5.6716 ms** (1.8905 each) | **+5.582** | **98 %** |
| `model_gather_bf16` (6 launches) | 0.0507 | 0.1133 | +0.063 | 1 % |
| `indexer_group_topk` (3) | 0.0233 | 0.0478 | +0.025 | 0.4 % |
| `indexer_block_scores_tc` (3) | 0.0109 | 0.0355 | +0.025 | 0.4 % |
| `indexer_project_staged` (3) | 0.0369 | 0.0369 | 0.000 | 0 |
| `indexer_expand` / `_norm_rope_q` / `_append_key` | 0.033 | 0.033 | +0.001 | 0 |
| everything else (MoE, GDN, hyper, dense gemv, head) | 7.0 | 6.2 | −0.8 | — |
| **audited total** | 7.2365 | **12.1377** | **+4.90** | |

- The Delta in the counters lands on the `route_ids` readback wait (271 → 684–823 µs/layer),
  which W2-E showed is **device** time in a stream drain, not a host term — so the audit and
  the wall agree: **the context-scaling term is `attn_prefill` at `rows == 1`**.
- **The indexer is not the problem at 4 k**: block scores over 1,000 pooled blocks are 11.8 µs a
  launch (35.5 µs a token for 3 layers), the selection 15.9 µs. Its whole context-scaling
  share is 0.05 ms/token against 5.67 ms.
- Caveat on the `past` 16 column: that audit sample landed in a **cold** forward (its forward
  was 81.2 ms and `moe_silu_mul` read 21.1 µs, the W2-E signature of a tier fill), so only the
  two context-scaling families are read from it; the steady-state per-family baseline at
  `past` 16 is W2-E's SKIP=40 table (`gemv_q8_rows` 1.874, routed gate_up 0.66, hyper
  0.595 + 0.514, `gdn_decode` 0.175, `indexer_project` 0.037 — all of which the 4 k table
  reproduces to 1 %).

### Why the decode attention is 1.89 ms a launch

`attendRow` → `attention.prefill(rows = 1)` → `prefillScalar` → `attn_prefill`: **one warp per
query head**, 24 warps in 6 blocks of 4 on a 36-SM card, each running the warp-scalar
streaming online softmax **serially** over 2,049 keys (the QSA budget at 4 k: 512 blocks × 4
+ the tail). At 1.89 ms for 2,049 keys that is **~2,770 cycles a key** for ~50 instructions:
one warp per scheduler has nothing to hide a memory round trip behind. The selection is not
growing with the context past 4 k (`count` is capped at 2,049 by `indexer_budget`), so this
is a fixed cost of a long history, not a curve.

## 3. The swing landed: `attn_prefill_row` — 2.33× on the kernel, byte-identical

**Bench first** (`tools/bench/attention_decode_row.cu`, new; production shape: 24 heads,
2 kv heads, head_dim 256, rows 1, count 2,049, position 4,000):

| arm | µs a launch | vs shipped | output bytes |
|---|---:|---:|---|
| shipped `attn_prefill` (grid 6 × 128) | **1,881.8** | 1.00× | digest `04834a56b6e72dc1` |
| pipelined, runtime `passes`/`head_dim` | 1,449.8 | 1.30× | identical |
| **pipelined, compile-time geometry (shipped as `attn_prefill_row`)** | **809.1** | **2.33×** | **0 of 6,144 bytes differ** |
| same, 2-warp blocks / 4-warp blocks | 809.0 / 816.1 | 2.33× | identical |
| two-slot (two scores in flight) | 837.9 | 2.25× | identical |
| split-K `attn_decode` (32 warps a head) | **49.4** | **38×** | 10 of 6,144 differ, worst 3.8e-6 |

**What changed** (`attention.cu` `attend_head_decode_row` + `attn_prefill_row{,_f16}`,
`attention.zig` `decode_row_head_dim` / `prefillScalarRow`): the same streaming softmax in the
same slot order, the same `warp_sum` tree and the same online max/rescale sequence, with
(a) the pass count and dims per lane **compile-time** (head_dim 256, four passes) and
(b) a slot's V reads and the **next** slot's index, K reads and dot product issued before the
current slot's softmax update. Neither reorders a value: the shipped arithmetic was blocked
from hoisting the loads by the per-pass `pass < passes` / `dim + 1 < head_dim` guards.
Taken only when `rows == 1`, `head_dim == 256` and there is no per-row selection mask; every
other geometry keeps the general kernel, and the prefill path (`attn_prefill_rows` at
`rows > 1`) does not see this kernel at all.

**Gates**: `core/src/kernels/attention.zig` "the decode row kernel is byte-identical to the
warp-scalar prefill" — both kernels at 2,049 keys and at a second list with two `-1` slots and
two slots past the position: **0 of 12,288 bytes differ, violation counters equal**.
`zig build test-attn-ew` green.

## 4. Engine arms and gates (`fe694bd`)

Same two arms, same binary, `INFERNO_DECODE_IDS=1`, four ranks under the whole-box lock:

| arm | median ms / 64 steps | ms/token | t/s | per-rank lines (0/1/2/3) | outcome |
|---|---:|---:|---:|---|---|
| `past` 16, before (`050ff9f`) | 1,460.2 | 22.816 | 43.83 | 6.271 / 11.476 / 15.901 / 21.144 | void (load drift) |
| `past` 16, after (**this lane**) | **1,454.5** | **22.727** | **44.00** | — | **reported** |
| `past` 4,000, before (`050ff9f`) | 2,900.8 | 45.326 | 22.06 | 11.965 / 22.579 / 32.681 / 43.595 | void (load drift) |
| `past` 4,000, after (**this lane**) | **2,102.7** | **32.854** | **30.44** | **8.785 / 16.384 / 23.341 / 31.093** | **reported** |

- **`past` 4,000: −797.9 ms over 64 steps = −12.47 ms/token (−27.5 %), 22.1 → 30.4 t/s.**
  Per-rank increments 8.785 / 7.599 / 6.957 / 7.752 (relay 1.76): every rank pays 3.0–3.2 ms
  less, which is 3 launches × (1.89 − 0.81) ms = 3.24 ms the bench predicted.
- **The context delta is now +10.1 ms/token** (was +22.5; Dec-16 tree +22.4), and 9.7 of that
  10.1 ms is the same kernel at its new 809 µs.
- **`past` 16 unchanged**: 22.727 against 22.816 in the same session (−0.4 %, inside the
  ±1.3 % sample spread), as expected — 3 launches × 30 µs is 0.09 ms/token of the step.
- **64-step decode ids 0..63** (`INFERNO_DECODE_IDS=1`): identical in all three reported
  samples of each arm, and the chain matches the recorded one
  (`279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,…`); the
  4,000-token arm (the cycled 8-id prompt) repeats `279,2614,10895,11,321,3019,25522,1518`
  for all 64 steps. The 65th id is the unconsumed final step's (the K2 note's caveat).
- **Prefill digest**: `INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release
  --test real_determinism` → **ROW-DIGEST `0fbd2d6b82aea526` ×2**, 0 of 248,320 logits differ.
- `zig fmt --check` green, `core && zig build -Doptimize=ReleaseSafe` green,
  `core && zig build test-attn-ew` green (`zig build test-attn-ew` is the shard that carries
  the byte-identity test).
- **Not run: `tools/lane-gate.sh`** — the GPU was held by other lanes (slot-17, slot-18) for
  the whole of this lane's tail, and the quad-rank step it runs opens all four cards. The
  orchestrator should run it before merging.

## 5. Priced remainder

- **`attn_decode` (split-K, 32 warps a head) is 38× faster — 49.4 µs against 809.1 µs**, i.e.
  3 launches × 4 ranks ≈ 0.6 ms/token instead of the ~4.9 ms/token this lane left, taking the
  `past` 4,000 step back to **~the `past` 16 step (≈23 ms/token, ≈44 t/s from 22)**. It is the
  one swing that closes the context term completely, and it is **not bit-identical**: a
  different reduction (one dense softmax over the selection, 32 partial warps summed), 10 of
  6,144 bf16 outputs differ, worst 3.8e-6 (1 ulp). That is an **arithmetic change** and owes a
  **KLD arm** under rule 20: T=512 4-chunk probe first, then T=66, against the **0.00086**
  margin (0.05482 vs 0.05568). Not spent here: the task's gate was a bit-identical swing.
  The projection is `past` 4,000: 45.26 → ~23.5 ms/token.
- **Above 4 k nothing more is bought by this kernel**: the selection is capped at 2,049 keys
  (`indexer_budget` 2,048), so the decode attention is flat in the context once the history
  passes the budget — the cost is a step, not a curve. The *indexer's* block-score pass is the
  only part that still grows with context (11.8 µs a launch at 1,000 blocks, 3 launches a
  rank = 0.07 ms/token at 4 k; at 65,536 blocks the recorded figure is 76.2 µs → 0.69 ms/token
  a rank at 262 k). It is the next context term **past** 64 k, and it is 1 % of the 4 k delta.
- The one-warp-per-head ceiling of the streaming form: 809 µs is ~1,180 cycles a key, the
  memory round trip, and no scheduling change inside one warp shortens it — the two-slot arm
  measured 838 µs. Only more warps per head (the split-K form) or fewer keys moves it.
