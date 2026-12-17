# W2-A — decode indexed-attention path: `indexer_project` staged block, 5.90x (bit-identical)

Lane slot-15, 2026-12-17, tree `3419c6c` (main HEAD) → commit **`b127bb9`**. Scope: the
indexed-attention decode (`tokens == 1`) path — `indexer_project` (the worst achieved rate in
the step), the indexer's small kernels, and `attn_prefill` in its one-row form.

| | burst median (64 steps) | ms/token | t/s |
|---|---:|---:|---:|
| control, recorded on `3419c6c` (`NIGHT-LEDGER-2026-12-17.md` §13:01) | 1,602.848 ms | 25.044 | 39.93 |
| control, this lane, `b127bb9~1` rebuilt (2 runs, mean) | 1,596.107 ms | 24.939 | 40.10 |
| **arm, `b127bb9` (4 reported runs, mean)** | **1,565.076 ms** | **24.454** | **40.89** |
| arm, median of those four medians | 1,560.684 ms | 24.386 | 41.01 |

**Δ −31.0 ms per 64-step burst = −0.485 ms/token (−1.95 %) on the mean of runs, −0.553 ms/token
on the median of the arm's medians.** Per-launch mechanism: **64.2 → 12.5 µs** on the engine's
own audit, i.e. 12 indexed layers × 51.7 µs = **−0.62 ms/token** predicted; the wall lands inside
that by the run noise (see §4).

Gates: prefill digest **`0fbd2d6b82aea526`** ×2, 0 of 248,320 logits differ; the 64-step decode
argmax ids 0..63 identical to control (7 runs an arm, §5); `tools/lane-gate.sh` **passed (fast)`;
`zig build test-attn-ew` green including `the decode indexer project is bit-identical to the
tiled prefill form` at k 2,560 and k 64.

---

## 1. The audit: where the indexed-attention decode path goes

`INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1 INFERNO_KERNEL_AUDIT_SKIP=4 perfbench
--scenario decode --steps 16 --samples 6 --warmup 1` (default dense mode = one rank walking all
48 layers, 1 token, **1,625 launches recorded of 1,625 issued, 27.3253 ms sampled in an 81.0998 ms
forward**). The 12 indexed layers, per launch:

| kernel | grid / block | µs each | ms/token (×12) | pushed bytes | achieved |
|---|---:|---:|---:|---:|---:|
| `attn_prefill` (1-row decode attention) | 6×1×1 / 128 | 22.7 | **0.272** | 8.4 MB (K+V over 2,051 keys) | ~370 GB/s of the 474.3 ceiling, on **6 blocks** |
| `indexer_project_staged` (**this lane**) | 80×1×1 / 128 | **12.5** | **0.150** | 3.28 MB + 5 KB | **302.9 GB/s** (bench), 55 % of ceiling |
| `indexer_group_topk` | 1×1×1 / 1024 | 7.7 | 0.093 | 512 blocks of scores | one CTA, radix |
| `indexer_append_key` | 1×1×1 / 128 | 3.6 | 0.044 | 1 KB | **launch floor** |
| `indexer_norm_rope_q` | 1×4×1 / 128 | 3.6 | 0.044 | 1 KB | launch floor |
| `indexer_block_scores_tc` | 1×1×1 / 256 | 3.6 | 0.044 | 1 block group | launch floor |
| `indexer_expand` | 1×1×1 / 1024 | 3.6 | 0.044 | list | launch floor |
| **indexed-attention family** | | | **0.689** | | was 1.32 with the 64.2 µs project |

The audit's own floor is ~3.6 µs a launch (the event pair costs ~2 µs, `k4-decode-residual-2026-12-17.md`
§1), so the four 3.6 µs kernels are **launch count, not kernel work** — nothing to win there
without fusing launches in `exec.zig`, which is not this family.

## 2. The term, and the before-picture

`indexer_project` at decode (`rows == 1`, `in_features` 2,560, `out_features` 640) is
`grid (1, 5, 1) block (128, 1, 1)`: one thread per output column, **20 warps on a 36-SM card**,
so its weight reads were 20 independent dependent-load streams with nothing else resident to hide
a DRAM trip. K4's audit measured it at **64.2 µs a launch = 51 GB/s** against a 3.28 MB /
474.3 GB/s = **6.9 µs** byte floor — **11 % of the ceiling, the worst achieved rate in the step**,
the same shape the decode router GEMM had before its staged block.

The regime that matters is **cold**: each of the 12 indexed layers has its own 3.3 MB weight and
the layer's own ~118 MB of other reads evicts it from L2 every step.
`tools/bench/indexer_project_shape.cu` (new) reproduces that with **12 weight copies rotated** and
reproduces the engine: **ship cold 63.92 µs against the audit's 64.2 µs** (0.4 %), ship warm
(one copy) 30.0 µs.

## 3. The swing: a cooperative staged block

`indexer_project_staged` (`core/src/kernels/attention.cu`, dispatched by `attention.zig::project`
for `rows == 1 and in_features % 8 == 0`): one block owns 8 output columns; 128 threads stream
those columns' weight rows and the activation chunk into shared with `cp.async` while **one thread
per column accumulates the previous chunk** through the kernel's own `index_dot_octet`
(`total += a.x * b.x + a.y * b.y` over ascending pairs, same scalar tail).

| arm (bench, 200 iterations, 12 cold copies) | µs | GB/s | vs cold ship |
|---|---:|---:|---:|
| ship cold (1×5×128) | 63.92 | 51.3 | 1.00x |
| **staged 8 cols × 256 chunk × 2 stages** | **10.83** | **302.9** | **5.90x** |
| staged 20×256×2 | 11.14 | 294.7 | 5.74x |
| staged 8×256×3 | 11.30 | 290.4 | 5.66x |
| staged 8×512×2 | 11.80 | 278.2 | 5.42x |
| staged 16×256×4 | 12.54 | 261.7 | 5.10x |
| staged 32×128×4 | 12.57 | 261.1 | 5.09x |
| staged 16×512×2 | 13.18 | 248.9 | 4.85x |
| staged 8×128×2 | 13.57 | 241.9 | 4.71x |
| staged 4×512×2 | 13.76 | 238.5 | 4.64x |
| staged 8×512×4 | 19.43 | 168.9 | 3.29x |
| staged 8×1024×2 | 20.30 | 161.7 | 3.15x |

Two stages beat three and four, a 256-element chunk beat 128/512/1024, and eight columns a block
beat 4/16/20/32 — the copy wants a chunk that costs about as long as the accumulate chain it
overlaps, and 80 blocks over 36 SMs wants the block small enough to fill the last wave. Every arm
is **byte-identical** to the shipped kernel's output (`memcmp` on the 640 f32 words, printed by
the bench; the identity is not argued from the load width).

**In the engine**, same audit as §1: `indexer_project_staged` grid 80×1×1 block 128×1×1, 12
launches, **0.1495 ms = 12.5 µs each** against the control's 64.2 µs — **5.1x in the engine**
(the bench's 5.90x minus the deeper-queue tail).

**Why this is not a KLD arm.** The contraction is never split: one thread still walks one column's
2,560 elements in ascending pairs, so no summation order changes and no KLD is owed. The kernel's
own doc suggested splitting the contraction across CTAs (a KLD arm at 0.00086 margin); that is not
what was done and it is not needed.

## 4. The wall, and its noise

`CUDA_VISIBLE_DEVICES=0,1,2,3 INFERNO_MODEL_DIR=… INFERNO_SHARD_LOAD=1 perfbench --scenario decode
--dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1`, under
`tools/gpu-lock.sh` (whole box), one engine on the box at a time, **the control rebuilt from
`b127bb9~1` in this same slot** so nothing but the kernel differs:

| run (UTC) | build | median ms | p10 / p90 | outcome |
|---|---|---:|---|---|
| 14:18:23 | control | 1,597.658 | 1,596.276 / 1,604.324 | reported |
| 14:31:21 | control | 1,594.555 | 1,593.439 / 1,609.516 | reported |
| 14:13:57 | **arm** | 1,580.220 | 1,564.189 / 1,608.359 | reported |
| 14:24:01 | **arm** | 1,560.426 | 1,558.556 / 1,565.564 | reported |
| 14:41:39 | **arm** | 1,558.717 | 1,558.050 / 1,566.106 | reported |
| 15:02:37 | **arm** (ids run) | 1,560.941 | 1,560.449 / 1,594.973 | reported |
| 14:35:17 | arm | — | — | **Void** (`load_average.one 3.680 → 3.160`) |
| 15:11:57 | control (ids run) | — | — | **Void** (`load_average.one 6.120 → 5.440`) |

Both voids are the harness's own load-average fingerprint, from the other three lanes measuring on
this box at the time; per rule 12 they are **not quoted**, and both sat inside their arm's
reported range anyway (the void arm's samples medians 1,566.79; the void control's ~1,599.8).

**The control reproduces the recorded baseline**: 1,596.1 mean against `3419c6c`'s recorded
1,602.848 (0.4 %), so the arm means something (rule 16). The delta is −31.0 ms/burst = **−0.485
ms/token** on the mean of runs and −0.553 on the median of the arm's medians, against the
**−0.62 ms/token the audit's 12 × 51.7 µs predicts**. Both are inside the same direction and the
gap is the run spread (the arm's own four reported medians span 21.5 ms = 1.4 %, the control's
two span 3.1 ms), so the honest statement is: **the wall moves by 0.48-0.55 ms/token and the
mechanism behind it is the 64.2 → 12.5 µs per launch the audit measures directly.** The audit is
the tighter instrument; the wall is the gate.

## 5. Gates

| gate | command | result |
|---|---|---|
| kernel bit-identity | `zig build test-attn-ew` | green; `indexer project rows 1 vs 16, k 2560: y[0]=-5.275e-1` and `k 64: y[0]=-4.546e-2` — the engine's decode dispatch (the staged kernel) against `indexer_project_tiled`, byte for byte, at the model's contraction and at a 64-deep one |
| prefill digest | `INFERNO_SHARD_LOAD=1 INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test real_determinism -- --nocapture` | **`0fbd2d6b82aea526`** ×2, `runs 0/1: 0 of 248320 logits values differ, max |d| 0.000000e0` |
| decode argmax ids 0..63 | `INFERNO_DECODE_IDS=1 perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1`, arm vs the same run on the control build | **identical for all 64** across 7 runs an arm; the 65th alternates `198`/`248046` as documented (it is the unconsumed final step's id) |
| fast gate | `tools/lane-gate.sh` (under the lock) | **passed (fast)** |

## 6. What is left in this family, priced

| item | ms/token | verdict |
|---|---:|---|
| `attn_prefill` 1-row form, 22.7 µs on **grid 6** (6 blocks of 128 for 24 heads on 36 SMs) | **0.272** | the largest remaining term, and the only one with a bit-identical lever: `prefillScalar` packs `prefill_warps` heads into a block, so 24 blocks of one warp would spread the same per-head chain over 24 SMs instead of 6. Unmeasured; the contraction per head is untouched so it would be bit-identical. Not taken here — the family's biggest term after this commit is 0.27 ms and it needs its own bench to price |
| `indexer_group_topk` 7.7 µs, one 1,024-thread CTA | 0.093 | radix scan; already the streaming form |
| `append_key` / `norm_rope_q` / `block_scores_tc` / `expand` at 3.6 µs | 0.176 for four | **the event-pair floor** — launch count, not kernel work; fusion in `exec.zig` only |
| `indexer_project_staged` residual | 0.150 | 302.9 GB/s = 55 % of the 474.3 GB/s read ceiling at 80 blocks; the next leaf is ~0.03 and is hill-climbing (rule 44) |

## Provenance

| item | command | result |
|---|---|---|
| bench | `nvcc -gencode arch=compute_120a,code=sm_120a -O3 -o /tmp/indexer_project_shape tools/bench/indexer_project_shape.cu` then `tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0 /tmp/indexer_project_shape 200` | §3 table |
| engine audit | `INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1 INFERNO_KERNEL_AUDIT_SKIP=4 perfbench --scenario decode --steps 16 --samples 6 --warmup 1` | §1, 12.5 µs a launch |
| wall | `tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0,1,2,3 INFERNO_MODEL_DIR=… INFERNO_SHARD_LOAD=1 perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1` | §4 table, ledger `.agents/perf/ledger.jsonl` |
| ids | same + `INFERNO_DECODE_IDS=1` | §5 |
| digest | `cargo test --release --test real_determinism` | `0fbd2d6b82aea526` ×2 |
| fast gate | `tools/lane-gate.sh` | passed (fast) |
