# GDN scan: the blocked solve + tensor-pipe intra-chunk output — 29.81 → 24.55 ms (1.214×), KLD −0.00054

2026-12-16, slot-15, branch `lane/w4a8-4x` (code `c961485`, this note). Behind
`INFERNO_GDN_MMA=blocked`, **default off** — it changes arithmetic and its number is
reported, not promoted.

## 1. The phase table the lane brief used was wrong, and the ablation that replaces it

The brief priced the first swing as "state update 9.38 ms of a 29.894 ms launch → operand
layout → 2.78 ms → −6.6 ms = 1.28×". That table is a reconciliation of the *FFMA* kernel's
ablations. Four direct ablations of the shipped `gdn_prefill_mma` (one block removed per
arm by a runtime-false condition, so launch geometry and instruction footprint are
unchanged; `tools/bench/gdn_prefill_shape.cu`, 20 iterations, exclusive lock):

| arm | patch in a `/tmp` copy of gdn.cu | `gdn_prefill_mma` | Δ | share |
|---|---|---:|---:|---:|
| control | — | **29.84 / 29.86** (three builds) | — | — |
| state update skipped | `if (tokens < 0) {` on the state-update block | **26.62** | **−3.22** | **10.8 %** |
| intra-chunk output skipped | `if (column_valid && tokens < 0)` on the `row_acc` loop | **24.38** | **−5.46** | **18.3 %** |
| solve loop skipped | `for (int row = 0; row < (tokens < 0 ? 64 : 0); ++row)` | **15.93** | **−13.91** | **46.6 %** |
| ⇒ substitution alone (subtraction) | | | −8.45 | 28.3 % |
| ⇒ everything else (stage D, dot MMA, key stage, cum/beta, remainder) | | | 12.71 | 42.6 % |

`ncu --set detailed --import-source yes` on one launch agrees, per source line (SASS mapped
through `nvdisasm -g`): 4,875.1M warp-instructions, 2,768,750 stall samples, 1,313.9M shared
wavefronts of which 701.6M excessive. The state-update block (gdn.cu:1460-1535) is 168.0M
instructions (3.4 %) and 2.4 % of the samples; the solve's inner `vnew_shared` read (line
1415) is **13.3 %** of samples and the kernel's one big conflict (421.5M of 1,313.9M
wavefronts, 3.83× ideal), whose stride-68 repad the bench header already measured **flat
(−0.06 %)**.

**So the swing is the solve loop, and both of its halves reassociate → one KLD arm.**
Recorded in `gdn-scan-solve-term-2026-12-16.md` (committed separately, `98956d7`).

## 2. What was built (`gdn_prefill_mma_blocked`, `gdn.cu`)

`gdn_prefill_mma_body<kTensorDot, kBlockedSolve>`; the shipped entries instantiate
`<..., false>`, the new one `<true, true>`. Nothing else moves: chunk 64, the dot matrix's
tensor form, the state update's tensor form, the shared-memory layout (100,608 B), the
launch geometry (96 blocks × 512 threads), the stage-D inter-chunk read and its register
preload.

- **substitution** — `(I + U) v = v_new` in four 16-row blocks. Only the diagonal 16×16
  stays serial (`step` 0..15, the shipped 8-lanes-per-column loop); the off-block product
  `U[row_base..][0..row_base) . v[0..row_base)` is one `m16n8k16` contraction (eight warps as
  the block's eight 8-column n-tiles, k = `row_base` in steps of 16, the shipped three-pass
  hi/lo), its result subtracted from the staged `v_new` before the diagonal solve. Max
  serial depth a row: 15 earlier rows instead of up to 63.
- **intra-chunk output** — for every `ahead`, `Σ_{row ≤ ahead} A[ahead][row] v[row][col]` as
  one `m16n8k16` contraction per chunk over the *solved* `v`: 16 warps as four 16-row
  ahead-bands × four 16-column groups (two n-tiles each), k = the 64 chunk rows, the
  `row ≤ ahead` mask applied in the A operand (`gdn_blocked_weight`, the same select the
  shipped epilogue makes). The result is written back through `row_out` under a barrier and
  folded into the inter-chunk read the thread already holds in `row_acc`.
- 128 → **96 registers**, 0 spills, 10 extra barriers a chunk.

## 3. Measured

Bench `tools/bench/gdn_prefill_shape.cu`, production shape (16,384 tokens, 16 k-heads × 128,
48 v-heads × 128, chunk 64), 20 iterations, `tools/gpu-lock.sh`, box idle:

| arm | launch ms | us/token | vs tensor | vs FFMA |
|---|---:|---:|---:|---:|
| `gdn_prefill` (FFMA control) | 44.423 | 2.71 | — | — |
| **`gdn_prefill_mma` (shipped default)** | **29.811** | 1.82 | — | 1.49× |
| **`gdn_prefill_mma_blocked`** | **24.552** | **1.50** | **−17.6 % (1.214×)** | **1.81×** |

Numerics, `--tokens 128 --control` (the length at which the bench's synthetic signal is
finite; at 16,384 both kernels reach `inf` and nothing may be read off it):

| arm | state max abs diff (rel. to max state 3.466e3) | out words differing of 100,663,296 | non-finite |
|---|---:|---:|---:|
| `gdn_prefill_mma` | 2.599e-05 | 8,653 | 0 |
| `gdn_prefill_mma_blocked` | **2.620e-05** | 10,436 | **0** |

`max |d|` of the output is 16.0 on a max |out| of 7,744 = one bf16 ulp, i.e. the difference
is rounding-level; the state lands at the shipped arm's own 2^-18 class. Chunk 0
(tokens 0–63) moves 3,735 words against the sold tensor arm's 2,976 — the intra-chunk
output's reassociation, as expected.

### KLD — the gate that decides (`qualitygate`, `--kld-t 512`, `INFERNO_SHARD_LOAD=1`)

Both arms, same invocation, only `INFERNO_GDN_MMA` differing; `tensor` names the shipped
default explicitly (an empty value is that same entry point).

| chunks | arm | KLD mean | median | p99 | max | top-1 | mean \|dlogp\| | ln(PPL/base) | PPL |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | control (`tensor`) | 0.07969 | — | — | — | — | — | — | 2.0583 |
| 4 | blocked | **0.07524** | — | — | — | — | — | — | 2.0447 |
| 100 | control (`tensor`) | 0.05559 | 0.01214 | 0.6477 | 14.5500 | 92.16 % | 0.11270 | 0.00468 | 3.2886 |
| 100 | **blocked** | **0.05505** | **0.01196** | 0.6525 | 16.6424 | **92.18 %** | **0.11139** | **0.00345** | 3.2846 |

**The arm is 0.00054 BETTER than the shipped default at T=512** (mean KLD, median, top-1,
mean |dlogp|, ln(PPL/base) all better; p99 and the single worst row slightly worse). It does
not spend the T=66 margin (0.00073 against the 0.05568 bar) — it buys ~0.0005 of it.

Control caveat, stated because rule 16 asks it: the control reads **0.05559** at T=512 where
the ledger's 0.05522 was taken on the *pre-shrink* default (hyper two-term 0–11, night
start). The current default (layers 0–5) reads T=66 0.05495 and its T=66→T=512 offset is
config-dependent (0.00019 to 0.00091 across the two configs measured), so 0.05559 is inside
that band; the arm-vs-control pair here is same-invocation and same-tree, which is what the
delta needs.

### Gates

- `tools/lane-gate.sh` under `tools/gpu-lock.sh`: **passed** (fast battery).
- `INFERNO_SHARD_LOAD=1 INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release
  --test real_determinism`: **ROW-DIGEST `607a6925aca5728f`** twice, 0 of 248,320 logits
  differ — the shipped default path is untouched by the new entry point.

## 4. Priced for the wall (not measured — a wall arm is owed)

The scan is 1,060.4 Σ4 of the GDN family's 2,941.8 Σ4 (36 %), 36 layers, so ≈ 29.5 ms a
layer per rank. A 17.6 % cut is **−187 Σ4** → the family 2,941.8 → 2,755 Σ4 (1.76 → 1.65×
basalt). Rank 1 (10 GDN layers, 2,767.3 ms compute, the max rank) loses ~52 ms of compute
and stays the max, so the projection is **~−45…−52 ms of the 3,938.672 ms wall ≈ 4,210 t/s**
(rank 1's band pays ~1:1). That is a projection from the bench, not a wall number.

## 5. What is left in the scan

- The scan's shape after the arm: the substitution's four diagonal 16×16 solves are still
  serial (64 row-steps a chunk, 1-2 lane iterations each) and the state update (3.22 ms) is
  untouched. The next cut inside the scan would be the diagonal solves (an 8-row second
  level would make it 8 blocks of 8 — another reassociation, so a second KLD arm) — price
  it against the wall first.
- The dot matrix still computes both products over all 16 tiles where 12 are one-sided
  (L3 §2c): byte-identical, ~1.03×, a hill-climb under rule 44.
- The GDN family's other half — the projections (1,463 Σ, 49.9 TF after `5b9c0c2`) — is the
  Q8_1 fold, and fold-free was measured **dead on quality** (+0.00895 KLD).

## Provenance

| arm | command |
|---|---|
| bench | `tools/gpu-lock.sh /tmp/l15/gdn_shape2 20` (control `gdn_prefill_mma` 29.811, blocked 24.552) |
| bench numerics | same binary, `20 --tokens 128 --control` |
| KLD 4 chunks | `tools/gpu-lock.sh /tmp/l15/kld-blocked.sh 4 512` — 0.07969 / 0.07524 |
| KLD 100 chunks | `tools/gpu-lock.sh /tmp/l15/kld-blocked.sh 100 512` — 791 s / 783 s, 0.05559 / 0.05505 |
| gate | `tools/gpu-lock.sh timeout 700 tools/lane-gate.sh` — passed |
| digest | `tools/gpu-lock.sh env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=… INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test real_determinism` |
| ablations (§1) | `/tmp/l15/gdn_abl_{state,solve,intraout}` (bench copy, include repointed) |
