# KLD-CERT — the 2026-12-17 decode set certified at `--kld-t 1`, and the W4-A arm at 100 chunks

Slot-18, 2026-12-17, worktree at `1c2f4dc` (main HEAD). Note only: no code change.

## 0. Verdict

1. **The day's decode set certifies at KLD Δ = 0 on the decode path.** `qualitygate --chunks 4
   --kld-t 1` on the pre-campaign tree **`0a22768`** and on **main `1c2f4dc`** produce a
   **byte-identical `rows.tsv`** (1,020 rows, `md5 7ba4b3bb271b11ad403843eec55b9228`, `cmp` clean),
   the same `verdict.txt` to the byte, and the same KLD mean **0.07690** (median 0.00397, p99
   1.0192, max 2.2022, same top-1 94.71 %, mean |dlogp| 0.11609, ln(PPL/base) +0.00486). The only
   line of `report.txt` that differs is the wall (48.01 s/chunk → 44.32 s/chunk: the day's work is
   in the tree and in the timings, not in one scored value).
2. **W4-A (`INFERNO_ATTN_DECODE_SPLIT=on`) at 100 chunks of T=1 — the +0.0019 is real, and less
   than half its 4-chunk size.** 25,500 rows, same base, same binary: control KLD mean
   **0.05410** → arm **0.05489**, **Δ = +0.00079**, SE 0.000378 (z **+2.10**; chunk-clustered SE
   0.000387, z +2.05; 95 % CI **[+0.00005, +0.00153]** — excludes 0). The per-row median delta is
   **+1.4e-6** and the whole of the mean sits in the tail: trimmed 5 % a side it is +0.00012. 775 of
   25,500 rows (3.0 %) change their top-1 id; same top-1 −0.06 pt; ln(PPL/base) +0.00202 → +0.00296.
   **By the agreed rule (95 % CI excludes 0 and |Δ| > 0.0005) the arm is not noise: default stays
   off.** §3.
3. **The 4-chunk probe overstated it 2.4×.** The first four chunks of the 100-chunk runs reproduce
   W4-A's +0.001903 exactly, and the corpus' first four chunks happen to hold a +1.36 row. The
   100-chunk control also corrects a claim in W4-A §3: **`--kld-t 1` is not a harsher regime**, it is
   the same corpus read at one token a forward — 0.05410 against the T=66 gate's 0.05482 and T=512's
   0.05493, inside 0.0007. `0.07690` was four chunks, not the condition.

## 1. Which instrument reaches the decode path

`attend` sends **`tokens > 1`** to `attn_prefill_rows` and **`tokens == 1`** to the decode row
(`attendRow` → `prefillScalar`). `qualitygate --kld-t T` makes one forward of T tokens per call, so
the condition it exercises is chosen by T alone:

| condition | forwards per chunk | what runs | sees a decode-only kernel? |
|---|---|---|---|
| `--kld-t 512` | 1 × 512 rows | `attn_prefill_rows` | **no** |
| `--kld-t 66` (the recorded gate) | 8 × 66 rows | `attn_prefill_rows` | **no** |
| **`--kld-t 1`** | **511 × 1 row** | **the decode kernels** | **yes** |

So the T=66 number (`0.05482`) and the T=512 probe (`0.07327`) are **prefill-path** conditions,
blind by construction to every kernel the 2026-12-17 campaign touched (they are all gated on
`tokens == 1`). That was W4-A's §3 finding, and it applies to the whole day's set, not just to the
split-K row: `0fbd2d6b82aea526` at 16,384 tokens is a prefill digest too. The bit-identity tests in
the set are the per-kernel evidence; `--kld-t 1` is the only *quality* instrument that runs the
kernels at all.

`rows.tsv` is the per-row output: `chunk, pos, target, nll, nll_base, kld, same, top, top_base,
dlogp` — basalt's ten columns, printed at 6 dp (kld at 7), so a byte-identical file means the same
scored value on every one of the 1,020 positions, not a rounded-equal mean.

## 2. Certification — `0a22768` vs `1c2f4dc` at 4 chunks of T=1

`--chunks 4 --kld-t 1`, same base (`/home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld`),
same four cards under `tools/gpu-lock.sh`, both binaries built from the worktree's own
`cargo build --release --bin qualitygate` (the core's cubins are embedded, so a tree needs its own
build). `host/src/bin/qualitygate.rs` and `server/src` are **unchanged** across the range
(`git diff --stat 0a22768 1c2f4dc -- host/src server/src` names only `perfbench.rs`), and the
control reproduces W4-A's recorded control to the digit (0.07690 / 0.00397 / 1.0192 / 2.2022 /
94.71 % / 0.11609 / +0.00486).

| tree | KLD mean | median | p99 | max | same top-1 | mean \|dlogp\| | ln(PPL/base) | PPL | wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0a22768` (pre-campaign) | 0.07690 | 0.00397 | 1.0192 | 2.2022 | 94.71 % | 0.11609 | +0.00486 | 2.0473 | 269 s, 48.01 s/chunk |
| `1c2f4dc` (main) | 0.07690 | 0.00397 | 1.0192 | 2.2022 | 94.71 % | 0.11609 | +0.00486 | 2.0473 | 252 s, 44.32 s/chunk |
| Δ | **0** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | −3.69 s/chunk |

- **`cmp` clean, `rows.tsv` byte-identical**, 1,020 rows: 1,020 × 10 columns, no value moved in the
  sixth decimal.
- **`verdict.txt` byte-identical**; `diff report.txt` is the wall line alone.
- 1,020 scored positions = 2,044 one-token forwards in each run (511 per chunk × 4), each forward
  all 48 layers: **98,112 layer executions** per tree with every decode kernel the campaign
  touched on the critical path.
- **Reach control (why "identical" here is neutrality, not blindness):** the same instrument, same
  binary, with `INFERNO_ATTN_DECODE_SPLIT=on` moves the rows — W4-A measured control 0.07690 →
  arm 0.07880 on this exact 4-chunk condition, which is this section's own proof that T=1 launches
  a decode-only kernel; §3 below re-measures that arm at 100 chunks. The T=512 probe that read
  identical for W4-A's arm did so because *no* decode kernel ran there; here the wall also moved
  (48.01 → 44.32 s/chunk), so the T=1 path demonstrably executes different code with different
  timings and the same arithmetic.
- Range certified: **104 commits** `0a22768..1c2f4dc`, 24 files under `core/src` (+7,476/−624),
  i.e. every decode-path change of the day (§4).

## 3. W4-A at 100 chunks of T=1 — control vs `INFERNO_ATTN_DECODE_SPLIT=on`

`--chunks 100 --kld-t 1` (`/home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld`), main
`1c2f4dc` binary, both arms under one `tools/gpu-lock.sh` acquisition (control 22:05→23:11, arm
23:11→00:16, 38.67 / 38.18 s a chunk, 25,500 scored rows each: 51,000 one-token forwards, 2.45 M
layer executions an arm).

| arm | KLD mean | median | p99 | max | same top-1 | mean \|dlogp\| | ln(PPL/base) | PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control (default) | **0.05410** | 0.01169 | 0.6195 | 13.5418 | 92.33 % | 0.11016 | +0.00202 | 3.2799 |
| `INFERNO_ATTN_DECODE_SPLIT=on` | **0.05489** | 0.01187 | 0.6241 | 15.1329 | 92.27 % | 0.11117 | +0.00296 | 3.2830 |
| Δ (arm − control) | **+0.000791** | +0.00018 | +0.0046 | +1.5911 | **−0.06 pt** | +0.00101 | +0.00094 | +0.0031 |
| 4-chunk probe (W4-A §3) | +0.001902 | +0.00002 | +0.0624 | +0.4195 | +0.09 pt | −0.00043 | −0.00570 | −0.0117 |

The per-row delta `arm.kld − control.kld` over the 25,500 paired rows:

| statistic | value |
|---|---:|
| mean | **+0.000791** |
| SE of the mean (rows) | 0.000378 → **z +2.10**; 95 % CI [+0.000051, +0.001531] |
| SE of the mean (100 chunk means, cluster-robust) | 0.000387 → **z +2.05**; chunk bootstrap 2,000 draws [+0.000019, +0.001550] |
| per-row sd | 0.0603 |
| median | **+1.44e-6** |
| mean \|Δ\| | 0.01676 |
| rows with \|Δ\| > 1e-3 / > 1e-2 / > 0.1 | 15,500 / 7,009 / **857** |
| largest five / smallest five | +1.591, +1.359, +1.204, +0.972, +0.939 / −3.869, −1.463, −1.143, −0.944, −0.883 |
| rows positive / negative | 12,984 / 12,511 (sign test z +2.96; not independent rows — the chunk test is the honest one) |
| chunks worse / better | 58 / 42 |
| trimmed mean, 0.5 % / 1 % / 2.5 % / 5 % a side | +0.00050 / +0.00036 / +0.00023 / **+0.00012** |
| rows whose our-top-1 id changed | **775 (3.04 %)** |
| same-top-1 rows | 23,544 → 23,529 (net −15) |

- **The sign is consistent and the magnitude is small.** Δ +0.00079 at z ≈ 2.1 (row-level and
  chunk-level agree — the rows are not clustered within a chunk in a way that inflates it), the
  same sign as the 4-chunk probe, 58 of 100 chunks worse. It is **not** a shift of the bulk: the
  median is a millionth, and trimming the extreme 5 % a side leaves +0.00012 of the +0.00079. It is
  the mechanism W4-A named — a 1-ulp attention output flipping a near-tied NVFP4 top-10 route, 775
  rows of 25,500 — read at a row count where the mean is no longer one row's draw.
- **The 4-chunk +0.0019 was one draw of a heavy tail.** The first 1,020 rows of the 100-chunk pair
  give **+0.001903**, reproducing W4-A's probe to the digit; over 100 chunks the same arm reads
  **+0.00079**. With a per-row sd of 0.0943 on those 1,020 rows the SE of that mean is 0.00295, so
  the recorded probe was **+0.64 σ of its own noise** — a number that could not have decided
  anything, and did not: 0.00079 is what the same arm reads at a row count that can.
- **Decision (the agreed rule).** The rule was: flip the default if the delta is noise (95 % CI
  contains 0, or |Δ| < 0.0005); otherwise it stays off. 95 % CI = [+0.00005, +0.00153] excludes 0
  and |Δ| = 0.00079 > 0.0005 → **not noise → default stays `off`**. Against the 0.00158 the T=1
  control has to the 0.05568 bar, the arm spends **half the margin** (0.05410 → 0.05489, still
  0.00079 inside — it is not disqualified, it is a cost the gate condition cannot see).
- Two caveats the orchestrator should weigh. (a) This is a 2.1-σ result on a heavy-tailed
  statistic: a different 100-chunk sample could read anywhere in +0.00005 … +0.0015, and the
  trimmed means say the mean is set by ~250 of 25,500 rows. (b) The speed it buys is not marginal:
  `past` 4,000 decode 32.30 → 22.92 ms/token (−29 %, W4-A §2), and at `past` 16 it is neutral, so
  the arm is worthless unless long-context decode matters — rule 40 makes that a phase-3 item, and
  the pre-MTP decode step is the priority. Recommendation on the record: **arm only, default off**,
  as W4-A left it.
- **This pair is also the reach control for §2.** The instrument moved 775 top-1 ids and +0.00079 of
  KLD mean on a change that touches only the `tokens == 1` attention row — so `--kld-t 1` does
  launch the decode-only kernels, and §2's byte-identical `rows.tsv` is neutrality, not blindness.

## 4. Attribution table — one row per decode optimisation

Bit-identity evidence is the gate each change landed under; **KLD Δ is 0 for everything in the
certified set** (§2), because the set's arithmetic is bit-identical and the T=1 run is the
instrument that reaches it. The one row that is not bit-identical carries its measured Δ.

| # | change (commit) | decode kernel / seam | bit-identity gate evidence | KLD Δ at `--kld-t 1` |
|---|---|---|---|---|
| K1 | routed-expert decode GEMV stages the activation row (`25284a9`) | `gemv_nvfp4_f32_split_grouped` | `the grouped f32 nvfp4 gemv is bit-identical to one launch per expert` (0 words differ, both decode shapes, 1 and 3 groups); `test-gemm-gemv` 59/59; digest `0fbd2d6b82aea526` ×2; 65-id decode sequence identical | **0** (certified) |
| K3 | hyper decode read, up and down to the read floor (`8726439`) | `ew_hyper_down_bf16`, `ew_hyper_up_bf16` | 0 of 5,242,880 mixed bytes, 0 of 8,192 injection words differ; digest `0fbd2d6b82aea526` ×2; 65 decode ids identical | **0** |
| K4 | decode router GEMM, staged cooperative block (`d93e34e`) | `moe_dense_f32_gemm_row_staged` | `dense_f32_row … byte-identical to the fused tile` (4 decode shapes, `test-moe`); digest ×2; lane-gate | **0** |
| R1 | teardown/stderr: `Stream.fill_byte` in `epochs.fillZeros`, one write a diagnostic line, tail stops broadcasting the final id (`87f4330`) | host + `cuMemsetD8Async` | `test-gpu-support` (`fillVoid` + `reset` equivalence); `real_determinism` ROW-DIGEST `0fbd2d6b82aea526` ×2, 0 of 248,320 logits differ | **0** (no arithmetic in the forward) |
| W2-A | `indexer_project_staged`, one block per 8 columns (`b127bb9`) | `indexer_project_staged` | same `index_dot_octet` body, bit-identical by construction; digest ×2; decode ids[0..63] identical across 7 runs an arm | **0** |
| W2-B | GDN decode state in the column thread's registers (`a69c3ea`); decode prologue in one launch (`377de39`) | `gdn_decode_reg_state`, `model_gdn_decode_prologue` | `gdn_decode and gdn_decode_reg_state agree byte for byte` (0 of 6,144 outputs, 0 of 786,432 state bits); `the decode prologue agrees with the three separate launches byte for byte` (0 of 122,880 conv-history …) | **0** |
| W2-C | fused gate/up + `moe_silu_mul` (`1c56965`); `model_moe_combine` column stripes (`1c56965`) | `gemv_nvfp4_f32_split_grouped_gate_up`, `model_moe_combine` | word-identical to the three launches it replaces (in-tree test, 10/1/3 groups); combine `grid.y = 1` vs `10` compared on the same operands (`test-gpu-support`); digest ×2 | **0** |
| W2-D | staged argmax (`1f3f4c1`) | `ew_argmax_partials` + `ew_argmax_pairs` | `ew_outranks` is a strict total order, so a partition maximum equals the row maximum; `test-attn-ew` bit-identity test green; digest ×2; ids 0..63 identical in 7/7 samples | **0** |
| W3-A | routed down GEMV grid-stride over one activation stage (`b1a799a`) | `gemv_nvfp4_f32_rows_block_at`, `groupedRowBlockPasses` | 0 words differ from the per-expert launches at six shapes incl. the multi-pass grids; digest ×2; 65-id sequence identical | **0** |
| W3-B | decode router pair in one launch (`96518fd`) | `moe_router_row_topk` | `the fused decode router is bit-identical to the two launches` — 5 shapes / 3 tie structures, logits + ids + weights words (`test-moe`); digest ×2; ids identical; lane-gate | **0** |
| W3-D | launch-tail folds: finiteness scan rides `model_inject`, `ew_hyper_up_bf16` writes the bf16 word, `model_inject_bf16` reads the GDN out_proj row, `model_sigmoid_mul_bf16` reads attention's bf16 output (`dd16e5a`) | 4 folds, 403 → 361 launches | digest `0fbd2d6b82aea526` ×2; decode ids[0..63] identical across 21 samples | **0** |
| W4-B | `model_moe_combine` writes the residual injection (`b81a87b`); `ew_rmsnorm_grouped` writes the bf16 word beside the f32 one (`2cbc715`) | 2 folds, −20 launches on rank 0 | digest ×2; decode ids[0..63] identical 7/7; `test-gpu-support` green; lane-gate | **0** |
| **W4-A** | **split-K `attn_decode_row` behind `INFERNO_ATTN_DECODE_SPLIT` (`df2ad49`), default off** | `attn_decode_row{,_f16}` | **not bit-identical**: 10 of 6,144 bench outputs differ, worst 3.815e-6 (one body, two reductions — a skipped slot vs a `-inf` probability); `test-attn-ew` new test: 4 of 6,144 differ from the streaming row, rel vs oracle 2.649e-3 inside the 4.0e-3 bound; decode ids 0..63 identical at `past` 16, the 65th differs (198 → 248046); `past` 4,000 all 65 identical | **+0.00079** at 100 chunks (25,500 rows, SE 0.00038, z +2.1); 775 top-1 id flips; **default off** (§3) |

Not in the shipped default, listed so the table is complete: `INFERNO_KV_FP16` (`58e3d02`, default
**off**, measured at T=512: 0.07327 → 0.07413, +0.00086) — it is a prefill-path *and* decode-path
KV-dtype arm, and it stays off. Instruments with no arithmetic: `INFERNO_HOST_GAP` (`5dc4ab1`),
`kernel_audit`'s host/fetch-paced label (`725cba3`), the D2a/MTP probes and manifest typing
(`2dd17bb`, `4b0c26b`, `78bfa49`, MTP stays off the walk), the concurrency instruments
(`242c2f0`). Also in the range and *not* a forward change: `W4-C`'s re-test of K2's banked Q8 arms
(both re-refuted, reverted), `G1` decode graphs (no graph path built).

### 4b. The T=1 forward really runs those kernels — the audit's family table

`INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_SKIP=16 --chunks 1 --kld-t 1` (one decode step, all
four ranks, 1,122 launches, 100 % recorded). Every decode kernel of the set is in the table with
its per-48-layer launch count; the *times* are a cold forward (23.2 % of the wall in launches,
W3-C's label) and are not quoted:

| family | launches | family | launches |
|---|---:|---|---:|
| `gemv_nvfp4_f32_split_grouped_gate_up` (W2-C) | 48 | `gdn_decode_reg_state` (W2-B) | 36 |
| `gemv_nvfp4_f32_split_grouped` (K1 + W3-A) | 48 | `model_gdn_decode_prologue` (W2-B) | 36 |
| `ew_hyper_up_bf16` / `ew_hyper_down_bf16` (K3) | 97 / 96 | `indexer_project_staged` (W2-A) | 12 |
| `moe_router_row_topk` (W3-B) | 48 | `model_inject_bf16` (W3-D) | 36 |
| `model_moe_combine` grid `1x10x1` (W2-C stripes + W4-B ride) | 48 | `model_sigmoid_mul_bf16` (W3-D) | 12 |
| `ew_rmsnorm_grouped` (W4-B fold 2) | 24 | `ew_argmax_partials` + `ew_argmax_pairs` (W2-D) | 1 + 1 |
| `attn_prefill_row` (W3-E; the streaming row, split off) | 12 | `model_inject` (W4-B fold 1 left 12) | 12 |

No `ew_argmax` (one-block) launch and no `attn_prefill_rows` — the staged argmax and the row
kernel are the paths T=1 takes, and `moe_router_topk` / `moe_dense_f32_gemm_row_staged` are absent
because W3-B's fused pair replaced them.

## 5. What this certification is, and is not

- **It is** the statement that the shipped decode path at `1c2f4dc` produces the same scored
  quality as `0a22768` on 1,020 decode-regime positions, and that every change in §4 except W4-A
  is bit-identical by test, digest and argmax chain.
- **It is not** a claim about the T=66 gate value: `0.05482` is a prefill-path number and this
  change set does not move it (`0fbd2d6b82aea526` ×2 in every lane).
- **It is not** a claim that the decode regime reads a different quality level. Over the same 100
  chunks the T=1 control reads **0.05410**, against the T=66 gate's 0.05482 and T=512's 0.05493 —
  inside 0.0007. W4-A §3's "0.07690, not 0.05482" was the corpus' **first four chunks**, not the
  condition (corrected in §0.3). What T=1 *is* different in is **resolution on an arithmetic
  change**: the per-row delta's sd is 0.0603, so the SE of a mean difference is 0.00038 at 100
  chunks (0.0019 at 4) — `--kld-t 1` is a usable gate condition, and it needs ~25,000 rows to
  resolve 0.0005.
- **Run-to-run determinism of the instrument:** the 4-chunk control and the first 1,020 rows of the
  100-chunk control (two separate processes, 70 minutes apart) are **byte-identical**. So §2's
  byte-identical `rows.tsv` between two trees is an equality of the instrument, not a tolerance.
- **It is** a bound on the whole set's arithmetic: the set was designed bit-identical and the
  single arithmetic change is measured in §3.

## 6. Commands

```
# main tree (slot-18 @ 1c2f4dc) and the pre-campaign tree (scratch worktree at 0a22768)
git worktree add --detach /tmp/kld-base 0a22768
(cd /home/gary/dev/inferno/.agents/worktrees/slot-18 && cargo build --release --bin qualitygate)
(cd /tmp/kld-base && cargo build --release --bin qualitygate)

# certification pair (4 chunks of T=1, ~4.5 min each)
tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0,1,2,3 \
  INFERNO_MODEL_DIR=/home/gary/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 \
  INFERNO_GPU_LOCKED=1 <tree>/target/release/qualitygate \
  --base /home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld \
  --chunks 4 --kld-t 1 --out /tmp/kldcert/{base4,main4}
cmp /tmp/kldcert/base4/rows.tsv /tmp/kldcert/main4/rows.tsv

# the W4-A arm at 100 chunks of T=1 (control, then the arm, one lock acquisition)
tools/gpu-lock.sh bash -c '
  timeout 5400 env <common>                       ./target/release/qualitygate … --chunks 100 --kld-t 1 --out /tmp/kldcert/mainT1-100-control
  timeout 5400 env <common> INFERNO_ATTN_DECODE_SPLIT=on ./target/release/qualitygate … --chunks 100 --kld-t 1 --out /tmp/kldcert/mainT1-100-split'
```
