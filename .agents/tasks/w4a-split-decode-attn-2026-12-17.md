# W4-A — split-K `attn_decode_row`: the long-context decode step, and its KLD arm

Slot-15, 2026-12-17, from main `e99d16b`. W3-E left the decode step's single query row
at **809.1 µs a launch** (`attn_prefill_row`, one warp a head) and priced the remainder:
32 warps a head is 38× faster and is a different reduction, so it owes a KLD arm. This
lane builds that form, wires it behind the decode row path, measures it, and runs the
arm.

## 1. What landed — `attn_decode_row`, 37.3 µs a launch (21.9×)

`attention.cu`: `attn_decode_row{,_f16}` — the existing `attn_decode_body` (32 warps a
head: score the residue classes of the selection into hard-wired shared memory, one
dense softmax over `probabilities[count]`, accumulate the values per warp, sum the 32
partials) called at the row geometry (`decode_row_head_dim` 256, one 256-dim pass) with
the query's position read from the launch's `positions` buffer, exactly as
`attn_prefill_row` reads it. No new arithmetic: one body, one spelling, two launch
shapes.

`attention.zig`: `prefillScalarRow` stays the streaming row (the `rows == 1`
byte-identity gate); `prefillScalarSplit` is the new launch (grid `heads`, block
`decode_warps * 32`, the same arguments minus `rows`/`head_dim`/`passes`). The dispatch
in `prefillScalar` picks between them on `self.decode_split`, read once at init from
**`INFERNO_ATTN_DECODE_SPLIT`** (`on` | `off`; registered in `host/build.rs`'s scan) —
the `kv_fp16` pattern, and **default off**: no quality-bearing default flips in a lane.

`tools/bench/attention_decode_row.cu`: two arms added — the production kernel timed, and
the production kernel against the streaming row on a list with two `-1` slots and two
slots past the position (the two reductions mask differently: a skipped slot against a
`-inf` probability).

### Bench (`tools/bench/attention_decode_row.cu`, 50 iterations, count 2,049, position 4,000)

| arm | µs a launch | vs shipped `attn_prefill` | vs `attn_prefill_row` | outputs differ |
|---|---:|---:|---:|---|
| shipped `attn_prefill` (grid 6 × 128) | 1,885.4 | 1.00× | — | — |
| W3-E `attn_prefill_row` (fixed 4-warp) | 818.7 | 2.30× | 1.00× | **0 of 6,144** |
| `attn_decode` (runtime `passes`/`head_dim`) | 49.6 | 38.0× | 16.5× | 10 of 6,144, worst 3.815e-6 |
| **`attn_decode_row` (the arm shipped here)** | **37.3** | **50.6×** | **21.9×** | 10 of 6,144, worst 3.815e-6 |
| `attn_decode_row`, masked list | — | — | — | 14 of 6,144, worst 7.629e-6, violations 2 = expected |

The compile-time geometry is worth 12.3 µs over the runtime-typed `attn_decode` (49.6 →
37.3), the same reason `attn_prefill_row` beat its general form: `head_dim` and `passes`
stop being loop guards.

## 2. Engine walls — the context term is closed

`perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64
--samples 6 --warmup 1`, four ranks under the whole-box lock, `INFERNO_SHARD_LOAD=1`,
control = default, arm = `INFERNO_ATTN_DECODE_SPLIT=on`, same binary (core stamp
`8697bfae993fcf62`, tree `e99d16b` + this lane's commit). Ledger entries reported; the
4,000-token arm's study hash is `4871e42b3cf18425` (W3-E's).

| arm | median ms / 64 steps | ms/token | t/s | p10 / p90 | per-rank lines (0/1/2/3) |
|---|---:|---:|---:|---|---|
| `past` 16 control | 1,414.626 | **22.103** | 45.24 | 1,414.132 / 1,428.383 | 6.065 / 11.079 / 15.348 / 20.450 |
| `past` 16 arm | 1,404.246 | **21.941** | 45.58 | 1,403.824 / 1,408.508 | 6.026 / 11.065 / 15.276 / 20.314 |
| `past` 4,000 control | 2,066.927 | **32.296** | 30.96 | 2,065.759 / 2,067.924 | 8.712 / 16.185 / 23.035 / 30.641 |
| `past` 4,000 arm | **1,466.852** | **22.920** | **43.63** | 1,466.237 / 1,469.550 | 6.315 / 11.532 / 15.997 / 21.284 |

- **`past` 4,000: −600.1 ms over 64 steps = −9.376 ms/token (−29.0 %), 30.96 → 43.63 t/s
  (1.41×).** W3-E's tree read 32.854; the control reproduces it to −1.7 % (box noise).
- **The context delta is now +0.82 ms/token** (was +10.19 on W3-E's tree, +22.5 before
  it): 3 launches a rank × 37.3 µs × 4 ranks = 0.45 ms/token of it, the rest the
  indexer/gather growth W3-E measured at 0.05 ms/token. **`past` 4,000 is now within
  3.7 % of `past` 16** (1,466.9 vs 1,414.6 ms).
- **`past` 16: −10.4 ms over 64 steps (−0.73 %), 22.103 → 21.941 ms/token.** At `past`
  16 the selection is 17 keys, so 3 launches × 4 ranks pay ~0.16 ms/token; the rest of
  the 10 ms is the same direction on the p10 (1,414.132 → 1,403.824) with the p90 tight.
  Not a claim of a 0.7 % win — the context term is the finding.

### 64-step decode ids (`INFERNO_DECODE_IDS=1`)

- `past` 16: **ids 0..63 identical** to the control's chain
  (`279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,…`);
  the **65th** id (the unconsumed final step's) differs: control `198`, arm `248046`.
  That is the arithmetic change, and it is 1 ulp away from changing nothing on this
  prompt for 64 steps.
- `past` 4,000 (the cycled 8-id prompt): all 65 ids identical in all 7 samples of both
  arms.

## 3. The KLD arm — and the instrument does not reach the kernel

### `--chunks 4 --kld-t 512` (the recorded probe): **identical, because the arm never runs**

| arm | KLD mean | median | p99 | max | same top-1 | mean \|dlogp\| | ln(PPL/base) |
|---|---:|---:|---:|---:|---:|---:|---:|
| control | 0.07327 | 0.00401 | 0.9460 | 1.7475 | 94.12 % | 0.11376 | −0.00188 |
| arm | 0.07327 | 0.00401 | 0.9460 | 1.7475 | 94.12 % | 0.11376 | −0.00188 |

- The control reproduces the recorded probe **to the digit** (0.07327 / 94.12 % /
  0.11376, `.agents/tasks/kv-fp16-2026-12-17.md` §1).
- **`rows.tsv` is byte-identical between the two arms** (`cmp` clean, 1,020 rows). That
  is not neutrality, it is reach: at `T 512` a chunk is **one forward of 512 rows**, and
  `attend` sends `tokens > 1` (with `prefillRowsUsesMma(shapes)`, true for this
  checkpoint) to `attn_prefill_rows`. **The decode row kernel is not launched at all.**
- **The same blindness covers `--kld-t 66`** (8 forwards of 66 rows a chunk: still
  `tokens = 66 > 1` → `attn_prefill_rows`) and every other `T >= 2`. The changed kernel
  is reachable only at `tokens == 1` — the decode step — because a `rows == 1` prefill
  tail would need `T % 32 == 1` and is not what the gate runs.
- **So the T=66 100-chunk pair was not spent** (2 × ~15 min of exclusive GPU for a
  number this arm cannot move; the shipped 0.05482 stands unchanged, and the prefill
  digest below measures that it is unchanged). What the gate condition cannot see, the
  next section measures instead.

### `--chunks 4 --kld-t 1` — the only instrument that reaches the kernel

At `T 1` each of the 511 forwards in a chunk is one token: `tokens == 1` → `attendRow` →
`prefill(rows = 1)` → **the dispatch this lane changes**. Same base, same binary, only
the env var differs.

| arm | KLD mean | median | p99 | max | same top-1 | mean \|dlogp\| | ln(PPL/base) | PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 0.07690 | 0.00397 | 1.0192 | 2.2022 | 94.71 % | 0.11609 | +0.00486 | 2.0473 |
| arm | 0.07880 | 0.00399 | 1.0816 | 2.6217 | 94.80 % | 0.11566 | −0.00084 | 2.0356 |
| Δ (arm − control) | **+0.00190** | +0.00002 | +0.0624 | +0.4195 | +0.09 pt | −0.00043 | −0.00570 | −0.0117 |

- **The mean moves +0.00190 (1,020 rows, 4 chunks), and it is a tail, not a shift.** The
  per-row delta's **median is −1.8e-7**; the largest single row is **+1.36** (70 % of the
  whole mean delta) and the top five rows sum to 244 % of it with the negatives offsetting
  (−0.54 … −0.38). 525 rows move by more than 1e-3, 15 of 1,020 same-top-1 flags flip,
  net +0.09 pt. That is the NVFP4 router's discontinuity: a 1-ulp attention output flips a
  near-tied top-10 expert route, and over 2,044 one-token forwards (48 layers each) that
  happens a handful of times.
- **Read it as a number with its regime attached.** `T 1` is not basalt's condition: its
  control reads 0.07690, not 0.05482, because the forwards are 1 token wide (the router
  sees one token, the expert set is small, the route readback dominates the wall: 43 s a
  chunk). The comparable numbers for the shipped default are T=512's 0.07327 and T=66's
  0.05482, and neither of those launches this kernel. What this pair says is: **in the
  regime where the kernel runs, the arm moves the mean KLD by +0.0019, the median by
  nothing, and the tail by up to −0.5/+1.36 on a handful of rows.**
- It is the same sign and the same mechanism as the fp16 KV arm's +0.00086 at T=512; it is
  larger because the instrument is 500× more forwards and therefore 500× more chances to
  flip a route.
- No 100-chunk `T 1` run was spent (2 × ~30 min): the decision the orchestrator has to
  make does not turn on the thousands-of-rows precision of a number whose regime is
  different from the bar's.

**Recommendation: arm only — default stays `off`.**
The speed is unambiguous (past 4,000: −29.0 %, the context term is nearly gone; past 16:
neutral). What blocks a default flip is that the arm's quality cost lands in a regime the
gate condition cannot measure: the T=66 number is blind to it, and the one instrument that
sees it reads +0.0019 KLD mean (tail-driven). Flipping a default on an arithmetic change
whose only measurable quality delta is adverse is the orchestrator's call, not a lane's,
and if it is flipped the tail is what it spends. A cheaper follow-up exists if wanted:
`--kld-t 1 --chunks 100` for both arms (~2 × 30 min) to turn 4 chunks of 1,020 rows into
51,000.

## 4. Gates

| gate | result |
|---|---|
| `tools/bench/attention_decode_row.cu` (50 iters) | 37.3 µs production kernel; 10/6,144 differ worst 3.815e-6; masked list 14/6,144, violations 2 |
| `zig build test-attn-ew` (default arm) | **53/53 passed**. New test: "the split-K decode row matches the fp32 oracle and is one ulp off the streaming row" — 4 of 6,144 outputs differ from the streaming row (worst 1.907e-6), rel vs oracle 2.649e-3 inside the 4.0e-3 bound every other kernel is held to; masked list 2 of 6,144, violations 2. The test sets `decode_split = true` itself, so the split kernel's arithmetic was exercised green in this default-arm run |
| `zig build test-attn-ew` with `INFERNO_ATTN_DECODE_SPLIT=on` | **passed, exit 0** (re-run on a free box at 20:38; the 20:23 attempt landed on another lane's quad-rank `real_determinism` — 44 of 53 failed in CUDA context creation, including every elementwise test, so that run was invalid as evidence). The byte-identity test prints 0 of 12,288 bytes differ on both lists under this arm too, because it launches `prefillScalarRow` by name |
| prefill digest `INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384`, default | **`0fbd2d6b82aea526` ×2**, 0 of 248,320 logits differ |
| prefill digest, `INFERNO_ATTN_DECODE_SPLIT=on` | **`0fbd2d6b82aea526` ×2**, 0 of 248,320 logits differ — the arm does not touch the prefill path |
| `tools/lane-gate.sh` (fast, default arm) | **passed**: fmt, ReleaseSafe build, `test-cpu` 49.9 s, quad-rank group 113.5 s, cargo fmt, clippy `-D warnings`, `cargo build --release` |

## 5. Commands

```
/usr/local/cuda/bin/nvcc -gencode arch=compute_120a,code=sm_120a -O3 \
    -o /tmp/attention_decode_row_W4A tools/bench/attention_decode_row.cu
tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0 /tmp/attention_decode_row_W4A 50

cargo build --release --bin perfbench --bin qualitygate
tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0,1,2,3 \
  INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 \
  ./target/release/perfbench --scenario decode --dense-mode layer-split --context 4096 \
  --steps 64 --samples 6 --warmup 1                       # past 16; add the ids for 4,000
  [--ids "$(python3 -c 'print(",".join(str(x) for x in ([279,2614,10895,11,321,3019,25522,1518]*500)[:4000]))')"]

tools/gpu-lock.sh env INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 \
  INFERNO_SHARD_LOAD=1 INFERNO_GPU_LOCKED=1 [INFERNO_ATTN_DECODE_SPLIT=on] \
  target/release/qualitygate --base /home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld \
  --chunks 4 --kld-t 512 --out /tmp/w4a/kld4-control        # 0.07327 both arms, rows.tsv equal
… --chunks 4 --kld-t 1 --out /tmp/w4a/kldT1-control         # 0.07690 control / 0.07880 arm

tools/gpu-lock.sh env INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 \
  INFERNO_SHARD_LOAD=1 INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 \
  [INFERNO_ATTN_DECODE_SPLIT=on] cargo test --release --test real_determinism -- --nocapture
tools/lane-gate.sh
(cd core && zig build test-attn-ew)                        # and again with the arm on
```

## 6. Open

- **The default is off.** Flipping it is the orchestrator's call on §3's numbers. If it
  flips, the shipped decode ids move: the 65th id of the 16-token prompt's 64-step chain
  (198 → 248046) is the recorded difference.
- **`T 1` is now the instrument for decode-form arithmetic changes**, and it is not
  basalt's condition: 0.07690 control against 0.05482 at T=66. A decode-regime quality
  baseline does not exist in this repo yet; this lane records its first pair.
- Above 4 k the decode attention is flat (the selection is capped at 2,049) — the
  remaining context term is the indexer's block-score pass (W3-E, 0.05 ms/token at 4 k;
  0.69 ms/token a rank at 262 k).
