# I-148 — the int8 expert prefill arm: 2.19× of the wall for +0.00009 KLD, and the tile-origin defect that made its numbers unquotable

**Status:** arm built and **default-off** at its best setting (activation block 16);
the tile-origin defect is fixed and gated; **the wall on the fixed tree is owed**.
**Decision:** the flip is the **user's**, not a lane's — the arm is *outside* the bar
by 0.00009, and the standing rule is that a default only moves on a measured KLD
**inside 0.05568**.

## The trade, measured

`qualitygate --base /home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld
--chunks 100 --warmup 1`, one run per arm, T 66 (the harness's own 66-token
forward), and the numbers are per arm, not per configuration:

| arm | KLD mean | against 0.05568 | same top-1 (bar 92.26 %) | ln(PPL/base) (bar 0.00491) |
|---|---:|---|---:|---:|
| row-batched GEMV — **the shipped default** | **0.05457** | inside | — | — |
| int8 prefill GEMM, activation block 32 | **0.05604** | 0.00036 outside | 92.19 % | 0.00222 |
| int8 prefill GEMM, activation block 16 | **0.05577** | **0.00009 outside** | **92.26 %** | **0.00467** |

Halving the activation grid bought 0.00027 (0.05604 → 0.05577) and a top-1 exactly
equal to basalt's. It did **not** buy the bar, by 0.00009 — four ulps of any
instrument we own, and still outside.

`INFERNO_INT8_PREFILL=1` is the A/B arm; `=0` is the shipped row-batched GEMV.

## Block 16 is the floor of the activation grid: there is no arm 8 and no arm 4

The epilogue applies **one activation scale per 16-element MMA k-step** —
`for (step = 0; step < kContractedTile / kWeightBlock; ++step)` with
`step_start = step * 16` — because `mma.m8n8k16` sums all 16 products into one
int32 accumulator. A per-8 scale would need **two scales inside one accumulator**,
which the instruction cannot express. So 16 is not a tuning choice, it is the
shape of the arithmetic, and **0.05577 / 0.00009 outside is where this arm lands**.
The step decay supports the same reading: 0.00027 for the last halving against
~0.0004 predicted linearly, because a block's amax shrinks more slowly each time
(Gaussian `E[max]` 2.35σ → 2.03σ → 1.79σ), so a hypothetical arm 8 would have
arrived around 0.0556 — inside by ~0.0001, i.e. unmeasurably close to the bar.

## The wall: 2.19× is **unverified**, and both sides of the ratio have moved

* The arm's 21,167.5 ms / 193.6 t/s was measured against the day's 46,357.7 ms
  default — 2.19× — **on a kernel that wrote the wrong rows above 64 rows per
  expert**, which a 4,096-token chunk always reaches. Its store count was
  unchanged, so the timing is plausible, but it is not a number about a correct
  kernel.
* The default's side has moved: hyper-connections became a real GEMM (`477a382`,
  46,357.7 → 42,364.1 ms). That kernel is shared by both arms, so the ratio is
  **not rescalable** — proportional or not depends on what fraction of each wall
  the hyper term is, and guessing it is how this project has produced wrong
  numbers before.

**Owed:** one wall on the fixed tree, `perfbench --scenario forward --context
4096 --samples 6 --warmup 12`, `INFERNO_CHUNK_TOKENS=4096`, one card, quiet.
Nothing in this issue quotes a wall until that exists.

## The defect this arm shipped with, and why every gate was green

`expert_int8_mma.cu` launches one block per **64-row tile** (`grid.x =
rowTiles(rows)`), and rows per expert are not capped: a 4,096-token chunk with
top-10 routing over 512 experts puts ~80 rows on an expert, up to thousands.

* **Store:** written at *tile-local* rows into an `out` pointer that was not
  advanced by the tile's origin — so every tile after the first rewrote rows
  `0..row_count` of the same expert.
* **Load:** the shared-tile activation load read *tile-local* rows when the caller
  passed no row map (the contiguous form the microbenchmark uses).
* **`qualitygate` cannot see it:** it scores 66-token forwards, where an expert
  has one or two rows. Every KLD number above is a correct measurement of a path
  that is only correct at that size.
* **No engine-level logit check could see it either:** `forward_logits` refuses
  `count > forward_arena.logits_rows` (66) inline, and `prefill_logits_at` chunks
  at the same bound. There is no call that forwards 4,096 tokens and returns
  logits, which is why the defect was unmeasurable at the shipped chunk.
* **The kernel oracle was green over a broken kernel:** `tools/bench/
  expert_int8_grouped.cu` compared two slots with `rows = min(slot_rows,
  kRowsPerTile)`, so no compared slot ever held a second tile — "0 of 460,800
  differ" and a wrong row origin coexisted for hours.
* **One comparison could never have caught it:** the `down` projection's
  reference is derived from the same corrupted gate/up plane, so the load defect
  cancelled inside the check meant to find it (`down 0 of 409,600` with the store
  fix alone).

**Fixed and gated** (patches below): `row_origin` threaded through the store *and*
both activation loads; the bench samples the **widest** slot with **all** its rows
and exits non-zero when no compared slot crosses the tile. Evidence, same sample
(widest slot 88 rows, two tiles):

| kernel | gate/up differ | down differ |
|---|---:|---:|
| fixed | **0 of 204,800** | **0 of 409,600** |
| pre-fix | **204,800 of 204,800** | 320,000 of 409,600 |

## The engine-level A/B at the shipped chunk, and what it cannot say

`host/tests/real_int8_tiles.rs` runs `forward_ids` on a ladder — 1,024 / 3,072 /
4,096 tokens, the top rung the chunk the wall is quoted at — under both arms, and
`tools/int8_tile_arm_gate.py` compares the last position's top-1 and logit:

| rung | int8 (top-1, value) | GEMV (top-1, value) | Δ | relative |
|---|---|---|---|---|
| 1,024 (control) | 248046, 39.500000000 | 248046, 39.500000000 | 0 | 0 |
| 3,072 | 248046, 39.500000000 | 248046, 38.250000000 | 1.25 | 3.27e-2 |
| 4,096 (shipped) | 248046, 39.750000000 | 248046, 39.000000000 | 0.75 | 1.92e-2 |

**Recorded honestly:** the reported logit is **bf16**, so one ulp is 0.25 = 0.63 %
and this instrument cannot resolve anything finer. It is a sanity check that the
two arms track each other (and that top-1 is identical at every rung), **not** the
gate — the gate is the kernel oracle above. An earlier band of `5e-2` *absolute*
sat below one ulp and was replaced by 5 % relative **after** seeing these numbers;
a ceiling under a single quantum cannot discriminate, and that is why the change is
legitimate rather than a widened gate. To make this instrument decisive, raise
`forward_arena.logits_rows` so a 4,096-token forward can return logits — an arena
decision, not a lane's.

## How to turn the arm on (one line, and it is the user's call)

```text
git apply /tmp/laneA-flip.patch && cargo build --release -p inferno-host --bin qualitygate --bin perfbench
```

Then it is the default with no environment set, and `INFERNO_INT8_PREFILL=0`
restores the row-batched GEMV. The patch carries both arms' numbers in
`int8PrefillEnabled`'s docstring, the grid-floor proof, and the note that the wall
is owed — so the flip cannot be re-read later as an unexamined default.

## Patches, in application order (all verified against `477a382`)

| patch | what |
|---|---|
| `/tmp/laneA-activation16-on-main.patch` | the arm: kernel `kActivationBlock = 16` + `kActivationCluster`, `expert_int8.activation_block_size = 16`, `int8_mma.zig` `activation_block = 16` / `activation_cluster`, half-warp `quantizeCluster`, bench's activation-block constant. **No flip.** |
| `/tmp/laneA-roworigin-fix.patch` | the contract: `row_origin` through the store and both activation loads, passed as `row_base` by `gate_up` and `down`. Carries lane B's store half; if lane B's own fix lands, take only the load half. |
| `/tmp/laneA-int8-tile-gate.patch` | the check that would have caught it: bench samples the widest slot with all rows and refuses a vacuous sample, plus `host/tests/real_int8_tiles.rs` and `tools/int8_tile_arm_gate.py`, registered in `tools/real_checkpoint_gate.py`. |
| `/tmp/laneA-flip.patch` | default-on, with the trade written into the code. `exec.zig` only. |

Constant agreement is the trap that produced the dead `slot-6` tree: the kernel's
`kActivationBlock`, `int8_mma.zig`'s `activation_block` and
`expert_int8.activation_block_size` are **three** places and must be one number.
The arm patch sets all three; verify with

```text
grep -o 'kActivationBlock = [0-9]*' core/src/kernels/expert_int8_mma.cu; \
grep -o 'activation_block: u32 = [0-9]*' core/src/kernels/int8_mma.zig; \
grep -o 'activation_block_size: usize = [0-9]*' core/src/weights/expert_int8.zig
```
