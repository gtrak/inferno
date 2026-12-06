# Pivot: single-GPU structure first. TP4 and library GEMMs are parked, with re-entry conditions.

## Why (the user's call, and the arithmetic agrees)
Per token, on the shipped tree, on **one** card:

| regime | ours | baseline | deficit |
|---|---:|---:|---:|
| prefill | **11.30 ms/token** (88.48 t/s) | basalt 1,755 t/s = 0.57 ms | **20×** |
| decode | **70.73 ms/token** (14.1 t/s) | basalt ~100 t/s = 10 ms | **7×** |

**Decode is 6.3× slower per token than prefill, and it should be the other way round**: one decode step touches ~10.6 MB of weights plus a KV row, where a prefill
token amortises the same weights over 4,096 rows. So decode's deficit is the *larger* structural failure and it is entirely single-card.

Multiplying a weak structure across four cards multiplies the weakness: TP4 at 88 t/s buys ~300 t/s and still loses to 1,755. A library GEMM cannot fix a shape
problem whose real cause is that the expert family runs a **GEMV because W4A4 is refused** — the library refuses the same dtype pair (`MIXED_AB` unsupported).
**Both postponed tracks were compensating for structure, not replacing it.**

## What "the right basic structure" means, as six checkable properties
1. **One dispatch authority.** Host issues **O(1)** launches per forward. Today: **87,179 launches per 4,096-token forward**, and **host-blocked 5.25 → 6.84 ms/token,
   linear in tokens**. Property: the host's per-forward work is independent of token count and of layer count.
2. **One tiling family, M-aware.** A single GEMM kernel with an `M=1` fast path and an `M≥64` tile path. Today: **eight bespoke GEMV-derived families**, each capped by its
   shape at 2.6–10 % of the library's rate.
3. **Quality-clean tensor cores by construction.** The two-term hi/lo activation split (`_f32x`, keeps **~2⁻¹⁷** of the operand) generalised to the expert and dense paths, so
   tensor cores become available **without** W4A4 or W8A8 — both refused on measurement. This is the structural answer to "fast but lossy", and it already exists for one family.
4. **Decode at its byte floor.** ~10.6 MB/step at ~600 GB/s effective = **~18 µs of bytes**; we are at 70.73 ms. The gap is dispatch and kernel-count, not bandwidth.
5. **262k on one card, with a stated budget.** We are ~1.03 GB short today with layer-sharded KV as the planned fix; layer sharding is TP4-flavoured. Single-GPU needs the
   budget written down: weights + experts + KV + arena + scratch ≤ 16.6 GB at 262,144 tokens, and the largest term named.
6. **No env-var-dependent shipping.** Every default is either **on-and-gated** or **off-with-a-cited-refusal**, and a test asserts that a flag with a measured win cannot silently
   be default-off. Tonight's confusion — the board quoting an opt-in arm as shipped for five stages — is this property missing.

## Order of work
1. **Noise floor** (lane DJ, running) — property 3's precondition: which arms are numerically shippable at all.
2. **Two-term split generalised** to the expert path (63.2 % of the prefill wall) and dense, so property 3 holds.
3. **Dispatch consolidation** — property 1. This is the structural item the copies pointed at.
4. **Decode** — property 4, and on the evidence the largest single-card deficit.
5. **262k budget** — property 5, written down and checked against the arena.
6. **The flag-discipline test** — property 6, cheap, and it stops the campaign from repeating tonight.

## Parked, with re-entry conditions
- **cuDNN / cuBLASLt (I-138).** Re-enter when **property 2 and 3 hold** — i.e. when the projections are one M-aware family with a quality-clean operand. Then a library is a
  drop-in comparison against a fair yardstick instead of a rescue. Findings kept: `MIXED_AB` unsupported; cuDNN fused SDPA 6.55× on dense causal; cuDNN GEMM numbers are
  fake (buffer untouched); FP8 GEMM is provably bit-identical to `ref/`; G1 permits the link; the stage-89 peaks were 3–4× too generous
  (`.agents/design/peak-rebase-2026-12-05.md`).
- **TP4 / EP (I-097) and layer-sharded KV (I-042).** Re-enter when **one card is within ~2× of a defensible roofline**. Until then four cards would produce a number that
  measures the structure rather than the parallelism.

## The structural fact that has to be fixed first: there is no single-GPU mode
```zig
// core/src/mem/placement.zig:31
/// Ranks the engine runs on: one per GPU on this machine.
pub const rank_count: u32 = 4;
```
**`rank_count` is a compile-time 4 and nothing reads it from the environment.** Every number this project has quoted is therefore a **four-card expert-parallel** number, including
"88.48 t/s prefill" and "14.1 t/s decode". There is no one-card measurement to optimise, because **the one-card structure does not exist**.

That is the same disease as the GEMV and the flags: the cluster shape was chosen early (episode I-105's EP skeleton), and every later conclusion inherited it without anyone asking
whether the single-device path should exist at all. **A "single-GPU speed" objective is therefore a build task, not a measurement task**, and it is the first one.

Required: `rank_count = 1` reachable without editing source (a build option with the default unchanged), dense weights resident, experts **streamed** through the existing fetch
pool (480 hot slabs + pool is already sized for one card: the log shows 5,728,960,512 B free beside the arena), KV at the configured context, and **the same refusal codes**
when it does not fit — never an `assert`.

## Parallelism policy: four cards as four independent lanes, in two tiers
The user's instruction is that independent work may be parallelised across four GPUs. It can, with one rule, because **the interference mechanism is our own host-boundness**
(host-blocked copies are 46–60 % of the wall): four concurrent lanes contend for the 24-thread CPU and for host-side assembly, so a *wall* number taken in parallel is not a
wall number.

**Tier S — screening, 4 lanes in parallel, one card each.** Use to *kill* arms cheaply: if an arm is not >10 % different from the baseline while four lanes are running, it is
dead and needs no confirmation. Never quoted. Requires: `CUDA_VISIBLE_DEVICES=<n>` per lane, and a **per-card** lock so lanes cannot collide (`tools/gpu-lock.sh --card N`).
Checks that must hold for a lane to count as independent: separate worktree, separate process, its own card, its own arena, **no shared writable file**.
Independent resources: each card has its own ×4 PCIe slice (~7.11 GB/s), its own clocks and power. Shared and therefore suspect: CPU, host RSS/page cache (one run is
41.7–45.9 GB against a 62 GB box — **four concurrent full loads are not obviously possible; measure before assuming**), and the disk.

**Tier C — confirmation, one lane, quiet box, global lock.** Every number that gets quoted: ids, hash, chunk, context, `--warmup 12`, `outcome=reported`, and a statement that no
other lane touched the cards. **Screening may propose; only Tier C disposes.**

## Dispatch order after the pivot
1. **`rank_count = 1`** — the structural prerequisite (above). No GPU needed to write it.
2. **Noise floor** (DJ, in flight) — decides which built arms may ship at all.
3. **Two-term split generalised** to the expert path (63.2 % of the wall) so tensor cores are available without W4A4.
4. **Dispatch consolidation** — 87,179 launches per forward down to O(1); the copies point at it.
5. **Decode** — 70.73 ms/token against a ~18 µs byte floor.

## Staging, as instructed (user, 2026-12-05)
> "if we achieve basalt single-gpu speeds, see if we can take it further for a bit, then double-back to tp4 ep4"

**Stage 1 — reach basalt-class speed on ONE card.** Target to be pinned with a *measured* single-GPU basalt number, not an inferred one. Their served config on this box is a
**4-card layer-split** (`--layer-split 9,21,35`) at decode **102 t/s** / pp16k **2,298 t/s**, so that is an upper reference and **not** the single-card target; the single-card
figure has to come from their own single-GPU measurement or none of it is comparable. **Open item: find basalt's one-card number before declaring stage 1 met.**

**Stage 2 — push past it for a while.** Only after stage 1 is measured and met: the levers already identified and priced (int8/integer expert inner product, the hi/lo split,
dispatch consolidation, decode's 70.73 ms/token against an ~18 µs byte floor).

**Stage 3 — double back to TP4/EP4.** The foundation is being laid now, deliberately: lane DK is making `rank_count` a **build option with the default unchanged at 4**, so
reintroducing TP4/EP4 becomes *a dimension of the same code* rather than a fork. Layer-sharded KV (I-042) and EP residency return in stage 3, and only then does the
residency/pipeline comparison with basalt's production placement become meaningful — because by then we would be comparing placements at comparable per-card speed rather than
comparing our development structure against their shipped one.

**What must not happen in stages 1–2:** no multi-rank work, no library GEMM wiring, no placement changes. Those are stage 3, and starting them early is how this campaign ended up
with four-card numbers quoted as if they described one GPU.
