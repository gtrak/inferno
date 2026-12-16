# NIGHT PLAN — 2026-12-16: beat basalt on prefill, start decode

Written 01:35, after `0ad38f6` (fragment fix, 4,025 t/s) and the attribution sweep (`fb510d1`).
Rule 40 order: prefill first, decode second, everything else after.

## Targets (numbers, not vibes)

| | now | basalt | target tonight |
|---|---:|---:|---|
| 16k warm wall (walk 2,048, split 14/12/10/12) | **4,070.265 ms = 4,025 t/s** | 4,164 ms = 3,934 avg | hold |
| ... their steady | | 3,437 ms = 4,767 | **≤ 3,437 ms (beat)** |
| ... their tail | | 2,979 ms = 5,500 | stretch |
| KLD T=66 / T=512 | 0.05613 / 0.05522 | bar 0.05568 | reclaim 0.00045 at ≤ +124 ms |
| decode, layer-split | **never measured** | 102–192 raw, 250–500 w/ spec | baseline + MTP path started |

Digest baseline at the shipped shape: `58d29f013e3f87df` (16,384 tokens, walk 2,048).

## The map: what stands between 4,070 and 3,437 (per-region gap, +755 ms/stage)

| region | ours Σ4 /stage | theirs /stage | gap/stage | state |
|---|---:|---:|---:|---|
| GDN family | 757 | 417 | **+340** | scan instruction-bound (2.33× its floor); projections fold-bound (fold-free 1.25–1.35×, −400 ms Σ, is a KLD arm) |
| hyper read | 515 | 282 | **+233** | 1/M VRAM-bound: M=64 needs 2.95 MB, 413 KB free |
| routed MoE | 720 | 651 | +69 | 1.11×, level; fragment fix landed; gather/quantise ALU 53.8 % |
| QSA proj + attn | 435 | 371 | +64 | `attn_prefill_rows` 1,119 Σ, 1.19× |
| router/shared/PLE | 151 | 102 | +49 | 2.50× / 1.34× / 1.36× |
| indexer | 123 | 297 | −174 | we win 0.41× |
| **total** | **2,707** | **1,952** | **+755** | |

Per-rank forward on the fixed tree (same run): 3,040.6 / 3,382.0 / 3,700.4 / **4,045.8 ms** — the wall
is rank 3's forward (12 layers, hop wait 1,268.9 ms, compute 2,682.9 ms); Σ compute 10,755.5 ms.

## Queue

| # | item | deliverable | gate |
|---:|---|---|---|
| **Q1** | **QSA attention** (`attn_prefill_rows`, 1,119 Σ, 1.19×): ncu → name the term → cut it | bench ≥ 1.15× + an engine arm (wall) | digest (byte-identical) or KLD |
| **Q2** | **GDN family** (3,029 Σ, 1.82×): scan (instruction-issue bound) and/or `gemv_q8_rows_mma32_batched` projections (1,463 Σ) | bench + engine arm | digest; fold-free is an arithmetic arm → KLD |
| **Q3** | **hyper read + crumbs** (515 + 49/stage): M=64 is VRAM-blocked (2.95 MB vs 413 KB free); router 2.50×, shared 1.34×, PLE 1.36× | bench + arm | digest |
| **Q4** | **quality leg**: `EXPERT_MMA=bf16` (−0.00028, ~+12 ms), hyper single-term per layer (~25/96, −0.00017, ~+110 ms) | KLD arms (11 min each) + T=66 100-chunk gate | T=66 ≤ 0.05568 |
| **Q5** | **decode**: measure the baseline in **layer-split** (never measured); decompose; start MTP/spec (weights on disk, 2.70 GB; gate = byte-identical tokens) | baseline number (t/s, ms/token) + decomposition + first spec step | byte-identical tokens |
| **Q6** | **after the kernels**: re-price the split (`tools/split-quick.py`, one forward → 16,215 splits; 14/26/36 re-opens), re-measure the 232k curve | wall arm | — |

## Rules of the road tonight

- One GPU user at a time: wall/decode arms under `tools/gpu-lock.sh` (blocking); a `qualitygate` run
  uses **all four cards** (7.4 GB per card) — never start one beside a wall arm, and never beside
  another qualitygate. KLD arms are ~11 min each (100 chunks, T=512), 4-chunk probes ~100 s.
- No commits while an arm samples (rule 36); no builds during an arm (rule 10); `timeout` everywhere.
- **Worktrees: the 4 persistent slots `.agents/worktrees/slot-15|16|17|18`** (git worktrees at the
  current HEAD), never pi-subagents `worktree: true` — a managed worktree is DELETED on timeout
  cleanup and that is how a lane's tree was lost twice on 2026-12-16 (its patch alone survived in
  the run's `worktree-diffs/`). Dispatch with `cwd: /home/gary/dev/inferno/.agents/worktrees/slot-N`
  and `worktree: false`; one lane per slot; reset a slot to HEAD (`git -C <slot> reset --hard <HEAD>`
  + `git -C <slot> clean -fd`) before handing it to a new lane. The shared tree is the parent's to
  build and measure.
- Disk is 34 GB free — don't leave worktrees or big /tmp trees behind.
- Every arithmetic change is a KLD arm; every non-arithmetic change holds the digest.
- Commit every green step immediately, code and the note that carries its numbers separately.

## Lane assignment at 01:35

- **L1 (decode baseline + MTP start)** — measure `perfbench --scenario decode` in layer-split
  (`--dense-mode layer-split`), at 4k context first with `--steps 64`; report t/s and ms/token; then
  find where a decode step spends its time (per-region/per-launch), and write the MTP/spec plan +
  the first step of it.
- **L2 (Q1: QSA attention)** — `attn_prefill_rows`.
- **L3 (Q2: GDN family)** — scan / projections.
- Parent: quality legs (Q4) on the cards between arms, integration, the 16k wall, the night ledger.
