# HANDOFF — prefill (shelved 2026-12-17 ~05:40; decode campaign next)

## State at shelving (tree `a7f7015`, digest `0fbd2d6b82aea526`, KLD T=66 **0.05482** = 0.00086 inside the 0.05568 bar)

Shipped defaults: walk 2,048 (`INFERNO_MICRO_BATCH`), **split 14/12/10/12** (`balanced_ranges`,
boundaries 14,26,36), **hop depth 2** + 8 MiB tier mapping reserve, hyper two-term on layers 0–5
(`INFERNO_HYPER_SINGLE_TWO_TERM`), hyper read fused + ldmatrix (two-term 1.162×, one-term
1.046×, `0920680`), GDN scan `blocked` solve + `gdn_split_pair` (1.083×), MoE pair `tile_n=32` +
copy-form, MoE down two-regime, QSA `q_proj` headgroup 4, GDN projections stride 48 B.

**Numbers (16,384-token chunk, walk 2,048 = 8 slices, context plan 262,144):**

| measure | value | note |
|---|---:|---|
| `--scenario forward` wall (past 49,152, 6+12) | 3,690.037 ms = 4,440 t/s | `q-split14`; **with-join control** (every chunk drains) |
| rank 0 compute after hyper merge (`0920680`) | 2,705.3 ms | `q-hyper` voided arm, compute line; was 2,743.7 |
| `--scenario stream` steady (chunks 2–6, one thread/rank alive) | **2,694–2,740 ms = 6,000–6,088 t/s** | `f438147` `stream 232k`, chunk medians n=7 |
| stream chunk 1 (cold + fill) | 4,728 ms = 3,466 t/s | excluded from steady |
| **232k stream prompt whole-prompt avg** | **42,222 ms = 5,505 t/s** | was 3,254 avg with the per-chunk join |
| far end (chunk 14, 229k ctx) | 2,992 ms = 5,475 t/s | −9 % from 100k → 229k (attention/indexer growth) |
| KLD T=66 / T=512 | 0.05482 / 0.05425 | 100-chunk qualitygate; T=512 is the fast arm |

vs basalt (205k read @12,288 chunks): 3,934 avg / 4,767 steady / 5,500 tail → we are **1.40× avg,
1.26× steady, level at the tail**. Wall model: `wall = Σ/8 + 7/8·max` (flow-shop, residual ≈ 0);
streaming removes the `7/8·max` fill, leaving the slowest rank's own slices.

Per-rank compute at `q-split14` (pre-hyper): 2,743.7 / 2,510.2 / 2,300.8 / 2,528.3; after hyper
−38.4 ms on rank 0 only → **r0 2,705 / r1 2,462 / r2 2,290 / r3 2,515** (rank 0 = max, layers 0..13).

## What moved tonight (all merged; see `NIGHT-LEDGER-2026-12-17.md`)

- **Long-prompt cliff diagnosed and fixed**: 13/13/10/12 put 13 layers on rank 1 (6,656 tier
  slabs vs 3,904-slab pool) → rank 1 fetched 1,096 → 5,420 slabs (15 GB) at depth, curve 229k
  1,975 t/s. Reverted default to 14/12/10/12 (`a5edc43`): curve flat (3,419 → 3,204). Cost +65 ms
  on the single-chunk 16k wall; `13/13/10/12` stays as `INFERNO_SPLIT_RANGES=13,26,36`.
- **Cross-chunk overlap** (`f438147`, note `cross-chunk-stream-2026-12-17.md`): the drain was the
  harness (`forward_four_ranks` spawned+joined 4 rank threads per chunk), not the engine — with
  one thread per rank alive across the prompt the same `forward_ids` calls stream slices across
  chunk boundaries. Identity: byte-identical on the 66 × 248,320 logits window of every chunk's
  final slice (`host/tests/real_stream_chunks.rs`, 90 s). New `--scenario stream` in perfbench.
  Production `openSequence` (`loaded.zig:7886`) already loops chunks in one call per rank with no
  barrier; the server has no real multi-rank prefill driver yet — wire it to the sequence ABI
  from persistent rank threads, not a loop of `forward_ids` behind a `join`.
- **Hyper read 1.162× (two-term) + 1.046× (one-term)** (`0920680`, note `hyper-read-2026-12-17.md`):
  ldmatrix fragments, aligned block, L2-prefetched epilogue; byte-identical.
- **Negative results recorded** (no code): GDN stage-D product fusion 0.974× (`c441415` —
  halved active warps 16→8, stage D latency-bound at 1 blk/SM); MoE pair down-epilogue store hint
  `__stcs`/`__stwt` ≤1.0069× (`ecc504a`); **engine trace closed the 1.23× pair residual** — the
  engine runs `moe_grouped_gemm_inplace_pair` at its solo bench rate (169.41 µs/launch r1 vs
  170.16 pair-alone = 1.005×), 1,703.07 Σ4 = 60.3 % of routed_experts = 11.5 % of wall×4.
- **Quality**: T=66 bisect read 0.05482 (`blocked`) vs 0.05567 (`blocked_col`) → `blocked_col`
  reverted to an arm (`6e68969`); margin restored to 0.00086.

Caveat carried: the last several arms (232k stream, `q-hyper`, the audit run) were **voided on
`load_average.one` jitter** from other processes on the box; per-chunk medians are tight (n=7)
but a clean `outcome=reported` arm is owed for the record.

## What is left, priced (do these before touching the next big thing)

1. **Clean reported arms** (one quiet box): `--scenario stream --prompt-tokens 232448 --samples 6
   --warmup 1`, and `--scenario forward` (the with-join control, 3,690 → ~3,651 expected after
   hyper). Decide whether `--scenario curve` switches `sample_curve` to the streaming driver (the
   note calls it a one-line follow-up; today curve = with-join control).
2. **Steady state is now the max rank's compute**: r0 2,705 ms, Σ/4 = 2,493 → balancing is worth
   up to **+8.5 % (≈ 6,500 t/s)**. Every split change must be re-checked on the 232k stream
   (rank 1 pool thrash at 13 layers; `14,25,36`/`13,25,36` were worse or cold). `INFERNO_SPLIT
   _RANGES=13,26,36` is the short-chunk arm but thrashes at depth under the *with-join* curve —
   with streaming, a receiving-rank max would also expose the one exposed hop copy per boundary
   (item 4).
3. **Context growth**: 100k → 229k −9 % (attention 2.0×, indexer 4.6× at 262k per `ad43352`'s
   table; block scores 7.3×). Attack indexer block-score tile first, then the attention row
   path; goal keep the far end at 6,000 t/s.
4. **Core polish owed by streaming** (note §"What a pure streaming prefill ABI still owes"):
   (a) `next_width = 0` on a chunk's last slice → chunk k+1's slice 0 copy is not prefetched;
   pass the next chunk's first-slice width instead (off critical path while rank 0 is max;
   owed if a receiving rank is max). (b) Defer/async the tail rank's per-chunk argmax readback
   (`runForwardIds` `downloadRawAt` + `settleFetchTimings`, ~21.8 ms after `forward()`).
   (c) `openSequence` resets per rank (`resetState`) — must be quiescent-then-open. (d) The
   `head_band` window is read before the rank starts another chunk.
5. **Kernel residuals** (all measured; only reopen if a term is ≥ ~3 % of the max rank's chunk):
   one-term hyper read `STL` spill sites 20.5 % of stall samples (long_sb 25.8 %); GDN scan
   `blocked` 23.0 ms (stage D latency-bound at 1 blk/SM; `blocked_col` 18.85 ms but +0.00085 KLD
   at T=66 — buyback impossible); MoE pair 1,703 Σ4 at bench parity; combine 221 Σ4 at the
   bandwidth roofline; gather 135; quantize 31. **Dead, do not reopen**: fold-free GDN
   (KLD +0.00895, no buyback exists), `blocked_col` default, `__stcs`/`__stwt`, stage-D fusion,
   combine/gather crumbs, two-term hyper kernel (rank 0, 1/8 leverage at the old split).

## Pointers

- Ledgers/plans: `.agents/tasks/NIGHT-LEDGER-2026-12-17.md`, `NIGHT-PLAN-2026-12-17.md`,
  `quality-budget-2026-12-16.md` (floor 0.02017; whole arithmetic axis ≈0.001–0.002;
  buyback ≈none), `basalt-quality-attributions-2026-12-16.md`.
- Notes landed tonight: `cross-chunk-stream-2026-12-17.md`, `hyper-read-2026-12-17.md`,
  `routed-experts-pair-hint-trace-2026-12-17.md`, `gdn-scan-stage-d-2026-12-17.md`,
  `gdn-scan-split-pair-2026-12-17.md`.
- Commands: stream arm `INFERNO_CHUNK_TOKENS=16384 INFERNO_SHARD_LOAD=1 target/release/perfbench
  --scenario stream --dense-mode layer-split --context 262144 --prompt-tokens 232448 --samples 6
  --warmup 1`; wall arm `tools/longwall.sh <name>` (with-join control); identity
  `INFERNO_CHUNK_TOKENS=16384 INFERNO_MICRO_BATCH=2048 INFERNO_LAYER_SPLIT=1 cargo test --test
  real_stream_chunks -- --nocapture` under `tools/gpu-lock.sh`.
- Quality gate: KLD ≤ 0.05568 at T=66, 100 chunks; T=512 4-chunk probe ≈100 s; digest
  `0fbd2d6b82aea526` for byte-identical changes.
