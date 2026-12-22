# CAMPAIGN — beat basalt (2,298 t/s) on this box, overnight, serial

**Read `.agents/tasks/PLAN-four-cards.md` first — it is the plan, and its Phase 0 section is
measured fact.** This file is the campaign brief: who runs which phase, in what order, and the gates
that must be green before anything is committed.

## Hard rules (each one earned; a violation voids the night's work)

1. **One engine process at a time.** The engine shards across all four cards and refuses a
   restricted `CUDA_VISIBLE_DEVICES`. Never run two walls, and **never build or test while a wall
   runs** — `perfbench` fingerprints the host and voids the run on `load_average.five`.
2. **Walls run in the foreground** via `/tmp/wallrun.sh <name> [ENV=…]`; it returns the median or
   the failure. `WALL_CHUNK=16384 /tmp/wallrun.sh <name>` runs a 16k chunk (ids in
   `.agents/perf/ids-16384.txt`). **Never sleep, never poll** — block on the process.
3. **Commit only with a measured wall and a green gate**:
   `env -u INFERNO_MODEL_DIR -u INFERNO_SHARD_LOAD tools/gpu-lock.sh bash -c 'unset INFERNO_GPU_WAIT; tools/gate.sh'`
   must print `== gate passed (tier FULL)`. Quote **tree + flags + chunk + samples** with every
   number. A default and an arm are different products.
4. **Quality is a gate, not a trade.** Bar is **KLD ≤ 0.05568** via
   `target/release/qualitygate --chunks 100` (baseline 0.05462). A near miss is a **fail**.
5. **Delete diagnostics before committing** (audit env vars, probe kernels, temporary prints).
6. **Do not touch** the expert kernels' arithmetic, route/fetch seam semantics, or the chunk default
   without saying so in the commit message. Arena changes are **approved for this campaign**.
7. **Do not rebase, revert or reset** another lane's commits. `main` is shared and serial.

## The target

`perfbench --scenario forward` at a pinned chunk, **below 435 µs/token (2,298 t/s)**, KLD ≤ 0.05568,
`tier FULL` green. Baseline today: **2,335 µs/token = 428 t/s at chunk 4,096**, KLD 0.05462.

## Phases, in order, serial

| # | phase | why it is here | the number that proves it |
|---|---|---|---|
| 1 | **Arena slimming → chunk 16,384** | the wire is 1,193 µs/token at a 4k chunk and 499 at 16k; no overlap can fix 4k | 16,384 loads (`vram_below_resident_set` today) and the wall per token beats 4,096 |
| 2 | **Pinned-RAM expert cache + in-place reads** | kills the 884 µs/token bounce wait and 441 of assembly; lets the link overlap compute | fetch audit `exposed` falls; the wall follows |
| 3 | **Expert-parallel across ranks** | four links instead of one: 499 → ~125 µs/token, and 4× the expert compute | wall; combine cost ≤ the batch compute |
| 4 | **TP4 dense** | ~4× on the block/attention term (`DenseMode.tensor_parallel` already reserved) | per-family oracle + wall |
| 5 | **Kernel efficiency** | expert tile 10.4→18 TF, hyper 5.8→12, gdn 0.93→4 | per-family TF and the wall |

A phase that fails its gate twice is **stopped and reported**, not forced — the next phase still
runs, because the phases are independent until the last.

## Measured checkpoint (overnight, by the orchestrator on the wall logs)

- **Chunk 16,384 LOADS** after the gather/PLE tiling (`8de6752`): `INFERNO_CHUNK_TOKENS=16384 pins
  the chunk (ceiling 16384)` and the load completes. The keystone is in.
- **The tiling costs 0.52 % at a 4k chunk** (`/tmp/wall-p1-tiles.log`: median 9,615.902 ms against a
  9,566.0 ms baseline, p10 9,561.7 / p90 9,642.9). Correct trade: it buys nothing at 4k and buys the
  16k chunk, where the wire falls from 1,193 to 499 us/token.
- **Forward arena: 892,928 -> 573,440 B/token at 4k, 569,344 B/token at 16k.** The arena now fits.
- **The 16k chunk's real price is the state, not the arena**: at 16,384 tokens the arena is 15.0 GiB
  of which **state is 9.4 GiB** (KV + indexer, up from 3.24 GiB at 4k) and the forward arena 9.25 GiB,
  leaving **192 MB — 71 slabs — for the expert fetch pool** (against 1,898 at a 4k chunk).
- **Consequence, and it is a Phase 2 argument**: 71 VRAM slots cannot stage a 68.1 GB tier. VRAM
  staging is finished as a strategy at any useful chunk size; a **pinned host cache read in place**
  is the only way left to serve experts without the bounce wait (884 us/token) and the assembly
  (441). Phase 2 is not an optimisation — it is what the 16k chunk requires.

### The 16k chunk pays: 426 -> 649 t/s (1.52x per token), measured

`/tmp/wall-p1-16k-a.log`, chunk 16,384, 6 samples, 12 warmup, p10 25,223.5 / p90 25,317.7 (±0.2%):

| chunk | wall | per token | t/s |
|---|---:|---:|---:|
| 4,096 (after tiling) | 9,615.9 ms | 2,348 us | 426 |
| **16,384** | **25,262.0 ms** | **1,542 us** | **649** |

**1.52x per token.** And the fetch audit explains it: **3.0 MB/token** moved (was 9.94), fetch span
0.47 ms with **exposed 0.10 ms** (88 % overlapped) and host assembly 0.2 ms — against a 4k chunk's
1,353 us/token fetch gate with 586 exposed. The wire stopped being the wall.

**Caveat, stated because it flatters the number**: the 16k ids are the canonical 4,096 ids repeated
four times, so the routing distribution is that of a 4k prompt amplified — 17,837 slabs touched per
chunk against 14,704 at 4k, where a genuinely distinct 16k prompt would touch ~24,576 (4.16 MB/token).
Expect some of this gain to soften on real distinct prompts; the direction and the overlap will hold.

**What the wall is made of now**: ~1,337 us/token of single-card kernels + 100 us of exposed fetch.
**The expert fetch is no longer the bottleneck — compute is.** Spreading compute across four cards
(334 us/token) plus the 100 us of exposed fetch plus ~70 us of other work is **~504 us/token =
~1,984 t/s**, i.e. basalt's number. That is what phases 3 and 4 exist to collect.

### The 16k arm, its hash, and the caveat stated properly

`.agents/perf/README-ids.md` records that the canonical 4,096-token arm is **the 8 recorded greedy
ids cycled 512 times** — so it has **8 distinct tokens**, and every wall this project has ever quoted
is measured on a cycled 8-token prompt. The 16k arm in the table above is that same file four times
over, i.e. 8 distinct tokens again. **The 4k-vs-16k comparison is therefore fair within its own
synthetic family, and the 1.52x is a real engineering result about chunk size — but neither number
predicts real-text prefill throughput.** No wall in this project has ever been measured on real text.

Hashes, computed with the README's own recipe (u32 LE bytes, FNV-1a-64; the canonical file
reproduces `925e9008f57ca325`, which validates the implementation):

| arm | ids | distinct | fnv1a64 |
|---|---:|---:|---|
| `ids-4096-canonical.txt` | 4,096 | 8 | `925e9008f57ca325` |
| `ids-16384.txt` | 16,384 | 8 | `2f8bad55498c2325` |
| `ids-16384-varied.txt` | 16,384 | **9,389** | `59aefae7d6cfcd30` |

**Next arms to land, in order**: (1) re-wall 16k on `ids-16384-varied.txt`
(`WALL_IDS=.agents/perf/ids-16384-varied.txt WALL_CHUNK=16384 /tmp/wallrun.sh p1-16k-varied`) to price
the synthesis, before 649 t/s is quoted as a product number; (2) tokenise a real text corpus with the
model's own tokenizer and store it beside its hash — that is the arm this project still lacks, and the
one basalt's 2,298 was measured on.

### The next phase must be chosen by measurement, not by the pre-16k plan

The phase order in the table above was written when the wire owned the wall. At a 16,384-token chunk
the composition has changed underneath it (`/tmp/wall-p1-16k-a.log`, per token): **3.0 MB moved,
fetch span 0.47 ms, exposed 0.10 ms, overlapped 0.40 ms (88 %), host assembly 0.2 ms of the tier's
0.4 ms wait.** So:

- Phase 2's remaining prize is ~0.1-0.3 ms/token (the exposed slice plus the 200 us of assembly) —
  real, but no longer the 1,353 us/token it was priced at.
- Phases 3 and 4 (four-card compute) now own the wall: ~1,337 us/token of single-card kernels.

**Before launching either, re-run the audit at 16k and let the numbers pick the phase:**

```
INFERNO_PHASE_AUDIT=1 INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_HOST=1 \
  INFERNO_KERNEL_AUDIT_TOKENS=16384 tools/gpu-lock.sh bash -c \
  "unset INFERNO_GPU_WAIT; INFERNO_CHUNK_TOKENS=16384 target/release/perfbench --scenario forward \
  --context 16384 --samples 6 --warmup 12 --ids \$(tr -s ' \n' ',' < .agents/perf/ids-16384.txt | sed 's/,\$//')"
```

Then pick: if the MoE/expert families dominate -> Phase 3; if block/attention/GDN/hyper dominate ->
Phase 4; if one family is at a fraction of its tile ceiling -> Phase 5. **A phase chosen on a stale
audit is how a night gets spent on the wrong 300 us.**

### Two findings on process cost (operator asked for cheaper gate/KLD)

**1. The `argmax_index` "20 ms stall" is an attribution artifact — hypothesis killed.**
`/tmp/qg-tiles2.log`: `copy sites total 150 copies, 150 barriers, host blocked 431834 us for 50
tokens` — that is **8.6 ms/token on a 50-token warm-up forward**, i.e. the whole pipeline drain,
attributed to the first host sync after the queue (which happens to be the 4-byte argmax readback).
The audit's "391,300 us per 1000 tokens" is an extrapolation from a 50-token sample. **There is no
20 ms stall to collect.** The real signal in that line is **150 barriers for 50 tokens** — syncs, not
bytes, which is the already-recorded reason a CUDA graph cannot be captured (48 host syncs/forward).

**2. The 42-minute KLD is spent on basalt's *measurement conditions*, not on quality.**
`qualitygate --kld-t <N>` is a **pure batching bound**: `per_forward`, bounded by the plan's
`chunk_tokens`, with the scoring rule fixed ("each chunk's first N tokens are the prompt; positions
first..=n_ctx-2 are scored"). The run used **T=66**, our own prefill-path condition (`--kld-t 0`, the
plan's logits window); basalt's 0.05568 bar was measured under a different one (100 chunks,
T=3 verify windows through the decode path, int8 KV: INDEPENDENT-COMPARE-2026-12-17 §4), so T=66
is the published arm quoted against their bar, not their condition. It is
7.75x more forwards than a 512-token forward and 62x more than 4,096:

| T | forwards for 51,200 tokens | expert wire/token | link time alone |
|---:|---:|---:|---:|
| **66** (today) | 775.8 | **1,031 MB** | ~106 min |
| 512 | 100.0 | 133 MB | ~14 min |
| 4,096 | 12.5 | 16.6 MB | **~1.7 min** |

Same scored rows in every case. At a 66-token forward every layer touches most of its 512 experts
for 66 tokens, which is why a chunk costs 24.25 s.

**The experiment that licenses the change** (run when the box frees, same tree, three runs):
```
for T in 66 512 4096; do
  target/release/qualitygate --base <basalt kld base> --chunks 25 --kld-t $T --out /tmp/kld-T$T
done
```
If the KLD mean moves by **much less than the 0.00106 margin** across T, then routine gating uses
**T=512 or 4,096** (minutes instead of 42) and the full **T=66 / 100-chunk** run is reserved for the
final basalt-comparability verification. If it moves materially, T stays at 66 and the cost is real.

**The gate itself needs no change**: `zig build test` is 259.85 s of a 261.65 s run, everything else is
sub-second, and `--core-only`/`--rust-only` already exist for scoped runs. The 42-minute item was the
KLD, not the gate.

### Phase 1's KLD: a pass that halved the margin — and it needs a bisect

`/tmp/qg-final.log`, 100 chunks, T=66, on the Phase 1 tree:

| tree | KLD mean | inside the 0.05568 bar by | top-1 |
|---|---:|---:|---:|
| `1a91c80` (pre-campaign) | 0.05462 | 0.00106 | 92.26 % |
| **Phase 1 (`5d9869e`+)** | **0.05515** | **0.00053** | 92.28 % |

Top-1 is slightly *better* (92.28 vs 92.26) and ln(PPL/base) is 0.00507 against their 0.00491, so
this is not a broken model — but **the KLD margin halved for changes that were billed as scheduling**:
the gather tiling (`8de6752`) and, in `5d9869e`, "the shared expert joins the tiles and the PLE block's
tile is halved".

A halved tile is a **numerics** change, not a scheduling one: it splits a reduction differently. That
is the prime suspect, and it must be bisected before anything else is built on this tree:

1. Re-run 25-chunk KLD at `8de6752` (tiling only) — expect 0.05462 if the tiling is clean.
2. Re-run 25-chunk KLD at `5d9869e` (PLE tile halved) — if it lands near 0.05515, the PLE tile is the
   cause.
3. If it is: keep the arena bookkeeping win and restore the PLE tile's width, or accept the cost with
   the reason recorded.

**Consequence for the campaign**: with only 0.00053 of margin, a cheap short-KLD tripwire cannot
resolve a regression — the T-sweep's stability threshold must be << 0.00053, not << 0.00106, and any
phase that touches activation numerics (Phase 2's bf16 combine, Phase 3's bf16 products) now has half
the room it thought it had.

### Cheap-KLD experiment: the chunk-count shortcut is dead, the T shortcut needs a tool change

Three runs on the Phase 1 tree, same base (`flashnext-bf16-base.kld`), 25 chunks:

| run | result |
|---|---|
| T=66, 25 chunks | **KLD mean 0.06307** (wall 702 s) |
| T=512, 25 chunks | refused: `T 512 is outside the plan's 1..=66 tokens per forward` |
| T=4096, 25 chunks | same refusal, even with `INFERNO_CHUNK_TOKENS=4096` |

**Finding 1 — fewer chunks is NOT a usable tripwire.** 25 chunks gives **0.06307** where 100 chunks
gives **0.05515**: a 0.008 swing, which is 15x the 0.00053 margin. The WikiText chunks differ wildly
(per-chunk KLD median 0.012, max 15), so any subset is a different measurement. **The KLD gate must
stay at 100 chunks**, and my earlier "20-chunk smoke test" proposal is withdrawn on measurement.

**Finding 2 — the T shortcut is blocked by the tool, not by physics.** `qualitygate`'s
`limits.chunk_tokens` is **66** (the base's condition) and it bounds `--kld-t`, even though the engine
loaded a 4,096-token plan happily ("forward arena 2,923,208,704 B at 4096 tokens"). So the 42 minutes
are structural *as the tool is written*: the plan is sized at the base's T and T cannot exceed it.

**The fix that pays**: decouple `--kld-t` from the plan's chunk bound in `qualitygate` (host-only Rust,
no engine arithmetic), so the plan can be loaded at 4,096 while scoring the same 100 chunks and the
same 25,500 rows. Expected: **~106 min of link becomes ~1.7 min**, i.e. the 42-minute check becomes
~2-3 minutes, with the KLD value verified against the T=66 number before it is trusted.

## The hot/pool split becomes a rule — 600 -> 650 t/s as a DEFAULT (`9d76cce`)

`mem/placement.zig`'s `policyHotSlabs` (`hot_share_divisor = 4`): the fetch pool is served one token's
route (480 slabs) of VRAM first, the hot set then takes what is left up to one route, and **never
less than a quarter of what the card holds**. So a card with room for two routes keeps one hot (every
4,096-token shape, byte-identical residency) and a card the chunk has eaten keeps its quarter.

| 16,384-token chunk | hot | pool | median | µs/token | t/s |
|---|---:|---:|---:|---:|---:|
| default before the rule | 63 | 16 | 27,300.978 ms | 1,666.3 | 600 |
| `HOT_SLABS=8` (arm) | 8 | 71 | 25,226.216 ms | 1,539.7 | 649 |
| `HOT_SLABS=16` (arm) | 16 | 63 | 25,222.209 ms | 1,539.4 | 650 |
| `HOT_SLABS=32` (arm) | 32 | 47 | 25,322.093 ms | 1,545.5 | 647 |
| **rule, no env** | **15** | **64** | **25,207.1 / 25,176.6 / 25,226.4 ms** | **1,538.5** | **650** |
| **rule, no env (orchestrator re-wall)** | 15 | 64 | **25,273.985 ms** | 1,542.6 | **648** |

Flat 8→16, +0.4 % at 32, and a cliff at 16 pool slabs. `HOT_SLABS` above the card's 63-slab capacity
is refused (`hot_slab_count_too_large`), which is why the pre-rule default is the 480 row clamped to 63.

**4,096 stays byte-identical in residency**: 9,585.024 ms (p10 9,549.6 / p90 9,598.1) = 2,340.1
us/token, hot 480 / pool 2,258 — inside the previous lane's window, -0.09 % on the median.

**Gate**: `== gate passed (tier FULL)`, 503.46 s. Residency-only change, so no KLD is owed.

**Campaign standing: 428 -> 648-650 t/s (1.52x), all measured as defaults at a 16,384-token chunk.**

## The 42-minute KLD is **810 s**: one forward per chunk, and 66 was the engine's logits window

The brief above said the fix was "host-only Rust" and worth ~15x. Both halves were wrong, and the
measurement says so.

**66 was never the tool's bound — it is `forward_arena.logits_rows`** (`core/src/mem/forward_arena.zig`),
a constant sized by `real_quality`'s 66-id natural-text pass. `inferno_model_prefill_limits_loaded`
answers `chunk_tokens = min(State.tokens_max, logits_rows)`, so the plan really is loaded wide
(`/tmp/qg-final.log`: "forward arena ... at 1024 tokens", "1024 token bound") and the `min` pins 66.
`INFERNO_CHUNK_TOKENS` moves `State.tokens_max` and the `min` swallows it. Worse,
`inferno_model_forward_logits_loaded` **refused** `count > 66` because `forwardHeadBf16` wrote only the
chunk's last `min(tokens, 66)` rows into a 66-row `state.logits` — and the scored rows are positions
256..510, i.e. the last 255 rows of a 512-token chunk. There were no rows for host Rust to read.

**The fix is a banded head, and it costs no VRAM and no arithmetic.** `rerunHeadBand` is now the one
head seam: one window of `[first, first+band)` over the forward's own final `stream_bf16`,
`forwardHeadBf16`'s single launch and the wide forward's per-band loop are the same call, and
`inferno_model_forward_logits_loaded` copies each band out before the next overwrites the arena.
`PrefillLimits` gained `chunk_tokens_max` in the slot its explicit padding occupied (size and offsets
unchanged, artifacts regenerated), `chunk_tokens` still answers 66 so no arm moved, and `qualitygate`
validates `--kld-t` against `chunk_tokens_max`. `--kld-t 0` is still T 66: the default is byte-for-byte
the old measurement.

**Bit-identity, held by bytes** (`host/tests/real_head_bands.rs`, in the gate's `RUN` list, 85 s): the
window path and a re-headed window on the same activations are byte-identical; bands `[16,66)` and
`[0,66)` agree on every shared row; a **6-row** band — below `gemv.tile_tokens` 16, i.e. the
non-tiled kernel — agrees with the 66-row tiled window on every shared row, which is the check that
says the width is not part of the arithmetic; and a 512-token forward's band loop reproduces its last
window exactly.

**The two arms, same tree, same base, 100 chunks, 25,500 rows:**

| arm | T | KLD mean | same top-1 | ln(PPL/base) | wall | per chunk |
|---|---:|---:|---:|---:|---:|---:|
| reference (`--kld-t 0`) | 66 | 0.05515 | 92.28 % | 0.00507 | **2,583 s** | 25.19 s |
| **fast (`--kld-t 512`)** | 512 | **0.05493** | 92.20 % | 0.00679 | **810 s** | **7.48 s** |

**ΔKLD mean 0.00022**, inside the 0.0005 the 0.00053 margin allows — and the T 66 arm reproduces the
pre-change tree exactly (0.05515 / 92.28 % / 3.2899 / 0.00507 / 2,587 s), so the default is untouched.

**Cheaper, but 3.2x and not 7.75x, and the reason is worth keeping.** Per-row the measurement is *not*
stable: 63 % of rows move by more than 1e-3, the mean |Δkld| is 0.020, the worst row moves 7.03, and
818 rows (3.2 %) flip top-1 (92.28 → 92.20 %). What is stable is the mean over 25,500 rows. And the
wall: T 66 runs 8 forwards per chunk and refetches experts between them (53,120 slab fetches/chunk),
T 512 runs one forward and fetches the tier once (13,626/chunk, 3.9x fewer) — but that one pass is now
the wall, so the 7.75x on the wire becomes 3.4x on the clock. **T 4,096 is not available for this
base at all**: a chunk is an independent 512-token window, so 512 is the ceiling and 8 -> 1 forwards
is the whole prize.

**The routine command line** (13.5 min, of which 43 s is the load):

```
INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 tools/gpu-lock.sh bash -c \
  "unset INFERNO_GPU_WAIT; target/release/qualitygate \
     --base /home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld --chunks 100 --kld-t 512 \
     --out /tmp/kld-fast"
```

The full **T 66 / 100-chunk** arm stays the basalt-comparable one and is now for the final verification
only (43 min), since a 0.00022 swing on the mean is 0.44 of the margin left — not a tripwire on its
own, but it is the number that resolves a regression the mean-shift cannot.

**Gate**: `== gate passed (tier FULL)`, 685.5 s (the real-checkpoint suite is now 445 s of it; 85 s is
the new band test).

## The 42-minute quality check is now 810 s (`97636e1`)

`66` was never the base's condition — it was `forward_arena.logits_rows`, the engine's logits window,
and `inferno_model_forward_logits_loaded` refused more than 66 tokens because `forwardHeadBf16` wrote
only the last 66 rows. So the head now **bands**: `rerunHeadBand` is the single head launch, one
window of `[first, first+band)`, and the window path and a band are literally the same call.

| arm | wall | KLD mean | top-1 | ln(PPL/base) |
|---|---:|---:|---:|---:|
| T=66 (reference, same tree) | 2,583 s | 0.05515 | 92.28 % | 0.00507 |
| **T=512 (new)** | **810 s** | **0.05493** | 92.20 % | 0.00679 |

**Δ = 0.00022 against a 0.0005 threshold. 3.19x cheaper.** Byte identity is a gate test
(`real_head_bands`, 85 s): window vs re-headed window byte-identical, bands `[16,66)` vs `[0,66)`
row-for-row, a 6-row band (below `gemv.tile_tokens` 16, i.e. the non-tiled kernel) agreeing with the
66-row tiled window, and a 512-token forward's band loop reproducing its own last window.
`--kld-t 0` still means T=66, so no existing arm moved; `chunk_tokens` still answers 66.

**Also confirmed by the reference run**: the hot/pool rule is KLD-neutral (0.05515, identical to
before it landed) — residency-neutrality proven, not assumed.

**What this buys**: a quality check now costs 13.5 minutes, so the PLE-tile bisect (below) costs ~30
minutes instead of ~90, and every future bf16 experiment can afford its own 100-chunk arm.

### The margin bisect: tiles exonerated, 0.00031 left unattributed

Three 100-chunk arms at T=512, diagnostics reverted, tree clean:

| arm | PLE tile | shared tile | KLD mean | `rows.tsv` md5 |
|---|---:|---:|---:|---|
| A1 shipped | 1,024 | 2,048 | 0.05493 | `e2c07eb…` |
| A2 PLE narrowed (really splits: 2 calls/forward) | **256** | 2,048 | **0.05493** | `e2c07eb…` (identical) |
| B shared expert narrowed (really splits) | 1,024 | **256** | **0.05493** | `e2c07eb…` (identical) |

**The tiles are inert, and not merely equal on the mean — all 25,500 rows are byte-identical.** The
reason is structural: at T=66 and T=512 every tiled family is inside one tile (1,024 PLE, 2,048
gather/shared), so tiling never splits at the shapes where the delta was recorded. My "a halved tile
splits a reduction differently" hypothesis is **dead**.

So the delta decomposes as:

| | KLD mean | what it is |
|---|---:|---|
| `1a91c80`, T=66 | 0.05462 | pre-campaign |
| `main`, T=66 | 0.05515 | **+0.00053 total** |
| `main`, T=512 | 0.05493 | **−0.00022 is the fast gate itself** |
| **residual** | **+0.00031** | **unattributed** |

**Recorded as unattributed, not as explained.** It is inside the bar, the hot/pool rule is separately
confirmed neutral (0.05515 before and after it landed), and the tiles are byte-identical across arms —
so the remaining 0.00031 sits in some other Phase 1 edit and has not been found. It is worth one
cheap check later, not a night.

**Instrument bias to remember**: arms measured at **T=512 sit ~0.00022 above** what T=66 reports, so
the effective bar at T=512 is **~0.05546**, not 0.05568. Quote the T with every KLD from now on.

## The 16k audit: the route readback is now the wall (631 us/token, 41 % of it)

`/tmp/wall-p3-audit16k.log`, chunk 16,384, `INFERNO_PHASE_AUDIT=1`, median 25,179.347 ms = **1,537
us/token = 651 t/s** (so the audit costs nothing):

| | per forward | per token | share |
|---|---:|---:|---:|
| **moe lap** | 17.729 s | 1,082 us | 70 % |
| **route readback (host-blocked)** | **10.343 s** | **631 us** | **41 %** |
| fetch | 0.5 ms span | 0.1 ms exposed | 0 % |
| per layer | 525 ms | | |

`route_ids`: **48 copies, 30,720 KiB, 215 ms host-blocked EACH** — i.e. of each layer's 525 ms, 215 ms
is the host waiting for the router's ids. `route_pairs` and `grouped_schedule` cost 9 and 10 ms total,
so it is the ids readback alone.

**This is the same readback that was measured as "106:1 absorbed" at a 4k chunk** — and the reason it
was absorbed is now gone: at 4k the fetch gate was 1,353 us/token and the readback hid under it. At 16k
the fetch span is 0.5 ms/token, so **the readback has nothing left to hide under and stands exposed.**
The measurement that killed device-side dispatch was correct for the world it was taken in, and that
world has changed.

**Consequence for the phase order**: the next phase is neither expert-parallel nor TP4 — it is **getting
the host out of the route round-trip**, because 631 us/token is 41 % of the wall and it needs no
multi-rank machinery. The 4x compute spread (1,337 us/token of kernels) is still the bigger prize
overall, but this one is contained, already half-built (the grouped pointer tables exist), and its
old falsification is out of date.

### The 16k kernel audit, and a correction to my own reading of it

`/tmp/wall-p3-kaudit16k.log`, chunk 16,384, `INFERNO_KERNEL_AUDIT=1` (wall 25,194.3 ms = 1,537 us/token
= 650 t/s, so the audit is free):

**Kernels are 22,881.8 ms of the 25,194.3 ms wall — 91 %.** The route readback's 10,343 ms of host
block is the host *waiting on device work already counted in that 22.9 s*, not idle GPU. I briefly
read it as 41 % idle time; the sum corrects me, and the correct statement is that the wall is
kernel-bound and always was.

| family | ms/forward | us/token | share | known ceiling |
|---|---:|---:|---:|---|
| `moe_grouped_dequant_hmma` | 5,031.3 | **307** | 22 % | 10.4 TF of 18.1 bf16 |
| `ew_hyper_mma_bf16` | 3,984.4 | **243** | 16 % | 5.8 TF of 18.1 |
| `attn_prefill_mma` | 2,979.5 | 182 | 12 % | 6,144 launches |
| `gdn_prefill` | 2,767.2 | 169 | 11 % | 0.93 TF = 3.9 % of FFMA |
| `gemv_q8_rows_mma_staged` | 2,200.2 | 134 | 9 % | 10.4 TF of 18.1 |
| `gemv_q8_rows_mma_staged_f32x` | 996.1 | 61 | 4 % | |
| `indexer_block_scores` | 886.3 | 54 | 4 % | |
| `gemv_q8_quantize_rows_f32` | 457.6 | 28 | 2 % | |
| `indexer_project_tiled` | 307.8 | 19 | 1 % | |
| everything else | ~5,900 | ~360 | 23 % | |

Host launch cost is 141 ms/forward for 35,027 launches (4.0 us each) — not a lever.

**The top four families are 79 % of the wall and all single-card.** The 4x compute spread (phases 3/4)
remains the only route to basalt's 3.5x, but it needs the operator's decision on the combine; kernel
efficiency on these four is what can be done tonight without that decision, and the expert tile alone
is 307 us/token at 57 % of its measured ceiling.

## The expert tile is at 88 % of peak — and it bought only 1.2 % of wall (`tile lane`)

**The bound was occupancy, not dequantisation and not the `tile_k` substrate.** 128 threads with
63,552 B of shared memory is one resident block per SM: four warps, one per scheduler, nothing behind
them to cover a stall. The isolated harness (`tools/bench/moe_dequant_tile.cu`) priced it: 568 issued
instructions per warp per k-stage of which only **32 are HMMA**, 2.9 clocks/instruction plus 0.53
us/stage that no instruction count explains. Two bit-identical fixes attack both leaves:

| arm | TFLOP/s |
|---|---:|
| before | 16.05 |
| `cvt.rn.bf16x2.e2m1x2` + `mul.bf16x2` replace a 16-entry shared magnitude table (166 instructions/stage) | 19.35 |
| expanded bf16 tile collapses two barrier-fenced stages into one -> 45,056 B -> **two blocks/SM** | 23.40 |
| **both** | **28.98 = 88 % of this box's measured 32.9 TF bf16 peak** |

**Output byte-identical** (3,440,640 words compared across every arm, 0 differ), so no KLD arm was owed.
Family at 16k: **5,031.3 -> 3,199.3 ms (307 -> 195 us/token, 0.922 -> 0.5925 ms/launch)**. Gate
`tier FULL`, 576 s. Walls with a stash-controlled pair: 16k **25,199.8 -> 24,896.6 ms (650 -> 658 t/s,
-1.20 %, p10/p90 disjoint)**, 4k **9,572.3 -> 9,556.5 ms (-0.17 %, inside the window)**.

### The consequence, which matters more than the win

**The tile saved 112 us/token; the wall gained 16.** The fetch absorbed the rest: its overlap fell
**88 % -> 76 %** in the same audit, because the compute it was hiding under shrank. So:

- the MoE phase is now **wire-bound**: 3.0 MB/token at 6.3 GB/s = **476 us/token of span**;
- **no further tile work can reach the wall** — 28.98 TF is 88 % of peak and it is no longer the limit;
- the wire can only move by **spreading it across four links** (expert-parallel) or by a bigger chunk,
  which the arena cannot hold.

That makes expert-parallel the only remaining lever on the dominant phase, and it makes the combine's
price worth re-measuring with today's numbers rather than the spike's (which were taken when the batch
was fetch-dominated at 4,120 us).

## Re-pricing expert-parallel at the new tile: the combine is now **1.07x the batch's compute**, and expert-parallel no longer pays

**Lane report, and the first honest line is what it is not: the three arms were not re-run on the current
tree.** The operator escalated mid-lane and the box went to the TP4 lane, so this section is a
re-pricing built out of measurements that already exist on this box — the previous spike's copies and
combine, and the tile lane's current-tree arithmetic — with every derivation shown so a reader can
reject one line without rejecting the rest. It contains **no all-multi-rank measurement**.

Provenance, because a re-pricing lives or dies on it:

| input | value | measured where |
|---|---:|---|
| P2P copy rate / latency | **7.14 GB/s**, 5 us | previous spike (`/tmp/laneSpike/FINDINGS.md`), 10-slab payload, both directions agree to 0.1 % |
| combine, 3 owners -> 1 consumer, 80x2,560 f32 (2,457,600 B) | **348 us/batch**, 7.07 GB/s | previous spike — **a copy, so tile-independent** |
| combine, 640-wide f32 (the plan's unit) | 89.8 us/batch | previous spike |
| host->device (today's tier read) | 6.3 GB/s | 16k fetch audit |
| expert tile | **28.98 TFLOP/s** isolated = 88 % of the 32.9 TF bf16 peak; family **307 -> 195 us/token** at 16k | tile lane, current tree (`0ef9bb0`, `7db3144`) |
| 16,384-token wall | **24,896.6 ms = 1,519.4 us/token = 658 t/s** | tile lane |
| fetch at 16k | **3.0 MB/token**, span 476 us/token, **exposed 100**, 76 % overlapped | 16k fetch audit |
| kernels at 16k | 21,049.8 ms = **1,284.6 us/token**, of which the expert family is 195 | 16k kernel audit less the tile lane's delta |

### 1. The batch, three ways, at today's tile

The batch is unchanged from the earlier pricing (10 experts, 80 rows each, 800 gathered row-experts,
30 tiles of 32 = 960 padded row-experts, one row-expert = 2 x (1280x2560 + 2560x640) = **9.8304 MFLOP**).

The compute term at the current tile is **326 us/batch**: 960 padded row-experts x 9.8304 MFLOP =
9.437 GFLOP at the measured 28.98 TF. Two independent measured inputs agree: the whole forward's
195 us/token family divided by the 0.6 batches a token costs (480 row-experts/token / 800 a batch) is
**325 us**. The unpadded arithmetic is 7.864 GFLOP, so 24.1 TF is what a forward actually sees — the
80/96 tile padding, which is also why 28.98 TF isolated shows up as 24.2 TF in the audit.

| per batch (10 experts, 800 rows) | at the old tile (measured) | **at today's tile** | how |
|---|---:|---:|---|
| **(a) today** — fetch 10 slabs (27.65 MB) + compute | 4,120 us (fetch 3,872 + compute 562) | **4,198 us** (fetch 3,872 + compute 326) | fetch is 7.14 GB/s measured; compute from 28.98 TF |
| **(b) dispatch in + compute + product out** — 8.19 MB in, 8.19 MB out (2,560 f32) | 2,525 us | **2,627 us** (in 1,151 + compute 326 + out 1,150) | same wire, new compute |
| **(c) weights resident on the owning rank** | 217 us (production FP4 route, 43.5 TF) / 562 (shipped dequant-HMMA) | **326 us** | shipped route at 28.98 TF |
| **combine, 2,560-wide f32, 3 owners** | **348 us** | **348 us** | measured copy, unchanged by the tile |
| combine, 2,560-wide bf16 | — | ~174-190 us (by the measured rate; **not separately measured**) | halves the bytes |
| combine, 640-wide f32 (the plan's unit) | 89.8 us | 89.8 us | measured |

**The number the decision turns on: combine / compute = 348 / 326 = 1.07x.** It was 348 / 562 = 0.62x
when the batch's compute was fetch-starved at 16.8 TF. The old verdict ("(c) beats (a) 19x, (b) is never
worse than (a)") is still true **per batch** and is now irrelevant: the batch framing stops being a
forward model at a 16k chunk, for the reason in §4.

**(a):(b) = 1.60x** (4,198 / 2,627) against 1.63x before — the tile speedup barely moves that ratio
because both arms are wire-dominated.

### 2. The wire ledger for a 16,384-token forward

Rates measured; byte counts derived from the audit's own slab count and from the checkpoint's shapes.

| per 16,384-token forward | GB | MB/token | at the measured rate |
|---|---:|---:|---|
| **today, one link**: 17,837 slabs x 2.7648 MB | 49.32 | **3.01** | 476 us/token of span, **100 exposed** (measured) |
| EP fetch, tier sharded 4 ways, nothing resident | 12.33 **per rank** | 0.75/rank | **119 us/rank** if four links aggregate |
| EP dispatch in: a row once per **destination rank** (3.77 = 4(1-(3/4)^10)) | 15.18 | 0.93 | 33 us (four links) / 131 (one) |
| EP combine out: **2,560-wide f32** per owner (2.77 other owners) | 22.29 | **1.36** | 48 us (four links) / **192** (converging on one consumer) |
| the same combine in bf16 | 11.15 | 0.68 | 24 / 96 |

Three honest facts the ledger must carry:

1. **A row is sent once per destination rank**, not once per expert — 3.77 ranks, not 10 sends.
2. **A down projection returns 2,560-wide f32.** The plan's 640-wide combine unit does not exist in this
   model; the only narrowing available is bf16 (2x), and it changes activation numerics, so it owes its
   own KLD arm (810 s, bar 0.05546 at T=512).
3. **The shard does not fit.** 68.1 GB of experts / 4 = **17.0 GB per rank against a 16.4 GB card**,
   before the dense path and KV. The 0.75 MB/token above is therefore a *floor*: a hot/cold set or a
   per-rank overflow read is still owed on top of it.
4. **Four links' worth of aggregate bandwidth is UNMEASURED.** Every EP row above is conditional on it.
   The one converge measurement the spike took (3 owners -> one consumer, 2.46 MB at 7.07 GB/s) is
   consistent with a **per-link** cap, and says nothing about four disjoint flows.

### 3. The decision arithmetic

Per token, using the measured 16k composition: non-expert kernels **1,089.6** + expert compute **195** +
exposed fetch **100** + host/assembly **134.8** = 1,519.4 us/token today. EP's arithmetic changes exactly
three of those terms: expert compute 195 -> 48.8, exposed fetch 100 -> 25 (span 476 -> 119), and it adds
a dispatch and a combine that are **not overlappable** (they sit between the down stage and the next
layer's residual).

| arm | kernels | wire on the critical path | wall us/token | t/s | vs today |
|---|---|---|---:|---:|---:|
| **(i) no change** | 1,284.6 | exposed fetch 100 + host 134.8 | **1,519.4** | **658** | — (measured) |
| (ii) EP, 2,560 f32 combine, **four independent links** | 1,138.4 | dispatch 33 + fetch 25 + combine 48 + host 134.8 | 1,379 | 725 | **1.10x** |
| (ii) EP, 2,560 f32 combine, **wire converging on one consumer** (the convention the spike measured) | 1,138.4 | dispatch 33 + fetch 25 + **combine 192** + host 134.8 | 1,523 | 657 | **0.999x** |
| (iii) EP, 2,560 **bf16** combine, four links (**owes a KLD arm**) | 1,138.4 | 33 + 25 + 24 + 134.8 | 1,355 | 738 | 1.12x |
| (iii) EP, bf16 combine, converging | 1,138.4 | 33 + 25 + 96 + 134.8 | 1,427 | 700 | 1.06x |

Per batch the same arithmetic reads: four-way spread saves 147 us/token of compute and the combine as it
must be built spends **209** (0.6 batches x 348 us). The win only appears if the partials ship in bf16 —
a protocol choice that owes a quality arm — and even then it is 1.12x.

### 4. Recommendation: **do not build expert-parallel for the expert phase**

**Expert-parallel no longer pays, and the reason is arithmetic, not wire luck.** Its whole plausible
range is **657-738 t/s against today's measured 658** — between a wash and a 12 % gain — for a
multi-day multi-rank rewrite that also owes a combine KLD arm and a hot/cold set to make 17.0 GB fit a
16.4 GB card. Three measured causes:

- **the tile lane shrank the prize 3x.** The expert family is 195 of 1,519 us/token — **13 % of the
  wall**. Four-way spread can reach 13 % of it.
- **the wire it removes was never the exposed wall.** 476 us/token of span, 100 exposed, 76 % already
  overlapped; sharding it to a quarter saves ~75 us/token.
- **the wire it adds is on the critical path and is 45 % of today's entire fetch.** 1.36 MB/token of
  2,560-wide f32 partials, un-overlappable, against 3.01 MB/token of overlappable fetch.

The multi-rank budget belongs on **TP4 dense**, which asks the *same* combine-shaped question about the
same fabric but against **1,089.6 us/token of single-card kernels (72 % of the wall)** instead of 195.
A 4x on those, with a bf16 all-reduce of 368 KB/token, lands near **533 us/token = 1,876 t/s** — a
projection, and labelled one, but it is where basalt's number is and EP's ceiling is 738.

**Risk of that recommendation, stated:** TP4 inherits the one thing nobody has measured — whether this
bifurcated x16 gives four links' worth of aggregate bandwidth. If it does not, TP4's all-reduce is
priced at the same 6.3-7.1 GB/s and its wire doubles to ~139 us/token: still the better lever by 7x,
but not the 1,876 figure.

**Correction to the earlier ledger:** its per-batch framing over-charges the fetch by **5.5x** at a 16k
chunk (80 rows per fetched slab in the batch framing against **441** rows/slab measured: 17,837 slabs
serving 7,864,320 row-experts), so no per-batch ratio there may be multiplied by a batch count to model
a forward. And its "(b) is never worse than (a), so dispatch passes" verdict was priced against a 562 us
batch compute; at 326 us the combine is 1.07x the compute and the verdict flips on the same numbers.

### 5. The measurement this section owes, and where it now lives

`/tmp/laneSpike/spike.zig` has been extended with exactly the arms this re-pricing could not take:

- `runFabric` — four concurrent **disjoint** peer flows (a ring, so every card sends and receives) and
  four concurrent **host-to-device** transfers, each against the same transfer run alone, at a 10-slab
  fetch and at one batch's 2,560-wide partial. This is the four-links question, and it is the one number
  that decides both EP and TP4.
- the combine extended with a **2,560-wide bf16** unit (so arm (iii) stops being a derivation).
- the fetch arm switched to **host-to-device**, which is what today's tier read is (the old arm used a
  peer copy, i.e. the pre-pinned-cache world).

It passes `zig ast-check` but was **never compiled or run**: the box was released to the TP4 lane. Two
seconds of box time, one engine process, nobody else on the cards:

```
/tmp/laneSpike/build.sh && /tmp/laneSpike/spike     # 4 GPUs, ~2 s, no tracked file touched
```

Run it before either multi-rank lane commits, and quote its fabric line as the assumption both of them
rest on.

## The layer-split design, priced (`0e9d52b`) — and it corrects my arithmetic twice

`.agents/tasks/DESIGN-layer-split.md`, 625 lines, read-only lane. It **departs from my brief in two
places, both in the direction I needed**:

1. **The handoff is not 42 MB.** A hidden-wide bf16 plane at 16,384 tokens is 80 MiB, and the real
   boundary payload is the **4-stream hyper residual, 640 MiB f32** — but at three boundaries and 12
   hop events it is **16.5 us/token (1.2 % of the wall)**. The handoff is not the problem.
2. **Layer-split is not 4x by itself.** With one chunk in flight there is nothing to overlap, so the
   split is *serial*: 736 t/s (+12 %), because it is a memory-placement win, not a compute win. The 4x
   only arrives with **micro-batching (m)**:

| arm | micro-batch | arena | hot slabs | cold GB/rank | kernels (work + bubble) | wall | t/s | pipelined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `m=1` serial split | 16,384 | 9.93 GB | 1,812 | 12.0 | 1,284.6 + 0 | 1,358 us | **736** | 36 % |
| **`m=4` recommended** | 4,096 | 2.93 GB | 4,339 | 20.0 | 321 + **241** | **674 us** | **1,483** | 60 % |
| `m=6` | 2,730 | 2.16 GB | 4,620 | 25.3 | 321 + 161 | 619 us | **1,614** | 76 % |
| pessimistic | — | — | — | — | — | — | **1,108** | — |

**The bubble is the term that decides it**: 241 us/token at m=4, 161 at m=6, against 321 us/token of
real work. And the wire multiplies — 20-25 GB cold per rank, because each rank now serves its own
layers over its own link, and the current cold path costs **three DDR4 touches per byte** (page-cache
read, bounce write, DMA read), which is what a pinned in-place tier removes.

**Also recorded, because it bounds the ambition**: the design marks basalt's 435 us/token as **NOT
VERIFIED for our box** — we have not reproduced it, and our projection at m=6 is 1,614 t/s against
their 2,298. Their implementation is better than our projection by ~1.4x, and closing that needs the
split *and* kernel efficiency on hyper (5.8 TF of 18.1) and GDN (0.93 TF of 24) *and* the pinned tier.

**The realistic ladder**: TP4 ~1,100 (building) -> layer-split m=4 1,483 -> m=6 1,614 -> + kernel
efficiency on hyper/GDN ~2,000 -> basalt's 2,298 needs all of it plus the pinned DRAM tier.

## ARCHITECTURE DECISION (operator, 2026-12-08): the expert tier is a three-level cache, PLE is SSD-backed

**Experts are resident in DRAM and treated as a tiered cache. PLE is SSD-offload, copying basalt's
`--ple-io` design.**

The constraint that shapes it: the expert tier is **68.1 GB** and the box has **62 GB of RAM**, so the
DRAM level cannot hold it. Three levels, not two:

| level | holds | served by | notes |
|---|---|---|---|
| **L1 VRAM** | a hot set per card | HBM | decode's working set is small (10 experts × 48 layers, heavily reused between tokens); prefill at 16k touches 17,777 slabs and cannot be hot |
| **L2 DRAM** | **~50 GB pinned (73 % of the tier)** | any card, zero-copy, over its own link (6.3-6.7 GB/s measured) | this is the level that decouples *where weights live* from *how compute is split*, which is what makes TP4-for-decode and PP4-for-prefill both possible |
| **L3 SSD** | the remaining ~18 GB of experts **and the 51.2 GB PLE table** | page cache / direct I/O | PLE rows per token are tiny (~4.6 KB), so its cost is IO latency, not bandwidth — it needs prefetch, not residency |

**Why PLE must leave RAM**: the 51.2 GB table would evict the expert tier it is competing with. Basalt
solved exactly this with `--ple-io dir`; we copy the design rather than invent one.

**What this makes possible, and what it does not**: it removes the assembly (441 us/token at 4k, ~200
at 16k) and the bounce wait, and it makes the compute layout a free choice. It does **not** reduce the
bytes: 3.0 MB/token at a 16k chunk is a property of the tier and the chunk, and 73 % of it will come
from DRAM at 6.3 GB/s. The wire stays ~350-500 us/token of span; what changes is that it is no longer
serialised behind a copy path and no longer pins the placement.

**Placement consequence**: with experts in the shared tier, TP4 and PP4 stop being rival layouts of the
weights — they become rival layouts of the *compute*, chosen per workload: TP4 for an agentic mix
(parallelises the decode step, ~4× per-layer latency, all-reduce negligible at batch 1), PP4 for pure
prefill throughput (1,483-1,614 us/token projected).

## THE REAL TARGET (operator, 2026-12-08): 5,500 t/s on large prompts

2,298 t/s at pp16k was never the whole story. Basalt reaches **5,500 t/s on large prompts**, i.e.
**182 us/token**. Against tonight's 658 t/s that is **8.4x**, not 3.5x — and the shape of the work
changes, because 182 us/token is only reachable at a LARGE CHUNK.

The floor, per token, at four links:

| chunk | wire | over one link | over four |
|---:|---:|---:|---:|
| 16,384 | 4.16 MB | 660 us | **165 us** |
| 65,536 | 1.04 MB | 165 us | **41 us** |
| 262,144 | 0.26 MB | 41 us | **10 us** |

Compute is 66 us/token at four cards. So **182 us/token = 66 compute + ~41 wire (65k chunk, four
links) + ~75 of everything else** — it is inside the floor *only* with all of: a large chunk, four-card
spread, and a resident tier.

**The consequence for the plan, which is not optional:** our chunk ceiling is 16,384 because the
forward arena is chunk-sized (569,344 B/token = 9.3 GB at 16k, 37 GB at 65k). A large-prompt number
requires **micro-batching** — a 4,096-token arena (2.9 GB) with many micro-batches per chunk — which is
exactly the PP4 design's m parameter. **Without micro-batching we cannot even attempt 5,500**, because
the arena grows with the chunk and the experts get evicted.

Revised ladder to 5,500 t/s (182 us/token):

| step | wall | t/s | note |
|---|---:|---:|---|
| today (16k chunk, one card) | 1,520 us | 658 | measured |
| four-card spread (TP4 or PP4) | ~400 us | ~2,500 | TP4 building; PP4 designed |
| + kernel efficiency (hyper 5.8->12 TF, GDN 0.93->4 TF) | ~300 us | ~3,300 | not started |
| + micro-batched large chunk (65k, wire 41 us) | ~240 us | ~4,200 | needs the arena work |
| + resident tier removing assembly and stalls | **~182 us** | **~5,500** | the architecture decision |

**So the target is not a kernel problem and not a placement problem alone — it is all four, and the
micro-batch arena is the one that gates the large-prompt number.**

## CORRECTION (operator): 5,500 t/s at a 16,384 **prefill chunk** is reachable — I divided by one link

My "a single sequence cannot do 5,500 at 16k" was wrong, and the error was elementary: I computed the
whole tier's wire over **one** link. Under layer-split (or expert-parallel) **each card reads only its
own share over its own link**, so the aggregate is four links:

| | us/token | ceiling |
|---|---:|---:|
| 4.30 MB/token over ONE link (6.3 GB/s) | 683 | 1,465 t/s ← what I wrongly quoted |
| **4.30 MB/token over FOUR links, each its own share (1.08 MB/link)** | **171** | **5,859 t/s** |

**16384 is the prefill chunk size, not the prompt** — so a long prompt is many 16k chunks, and the
chunk's expert set is read once per chunk *per card, over that card's own link*. That is the
difference I was not taking into account.

**And the design lane already had this right**: its m=4 table lists fetch span **194 us/token** with
**41 exposed**. Its 674 us/token wall comes from **kernels 321 + bubble 241**, not from the wire.

### So the ladder to 5,500 is not about the wire at all

| term at m=4 | now | for 182 us/token |
|---|---:|---|
| kernels (per token, 4 stages) | 321 us | **~180** — hyper 5.8 -> 12 TF, GDN 0.93 -> 4 TF |
| pipeline bubble | 241 us | **~30** — more micro-batches (m=8+), not a kernel problem |
| wire | 194 us (41 exposed) | **stays** — it is inside the budget once overlapped |
| host + handoff | 72 us | ~40 |

**5,500 t/s = 182 us/token is therefore a kernel-efficiency and pipelining problem**, on top of the
layer-split build — and the two families that must move are exactly the two measured furthest from
their ceilings: `ew_hyper_mma_bf16` at **5.8 TF of 18.1** (243 us/token single-card) and
`gdn_prefill` at **0.93 TF of 24** (169 us/token single-card).

This is the most important correction of the night: it turns the target from "probably impossible" into
"kernel work plus a build we have already designed".

## TP4 dense lands, is bit-identical, and is a **1.65x regression at a 16k chunk** — the replicated expert wire is multiplied by four (`9ff14c5`)

**The dense split works.** `9ff14c5` lands the collectives (`core/src/model/collective.zig`), the
`lm_head` + GDN `out_proj` row split in the loaded forward, and an oracle that needs no tolerance:
four ranks' assembled logit rows are the replica single-device row's **own bytes over 3,973,120
values**, and a 16-token prefill followed by 7 single-token steps gives the recorded chain
`[279, 2614, 10895, 11, 321, 3019, 25522, 1518]`. `.replica` is still the default.

**And it does not pay, for a reason that is not about the split.** Same tree, same ids
(`.agents/perf/ids-16384.txt`), same flags, 6 samples + 12 warmup, `--scenario forward --context
16384`:

| arm | median | per token | t/s | MB/token/rank | achieved/rank | fetch span | MoE lap | forward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `replica` (default) | 25,008.470 ms | **1,526.4 us** | **655** | **3.0** | 6.31 GB/s | 0.5 ms | 1.1 ms | 1.5 ms |
| `--dense-mode tp4` | 41,279.541 ms | **2,519.5 us** | **397** | **3.2** | 2.35 GB/s | 1.4 ms | 1.6 ms | 2.5 ms |

**The expert bytes are not divided — they are multiplied.** TP4 splits the *dense* linears and
nothing else, so every rank still fetches and computes the whole route: **3.2 MB/token/rank against
replica's 3.0**, i.e. four ranks move the same 3 MB four times over one shared PCIe complex. The
per-rank rate falls 6.31 -> 2.35 GB/s (a 9.4 GB/s aggregate, which is the complex's shape), so the
wire goes 0.5 -> 1.4 ms/token while the compute it hides under barely moves. 12.8 MB/token at
9.4 GB/s is **1.36 ms of link against ~1.25 ms of per-rank kernels** — the wire becomes the wall
again, exactly as `1a91c80`'s Phase-0 note said it would if a second forward joined it.

**The dense saving is real and small next to that.** `out_proj` is 36 x 2,560 x 6,144 bf16 = 109
us/token at the measured 10.4 TF, divided by four to ~27; `lm_head` is 122 us/token at a chunk and is
only read over the 66-row logits window in a prefill, so its share of a 16k wall is a few us. That is
~90 us/token of compute bought against ~900 us/token of wire spent.

**What this establishes, and it reorders the campaign rather than the phase list.** Phases 3 and 4 are
not independent: **TP4 dense can only pay once each rank fetches a quarter of the experts**, i.e. on
top of expert parallelism. The floor table's 219 us/token is a *combined* four-card number and this
measurement is what that sentence costs when it is ignored. It also prices the standing blocker on
phase 3: `CombineLayout.expert` is `[512][tokens][2560]` f32 = **85.9 GB at a 16,384-token chunk**, so
expert parallelism at this chunk needs a **sparse** combine (dispatch by destination rank, combine by
token), not the row-per-expert buffer. That sparse combine is the real next piece of machinery on the
four-card path; TP4 dense is now one line of `LoadOptions` away from being ready for it.

**The collective's own cost, measured** (`model.collective`'s tests, slowest rank's median of 32,
`9ff14c5`): 10,240 B/rank **sum 27.8 us, band gather 22.6 us per layer**; 20,480 B: 37.2 and 24.2 us.
Over the model that is 1,334 us/token for a sum on 48 layers and 814 us/token for a band gather on the
36 GDN layers, against the design's 1,500 us/token bound (both gated). At one token these payloads are
latency-bound rather than bandwidth-bound — 3 x 2.5 KB cannot fill a link — which is the number to
hold the attention and hyper steps against when they are proposed: a per-layer collective that costs
~20 us is 700-1,000 us/token of decode on its own.

Harness: `tools/wallrun-flags.sh <name> [perfbench flags]` is `wallrun.sh`'s body with the flags
passed through, so a non-default deployment is measured on the same ids, chunk and sample count.

## M1 ANSWERED: the four links are INDEPENDENT — 26.7 GB/s aggregate, not 9.4 (`tools/bench/link_aggregate.cu`)

**Four ranks, four flows, one wall clock.** `tools/bench/link_aggregate.cu`, `nvcc -O3 -arch=sm_120a
-Xcompiler -pthread`, 20 samples per row, median, whole-box lock, box idle. Each rank's own mapped
pinned host buffer read **in place** by a kernel is the tier's zero-copy path; the copy engine row is
the tier's DMA path; the peer row is the product-exchange path (four flows in a ring).

| pattern (4 ranks concurrent unless marked) | 2,768,896 B/rank | 67,108,864 B/rank |
|---|---:|---:|
| one rank only, own DRAM in place | 417.2 us, **6.64 GB/s** | 10,006.4 us, **6.71 GB/s** |
| 4 x own DRAM in place | 419.0 us, 6.61 GB/s/rank, **26.43 agg** | 10,046.1 us, 6.68 GB/s/rank, **26.72 agg** |
| 4 x own pinned -> own device (DMA) | 409.5 us, 6.76 GB/s/rank, **27.05 agg** | 9,331.0 us, 7.19 GB/s/rank, **28.77 agg** |
| 4 x peer device memory (P2P ring) | 673.0 us, 4.11 GB/s/rank, **16.46 agg** | 16,552.6 us, 4.05 GB/s/rank, **16.22 agg** |

**The links are independent, and the number is the same at a slab and at 64 MiB** (26.4 and 26.7
GB/s), so it is the fabric's shape and not a size effect. Four ranks doing the same read one rank does
alone each get **6.68 GB/s against that rank's 6.71** — the bifurcated x16 is four x4s, each
delivering its own link, and the layer-split's wire claim is real:

- **1.038 MB/token/rank at 6.68 GB/s = 155 us/token** (the design priced 165 at 6.3 GB/s), against
  today's 3.01 MB/token on one link;
- the 640 MiB residual handoff is 16.5 us/token at the measured 7.14 GB/s peer rate;
- **P2P is not the same fabric as host↔device**: 4.05 GB/s per rank when all four exchange at once,
  0.61x the local rate, 16.2 GB/s aggregate. Any *combine* therefore costs 2.5x what a local read of
  the same bytes costs, which is the number to price an expert exchange against.

**This corrects the TP4 conclusion in the two commits below, and does not change its verdict.**
TP4's per-rank rate was 2.35 GB/s, and I read that as a shared uplink. It is not: pure DMA from
pinned memory delivers **7.19 GB/s on all four ranks at once**. The 9.4 GB/s TP4 achieved is the
**tier's assemble path** — three DDR4 touches per byte (page-cache read, write into the pinned bounce,
DMA read of that bounce) — now running on four host threads at once instead of one. So TP4's
regression decomposes into (a) the **4x byte multiplication**, which stands: four ranks each fetch the
whole 3 MB/token route, and (b) an assembly path that runs four times in parallel on the host, which
the campaign's Phase 2 (pinned cache read in place, two of the three touches removed) would fix.
(a) is why TP4 cannot pay and (b) is why it looked worse than the arithmetic predicted. A four-card
deployment still needs each rank to read a quarter of the experts, i.e. the layer-split (whole layers,
local experts) or an EP combine — and the layer-split is the one whose reads are local.

## M1 ANSWERED (`405c690`): the four links are INDEPENDENT, and the 2.35 GB/s was the assemble path

`tools/bench/link_aggregate.cu`, 20 samples per row, medians, box idle and locked:

| pattern (4 ranks concurrent unless marked) | 2.77 MB/rank | 64 MiB/rank |
|---|---:|---:|
| one rank, own DRAM in place | 6.64 GB/s | 6.71 GB/s |
| **4 × own DRAM in place** | **26.43 agg** | **26.72 agg** |
| 4 × own pinned -> device, DMA | 27.05 agg | 28.77 agg |
| 4 × peer device memory, P2P ring | 16.46 agg | 16.22 agg |

**The aggregate is 4× one link at both sizes: the bifurcated x16 is four independent x4s.** So the
target's arithmetic is decided:

| route | rate | 4.30 MB/token | ceiling |
|---|---:|---:|---:|
| **local reads, layer-split** | **26.43 GB/s** | **163 us/token** | **6,146 t/s** |
| P2P exchange, expert-parallel | 16.46 GB/s | 261 us/token | 3,827 t/s |

**And a correction that matters more than either**: TP4's 2.35 GB/s/rank was **not a shared uplink** —
it was the tier's **assemble path** (page-cache read, pinned-bounce write, DMA read: three DDR4 touches
per byte) on four host threads. So the tiered pinned in-place cache is not mainly about removing 200
us/token of assembly overhead — **it is a 2.8x rate fix on the wire itself** (2.35 -> 6.68 GB/s per
rank), which is the difference between 397 and 658+ t/s with four ranks active.

**P2P is 0.61x of a local read per rank (4.05 vs 6.68 GB/s), so any expert exchange costs 2.5x reading
the same bytes locally.** That is the number that kills expert-parallel for good, independent of the
combine: EP's ceiling is 3,827 t/s *before* the combine's 209 us/token, and it pays 2.5x on every byte
it moves.

### Revised priority, all of it now measured

1. **Tiered pinned in-place cache** — a 2.8x wire-rate fix, and it is the gating term for four ranks.
2. **Layer-split** — keeps expert reads local (163 us/token at 4 links), only activations cross.
3. **Hyper (5.8 TF of 18.1) and GDN (0.93 TF of 24)** — the compute terms, ~180 us/token required.
4. TP4 stays landed, `.replica` default, used for decode where its collective is 10 KB at batch 1.

# PLAN v2 — after the 2026-12-08 measurements

Supersedes `PLAN-four-cards.md`'s phase table. Every number below was measured on this box unless it
says "arithmetic".

## The target

**5,500 t/s at a 16,384-token prefill chunk** (basalt, on this box, PCIe 4x4) = **182 us/token**.
Not 2,298: that was their pp16k figure; 5,500 is what they reach at a 16k chunk. Decode must also be
won: their raw decode is 102-192 t/s but they run `--spec 8 --suffix-draft 8`, so their *effective*
decode is ~250-500 t/s.

## The thesis

1. **Match prefill** (no edge claimed): layer-split + kernel efficiency on hyper and GDN.
2. **Beat decode by composition**: TP4 divides per-layer latency 4x with a **10 KB collective at batch
   1**, and speculative decoding then multiplies tokens-per-step. They chose one lever; the two
   compose. TP4 is already built and bit-identical (`9ff14c5`).
3. **Beat both on work-per-byte**: continuous batching shares expert bytes across concurrent
   sequences (4 concurrent 16k requests = 1.08 MB/token instead of 4.30).
4. **Beat both on context/concurrency**: **KV streamed, not resident** — ~~which their production config
   cannot do~~. **SHELVED 2026-12-10; see "Shelved: KV streaming" below. Do not plan against this lever.**

## SHELVED: KV streaming (2026-12-10) — the arithmetic does not close on this box

The idea was sound and the mechanism is real (`indexer_budget=2048`, `compress_ratio=4` ⇒ 2,048 selected
tokens per query whatever the context, 12 attn layers × 2,048 × 512 × 2 B = **25.2 MB per decode step,
context-independent**). Three measured facts retired it as a *plan*:

1. **Resident KV is the cheaper purchase at low concurrency.** At 262 k, KV is **6.44 GB**, and every byte
   of resident KV is a byte of expert residency displaced. 6.44 GB ≈ **2,244 slabs ≈ 9 % of the 24,576-expert
   tier**, and at decode batch 1 the expert miss traffic is already the dominant PCIe consumer — it is paid
   **every token**, while the KV gather is at least prefetchable. Residency of KV therefore buys back more
   traffic than streaming it saves.
2. **Streaming puts ~0.95 ms/token on a ~5 ms decode step's critical path** (25.2 MB at 26.43 GB/s
   aggregate). That is an 18 % decode tax paid by *every* request, to buy capacity only some requests need.
3. **The host-RAM budget overdrew before decode was even considered.** This box has **62 GB of RAM**. The
   tier plan wanted 32 GB of expert spill **plus** ~30–32 GB of KV for five concurrent 262 k sessions —
   over 62 GB, leaving nothing for the page cache. We measured that failure mode directly: a 49.8 GB host pin
   squeezed `buff/cache` to 10 GB and the **same binary went from 655 to 407 t/s (−38 %)**. The plan was
   funded with memory that does not exist.

**What replaces it:** KV **resident** (6.44 GB fits inside the 262 k budget at low concurrency), and
concurrency at long context becomes an explicit VRAM question answered by admission control rather than by a
fetch path. The engine's remaining claims are work-per-byte via **continuous batching** (which needs no
streaming), **determinism**, and **quality headroom** — all three of which we can prove with code we already
have.

**Revival conditions (any one of these, measured):** (a) an expert-miss-traffic count at decode batch 1
showing that KV residency costs more than 0.95 ms/token; (b) more host RAM than 62 GB; (c) a real
requirement for ≥4 concurrent 262 k sessions — the only regime where KV and the expert hot set genuinely
cannot both be resident. Until one of those exists, this lever stays on the shelf and no lane budgets for
it.

## The architecture (one 128 GB tier, four cards)

| level | holds | rate |
|---|---|---|
| L1 VRAM | ~55 % of the expert tier + hot KV | HBM |
| L2 DRAM | ~45 % of the tier, KV for idle sessions, PLE staging | 6.68 GB/s per card, **26.43 GB/s aggregate** (4 independent links, measured) |
| L3 SSD | PLE only (`--ple-io` style), ~4.6 KB of rows per token | page cache / direct I/O |

**Budget arithmetic per card** (15.38 GB usable, layer-split, m=4 micro-batch, KV streamed):
dense 2.09 + arena 2.9 + PLE 0.75 + KV 0 => **9.65 GB/card for experts = 55 % of the 17.6 GB share**;
spill 7.97 GB/card => **0.49 MB/token at 6.68 GB/s = 73 us/token, overlapped under 321 us of
kernels**. Total 39 GB VRAM + 32 GB DRAM = the whole 70.47 GB tier, leaving **30 GB of DRAM for 5
concurrent 262k sessions**.

**KV streaming works because the selection is capped, not proportional to context**:
`indexer_budget = 2048`, `compress_ratio = 4` => **2,048 selected tokens per query** whatever the
context is. 12 attention layers x 2,048 x 512 x 2 B = **25.2 MB per decode step, context-independent**
= 0.95 ms/token at 26.43 GB/s aggregate. Context therefore stops being a VRAM question and becomes a
DRAM one.

## Measured facts (do not re-derive)

| fact | number | commit |
|---|---|---|
| 16k chunk wall, default | **25,058.1 ms = 654 t/s** after `9ebe28f` (p10 25,050.9 / p90 25,061.4). The pre-fix figures this row used to hold — 24,896.6 = 658 t/s, 24,953.6, 25,008.5, 25,012.1, and the hot/pool rule's 25,207.1 / 25,176.6 / 25,226.4 / 25,273.985 — were measured on a **nondeterministic forward** and are withdrawn, not re-read | `9ebe28f` |
| 4k chunk wall, default | 9,554.965 ms = 428 t/s after `9ebe28f` (p10 9,536.8 / p90 9,566.3); the pre-fix 9,556.5 / 9,572.3 / 9,585.0 / 9,615.9 stand, because 4k was **never** affected | `9ebe28f` |
| expert tile | **28.98 TF = 88 %** of this box's 32.9 TF bf16 peak (was 16.05) | tile lane |
| hyper | 243 us/token at **5.8 TF of 18.1** | audit |
| GDN | 169 us/token at **0.93 TF of ~24** | audit |
| attention prefill | 182 us/token | audit |
| four links | **independent**: 26.43 GB/s aggregate at 2.77 MB and 26.72 at 64 MiB | `405c690` |
| P2P | **16.46 GB/s aggregate = 0.61x** a local read per rank | `405c690` |
| assemble path | **2.35 GB/s/rank**, three DDR4 touches per byte | `12c2730` |
| KLD | 0.05493 at T=512 (829 s) / 0.05515 at T=66 (2,583 s); bar 0.05568; **T=512 reads ~0.0002 high**. Re-measured after `9ebe28f` at T=512: **0.05493, every printed digit unchanged**, because a 512-token chunk's 2.6 MB embedding upload never reached the staging loop — the quality gate was never affected by the hazard below | `9ebe28f` |
| TP4 dense at 16k | **1.65x SLOWER** (655 -> 397 t/s): ~90 us bought, ~900 spent | `12c2730` |
| in-place expert reads | **catastrophic and retired**: one 16k forward **255.7 s of host block = 15,606 us/token** vs 24.95 s / 1,523 (10.2x); five consecutive forwards 257.8 / 287.5 / 286.8 / 286.7 / 286.9 s; 48.6 GB gathered at an achieved **0.19 GB/s**, 35x under the 6.68 GB/s sequential probe | `b0d1627` |
| pinned staging cache (opt-in, 18,000 slabs = 49.8 GB) | **26,645.4 ms = 615 t/s at 88.2 % hits** against the default's 25,012.1 warm and **40,267.7 cold** page cache | `b0d1627` |
| **the page-cache state is a 1.61x term on the DEFAULT path** | same binary minutes apart: 40,267.7 ms (10 GB buff/cache) vs 25,012.1 ms (56 GB). Every 16k wall in this file is a warm-page-cache wall | `b0d1627` |

**Every 16k absolute in this table other than the two re-measured rows above was taken on a forward
that was not a function of its inputs** (see "THE SHIPPED 16k FORWARD WAS NONDETERMINISTIC" at the end
of this file). Their *ratios* — TP4's 1.65x, the pinned cache's 1.51x cold, the page cache's 1.61x —
compare two arms of one binary and are still the record; their absolute ms and t/s are not. 4k
absolutes are unaffected, because a 4k forward was measured deterministic **before** the fix.

## The pinned tier, measured (`b0d1627`): staging yes, in-place never

The operator's AD asked for a pinned host expert cache **and** an in-place read off the device alias.
Both were built; the arms are below, same tree, same ids, same flags, 6 samples + 12 warmup.

| arm | median | us/token | t/s |
|---|---:|---:|---:|
| default, page cache warm (56 GB) | 25,012.1 ms | 1,526.6 | 655 |
| default, page cache **cold** (10 GB) | **40,267.7** | 2,457.7 | 407 |
| pinned cache, 49.8 GB, 88.2 % hits | **26,645.4** | 1,626.3 | 615 |
| pinned cache, 11.1 GB, 0.0 % hits | 39,263.6 | 2,396.5 | 417 |
| in-place pool read (no copy at all) | **~256-287 s per forward** | 15,606 | — |

**Three things this settles.**

1. **In-place reads are retired, for a reason that is about the access pattern.** The Phase 0 probe
   read a slab *sequentially, coalesced, 1024 blocks* at 6.68 GB/s; the expert tile **gathers 128-byte
   rows** scattered over the same 2.77 MB, and each gather pays the full round trip with no DMA engine
   batching it - 48.6 GB per forward at **0.19 GB/s**. The assemble-then-DMA path exists because bulk
   copy is what a link is good at. The FLOP arithmetic caps it as well: at ~320 FLOP per weight byte a
   6.68 GB/s link allows ~2 TF against the 19.4 TF the tile reaches from HBM. Two further prices, both
   measured: the read is inside the product kernel, so its 449 us/token has no compute to hide under
   (the copy overlaps 76-88 % of it), and a 49.8 GB pin starves a 62 GB box's page cache.
2. **The pinned cache is not a speed-up; it is a determinism fix.** Against a *warm* page cache it
   loses (26.6 vs 25.0 s) because the page cache holds the same bytes in the same DRAM and its misses
   are cheaper - the 22 MB bounce ring stays in L3 while a 49.8 GB slot array does not. Against a
   *cold* page cache it wins 1.51x on identical bytes (40.3 -> 26.6 s). What it removes is the
   dependence on how much of a 132 GB checkpoint the kernel happens to be caching.
3. **The page-cache state is a 1.61x term on the default path, and it has been an uncontrolled
   variable in every wall in this file.** The 40,267.7 ms row and the 25,012.1 ms row are the same
   binary minutes apart; the difference is that the preceding 49.8 GB-pinned run had squeezed
   `buff/cache` from 56 GB to 10 GB, so every cold slab's assembly read NVMe instead of page cache.
   **A wall is only comparable after stating `buff/cache`**, and the honest way out is the
   determinism the pinned cache buys, not a faster assembly.

It also retires the earlier "the pinned tier is a 2.8x wire-rate fix" framing: the 2.35 GB/s it would
have fixed is TP4's *four-rank* assemble path, and on the assemble default this box already achieves
6.31 GB/s per rank. There is no 2.8x sitting in the single-rank wire.

## Dead ends, priced (do not re-open without new measurement)

- **Expert-parallel**: P2P is 0.61x local and every exchange costs 2.5x the same bytes read locally;
  ceiling 3,827 t/s *before* the combine's 209 us/token.
- **TP4 for prefill**: 1.65x regression; the dense split cannot pay while every rank pays the whole
  route. TP4 is kept for **decode**.
- **In-place expert reads from the host mapping**: the tile gathers rows, so the access pattern is
  scattered 128-byte requests over PCIe, not the sequential stream the microbench measured. The
  assemble-then-DMA path exists because DMA is bulk-optimised.
- **A chunk larger than 16k for the wire**: it touches 100 % of the tier instead of 72 %, i.e. more
  bytes per token.
- **Cheap KLD via fewer chunks**: 25 chunks gives 0.06307 against 0.05515 — a 0.008 swing, 15x the margin.

## Levers that would beat basalt, ranked by headroom per unit of risk

1. **Continuous batching** — share expert bytes across sequences; 4 concurrent 16k requests = 4x the
   tokens per byte. No quality risk; it is a scheduler.
2. **FP4 MMA with a 2-term hi/lo split** — the expert tile is at 88 % of bf16 peak; FP4 cores run ~4x
   bf16, so 2 passes = **2x net** (195 -> ~98 us/token). Owes a KLD arm; needs sm_120 FP4 MMA verified.
3. **GDN chunked formulation** — if the bound is the sequential recurrence (prove by timing vs sequence
   length), 169 -> ~40 us/token. Owes exactness proofs against both invariants.
4. **Remove the 48 host syncs** — a precondition for levers 1-3 paying in full, and for TP4 decode.
5. **Pinned staging (3 -> 1 DDR4 touches)** — keep the copy path, fill a pinned cache once, DMA from
   pinned to VRAM; do NOT read in place.

## Order of work

1. ~~Confirm the in-place result and retire in-place reads~~ **DONE (`b0d1627`)**: 10.2x regression,
   retired, the pinned cache kept as opt-in staging (`INFERNO_PINNED_SLABS`).
2. **Micro-batched arena** (m=4, 2.9 GB) — worth 7 GB/card of expert residency, the largest single
   budget win.
3. **Layer-split walk + handoff** (step 2 of `DESIGN-layer-split.md`), then m>=4.
4. **Hyper and GDN kernel lanes** (briefs in `briefs-phase-2-5.md`).
5. **KV streaming** through the attention gather, after measuring random-block KV read latency.
6. **Continuous batching**.
7. TP4 decode + speculation.

## The pinned tier is retired, and a measurement landmine was found (`b0d1627`)

**The in-place read path is dead, measured in situ**: **255.7 s** of host block for one forward against
24.95 s (**10.2x**), five consecutive forwards 257.8 / 287.5 / 286.8 / 286.7 / 286.9 s. It gathered
**48.6 GB per forward at an achieved 0.19 GB/s — 35x under the 6.68 GB/s sequential probe**, which is
the scattered-128-byte-row explanation confirmed on the real kernel. Against the 6.31 GB/s the
single-rank assemble default already reaches, and with the read landing *inside* the product kernel
where it has no compute to hide under, there is no wire win to be had.

**The landmine — pinning host memory is self-poisoning on a 62 GB box.** The same binary and tier
config, minutes apart, no environment:

| default arm | median | t/s | `buff/cache` |
|---|---:|---:|---:|
| page cache **cold** (after a 49.8 GB pin) | 40,267.7 ms | **407** | 10 GB |
| page cache **warm** | **25,012.1 ms** | **655** | 58 GB |

So the 40.3 s I flagged as a stale binary was a **cold page cache**, and the cause was the previous arm
having squeezed `buff/cache` from 56 GB to 10 GB. **Any experiment that pins tens of GB therefore
poisons every measurement that follows it**, and the first request after a load is up to 60 % slower
than the steady state. Rule for the rest of the campaign: after any host-memory experiment, warm the
page cache (or measure `buff/cache` alongside the wall) before quoting a number.

**What survives of the tiered cache**: the page cache already *is* L2 today (24,096 of 24,576 slabs are
read from the mapping), so pinning does not add a level — it steals one. A small pinned staging buffer
(three DDR4 touches -> one) is still defensible; a large one is not. **The real lever remains VRAM
residency, i.e. fewer copies**, which is the arena's job.

## THE RULE (operator): chase a winning architecture; backpedal only on surprise

Corrected from my own mis-statement tonight. The rule is **not** "land only measured improvements":

- **Architecture work is judged by whether the complete thing wins**, not by its intermediate walls.
  Components (micro-batching, layer-split walk, handoff, collectives) land behind flags with the
  default untouched, gated on **bit-identity and unit tests**, never on a single-card wall.
- **Backpedal only when surprised** — i.e. when a measurement contradicts what the architecture
  predicts. Not when an intermediate state is merely slower, which it nearly always will be.

Applying it honestly to tonight's reversals:

| reversal | surprise? | verdict |
|---|---|---|
| in-place expert reads (0.19 GB/s vs the 6.68 predicted) | **yes, 35x** | correct backpedal |
| 49.8 GB pin -> 407 t/s (cold page cache) | **yes** | correct backpedal, and a rule was added |
| TP4 at a 16k chunk, 1.65x slower | **yes** — the prediction was a speedup; the cause (every rank pays the whole route) explains it | correct: TP4 is a **decode** architecture, not a prefill one |
| micro-batching at m=2, +19 % on one card | **no** — `DESIGN-layer-split.md` §6 already prices the m-fold wire (m=4 -> 20 GB/rank, 194 us/token) | **not a backpedal**: keep it, it is a layer-split component |
| expert-parallel | no — P2P at 0.61x local was measured before the build | correctly rejected by arithmetic, not by a lane |

**What this means for the rest of the night**: the next work is the layer-split walk and handoff —
the piece that makes the four-card machine complete — measured as a whole, with the flag flipped. Its
intermediate walls are not evidence.

## THE SHIPPED 16k FORWARD WAS NONDETERMINISTIC — an 80 MiB embedding upload cycled a 1 MiB pinned staging window (`9ebe28f`)

**The measurement first, because it licenses or voids every number above it.** The same forward
twice, at the same chunk, same ids, same flags, comparing the whole last logits row — 248,320 f32,
by bytes (`host/tests/real_determinism.rs`):

| arm | before `9ebe28f` | after `9ebe28f` |
|---|---|---|
| **16,384, twice in one process** | **247,194 of 248,320 values differ, max |d| 3.71** | **byte-identical, 3 runs** |
| **16,384, twice across processes** | **247,336 differ, max |d| 3.73** | **byte-identical** (digest `3817c4a7752d9132` both) |
| **4,096, twice in one process** | byte-identical | byte-identical (digest `fcb9ded94cf95932`, unchanged) |
| **4,096, twice across processes** | byte-identical | byte-identical (same digest) |

**So the 4k history in this file was never affected, and the 16k history was.** That is the
sentence the walls need: every 16k wall, 16k fetch audit and 16k kernel audit quoted above was
taken on a forward that was not a function of its inputs and is **withdrawn**; the 4k numbers were
taken on a deterministic forward and stand. The 16,384 digest now equals the one the micro-batched
arm (walk 8,192) was already producing when it was measured as "bit-identical" — so the fixed
value is the correct one, not merely a stable one, and micro-batching was never the variable.

### The cause, and why every resource-shaped suspect was innocent

The standing suspicion was the fetch pool: a 16k chunk leaves 182 MB beside a 9.93 GB arena, so 15
slabs stay hot and the pool gets **64 slots against 24,576 selected slabs**. Three measurements
acquit it, and the third is the one that matters:

1. **Serialising the whole fetch pipeline** — a compute-stream drain before every move's refill wait
   and a lane drain after every copy — still differs (247,085 of 248,320, max |d| 3.29). No
   slot/bounce/`landed` ordering is at fault.
2. **Capping the pool at 64 slots at an 8,192-token chunk** (stock pool there ~1,288) is still
   byte-identical across 3 runs. Pool size alone is not it.
3. **Chunk 8,192 is byte-identical; 16,384 is not.** The boundary is neither the pool (1,288 vs 64
   slots and both clean/racy) nor the attention union path (both take it past 8,192 visible tokens)
   nor the MoE tile shapes.

Bisected inside the forward with a temporary per-phase digest (removed): **the residual already
differs at the embedding stage, before any layer** — 7,437,272 of 167,772,160 values, max |d|
4.4e-2 — while the **host's** gathered embedding bytes are identical between the two runs and the
**device's** `stream_bf16` is not. So the upload is what varies.

`State.uploadRawAt` sends a request through a 1 MiB pinned staging window in a loop, and
`copy_h_to_d` is `cuMemcpyHtoDAsync`: **the DMA is still reading the window when the next
iteration's `memcpy` overwrites it**, so the request lands as a mixture of two adjacent windows,
differently every run. Only requests larger than `bulk_staging` reach that loop at all, and
`bulk_staging` is the logits window — 66 x 248,320 x 4 = **62.5 MiB**. The embedding upload is
`tokens x 2,560 x 2 B`:

| chunk | embedding upload | path | verdict |
|---:|---:|---|---|
| 512 (KLD T=512) | 2.6 MB | one bulk copy | clean |
| 4,096 | 20.97 MB | one bulk copy | **clean, measured** |
| 8,192 | 41.9 MB | one bulk copy | **clean, measured** |
| **16,384** | **83.9 MB** | **80-chunk staging loop** | **racy, measured** |

**The scope, stated exactly: this affects every prefill chunk above 12,804 tokens**
(`65,556,480 / 5,120`), and any *other* upload over `bulk_staging`. It does **not** affect chunks at
or below 12,804, which is why 4k and 8k were clean and why the quality gate — 512-token chunks, a
2.6 MB upload — never saw it. `uploadF32` had the same shape and the same missing wait (no bulk
path at all, so every f32 upload above 1 MiB took it); `downloadRawAt`'s loop has always waited
here, which is why the same bug never showed on a read.

The fix is the ordering, not the sizing: each iteration waits for the copy that read the window
before rewriting it, and counts the barrier at its site — so `embedding_rows` now reads **80 copies
/ 80 barriers** at 16,384 instead of 1 / 1, which was the audit describing a loop as one copy.
**`bulk_staging` was deliberately not widened** to 80 MiB: that would take the single-copy path and
turn 80 barriers into 1, but it is a pinned-RAM decision (`+80 MiB`) and this lane is correctness
only. It is the follow-up if the waits ever show in a wall.

### The corrected ledger, measured after the fix, `buff/cache` quoted

| arm | wall | us/token | t/s | `buff/cache` |
|---|---:|---:|---:|---:|
| **16,384, default** | **25,058.1 ms** (p10 25,050.9 / p90 25,061.4, ±0.02 %) | 1,529.4 | **654** | 56 GB -> 56 GB |
| **4,096, default** | **9,554.965 ms** (p10 9,536.8 / p90 9,566.3) | 2,332.8 | **428** | 56 GB -> 58 GB |

**The fix is free on the wall, and it costs nothing measurable**: 25,058.1 ms sits inside the
24,896.6-25,012.1 window the pre-fix (invalid) runs spanned, and 9,554.965 ms is inside the
9,556.5-9,615.9 window the 4k runs spanned. The waits add 79 stream syncs per 16k forward (83.9 MB /
1 MiB) and 15 per 4k forward, which is under this harness's resolution at 6 samples — a correct
number, not a slower one.

**KLD, unchanged and proven so**: 100 chunks at `--kld-t 512`, 25,500 rows, 829 s —
**0.05493** mean, median 0.01193, p99 0.6332, max 7.0216, same top-1 **92.20 %**, `ln(PPL/base)`
0.00679, PPL 3.2956. **Every printed digit is identical to the pre-fix T=512 arm**, which is what the
scope predicts: a 512-token chunk's 2.6 MB embedding upload never reached the staging loop, so the
quality gate was never measuring a nondeterministic forward. The bar is unchanged (0.05568;
**0.05546 effective at T=512**), and the basalt-comparable reference at T=66 stays **0.05515**
(not re-run — 2,583 s, and nothing it measures was affected).

### The regression test, and how the next lane runs it

`model.exec`'s **`an upload that reuses the staging window waits for the copy that reads it`**, in
the `gpu-support` shard, so **every gate runs it** — that is the sanity check for any lane touching
the upload/download seam:

```
tools/gpu-lock.sh bash -c 'cd core && zig build test-gpu-support'
```

It is deterministic rather than lucky: a 16 MiB copy is queued on the same stream first, so the
window is certainly rewritten before the queue reaches the upload under test, and its pattern has a
period (251 x 4,096 B) that divides neither the 1 MiB window nor any multiple of it. **It fails on
the pre-fix tree — it did, at index 0 of a 4 MiB upload — and passes after.** The end-to-end
counterpart is `host/tests/real_determinism.rs` (one load, three forwards, the last logits row by
bytes, 172 s), named in `tools/real_checkpoint_gate.py`'s `NAMED_SKIP`: run it by hand with
`INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=<checkpoint>` for any change to the upload seam, the arena
sizing, the fetch pool or the walk split.

**Lesson worth keeping**: the three "innocent" measurements above each cost 3-20 minutes and the
bisect cost one instrumented build. The suspicion was a *plausible* mechanism with a matching
correlation (only at 16k, eviction-rate-shaped), and it was wrong — the correlation was the upload
size crossing a 62.5 MiB constant, which happens to be crossed by the same chunk size. A wall that
moves at exactly one chunk size should be tested against **every** term that changes at that chunk
size, not the most interesting one.

## Basalt measured on THIS box — the anchors (2026-12-10)

From `models/PACK-COMPARISON.md` (basalt's own report, 4x RTX 5060 Ti, our model) and our runs:

| item | value |
|---|---|
| served flags | `--layer-split 9,21,35 --split-device 2,3,1 --resident-budget-gib 37 --prefill 16384 --spec 8 --short-read 64 --ple-io direct --kv fp16 --max-context 262144 --adapt-swaps 96 --resident-experts --suffix-draft 8` |
| **pp16k (cold chunk)** | **2298 t/s** — *identical to our 16 k number* |
| cold 147 k prompt | **4569 t/s** (`pp=146822/0c 32.1s`) |
| cold 232 k prompt | **3882 t/s** (`pp=231897/0c 59.7s`) — the **average**; 5500 is the **tail peak** |
| decode | **113.8-158.5 t/s** |
| expert cache `hit=` | **89.5-96.9 %**, `pcie=0.0 %` (their console.py: `hit=expert cache, pcie=routed experts over PCIe`) |
| quality | KLD mean **0.05568** — where our gate came from |
| residency | `--resident-budget-gib 37` is **HOST DRAM** (`expert_source.cpp:1623` "keeps only the hottest experts in RAM"), plus `data/profiles/*.prof` pre-trained placement |

**The asymmetry that matters:** they **accelerate** over a long prompt (2298 cold chunk -> 3882 average -> 5500 tail);
we **decelerate** (2298 at 16 k -> 832 at 262 k). Same model, same fp16 KV, same box, same forced layer split.
So the campaign's premise "6.6x behind" was wrong: **we are level on a cold chunk and lose only the context curve.**

**Their architecture is three-level and ours is two:** VRAM pool (we have) / **DRAM tier 37 GiB, pinned,
pre-assembled, profile-driven (we lack)** / checkpoint mapping (we have, assembled on demand at 2.84 GB/s).
Our slab assembly is twelve host `@memcpy`s on ONE of 12 cores (`loaded.zig:4563`, pure extent copies —
`SlabMeta`, `shard.zig:1101`), over a mapping with 4 KB pages (18.4 M faults = the 24.8 s).
