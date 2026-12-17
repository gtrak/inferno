# routed_experts pair: the engine-vs-bench residual is (mostly) the batch's own serialized sequence — the down product's write-back — +13.6 % at rank 1's shape

Lane, 2026-12-16 night (slot-17, 00:19–01:14). Brief: find what the 1.23x warm
engine-vs-bench residual of `moe_grouped_gemm_inplace_pair` is (0.1912 ms a launch on rank 1,
tile_n 64, vs its DRAM-cold bench 0.1551) — per-launch blocks/tiles at the engine's route,
concurrent-kernel DRAM interference, occupancy/launch gaps — close it byte-identically or name
the term with its measured number and stop (rule 44). The concurrent H2D copy stream had
already been refuted (+2.4 %, `routed-experts-pair-levers-2026-12-16.md`).

**Found and measured: the engine never runs the pair alone.** One schedule entry in the engine
is `gather -> pair -> down` on one stream, and the pair that follows the down stage runs
**+13.6 % slower** (rank 1's shape) to **+8.8 %** (rank 0's) than the same pair alone, in the
bench's own cold window rotation — the term scales with the **down stage's f32 product write**
(dirty lines the next pair's 18.4 MB cold weight stream evicts), not with the cold down weight
bytes. The layer-cost instrument's event pair is only 1.5–2.4 us a launch (0.7–1.1 %). After
the sequence term, ~5–8 % of the old 1.23x remains on rank 1 and ~3 % on rank 0; the engine's
own tn32 trace (the exact per-launch numbers + the real route's tile map) could not run in the
window — the GPU lock was taken by another lane's digest+gate at 01:06 and queued a 43-minute
T=66 arm behind it. The bench and the trace instrument are committed; the command is §5.

## 1. The bench: `tools/bench/moe_pair_interleave_shape.cu`

The engine's launch sequence on one stream, 10 experts a batch, cold over a 12-window slab
rotation (each launch reads a fresh 18.4 MB gate+up), `tile_n` 32 (the shipped kernel), terms 2.
Seven arms: `pair_raw` (no per-launch events), `pair` (an event pair around each pair launch,
as the engine's kernel-family table does), `down`, `gather`, `pair+hotdown`, `pair+down`,
`full` (`gather -> pair -> down`, the engine's order). 5 samples x 10 passes of 12 launches,
median. Uniform route (10 experts x rows), rows = 8/16/44/71/96/175.

**Two bench defects the previous engine-shape bench carried, fixed here:**

- `tile_base` was the expert's **first row for every block of that expert**; the engine's
  schedule sets it per block (`row_cursor - entry_row_first` at each cut), so the old bench
  re-read the first 32 rows 3 times where the engine reads 80 distinct rows. Faithful at 71
  rows: **140.4 us** vs the old bench's 137.9 us (+1.8 %).
- the old cold arm did not interleave the engine's own neighbours; §2 is that difference.

| rows/expert (tiles, blocks at tn32) | pair_raw us | pair us | down us | gather us | pair+hotdown | pair+down | **full** | full vs pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 (10, 200) | 131.58 | 133.43 | 27.53 | 2.06 | +0.03 % | +0.08 % | 133.49 | +0.04 % |
| 16 (10, 200) | 131.72 | 133.44 | 28.28 | 2.50 | +0.15 % | +0.08 % | 134.30 | +0.65 % |
| 44 (20, 400) | 133.31 | 135.06 | 43.76 | 5.84 | +3.56 % | +3.18 % | 143.72 | **+6.41 %** |
| **71 (30, 600) = rank 1** | **140.44** | **141.97** | **61.79** | **9.06** | +9.11 % | +9.34 % | **161.34** | **+13.64 %** |
| 96 (30, 600, = rank 3's 71–81) | 140.78 | 142.31 | 63.98 | 11.09 | +11.28 % | +11.05 % | 163.30 | **+14.75 %** |
| 175 (60, 1200) = rank 0 | 199.52 | 201.87 | 121.71 | 19.56 | +8.72 % | +8.81 % | 217.22 | **+7.60 %** |

Readings:

- **The event pair costs 1.5–2.4 us** (`pair - pair_raw`: 1.85, 1.72, 1.75, 1.53, 1.53, 2.35 us)
  = 0.7–1.1 % of the pair. The kernel-family table's documented "~1–2 us a launch" holds; the
  instrument is not the residual.
- **The interleaved sequence costs the pair +13.6 % at rank 1's shape** (141.97 -> 161.34 us,
  +19.4 us), +14.8 % at rank 3's, +6.4 % at rank 2's 400-block shape, +7.6–8.8 % at rank 0's
  1200-block shape, and ~0 at 200 blocks. `pair+down` is +9.3 %, `gather` adds the other
  +4.3 % (+6.1 us).
- **The term is the product write, not the cold down weights.** Every rows arm reads the same
  9.2 MB of cold down weights (and the down kernel's unique DRAM bytes are constant); the
  interference instead tracks the **f32 product size**: 0.82 MB -> +0.04 %; 4.51 MB -> +3.2 %;
  7.27 MB (rank 1) -> +9.3 %; 9.83 MB -> +11.1 %; 17.92 MB (rank 0) -> +8.8 % (+0.05 to
  +17.6 us a launch). The mechanism: the down epilogue writes the `[rows][2560]` f32 product
  (`moe_expert_out` / `down_frag` handoff) dirty into L2; the *next* pair's 18.4 MB cold weight
  stream evicts those lines, so the pair's DRAM burst carries the write-back. The gather's
  dirty `a_frag` write (2–3 MB) is the remaining +4–6 us.
  (The `pair+hotdown` arm cannot separate this by itself: the rotating pair weights evict the
  fixed "hot" down window between launches too, so it reads cold as well — `hotdown ~ pair+down`
  is expected. The rows scaling is the discriminator: rows 8 and rows 175 read the same 9.2 MB
  cold and differ 0.03 % vs 8.7 %.)
- **The cold launch is latency-bound at small grids**: 10 tiles (200 blocks) = 131.6 us for the
  same 18.4 MB as 30 tiles (600 blocks) = 140.4 us; a single-launch fit has a ~118 us fixed
  term (the cold 18.4 MB at 200 blocks is only ~156 GB/s). So a route whose batches are smaller
  than the bench's pays a higher per-byte cost — which is exactly what the engine trace was to
  measure.

## 2. Decomposition of the 1.23x (tn64 measurement, tn32 predictions)

The 1.23x compared the engine's **interleaved sequence** pair time (0.1912 ms, tn64, warm
forward, kernel-family table) against the bench's **pair-alone** cold arm (0.1551 ms, tn64).
The bench's own sequence at rank 1's shape adds 13.6 %: 155.1 -> ~176 us equivalent. The
engine's tn32 per-launch is predicted from the old tn64->tn32 bench ratio (1.126x at 71 rows)
at 0.1912 / 1.126 = **169.8 us**; the interleaved bench at tn32 is **161.3 us** -> 1.053x.
Rank 0: engine tn64 0.2740 ms; predicted tn32 0.245 ms; interleaved bench at its 60–73 tiles
~0.234–0.238 ms -> ~1.03–1.04x. So the sequence term accounts for most of the residual; what
is left is 5–8 % on ranks 1–3 and ~3 % on rank 0, and its shape — the real route's
tiles-per-launch histogram (small batches vs the uniform 30-tile bench) plus any remaining
engine-only effect — needs the engine trace of §5.

## 3. Crumbs priced (from the warm table, `routed-experts-warm-shape-2026-12-16.md`)

- `model_moe_combine` 221.3 Σ4 (55.3/stage): 273 MB in 0.574 ms = **476 GB/s, the DRAM
  roofline**. A 2x cut needs the 209.7 MB f32 product handoff deleted (fuse the weighted sum
  into the down epilogue) — an arithmetic/layout change, not byte-identical; and on rank 1
  half of 52 x 0.575 = 29.9 ms is 15 ms, under the ~50 ms bar. **Excluded.**
- `moe_gather_frag` 138.6 Σ4 (0.0148 ms a launch rank 1): the bench's gather alone is 9.1 us
  hot; in the `full` arm it is ~14–15 us cold (the token plane is evicted between launches by
  the pair's weight stream) — matching the engine's 14.8 us. A 2x cut is ~10 ms on rank 1,
  under the bar. **Excluded.**
- `moe_quantize_gathered_f32` 30.4 Σ4 (7.6/stage): the token-major plane's one pass, 0.079 ms
  a layer-slice. **Excluded.**

## 4. What landed in the tree

- `core/src/model/exec.zig`: `INFERNO_MOE_SCHEDULE=1` prints one `moe schedule` line per
  layer-slice on the `INFERNO_LAYER_FAMILY` recorded forward: rank, layer, tokens, experts,
  capacity, entries, tiles, pairs, then `tiles=[] rows=[] pairs=[] counts=[]` — the launch
  geometry the pair/down kernels actually receive (grid `(intermediate/32, entry.tiles)`), so
  a bench is fed the real route instead of a uniform assumption. Off unless the env asks; no
  arithmetic or default touched (digest `9d89cb410d9a9f00` x2, lane-gate passed).
- `tools/bench/moe_pair_interleave_shape.cu`: the §1 bench, also taking a route file (one line
  per schedule entry, comma-separated per-expert row counts) so the engine's own tile map runs
  launch for launch.

**Checks run on the tree (slot-17, HEAD a49bf2a + the two files):**
`INFERNO_DET_RUNS=2 cargo test --release --test real_determinism -- --nocapture` ->
`ROW-DIGEST 9d89cb410d9a9f00` on both forwards (60.677 s, 44.793 s; 1 passed in 195.77 s,
01:03:27); `tools/lane-gate.sh` **passed (fast)** at 01:06:18 (zig fmt, core builds, test-cpu
49.7 s, quad-rank 113.1 s, cargo fmt, clippy, cargo build).

## 5. Owed: the engine trace (blocked on the GPU lock; 3–5 min)

Queued once at 00:59:52 and failed entry validation (`--samples 1` refused; `--ids` needs the
comma list, not a path); a second attempt at 01:06:18 lost the lock to slot-15's digest+gate,
which was followed by a 43-minute T=66 arm (`t66_d2_blocked`). Ready to run under the lock:

```bash
cd .agents/worktrees/slot-17   # or the merged tree with these two files
ids=$(tr -s ' \n' ',' < .agents/perf/ids-16384.txt | sed 's/,$//')
env CUDA_VISIBLE_DEVICES=0,1,2,3 INFERNO_CHUNK_TOKENS=16384 \
    INFERNO_MODEL_DIR=$HOME/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 \
    INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=1 \
    INFERNO_MOE_SCHEDULE=1 \
    timeout 600 target/release/perfbench --scenario forward --dense-mode layer-split \
    --context 262144 --past-tokens 49152 --samples 6 --warmup 1 --ids "$ids" > /tmp/slot17y/trace.log 2>&1
python3 /tmp/slot17y/route_from_trace.py /tmp/slot17y/trace.log 1 13 > /tmp/slot17y/route_r1.txt
/tmp/slot17y/pair_interleave 5 5 /tmp/slot17y/route_r1.txt 2 12
```

`route_from_trace.py` asserts the `counts=[]` cut reproduces the trace's `tiles=[]` entry for
entry (it is the same `planGroupedSchedule` cut), and prints *N* entries (one layer's 8 slices
= ~216 launches). It yields (a) the engine's actual tn32 per-launch for pair/down/gather/
combine/quantize from the recorded forward's kernel table, (b) the per-launch tile histogram
(min/mean/max tiles, blocks), and (c) the bench's seven arms on the engine's own route, which
closes the residual to its last percent or names the next term.

## 6. Next lever if the remaining ~6 % is the route's small launches

The fixed ~118 us term at 200 blocks (§1) is the cold 18.4 MB weight stream with too few
blocks to hide DRAM latency. A route whose batches average fewer tiles than 30 pays that fixed
term per launch. Anything that raises the effective grid (more blocks a launch) without
changing arithmetic — e.g. the `tile_n` 32 change already doubled it and gave 1.126x — or
batches that fill 10 experts every launch (the last batch of a layer is narrow) is where the
rest lives; that is a schedule lever, not a kernel one, and needs the §5 histogram first.

## Provenance

| arm | command | result |
|---|---|---|
| uniform interleave arms | `/tmp/slot17y/pair_interleave 5 10 {8,16,44,71,96,175} 2 12` (log `/tmp/slot17y/after.log`, 00:59:52–01:00:02, load 1.49) | §1 table |
| digest | `INFERNO_DET_RUNS=2 cargo test --release --test real_determinism -- --nocapture` | `ROW-DIGEST 9d89cb410d9a9f00` x2; 1 passed 195.77 s |
| lane gate | `tools/lane-gate.sh` | passed (fast) 01:06:18 |
| route trace | §5 command | **owed** — lock taken at 01:06:18; `--samples 1` refusal fixed to 6 |
| bench source | `tools/bench/moe_pair_interleave_shape.cu` | compiled `nvcc -gencode arch=compute_120a,code=sm_120a -O3 -std=c++17` |
