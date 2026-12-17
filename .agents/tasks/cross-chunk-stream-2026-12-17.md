# Cross-chunk overlap — the per-chunk join is the harness, not the engine (slot-15, 2026-12-17)

## Verdict

- **The drain between chunks is the host's per-chunk rank barrier in perfbench:
  `forward_four_ranks` (`host/src/bin/perfbench.rs:876`) spawns four rank threads and
  joins all four before returning, and every multi-rank scenario calls it once per chunk
  (`sample_four_ranks`, `sample_curve`, `prefill_prefix_four_ranks`).** Rank 0 finishes
  chunk `k`'s eight slices at ~2.76 s, then blocks in `join` until rank 3 finishes chunk
  `k`'s tail, head and argmax download at 3,668 + 22 ms. So every chunk traverses the
  conveyor from empty and pays `Σ/8 + 7/8·max + ~29 ms = 3,690.037 ms`.
- **The engine's own `forward_ids` needs no barrier between chunks.** The hop ring's
  `Stage.slice`/`Stage.issued`/`next_tokens` and the `Gate` publish/copied counters are
  monotone for the life of the process (`exec.zig`'s `Stage.slice` doc: *not* reset by
  `state.reset`), the slot is `slice % depth` on that absolute counter, and `State.length`
  carries the absolute position into the next chunk. Nothing in `exec.forward` restarts at
  a chunk boundary.
- **Prototype (`--scenario stream`: one thread per rank for the whole prompt, each rank
  walking every chunk's `forward_ids` in order) lands the overlap:**
  - identity: the streamed 3-chunk prompt is **byte-identical** to the per-chunk prompt
    (tokens, max-logit bits, finiteness masks, and **every** value of the 66 × 248,320
    logits window of each chunk's final slice);
  - wall: per-chunk falls from **4,654.5 ms** (chunk 1, fill) to **2,704.1 / 2,706.6 /
    2,728.1 ms** (chunks 2 / 3 / 4 = **6,059 / 6,053 / 6,006 t/s**). Target was ≤ 2,950 ms
    (5,550 t/s), full overlap 2,744 ms (5,970 t/s).

## What drained the pipeline, and what did not

Measured shape at HEAD (`c74b7a2`): chunk 16,384, walk 2,048 (8 slices), hop ring depth 2,
split 14/12/10/12, context 262,144, `/tmp/longwall-q-split14.log`, load 1.14:

| rank | forward elapsed (ms) | hop wait (ms) |
|---|---:|---:|
| 0 (max, layers 0..13) | 2,755.9 | 0.0 |
| 1 | 3,065.1 | 582.9 |
| 2 | 3,355.4 | 1,058.6 |
| 3 | 3,667.8 | 1,144.4 |

Wall = 3,690.037 ms. Rank 0's own work is 2,756 ms; the remaining ~934 ms is the other
three stages draining their last slices, each waiting on the previous stage's publish, plus
rank 3's post-forward argmax download (`downloadRawAt`, `loaded.zig:7326-7331`, ~21.8 ms
after `forward()`'s timer stops — `hop-overlap-2026-12-16.md` finding 3) and ~3 ms of
thread spawn/join.

The drain is the join, not anything inside the core:

- **Not a barrier:** `Gate.awaitRoom/publish/markCopied` (`collective.zig:174-258`) and
  `Stage.slice/issued/slice_done` (`exec.zig:1719-1778`) are absolute slice counts for the
  life of the process; `state.residualForSlice(slice)` (`state.zig:1260`) is `slice % depth`.
- **Not a barrier:** the per-chunk host syncs in `runForwardIds` (`loaded.zig:7195`) are
  *per rank*: the tail rank's `downloadRawAt(argmax_index/argmax_value)` (`loaded.zig:7326`,
  7331), the interior ranks' `ple.stream.synchronize()` (`loaded.zig:7348`), and
  `tier.settleFetchTimings()` (after the compute stream is already drained). Same for the
  per-slice `finishFiniteness` mask download and `sendResidual`'s stream sync, which already
  happen inside every chunk.
- **One thing in the core knows a chunk boundary:** `Model.forward` (`exec.zig:2993`) passes
  `next_width = 0` for a chunk's final slice to `forwardSlice`, which sets
  `Stage.next_tokens = 0`; `pumpIncomingHop` (`exec.zig:3578`) returns early on 0, so chunk
  `k+1`'s first slice is **not prefetched** during chunk `k`'s last slice. On a receiving
  rank the copy is then issued at the top of slice 0 after `awaitPublished` and the compute
  stream waits on the event (`receiveResidual`'s fallback, `exec.zig:3419-3480`). That
  exposes one copy latency per boundary on each receiving rank — off the critical path while
  rank 0 (the producer, no incoming edge) is the bottleneck; it would show up at a split
  where a receiving rank is max (13/13/10/12 had rank 1 as max).

## What was added (this commit)

- `host/src/bin/perfbench.rs`: `--scenario stream`. `--prompt-tokens` ids (cycled from
  `--ids`) walked one plan chunk (`chunk_tokens_max`) at a time with one thread per rank
  spawned once, released on a `Barrier`, each rank calling `forward_ids` over every chunk in
  order; the host joins once at the end of the prompt. Prints one `stream chunk=` line per
  chunk (`ms` = wall between consecutive `max over ranks` completion times) and a
  `stream steady:` mean over the post-first chunks. Ledger counters are the slowest rank's
  summed over the prompt; `declared_budget` prices it as a prefill. Existing scenarios are
  untouched (so `--scenario forward` at 3,690.037 and `--scenario curve` remain the controls).
- `host/tests/real_stream_chunks.rs`: the correctness gate. One `layer_split` deployment,
  both phases from a reset state over the same `INFERNO_STREAM_CHUNKS` ×
  `INFERNO_CHUNK_TOKENS` prompt: phase 1 = four threads spawned and joined per chunk
  (`forward_chunk_by_chunk`), phase 2 = one thread per rank for the whole prompt
  (`forward_streaming`). Per chunk and rank it compares the layer-finiteness mask, `layers`
  and `tokens`; on the tail rank the `next_token` argmax, `next_value`'s bits, and the
  `head_band` 66-row logits window of that chunk's final slice as bits. Gated behind
  `INFERNO_SHARD_LOAD=1` and `INFERNO_LAYER_SPLIT=1`, like `real_layer_split`.

## Identity proof

```
INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 INFERNO_LAYER_SPLIT=1 \
  INFERNO_CHUNK_TOKENS=16384 INFERNO_MICRO_BATCH=2048 \
  tools/gpu-lock.sh timeout 1200 cargo test --test real_stream_chunks -- --nocapture
```

`/tmp/slot15-stream-identity.log`: one plan, context 49,152, 3 chunks of 16,384, walked in
8 slices of 2,048, vocab 248,320. Each chunk: `top-1 248046`, every rank's mask and counts
identical, and `66 rows of vocab 248320 identical` (0 of 16,389,120 f32 values differ).
Control (per-chunk join) tail-rank elapsed 3,919.4 / 3,837.6 ms for chunks 2 / 3; streamed
2,586.7 / 2,754.8 ms. `test result: ok. 1 passed; finished in 90.09s`.

## Wall numbers

```
tools/gpu-lock.sh timeout 1800 env CUDA_VISIBLE_DEVICES=0,1,2,3 \
  INFERNO_CHUNK_TOKENS=16384 INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 \
  INFERNO_SHARD_LOAD=1 target/release/perfbench --scenario stream --dense-mode layer-split \
  --context 262144 --prompt-tokens 65536 --samples 6 --warmup 1
```

Ledger (`.agents/perf/ledger.jsonl`, outcome `reported`, fingerprints equal):
**median sample 12,781.681 ms**, p10 12,775.817, p90 13,911.012 (65,536 tokens, 4 chunks).
Whole-prompt average = **5,127 t/s** (still includes the one-time chunk-1 fill). Box state at
the run: load 2.30 / 3.03 / 3.06 (`/proc/loadavg` right after), buff/cache read at the same
point (the ledger's `fingerprint_before == fingerprint_after` is the harness's own stability
check; the later audit run was voided when `load_average.one` moved 2.700 → 3.390).

Per-chunk wall, `/tmp/slot15-stream-wall.log`, 6 timed samples (ms = perfbench's own chunk
line; t/s = 16,384 · 1000 / ms):

| chunk | context | median ms | range ms | t/s |
|---|---|---:|---|---:|
| 1 (fill) | 16k | 4,654.5 | 4,627.6 – 4,660.7 | 3,520 |
| 2 | 32k | 2,704.1 | 2,675.7 – 2,718.8 | 6,059 |
| 3 | 48k | 2,706.6 | 2,700.5 – 2,731.0 | 6,053 |
| 4 | 65k | **2,728.1** | 2,723.9 – 2,753.6 | **6,006** |
| steady mean (2–4) | | **2,714.1** | 2,707.7 – 2,734.3 | **6,037** |

Chunk 4 is the window the 3,690.037 ms `--scenario forward` arm measures
(`--past-tokens 49152`), so that row is the like-for-like number: **2,728 ms = 6,006 t/s**
against 3,690 ms = 4,440 t/s. Target ≤ 2,950 ms (5,550 t/s) cleared; the full-overlap
prediction (2,744 ms = 5,970 t/s, rank 0's own 2,743.7 ms in the load-1.14 arm) is met at
this box load.

**Caveat on the steady number (from the diagnostic run, not quotable).** A second run with
`INFERNO_FETCH_AUDIT=1` (voided on `load_average.one` 2.700 → 3.390; used only for its
per-rank lines, `/tmp/slot15-stream-audit.log`) shows the per-rank elapsed for chunks 2–4:
rank 0 2,832–2,876 ms, rank 1 2,830–2,851 (wait 193–211), rank 2 2,834–2,856 (wait
480–521), rank 3 2,666–2,772 (wait 0–50). The pipeline has no chunk-boundary drain (ranks
1/2 wait only on their producer's publish), and the rank-3-minus-rank-0 skew is constant
across samples at ~900–930 ms (one stage-chain latency) with the ring being used. In that
run rank 0's own per-chunk cycle is ~2.84 s (box load 2.3–3.0 vs 1.14 at `q-split14`), and
the chunk-2..4 walls are still converging toward it by ~50–100 ms over only 3 steady chunks.
So the asymptotic per-chunk wall = the bottleneck rank's own slices ≈ 2.76 s at the reference
load / ~2.85 s at the diagnostic's load — not the 2,714 ms transient mean across chunks 2–4.
A longer prompt (8–12 chunks) measures the asymptote directly; `--scenario stream` already
prints every chunk.

## Where the production prefill path stands (finding, not changed here)

- **The engine's prefill loop does NOT join per chunk.** `host/src/engine/loaded.rs:155`
  `LoadedModel::sequence(ids)` → `inferno_model_sequence_open_loaded` → core
  `Model.openSequence` (`core/src/model/loaded.zig:7886`), which loops all chunks inside one
  call per rank (`while done < ids.len { runForwardIds(ids[done..][0..take], ...) }`,
  `loaded.zig:7938-7945`). Driven from one thread per rank (as perfbench's `decode_burst`
  does: each rank thread calls `model.sequence(ids)`), a multi-chunk prompt already overlaps
  across chunks with no host barrier.
- **What does join per chunk:** perfbench's `forward_four_ranks` (`perfbench.rs:876`) —
  used by `--scenario forward`, **`--scenario curve`** (the 232k curve's per-chunk loop) and
  `prefill_prefix_four_ranks` — and the Rust tests' `forward_on_ranks`-style helpers.
  Consequence: the published 232k curve (3,254 t/s avg, 2,392 ms at chunk 8,192) is the
  *with-drain* number; a streamed long prompt would show the steady per-chunk wall on every
  chunk after the first. That curve arm has deliberately not been changed here (it is the
  published control); switching `sample_curve` to the streaming driver is a one-line
  follow-up once the orchestrator wants the new curve as the shipped number.
- **The server has no real multi-rank prefill driver yet** (`server/` drives `MockEngine`;
  `host/src/engine/generate.rs:224` `Generator::loaded` takes one `&mut LoadedModel` and
  calls `model.sequence(prompt)`; `inferno-generate.rs` opens one rank per process;
  `qualitygate.rs` uses single-rank `prefill_logits_at`). When the server wires the
  four-rank layer split it should use the sequence ABI from persistent rank threads (which
  already loops chunks) — not a loop of per-chunk `forward_ids` behind a `join`.

### What a pure streaming prefill ABI still owes (not in this commit)

1. **Defer the per-chunk argmax readback.** `openSequence` calls `runForwardIds` per chunk,
  and `runForwardIds` does the tail rank's synchronous `downloadRawAt(argmax_index/value)`
  (`loaded.zig:7326-7331`) plus `settleFetchTimings()` every chunk (~21.8 ms after
  `forward()` returns, rank 3 only). It is a per-rank sync, not a cross-rank barrier, and at
  14/12/10/12 it sits under rank 3's slack (2,700 vs 2,850 ms) — but if a split makes the
  tail rank the max it is wall time. Fix: read back only the final chunk's argmax, or
  double-buffer `argmax_index`/`argmax_value` and issue the D2H async, reading the previous
  chunk's slot during the next chunk.
2. **Cross-chunk hop prefetch hint.** For the last slice of a chunk, give `Model.forward`
  the next chunk's first-slice width instead of 0 so `pumpIncomingHop` can prefetch chunk
  `k+1`'s slice 0 during chunk `k`'s last slice (it already guards on `Gate.isPublished`,
  and the ring slot/events are the absolute slice's). The hint must be ≥ the next chunk's
  actual first-slice width (the copy's byte count is `stage.bytes(hint, hyper)`, and the ring
  buffers are `walk × hyper × 4 = 83,886,080 B`; a short hint would miss rows). Off the
  critical path while rank 0 is the bottleneck; owed if a receiving rank becomes max.
3. **Reset only when quiescent.** `openSequence` calls `resetState()` per rank at open
  (`loaded.zig:7928`), which clears `State.length`, KV, GDN and PLE history on that rank
  only; `Stage.slice`, `Stage.issued` and `stage_gates` are process-monotone. Resetting one
  rank while a peer still has slices in flight would reset positions against a live ring.
  4-rank opens must stay quiescent-then-open (true in `decode_burst` and in the new test).
4. **Head/logits window.** `head_band`/`rerunHeadBand` read the last forward's final-slice
  `stream_bf16` and the 66-row `logits` window (`exec.zig:4722`, `loaded.zig:13594`), so a
  deferred band read must happen before that rank starts another chunk or be copied out.

## Risks / limits of this prototype

- It is `forward_ids` per chunk on persistent threads, not a new batched core ABI: the
  tail rank still does its per-chunk argmax sync, and the last slice still sets
  `next_tokens = 0` (both analysed above; neither moves the steady wall while rank 0 is max).
- `--scenario stream` resets all four models on the main thread before spawning, so the
  first chunk of every sample is a cold-pool + fill chunk (~4.65 s, 3,520 t/s at the quoted
  run's load) — excluded from the steady lines, included in the ledger's whole-prompt
  average (5,127 t/s).
- Only the layer-split 14/12/10/12 / hop-depth-2 configuration was measured; the steady
  wall is the bottleneck rank's own per-chunk elapsed, so any split change moves it 1:1 with
  the max rank's compute (and a receiving-rank max would expose item 2 above).
