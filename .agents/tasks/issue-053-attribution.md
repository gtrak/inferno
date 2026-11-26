# I-053 — attribution of the 4,758 ms/token forward: it is not the PLE table, it is a per-token host round-trip of expert weights

Measurement lane. No product code changed: `git diff HEAD` empty, `git status --porcelain` empty,
HEAD `81398ad`; the temporary phase timers in `core/src/model/exec.zig` and
`core/src/model/loaded.zig` were reverted and both files hash to their HEAD blobs
(`ee02b202…`, `0479509b…`).

## What was run

One process, `host/tests/real_quality.rs::the_engine_reproduces_the_published_bf16_reference_on_its_own_ids`
(`INFERNO_SHARD_LOAD=1`, `INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4`,
`INFERNO_QUALITY_TRACE` pointed at the fetched trace), sampled once a second from outside via
`/proc/<pid>/io`, `/proc/<pid>/stat`, `/proc/<pid>/task/*/stat`, `/proc/diskstats`, `nvidia-smi`.
Inside, a temporary env-gated print (`INFERNO_PHASE_TRACE`) reported the forward's own lap timers:
`embed / attention / moe / head / ple / guard / check` plus the tier's `cold_fetch_ns`, for **every**
forward the test runs. Five forwards were captured in one process: 2, 5, 66, 64 tokens (and the run
was then stopped, because the remaining 64-token forwards could not add a new term).

## The attribution table — 66-token forward, 324,683 ms

| # | term | ms | % | how measured |
|---|---|---:|---:|---|
| 1 | **host dequantisation of expert weights** — NVFP4→f32→bf16 of gate/up/down, 4,915,200 elements, once per (token, expert) pair, 31,680 pairs | **219,574** | **67.6** | measured per-call cost **6.931 ms** (40 reps, best 6.819 ms, the repo's own `quant.zig` at the real shapes in `ReleaseSafe`) × 31,680 counted pairs |
| 2 | **host→pinned staging `@memcpy` + H2D** — 9.83 MB per pair, 311 GB total (D2H of the 2.76 MB slab included) | **83,754** | **25.8** | residual of the measured laps (`moe − cold_fetch − dequant`); independently checked: 19.7 MB/pair of copy at 7.4 GB/s is 2.65 ms, the residual is 2.644 ms/pair |
| 3 | tier cold-fetch wait (cold slab → VRAM pool slot) | **20,964** | **6.5** | the engine's own `cold_fetch_ns` timer, 20,471 moves × 1.02 ms |
| 4 | attention (36 GDN + 12 QSA blocks) | 295 | 0.09 | in-forward lap |
| 5 | per-layer finiteness check (1 D2H per layer) | 40 | 0.012 | in-forward lap |
| 6 | embedding gather | 38 | 0.012 | in-forward lap |
| 7 | **PLE** (1,056 row preads = 169 KB, projections, dilated conv) | **15** | **0.005** | in-forward lap |
| 8 | lm_head + forward tail (residual) | 3 | 0.001 | wall − rows 1–7 |
| | **total** | **324,683** | **100.0** | matches the measured wall to the millisecond |

Rows 4–7 are the engine's own timers, which partition the wall (sum of laps ≤ wall, residual = row 8).
Rows 1 and 3 are measured costs multiplied by counted call rates. Row 2 is a residual that a byte
count at the same bandwidth independently predicts.

Internal consistency: the process is **98.8 % CPU-busy** during the forward (319.1 s of CPU over
322.9 s of wall, single core) on 28 threads, so nothing is waiting on a device it cannot explain.
Rows 1+2 are **2.37 TB of host memory traffic in 303 s = 7.3 GB/s**, one core, streaming. That is the
whole forward.

## Cold vs warm — same process, both measured

| forward | tokens | wall | per token | cold slabs | tier wait | read_bytes during it |
|---|---:|---:|---:|---:|---:|---:|
| 1st in process | 66 | **324,683 ms** | 4,920 ms | 20,471 | 20,964 ms | 14.08 GB |
| 2nd in process | 64 | **311,207 ms** | 4,863 ms | 19,818 | 14,476 ms | 3.06 GB |
| 2-token (first ever) | 2 | 10,919 ms | 5,460 ms | 786 | 1,374 ms | 1.45 GB |
| 5-token | 5 | 24,378 ms | 4,876 ms | 1,615 | 1,142 ms | 0.11 GB |

**The warm re-run is 1.2 % faster per token.** Warmth removed 11 GB of the 14 GB of device reads and
6.5 s of tier wait (6.5 % of the forward); it left rows 1 and 2 untouched, as it must — they touch no
page cache. The per-token cost is flat from 2 to 66 tokens, which is the signature of a cost that is
per (token, expert) pair rather than per context.

## Verdict (one line)

**Dominant term: the MoE "fetch" re-materialises each expert's weights on the host for every token that
routes to it** — VRAM→host slab copy, single-threaded NVFP4→f32→bf16 dequant, host memcpy into pinned
staging, H2D — 31,680 times per 64-token forward, 2.37 TB of host traffic, **93.4 % of the wall**.
The next lane should hoist that to once per (layer, expert) at minimum, and preferably feed the
already-in-VRAM NVFP4 slab to the device NVFP4 GEMM the engine already owns (`launchGroupedGemm`,
I-010), which is the only route to the design's 6.7 ms/token.

Note for scoping that lane: a per-expert cache is only worth **~1.8×** (660 (token, expert) pairs per
layer collapse to ~371 distinct experts of 512), so caching alone does not reach the budget. Removing
the host leg entirely is the lever.

## What contradicts the PLE hypothesis (the hypothesis is dead)

1. **The PLE term is 15 ms, not 240 s** — 0.005 % of the forward. The gather is 66 tokens × 16 heads ×
   160 B = **169 KB** through 4 `pread` workers, and the table is mapped, never scanned. There is no
   47.7 GiB read to pay for.
2. **The page cache being full of the checkpoint does not matter**, because the table is never read:
   55.2 GB cached before the run, 56.9 GB after, `ple_ms` unchanged.
3. **The second forward in the same process is 1.2 % faster, not dramatically faster.** That is the
   cleanest single test in the spec and it refutes the hypothesis outright.
4. **`minflt` during the forward is 240,986**, not the ~12.5 M a 47.7 GiB page-in at 4 KB pages would
   require.
5. The 14 GB that *is* read from the device during the forward comes from the **expert mapping**, not
   the PLE table: 444 KB per cold fetch ≈ 16 % of each 2.76 MB slab missed the page cache. Real, but
   it costs ≤ 31 s of device time and 6.5 % of the wall, and warmth returns only 1.2 %.

## Two numbers in the campaign record that are wrong (right answer, wrong sum)

* **"22,031 slabs × 766 us = 16.9 s = 5.4 %"** — 22,031 is the tier's count of cold **addresses**
  (`slab_count − hot_slot_count` in the geometry), not the number of fetches. The 66-token forward
  makes **31,680** fetch calls, **20,471** of which miss the pool, at a measured **1.02 ms** each =
  **20,964 ms (6.5 %)**. The 5.4 % was right by coincidence.
* **"22,872 cold slabs off the 47.7 GiB demand-paged PLE table"** (run log, stage 24) — 22,872 is the
  *cumulative* tier counter after three forwards (786 + 1,615 + 20,471), and those slabs are expert
  weights, not PLE pages.

## Other facts worth carrying forward

* Only **rank 0 is driven**: card 0 held 15,880 MB and sat at 19–20 % utilisation during the forward,
  cards 1–3 held their 15,800 MB and sat at 0 %. Three of four cards hold weights and do no work on
  this path.
* Guard bands contributed **0 ms**: `INFERNO_GUARD_BANDS` is unset for the Rust integration tests
  (only `tools/gate.sh` sets it, for `zig build test`), so this is a bands-off number. Per plan §7j's
  arithmetic (66 × 2 MiB × 48 layers = 6.3 GiB of D2H) they would add ~1 %; not run banded, and not
  material to a 93 % term.
* The decode implication is not small: 480 pairs per step × 10.24 ms = **~4.9 s/token**, so the loaded
  path decodes at ~0.2 tok/s. The plan's 131 tok/s is a projection from kernel measurements and has
  never been through this path.

## Caveats

* Single run for each number (this is a profile, not a benchmark). The external window measured
  322.9 s against the engine's 324,683 ms, so the two methods agree to 0.6 %.
* Row 1 is a measured *unit cost* multiplied by a counted call rate, not a lap inside the forward. If
  the in-forward dequant were slower than the isolated one (it should be the same code on the same
  data), rows 1 and 2 would move against each other; their sum is measured either way.
* The load itself read only 6.1 GB of the 66 GB it copied, i.e. the checkpoint was largely page-cached
  before the run — that makes the first forward *less* cold than a fresh boot would be, which is the
  conservative direction for judging the paging hypothesis.
