# I-137 — re-derive the chunk optimum. The shipped default is 1,024 and it is stale by three kernel rewrites.

## The situation
```
loader default:  chunk = min(fitting, chunk_tokens_optimum)   where optimum = 1,024   ← stage 84
chunk cap:       ple.tokens_max = 16,384, with 8,192 proven to load (arena 6.47 GB)
stream ceiling:  ~214 t/s @1,024 · ~428 @4,096 · ~858 @8,192   (68 GB ÷ 7.11 GB/s per chunk)
```
Stage 84 measured 1,024 as the optimum **when the expert path was an FFMA GEMV** that dominated the chunk. Since then: the expert path became a grouped dequant-in-shared MMA (84.4 % → 9.3 %
of kernel time, stage 90), hyper was tiled (stage 94, −7.05 s), `_f32x` and the dense families got HMMA conversions (stages 96/98, −3.47 s and −3.14 s). **The cost curve that made 1,024
optimal no longer exists**, and the cap has doubled twice since.

## Scope — measurement only, then one constant
1. **Warm sweep on the current tree**: chunk **1,024 / 2,048 / 4,096 / 8,192**, `--warmup 12`, 6 samples, arm = `.agents/perf/ids-4096-canonical.txt` scaled (the canonical 8 greedy ids cycled;
   hash is FNV-1a-64 over **LE u32** = `925e9008f57ca325`, the text form differs). Report **ms/token, t/s, p10/p90, and the chunk printed** on every point.
2. For each point, the fixed-cost split so the curve is explained rather than just observed: **tier bytes/token, fetch span and exposed, host assembly, route readback, MoE lap, and the
   audited kernel sum**.
3. **Set `chunk_tokens_optimum` to the measured winner**, with the curve in the comment so the next person has to beat it rather than guess. Keep the cap at the ceiling.
4. If 8,192 does not fit or does not run, report the largest chunk that does **and its arithmetic** — that number is prefill's ceiling.

## Acceptance
- The four-point table, every number carrying its chunk.
- The new constant, with the curve and the date in the comment.
- **Ids exact** (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`); **KL on both gated arms** (66-id and 2,103-id, chunk stated) — the 2,103-id arm is gated and on by default.
- Both gates, unflagged, **on a quiet box** (`nvidia-smi` ~0 MiB on all four first).

## Rules
Two runs then report; `--warmup 12`; voided run → one retry. Do not touch the kernels, the arena, the PLE block, the fetch or placement — this lane changes **one constant** and measures the curve that justifies
it. /tmp/... patch convention; **never run `gate.sh` while another lane holds GPU memory** (stage 98: a co-tenant's 15.9 GB made the load refuse `vram_below_resident_set` and looked exactly like a regression).
