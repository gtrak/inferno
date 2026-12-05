# I-125 — prefill runs a head GEMM and a full stream barrier **per token**; that is 4.89 ms/token

## The measurement (stage 91, lane CU)
| chunk | host route readback | share of chunk | whole forward |
|---:|---:|---:|---:|
| 1,024 | **4.89 ms/token = 5.01 s** | 47 % | 10.1 ms/token |
| 2,048 | **4.79 = 9.80 s** | 55 % | 8.7 |
| 4,096 | **4.89 = 20.05 s** | **63 %** | 7.8 |

It scales **1:1 with tokens**, so it is **per token**, not per chunk. And the fit `ms/token = 3,593/chunk + 6.95` says the asymptote of the current design is **144 tok/s** — so this term,
not the chunk, is what caps prefill.

## The code, as it stands
```zig
for (...) |token| {
    try self.forwardHeadRow(loaded, token, chunk, token % forward_arena.logits_rows);
    try self.state.downloadRaw(&self.state.head_bf16, self.head_host[0..row_bytes]);   // ← a full stream barrier
}
```
**1,024 head GEMMs and 1,024 stream barriers per chunk.** Nothing can overlap across them, which is also why the "MoE lap" measures 6.6 ms/token of dead time.

## Scope
1. **Batch the head**: one GEMM over the chunk's token rows (respecting `logits_rows` as a window if it must roll), **one** D2H, **one** sync. Keep whatever rows the caller actually needs — all rows for a teacher-forced quality run, the last row for generation — and say which.
2. **Audit every other per-token device→host sync** in the prefill path and remove or batch it. Print the **count of per-token barriers before and after**; that count is the deliverable.
3. **Verify the route readback is per-*layer*** (one top-k per layer for the whole chunk). If it is per token, fix it the same way.
4. Report why the MoE lap is 6.6 ms/token — if it falls when the barriers go, that is the overlap finally happening.

## Acceptance
- Prefill at **chunk 4,096** against **7.824 ms/token = 127.8 tok/s**, and at 1,024 against 10.108 / 98.9 — **chunk and burst stated**.
- **The per-token barrier count**, before and after.
- Ids exact (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`); KL at 2,048 with chunk stated against `9.0522e-3`; both gates.
- The lanes to use the kernel that produced these numbers: `INFERNO_DEQUANT_PREFILL=1` and `INFERNO_CHUNK_TOKENS=4096` — keep both pinned in the measurement runs and say so.

## Rules
Two measurement runs then report; `--warmup 12`; voided run → one retry. Do not touch the kernels, placement, the fetch or the chunk policy. **The head must produce identical logits** — a batched head GEMM must accumulate in f32 and produce the same rows; if it cannot, stop and report the difference rather than shipping a numerically different prefill.
