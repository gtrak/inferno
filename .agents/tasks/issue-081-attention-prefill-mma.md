# I-081 — `attend()` runs one row per launch at prefill, so the MMA path never fires

## The measurement (I-080, measured not extrapolated)
`attend()` launches `rows = 1`, and `prefillUsesMma` requires `rows >= 8`. So **every prefill attention launch is warp-scalar**: **5,376 launches
per 448-token chunk**, measured exactly as 21 × 256 at a mean 224-key row. Cost **0.184 ms per (row, layer)**, i.e. `attn_prefill` = 1.129 s of a
8.87 s chunk (**11.2 %**), and it is the *second* largest family after the expert fetch term.

A 16-row MMA path **already exists and is unused at prefill**. The same one-row-per-launch shape is the I-065 batch-1 bug class that cost 76× on the
dense GEMV; here it costs attention its tensor cores.

## Why this is now the top lever, ahead of chunk size
I-080 also priced 16,384 and found it **unreachable three ways**: forward scratch is **1,761,887 B/token = 26.92 GiB/rank**, so a 16,384 chunk needs
**36.69 GiB against a 15.38 GiB card**; the Rust prefill scratch is a **15.16 GiB** `vec![f32; chunk*vocab]` zeroed every call, which with the 47.7 GiB
PLE table is **62.9 GiB against 62 GB of RAM**; and at context 262,144 the checkpoint **does not open at all**
(`load: the checkpoint does not fit: vram_below_resident_set`).

And attention at a large chunk is not 36× — it is **~9× per token, saturating at the QSA cap of 2,051 keys**, so ~20 ms/token over 12 layers at any
large chunk. Without the MMA path that is **328 s of scalar attention per chunk**. With it, 3–10× on a term already at 11.2 %.

## Scope
1. **Micro-batch `attend()`'s rows to ≥8** at prefill so the existing 16-row MMA path (`attn_prefill_mma`) fires, with the per-row masks the MMA
   path expects. Do not write a new kernel if the existing one can be reached — that is the point of the measurement.
2. Keep **decode untouched**: `rows = 1` is correct at batch 1 and must stay.
3. Report **launches per chunk** before/after for the attention family, the family's **ms and % of the chunk**, and the % of the 192.0 TFLOPS peak.

## Acceptance
1. Launches per chunk for `attn_prefill` family: **5,376 → the MMA's count**, with the arithmetic that produces it.
2. `attn_prefill` ms and share of the chunk before/after; prefill 448-chunk wall both ways (baseline **8,890.7 / 8,882.6 ms = 19.85 / 19.83 ms/token**),
   two runs per side, quiet box, fingerprint recorded.
3. **Correctness**: this is a numerics change (different accumulation order), so ids and quality are the bar — `real_pool_split` ids exact
   (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`), prefill cold **3,617**, and `real_quality` (top-1 5/5, KL ≤ 1.0, natural 8/10) with the
   pre-change numbers beside it. If ids move, report the KL rather than relaxing anything.
4. Decode unchanged: **93.8 ms/token** steady, ids exact, fetch span 0.378 s.
5. Both gates, foreground, quiet box.

## Do not
Do not attempt the 16,384 chunk in this lane (it needs O(tile) scratch, a Rust scratch that samples rows, and at 262k a checkpoint that loads at all).
Do not change the default chunk. Do not touch decode's attention path. Do not weaken an id or quality assertion.
