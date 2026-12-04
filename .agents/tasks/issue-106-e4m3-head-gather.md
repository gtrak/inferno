# I-106 — an E4M3 head gather, so expert parallelism can be measured against the FP8 default

## The blocker, measured (stage 75)
EP works: four ranks at 4,096, ids exact, **exposed fetch 17.3 → 4.67 ms (−73 %)**, bytes/rank **268.2 → 66.4 MB** (predicted 67.05). But `connect` **refuses a
converted head by name**, because the head gather moves BF16 rows — so an EP run forces `INFERNO_DENSE_FP8=0` and every EP number so far is BF16-dense against a
~71 ms FP8 step. The saving is therefore a **~17 % ceiling that cannot be cashed**, and the row-split `lm_head` is already FP8 in the shipped default (635,699,200 B
of E4M3), so the missing piece is a gather that moves E4M3 rows.

## What "the head gather" is
`lm_head` is row-split across ranks: each rank computes `vocab/4` logits, and the top-k comparison needs the other ranks' rows at their own offsets. Under BF16 the
gather moves whole rows of the BF16 table. Under FP8 it must move the **E4M3 payload and its scale block for the same rows**, so the receiving rank decodes with the
same kernel it already uses for its own rows.

## Scope
1. **A per-row E4M3 gather**: the payload (`rows × hidden / 2` bytes) plus the per-16 scale words that cover those rows, in one message per peer and a named alignment.
   One spelling with the existing row-split path — the receiving rank must compute identical logits whether a row arrived by gather or was its own.
2. **Make `connect` accept a converted head** and delete the BF16-forced refusal, with a test that would fail if it came back.
3. **Then measure EP against the FP8 default at 4,096**: decode wall, fetch span, exposed, bytes/rank, and **ids exact in both arms**. The prediction to test is
   stage 75's ceiling: **17.3 → 4.67 ms of exposed fetch inside a ~71 ms step**, so ~12.5 ms of wall if nothing else moves.
4. **Report the byte cost of the gather** — it is not free: the gather moves rows between ranks, so say how much and whether it lands inside or outside the exposed term.

## Acceptance
- A four-rank EP run at 4,096 **with `INFERNO_DENSE_FP8=1`**, ids exact (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`), `all_finite` on every rank.
- **Wall** measured for the four combinations (replica/EP × FP8/BF16) on one tree, with the id hash on each, so the 17 % ceiling becomes a number.
- The gathered-vs-own-row logits proven identical (bit patterns where the arithmetic allows; otherwise a dtype-derived tolerance with its reason).
- A test that fails if the converted-head refusal returns.
- Both gates; no default change.

## Rules
One lane, nothing else on the box; runs start under load < 1.5; voided runs reported not quoted. Keep `.expert` opt-in. Do not implement the per-mode layout split —
that question is separate and still open.
