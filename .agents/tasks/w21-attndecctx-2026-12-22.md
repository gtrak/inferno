# W21-ATTNDECCTX — the decode step's context term: the single query row's attention over its selection

Lane W21-ATTNDECCTX (slot-16), branch `lane/w21-attndecctx` off trunk `c11f93c`,
2026-12-22. Operator directive (night ledger 11:15): when the like-for-like
comparison returns, **fix what it exposes** and continue the campaign.

## 0. The finding this lane is fixing (W21-LIKEFORLIKE, 2026-12-22)

Fed basalt's own `data/bench/{conv,prose,struct}.ids` to our served engine, our
decode is **23.7–28.2 t/s** against their 60.3–61.3 raw and 104.5 / 161.1 / 102.7
spec-8, and the cause is not the serve path or the expert tier: the 1-row decode
step **grows with context**. Perfbench on conv's own ids reads 18.2 ms/token at
`past` 38 → 102; the harness averages **38.96 ms/token** over 38 → 1,092 and
**39.01** over 98 → 7,327. W3-E (2026-12-17) measured the curve and put 98 % of
its delta in the decode attention at `rows == 1`.

## 1. What the term is made of, on this tree

`attendRow` → `attention.prefill(rows = 1)` → `prefillScalar` → `attn_prefill_row`:
**one warp a query head**, 24 warps in 6 blocks of 4 on a 36-SM card, streaming
online softmax **serially** over the row's QSA selection (~2,049 keys at a
history past 2,048; the selection is already compacted — `gather_index` holds the
selected slots and the gathered K/V are exactly those rows, so there is no masked
union to waste arithmetic on at `rows == 1`).

W3-E's pipelined form (`fe694bd`) took the launch 1,881.8 → 809.1 µs and the
`past` 4,000 step 45.26 → 32.85 ms/token. The remainder was priced by W4-A:
`attn_decode_row` (split-K, 32 warps a head) is **37.3 µs — 21.9×** — but it is a
different summation order (10 of 6,144 bf16 outputs differ, worst 3.8e-6 = 1 ulp),
so it is an arithmetic change behind `INFERNO_ATTN_DECODE_SPLIT` (default off),
and its quality cost is not measurable by the T=66 gate at all (a chunk is one
`tokens > 1` forward; the 1-row kernel never launches there).

## 2. The mechanism this lane builds: the same arithmetic, scored by the block

`attn_prefill_row_fold` (`core/src/kernels/attention.cu`): one block a head of
`row_fold_warps` (32) warps.

* **Phase one** — every warp scores residue classes of the selection into shared
  memory (`scores[selected_slots_max]`) with **the streaming kernel's dot
  product**: the same per-pass `float2` pairs at the same `lane_dim`s in the same
  pass order, summed by the same `warp_sum` tree and scaled once.
* **Phase two** — warps `0 .. decode_row_passes - 1` (4, one per 64-dim
  `lane_dim` pass) fold that score list **in slot order** with the streaming
  kernel's own sequence: the same `-inf` skip, the same
  `if (score > running_max) { correction; running_sum *= correction;
  accumulator *= correction; }`, the same `weight`, the same accumulate, the same
  `1 / running_sum` and the same `store_bf16_pair`.

So the output is **byte-identical** to `attn_prefill_row`'s — no KLD arm, no
default-flip decision — and what the fan-out removes from the serial chain is the
score's warp reduction and its memory round trip: at 2,049 keys a single warp
cannot hide them (the two-slot arm W3-E measured was *worse*, 838 µs).

`attention.zig`: `prefillScalarFold` (grid `heads`, block `row_fold_warps * 32`),
the dispatch in `prefillScalar` at `rows == 1 && head_dim == 256 &&
selection_mask == null` (the same guard the streaming row took), with
`INFERNO_ATTN_DECODE_SPLIT` still selecting the split-K form when the arm is on.
`prefillScalarRow` stays as the streaming reference the tests hold the new
kernel to.

`tools/bench/attention_decode_row.cu`: the fold arm timed and diffed against the
streaming reference on the plain 2,049-key list and on the masked list (`-1`
slots and slots past the position), with the violation count checked.

## 3. Prediction (written before the first GPU run — rule 14)

* **Bench** (2,049 keys, 24 heads, 2 kv heads, head_dim 256): `attn_prefill_row`
  809 µs → **fold 30–120 µs**, **0 of 6,144 bytes differ** on both lists,
  violations equal (0 plain, 2 masked). If the bytes differ, the fold is not the
  change that ships: the streaming row stays the default.
* **Attribution**: at `past` ~4,000 the largest context-scaling family is the
  decode attention, and its per-launch time is 0.81 ms (the shipped row) — 12
  launches on four ranks ≈ 9.7 ms/token. If the audit instead reads ~1.8 ms a
  launch, the general `attn_prefill` is running and the dispatch guard is the
  finding, not the kernel.
* **Wall** (`past` 4,000, base → arm, four ranks, 64 steps, `--samples 6`):
  32.3 ms/token → **≈ 23 ms/token** (the term minus 9.7 ms), `past` ~1,000
  unchanged to within the sample spread if the selection there is already below
  the budget. The 64-step decode ids of both binaries identical.

## 4. Measurements

(Filled in from the lock sessions; see `### 4.1` onward.)
