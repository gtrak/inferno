# I-105 — wire the three EP hooks, and settle the prefill-chunk cost the skeleton exposed

## Where I-097 left it (stage 74, measured)
- **The `.expert` carve binds**: 17 bracketing contexts × both modes, every reservation equal to the carve byte for byte.
- **One layer on one rank with only its own 128 experts works**, route identical, and **0 of 10,240 products differ** under the replicated 512-row router the
  deployment actually has.
- **The batched collective is cheap**: 5.1–5.4 µs/layer at 5,120 B/rank, so **×48 = 246–258 µs/token** against 791–872 naïve.
- **The named next step**: `exec.zig`'s `Cluster` seam is declared and the EP block path already loops over the rank's expert range and calls `gather_experts`
  (exec.zig:6280–6302); `loaded.openForward`'s cluster needs the three hooks wired — `gather_experts`, `prepare_experts`, `expert_weights` — with
  `gather_dense`/`gather_shared` still refusing so the dense path stays replicated.

## The cost that must be settled before EP becomes a default
`moe_expert_out` is **6,703,080 B/token** under `.expert` against `.slot`'s 1,562,600, so the prefill chunk falls **448 → 59 tokens** — a **7.6× chunk-count
penalty**. On the measured chunk curve (448 → 19.83, 112 → 39.74, 64 → 52.11 ms/token) that is not a rounding error: it would roughly double prefill cost while
decode's fetch improves. **EP is not shippable as a default until this is either resolved or accepted as a labelled trade.**

## Scope
1. **Wire the three hooks** so a four-rank EP run works at 4,096 context, with the dense path still replicated. Bit-identical decode ids against the `.slot` plan:
   `279, 2614, 10895, 11, 321, 3019, 25522, 1518`.
2. **Measure decode** under EP: fetch bytes per rank, fetch span, exposed, and wall. The prediction from stage 73 is **268.2 → 67.05 MB/rank and 37.7 → 9.4 ms** of
   fetch, with 95.9 % of the exposed term being wire time, so a real gain is expected — **report what it is**, and if it is a null, say why.
3. **Settle the chunk penalty**, cheapest first:
   - **block the combine**: the 6.7 MB/token buffer is needed only for the MoE stage. Can the forward run a 448-token chunk while the EP combine is staged in
     59-token blocks? That would keep prefill at 448 and is the obvious resolution — measure it, do not assert it.
   - if blocking is not possible, quantify the trade: prefill ms/token under `.expert` at its own maximum chunk, against `.slot` at 448.
   - state plainly whether EP should be a default, an opt-in, or abandoned — with the numbers on both sides.
4. **Per-mode layout** (if (3) shows the two modes want different layouts): say what would have to change for decode to use `.expert` and prefill `.slot`, and whether
   the memory fits at 262,144 — **do not implement it** in this lane.

## Acceptance
- A four-rank EP run at 4,096 with ids exact and `real_pool_split` green.
- Decode fetch and wall under EP, measured, with the exposure split (host vs copy) so stage 73's claim is tested rather than assumed.
- The chunk penalty resolved by blocking, or quantified and stated as a labelled trade with a recommendation.
- `real_quality` unchanged where it can run; if the reference rows are absent, say so — I-102 makes that a refusal, and fetching them is a >2 GB download needing
  approval.
- Both gates. **No default change** unless (3) and (4) both support it.
