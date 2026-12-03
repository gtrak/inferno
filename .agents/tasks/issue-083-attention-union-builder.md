# I-083 — carry the attention win past 2,051 visible tokens: a union builder

## Where the win stops (I-081, measured)
Batching 16 rows took prefill **19.82 → 17.22 ms/token (−13.1 %)** by reaching the existing `attn_prefill_mma` path, and it works by a property that
holds only while the indexer drops nothing: inside `visible ≤ block_topk*ratio + ratio − 1 = 2051`, every row of a batch selects the whole prefix it
sees, so **the last row's selection list already is the batch's union gather** and the kernel's per-row causal mask is exactly each row's QSA selection.
No bitmap is built.

Past that ceiling two rows of a batch select different sets, so a union is at least `slots + 15*ratio = 2,111` entries — **beyond the 2,051-entry
gather buffer** — and it needs a per-row bitmap the engine does not build. There, every row falls back to its own launch, i.e. the old cost.

**This is the long-context lever.** At 262k the QSA cap saturates at 2,051 keys, so attention is ~20 ms/token over 12 layers; without batching that is
~328 s of scalar attention per chunk (I-080's arithmetic). The user's target context is 262,144.

## Scope
1. **A union builder**: for a batch of ≤ 16 rows, gather the union of their QSA selections into a buffer sized `slots + (rows−1)*ratio`, and build the
   **per-row mask** the MMA path consumes. Host-side or device-side is your call — say which and why, with the cost of each.
2. Grow the gather buffers to that size (the +3 % I-081 priced), and keep the existing fast path exactly as it is for `visible ≤ 2051` — do not regress the
   win that already landed.
3. Verify the batched result equals the per-row result **exactly**, row for row, at a context past 2,051 (a chunk at `past > 0` is enough; 262k is not
   required for this lane).

## Acceptance
1. **Bit-identity or a stated, derived tolerance.** The union must not change which keys a row attends: assert the gathered keys per row and the mask
   match the per-row path, on a case with `visible > 2051` and on one just below it.
2. Prefill 448-chunk at a `past > 2051` offset, before/after, **two runs per side**, with the attention family's launches per chunk. Report the
   **canonical id list and its hash** — see below.
3. The `visible ≤ 2051` path is unchanged: 17.22 ms/token class, ids exact, `real_quality` (top-1 5/5, KL ≤ 1.0, natural 8/10).
4. Both gates, foreground, quiet box.

## CANONICAL ID LIST (new rule, from I-082's discovery)
Wall numbers are not comparable across id lists — I-082's 7,939.7 ms and I-081's 7,712.8 ms differ **because the id lists differ**. Use
**`/tmp/laneAZ-ids448.txt`** if it still exists (448 ids of `plan.md`, FNV **0x9d85106a62240311**); otherwise generate 448 ids from `plan.md` with the
checkpoint's tokenizer and **record the FNV hash**. State the count and hash beside every wall number.

## Do not
Do not touch decode. Do not attempt a 16,384 chunk here (it needs O(tile) scratch — I-080's pricing). Do not change the default chunk. Do not weaken the
`visible ≤ 2051` fast path to make the union path simpler.
