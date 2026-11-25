# I-044 — a second forward over the same open tier serves wrong products (blocking decode)

**Severity: blocks decode.** Every decode step is a forward over a live tier, so this is not an edge case.

## Symptom (measured, stage M, real checkpoint)

Two forwards through one open tier, same tokens, same weights. Per-token routed agreement against the oracle:

```
token 0: 1.8e-6    token 1: 1.8e-6    token 2: 1.6e-6    token 3: 2.8e-1    token 4: 6.1e-1
```

Every product, weight and route that was checked individually agreed. The first three tokens are correct; tokens 3
and 4 are wrong by O(0.3-0.6), which is the magnitude of reading the wrong expert's bytes rather than of dtype
rounding. Reopening the tier before the second forward makes the numbers correct again — which is why the test
currently does exactly that, and why the engine bug is still there.

Stage L's routed-block test passes because it runs one forward per tier. Stage M's two-forward test is the first to
reuse a tier.

## Likely shape (to be confirmed, not assumed)

The fetch pool is 10 slabs and a token's route is top-10, so a full pass evicts and refetches within one forward. The
prime suspects are:

1. **A slab's host slot swapped underneath a still-in-flight consumer** — the pool evicts the tail, and if a kernel is
   reading a slot that the next token's fetch has already reused, tokens after the first few read another expert.
2. **`ready` bookkeeping not reset across forwards**, so `waitReady` returns for a fetch that has not completed.
3. **The dequant buffer being reused per projection** while a routed accumulate still references it (this was the
   stage-L oracle bug in harness form; the engine may have the same shape).

## Deliverables

- A reproducing test that runs two forwards on one tier and asserts per-token agreement, with **no reopen** between
  them. It must fail today and pass when fixed.
- The workaround in `measureLayerTotal` (reopen between forwards) deleted once the test passes — a workaround that
  stays becomes the documented behaviour.
- Root cause named, with the fix.
- If the cause is "evicting a slot a kernel still reads", the fix must be a completion barrier (stream event), not a
  wider pool: a wider pool only moves the threshold, and at 262k the pool cannot be one route wide forever.

## Why not just enlarge the pool

Tempting and wrong. The pool exists because VRAM is 99.99 % full; enlarging it steals hot slabs, and the failure
returns at the next larger batch or route. The invariant to establish is "a fetched slab is not evicted before its
consumer finishes", which is a lifetime property, not a capacity one.
