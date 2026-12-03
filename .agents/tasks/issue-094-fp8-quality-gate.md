# I-094 — the gate on shipping FP8: quality both ways, and the prefill number

## Where the numbers stand (I-093, merged, gate green)
| | BF16 (shipped) | FP8 | Δ |
|---|---:|---:|---:|
| decode median (prompt A, 32 steps) | 90.93 ms/token | **77.54 ms/token** | **−14.7 %** |
| J/token | 5.646 | **4.809** | −14.8 % |
| bytes/token | 340.5 MB | **268.2 MB** | −21.2 % |
| fetch span | 42.7 ms | 33.6 ms | −9.1 ms |
| pool slots | 1,896 | **3,174** | +1,278 (+3.54 GB) |

**Ids are exact under FP8** and BF16 is still the shipped default. What is **unmeasured** is the whole quality axis — and `lm_head` is quantised, so its
2.5–3.1 % RMS sits directly on the logits with a discontinuous NVFP4 router downstream.

## Scope
1. **`real_quality` both ways** on the same tree, same chunk size, BF16 beside FP8: prefix top-1 (**baseline 5/5**), mean KL (**baseline 6.7696e-2**),
   scale in [0.5, 2.0], natural text (**baseline 8/10**) with its KL and ΔPPL. **State the chunk size** — stage 24's rule.
2. **Attribute any movement.** If KL rises or natural drops, say which classes are responsible. The candidates, in the order I would test them: `lm_head`
   (directly on the logits), then the attention projections (feed the router, which is discontinuous), then GDN.
3. **Prefill 448-chunk both ways**: baseline **17.22 ms/token**.
4. **Decode `J/token` and `bytes/token` again** to confirm the merge did not move them.

## Acceptance
1. The quality table above, both ways, chunk size stated, with the **decision this enables**: is FP8 acceptable as the default, or does `lm_head` need to
   stay BF16 (a mixed whitelist) — or does it fail outright?
2. The prefill number and the decode confirmation.
3. Ids exact and prefill cold ~3,617 both ways.
4. Both gates, foreground, quiet box.

## Rules
- **Do not change the default** in this lane. The point is to produce the decision, not to take it silently.
- **Do not narrow the whitelist to make quality pass** — a mixed whitelist is legitimate **only** when the failing classes are named and the cost is stated
  (that distinction was recorded in I-090: coverage reasons are fine, hiding a quality failure is not).
- State the scope of both sides of any rate; quote the ledger's budget verdict; never `INFERNO_ALLOW_STALE`; id hash + FNV beside wall numbers.
