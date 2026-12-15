# The MoE token-major fragment is wrong in the engine — found by the KLD attribution sweep, reverted

2026-12-15 23:00. Commit `45a8f3b` (default off), wall `4,159.609 ms = 3,939 t/s` (p10
4,154.338 / p90 4,161.341).

## What happened

The attribution sweep was about to run 8 qualitygate arms at `--chunks 100 --kld-t 512`. The
**control** (shipped defaults) came back `KLD mean 5.33289, top-1 20.10 %` — garbage.

Bisection (4-chunk `--kld-t 512` probes, ~100 s each):

| arm | KLD mean | top-1 |
|---|---:|---:|
| shipped defaults (T=512) | 5.33289 | 20.10 % |
| `INFERNO_HYPER_LAYOUT=0` | 5.33289 | 20.10 % |
| `INFERNO_HYPER_SINGLE=0` | 5.33737 | 19.41 % |
| `INFERNO_ROUTER_HMMA=0` | 5.33968 | 19.31 % |
| `INFERNO_GDN_MMA=ffma` | 5.33984 | 18.63 % |
| `INFERNO_INDEXER_MMA=ffma` | 5.33289 | 20.10 % |
| **`INFERNO_MOE_TOKEN_FRAG=0`** | **0.07743** | **93.92 %** |
| `--kld-t 256` / `128` (multiples of 16, frag on) | 5.05 / 4.81 | 21 % / 23 % |
| git `0920ac8` (pre-merge) | 5.33289 | 20.10 % |
| git `2ca4a09` (14:14) | 5.33289 | 20.10 % |

So it is not the merge, the GDN crumbs, the hyper layout or the defaults flip: it is the
**MoE token-major fragment** (`INFERNO_MOE_TOKEN_FRAG`, default since 12:53, `b5a3ce2`), and it
has been the default since then.

Two more facts:

* **It is not byte-identical in the engine.** `ROW-DIGEST` at 16,384 / walk 2,048: `0291bead54de443d`
  with the fragment on, `58d29f013e3f87df` with it off (runs x2 each, 0 of 248,320 logits differ
  between the two runs of each).  The unit identity test (`the fragment gather leaves the
  quantiser's own words`, 64 tokens) passes, so the gather kernel's arithmetic is right and the
  fault is in the engine's use of the plane (schedule / plane lifetime / tile addressing at the
  engine's shape) — **not yet found**.
* **The T=66 KLD (0.05613) is valid**: a 66-token forward is not a multiple of 16 rows, so
  `moeRoutedSlab` takes the per-entry quantise instead (`token_fragment = tokens % 16 == 0`).
  The 100-chunk T=66 gate ran the non-frag path.

## What it costs

| shape | wall median | t/s |
|---|---:|---:|
| fragment on (broken output; the 4,056.948 ms arm) | 4,056.948 | 4,039 |
| **fragment off (correct, shipped now)** | **4,159.609** | **3,939** |

So the honest shipped number is **3,939 t/s**, 5 t/s above basalt's 3,934 average — the 4,039
was bought with a wrong forward.  (`-110 ms` is the fragment's claim at the earlier shape; the
measured give-back here is +102.7 ms = 2.5 %.)

Also: every wall arm since 12:53 ran with the fragment on; their **timings** stand (the forward
runs, only the values are wrong) and their **quality** did not exist (no KLD was taken on the
shipped default at a multiple-of-16 token count until now).
