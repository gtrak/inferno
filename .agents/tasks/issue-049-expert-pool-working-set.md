# I-049 — bring the loaded forward to the standing target: TP=4, wired collectives, pool sized from the working set

## Standing target (settled, not a proposal)
`plan.md` line 71/74: **TP=4 for dense, EP=4 for experts**. `replica` is a **diagnostic mode**, kept because it
did a real job — it proved layer totals were dtype numbers (stage 17: 4.790e-1 structural → 2.376e-3 dtype) —
but it is **not** a shipping target. Any number measured in replica or on one device is a *mode* number and
must not be quoted as the design's.

## The premise correction this lane opens with
`grep -c 'cluster|all_reduce' core/src/model/loaded.zig` = **0**. `cluster` is set only in `multi.zig` (the tiny
path, I-014). So the loaded forward is not "in replica mode"; it is **single device, complete residual, no
peer** — TP=4 has never been wired into the real path. Consequences:
- every loaded-path number to date (fixed 8.62 GB, hot 2,791, pool 10 slots, 480 selections, 91.7 % cold,
  ~340 ms/token) is a **single-device** number, not comparable to the 4-rank design budget;
- "flip the mode flag" is **not** the work: the collective has to be wired and proven in this path first.

## PREMISE CORRECTION (2026-11-26, orchestrator): the pool is real but it is NOT the dominant cost
I wrote that a token's 1.13 GiB of cold expert traffic at 3.2 GB/s is "~380 ms/token" and that this is why a
66-token forward takes 314 s. Recomputing: 22,031 cold slabs x 766 us = **16.9 s for the whole forward**, i.e.
**256 ms/token — about 5-7 % of the measured 4,758 ms/token.** The remaining ~93 % is UNATTRIBUTED and is the
subject of I-053. Two smaller corrections:
- `placement.tier_bytes` is `cold_slab_count * slab_stride` = **56.8 GiB**, the size of the cold population (a
  file-backed mapping), NOT a pinned reservation. The "plan reserves 7.7-9.3 GB of pinned tier" line I wrote was
  wrong; this path pins **5,537,792 B** of bounce and reads cold slabs from the mapping on demand.
- the pool is still 10 slots against a 480-slab per-token working set, so the *reuse* argument stands, but fixing it
  buys single-digit percent until I-053 says where the time actually goes.
**Do not dispatch this issue before I-053 lands.** Kept for the record and for the reuse argument.

## THE FIRST MOVE, from lane P's step 0 (2026-12-01) — costs no VRAM at all
Measured: decode at M=1 is **499.5 ms/token** and the dense term is **4 %** of it, so the tier is ~96 % of decode as
well as 84.8 % of prefill. And the arena holds **2,545 hot slabs = ~6.7 GB** while **84.8 % of fetches are still cold**.
So the hot/pool split is *misallocated*: converting part of the hot set into a pooled LRU (which has cross-token
router locality) needs **no new VRAM**, no TP arena, and no I-051 dependency. Track `cold_fetched / selections` per
token (the counter exists) and sweep the hot:pool split before spending a byte on anything else. I-051's 219 MB and the
TP arena's 1.68 GiB only matter if this sweep shows the pool is *still* the constraint afterwards.

## Why — and why this is probably the largest single number in the campaign
Decode at 262k measures **~340 ms/token**, and the arithmetic accounts for it exactly: the fetch pool is
carved from **whatever free VRAM is left beside the 16 GiB arena**, which is **27.6 MiB = 10.5 slabs**
(`loaded.zig` prints "pool N slots x stride", and the driver hands back 9–10). A token selects **480
experts** across 48 layers, **91.7 %** of them cold, so it streams **1.13 GiB/token** from host at ~3.2 GB/s
single-stream = **~380 ms/token**, matching the measurement. Nothing here is a bandwidth problem: the
per-token working set is **1.24 GiB** and the pool is **27.6 MiB** — 45× too small.

| quantity | measured / derived |
|---|---:|
| slab image (3 matrices, NVFP4 + group-16 scales) | 2.64 MiB |
| free VRAM beside the arena | 27.6 MiB = **10.5 slabs** |
| expert selections per token, single device, 48 layers | **480** |
| per-token working set, single device | **1.24 GiB** |
| cold share | **91.7 %** |
| host traffic per token | 1.13 GiB → ~380 ms at 3.2 GB/s |
| per-token working set under **EP=4** | **0.31 GiB** (120 slabs = 316 MiB) |
| VRAM freed by replica → TP dense | **1,802,895,360 B = 1.68 GiB** (plan-measured) |
| hot slabs, replica → TP | **2,791 → 3,442 (+651)** (plan-measured) |
| fetch pool, replica → TP | 47.8 MB (10 slots) → **~1.68 GiB (~661 slots)** |
| slabs needed to hold one token's whole route | **480** → a 661-slot pool **exceeds it** |

## The change (in this order — each is independently gateable)
1. **Wire TP=4 into the loaded forward** — the actual work, and the prerequisite for everything else here.
   Split `lm_head` rows and the 36 GDN `out_proj` across ranks, set `cluster`, and all-reduce the partials
   (~6.8 µs P2P per token, measured). This is the machinery `multi.zig` already has for the tiny path; it has
   never been carried into `loaded.zig`. The failure mode it must not repeat is the one replica was adopted to
   hide: an **incomplete residual that reads as a real number** (layer 0 was 4.790e-1 under TP before replica
   made it 2.376e-3). **The test that makes that failure impossible to miss:** the TP=4 loaded forward must
   produce the *same greedy ids as the replica loaded forward*, token for token — the reduction is correct iff
   both modes agree — on top of the 16 exact ids and `real_quality`. The
   architecture gate (16 exact ids, `ulp_error ≤ 16`) is the acceptance, so this is safe to *try*: if TP
   placement breaks the residual, the ids change and the test says so. (Replica was chosen for layer-0
   residual completeness; that reason is testable, not assumed.)
2. **Plan the pool instead of accepting the leftovers**: the pool's size becomes an explicit placement term
   sized from the working set — at least 1× the per-token set, ideally 2–4× for cross-token router reuse.
   With EP=4 that is **0.31–1.24 GiB**, which step 1's 1.80 GiB pays for. Fail loudly (`PoolDoesNotFit`
   with the two numbers) rather than silently running with 10 slabs.
3. **EP=4 — optional, and probably unnecessary.** A 661-slot pool already exceeds the 480-slab per-token route,
   so step 1 may finish the job without touching expert placement (and without a multi-day cutover). Only do
   EP=4 if the measured cold ratio after steps 1+2 is still material; if it is not, **stop and report** — that
   is a *success*, not a shortfall.

## Acceptance
0. **TP=4 agrees with replica**: same greedy ids token-for-token over ≥32 decoded tokens, in both modes,
   selectable through `DenseMode` (both modes stay supported). Then the 4-rank pool/placement numbers are
   *design* numbers for the first time.
1. **Behaviour unchanged**: the 16 exact greedy ids `169 252 39 151 132 239 223 20 198 120 47 121 121 144 96
   19`, `ulp_error ≤ 16`, and `real_quality` (top-1 5/5, scale ∈ [0.5,2.0], mean KL ≤ 1.0) all still pass.
   *This is the gate — do not trade it for speed.*
2. **The pool is planned, and the plan says so**: a test asserts `pool_slots >= per_token_working_set` (the
   term computed from the plan, not a literal), and a test asserts the refusal path fires when the arena
   leaves too little (non-vacuity: the same code succeeds when it does not).
3. **Cold fetches collapse**: report `cold_fetched` / `selections` from the real forward before and after
   (the tiny path's counters already exist). Expected: from 91.7 % to a small single-digit percentage after
   the first few tokens. **If it does not move, the fix is wrong — say so rather than reporting the timing.**
4. Timings are reported as **single runs** unless I-047's harness exists. Do not claim a speedup as evidence;
   the cold-fetch ratio is the evidence.

## Do not
Do not change `ref/` semantics or tolerances. Do not enlarge the pool by shrinking state or KV below what the
plan's context requires. Do not hardcode 480, 120 or 10.5 anywhere.
