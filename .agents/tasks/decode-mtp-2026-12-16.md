# decode-mtp-2026-12-16 — the layer-split decode baseline, its decomposition, and the MTP path

Lane L1 (decode), 2026-12-16. Baseline measured on `37395a9` + this lane's harness/pool commit (see
`git log`); design note only for the MTP path — no shipped default is flipped.

---

## 1. Baseline — decode in layer-split, measured for the first time

`CUDA_VISIBLE_DEVICES=0,1,2,3 INFERNO_MODEL_DIR=… INFERNO_SHARD_LOAD=1 tools/gpu-lock.sh perfbench
--scenario decode --dense-mode layer-split --context N --steps 64 --samples 6 --warmup 1`, ids = the
published trace's first 16 (`130d0de5c58edc70`), whole-box lock held, core stamp
`964300eb191d835c`, no build during any arm.

| mode | plan context | burst, 64 steps (median) | ms/token | **t/s** | p10 / p90 (ms) | outcome |
|---|---:|---:|---:|---:|---|---|
| **layer-split**, 16-id prompt (`past` 16) | 4,096 | **2,472.527 ms** | **38.633** | **25.88** | 2,471.316 / 2,475.803 | reported |
| **layer-split**, 16-id prompt (`past` 16) | 16,384 | **2,486.710 ms** | **38.855** | **25.74** | 2,484.647 / 2,489.283 | reported |
| **layer-split**, 4,000-id prompt (`past` 4,000) | 4,096 | **3,904.502 ms** | **61.008** | **16.39** | 3,903.375 / 3,907.112 | reported |
| tp4 | 4,096 | — | — | — | — | **void ×2** (load_average.one 2.78→3.66, then 2.02→3.02) |
| tp4 | 16,384 | — | — | — | — | not run |

Environment: `Cached` 59,156,040 kB (56.4 GiB) at the 16 k arm; load average 1.56–2.06 measured
around that arm, and both arms' fingerprints held (`3e1cc2903d716c94` before == after). Spread is
±0.1 % of the median.

**Two caveats that change what the number means, both from the harness as it stands:**

1. **The first two rows decode at `past = 16`.** `--context` sizes the plan (KV arena, layer state,
   expert pool) and not the attended history: the prompt is the 16 default ids and the 64 steps append
   to them. So the 16 k row is a *plan-sizing* sweep, not a 16 k-context decode — the 0.6 % difference
   between those two rows is the plan's own arithmetic. The third row is the same deployment with a
   **4,000-id prompt** (`--ids`, `.agents/perf/ids-4096.txt`'s first 4,000; study
   `4871e42b3cf18425`), so its `past` is 4,000 and it is the long-history number (§1.2).
2. **The warm tier is fully resident at this shape**: 0 cold slabs/token on every timed sample at both
   contexts. The first (warm-up, untimed) sample at 16 k pays the cold pool — 19 slabs/token, 3.36 GB
   at 5.57 GB/s, **2.755 ms/token exposed** — which is the cold-start cost and not the steady state.

**tp4 decode is *not reached*, not a number.** Both attempts were voided on the environment
fingerprint (`load_average.one` moved 2.78 → 3.66 and 2.02 → 3.02: lanes L2/L3 were building). The
voided runs' own counters (not quotable, recorded only as diagnosis) showed every one of the four
ranks moving ~95 cold slabs/token — the whole route re-read per rank per token, the same 4× byte
multiplication that made tp4's prefill 1.65× slower — with the host assembly inside the fetch span.
A quiet box re-runs it.

### 1.1 The decomposition — where one 38.633 ms/token step goes

Per-rank lines `perfbench` now prints for a decode burst (median of the six timed samples, 4 k arm):

| rank | layers | burst ms | **ms/token** | MoE lap ms/token | route readback µs/layer | cold slabs/token | exposed ms/token |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | 14 `[0,14)` (+embedding, PLE at layer 1) | 644.8 | **10.075** | 6.215 | 396 | 0 | 0 |
| 1 | 12 `[14,26)` | 1,189.4 | **18.584** | 5.041 | 372 | 0 | 0 |
| 2 | 10 `[26,36)` | 1,676.6 | **26.196** | 4.068 | 350 | 0 | 0 |
| 3 | 12 `[36,48)` (+final mixer, `lm_head`) | 2,236.8 | **34.951** | 5.099 | 374 | 0 | 0 |

The chain is the sum of four stages, not four parallel ones: rank `r`'s step cannot start until
rank `r−1` has published its residual, and the token chain is serial by data dependency. The
increments are the stages' own work —

| stage | increment | layers | ms/layer |
|---|---:|---:|---:|
| rank 0 | 10.075 | 14 | 0.720 |
| rank 1 | +8.509 | 12 | 0.709 |
| rank 2 | +7.612 | 10 | 0.761 |
| rank 3 | +8.755 | 12 | 0.730 |

— so **the three handoffs are not a term**: the boundary payload at one token is
`10,240 × 4 B = 40 KiB`, and each increment tracks its own layer count to within 5 % (the residual
`copy_peer` plus the publish/wait sits inside that). The whole 34.951 ms is per-layer work.

So the 38.633 ms/token splits as:

| term | ms/token | share | basis |
|---|---:|---:|---|
| **host-blocked route readback** (`copy site route_ids`, one per layer) | **18.0** | **47 %** | 396/372/350/374 µs per layer × 14/12/10/12; the core prints `13949 µs a copy (3 copy + 13949 wait)` |
| the rest of a layer (hyper ×2, attention/indexer or GDN, norms, dense/shared) | 14.53 | 38 % | 34.951 − 20.42 MoE lap, over 48 layers = 0.303 ms/layer |
| MoE lap remainder (dispatch, 10 routed experts, combine) | 2.42 | 6 % | MoE lap 20.42 − route readback 18.0 |
| host relay between steps (token broadcast + per-step ABI round trip) | 3.68 | 10 % | 38.633 − 34.951; outside the core's own forward timer |
| cold fetch / exposed | 0.00 | 0 % | warm tier, 0 slabs/token |
| **step** | **38.63** | 100 % | |

**The single largest term is the host waiting on a device copy of the top-10 route ids, once per
layer, 48 times per token.** It is 88 % of the MoE lap and 47 % of the step. No amount of
speculation changes it per round — it divides only by tokens/round.

### 1.2 What the attended history adds — 4,000 past tokens, +22.4 ms/token

Same deployment, same plan context (4,096), same 64 steps; only the prompt length changed:

| rank | `past` 16 ms/token | `past` 4,000 ms/token | delta | MoE lap at 4 k | route readback µs/layer at 4 k |
|---:|---:|---:|---:|---:|---:|
| 0 | 10.075 | **15.754** | +5.679 | 6.250 | 398 |
| 1 | 18.584 | **29.714** | +11.130 | 5.088 | 378 |
| 2 | 26.196 | **42.987** | +16.791 | 4.111 | 368 |
| 3 | 34.951 | **57.310** | +22.359 | 5.114 | 364 |

Two facts: the **MoE laps are unchanged** (6.2 / 5.1 / 4.1 / 5.1 ms/token) and the **route readback is
unchanged** (18.16 ms/token over the four ranks), so the whole +22.4 ms/token is the context-scaling
family — the indexer and the selected-key attention — and it lands ~5.6 ms on each of the four stages
(0.4–0.56 ms per layer across the 48). At a 4 k history the step is:

| term | ms/token (4 k history) | share |
|---|---:|---:|
| attention + indexer over the history (the delta above) | 22.4 | 37 % |
| host-blocked route readback (18.16, unchanged) | 18.2 | 30 % |
| the rest of a layer (hyper, GDN, norms, dense/shared, at past 16) | 14.5 | 24 % |
| MoE lap remainder (dispatch, 10 experts, combine) | 2.4 | 4 % |
| host relay between steps | 3.7 | 6 % |
| cold fetch / exposed | 0.0 | 0 % |
| **step (61.008 ms/token = 16.39 t/s)** | **61.0** | 100 % |

The context term is measured as *one row's* attention over 4,000 keys (the cap selects ≤2,048); it is
per query row, which is what §3's verify arithmetic has to pay once per verified row.

---

## 2. MTP — the mechanism

The checkpoint ships one MTP layer (`mtp.*`: 3,101 tensors, **2.698 GB resident**; the non-expert
tensors are byte-for-byte main indexed layer 3's, its 512 routed experts are 128×128 block-scaled FP8
at **1.78× the bytes** of a main NVFP4 expert). Full census: `.agents/design/mtp-feasibility.md` §2.
There is **no HF reference for MTP** — the arithmetic has to be pinned by an fp32 oracle we write,
and its usefulness only by measurement.

**A round.** Propose `k` draft ids through the MTP head (one layer, applied `k` times), verify them in
**one `k + 1`-row forward** of the target, accept the longest prefix where the draft and the target's
own argmax agree, and emit the target's own id for the first position that disagrees:

```
drafts  d[0..k]        verified  v[0..k]   (v[i] = target argmax after d[0..i-1], v[k] after all)
accept i while d[i] == v[i]; emit v[0..j] then v[j] where j = first disagreement, or v[0..k+1] if none
```

**The rule is built and tested** (`host/src/engine/speculate.rs`, this lane): `Round::accept`,
`expected_tokens_per_round`, and a property test over three draft policies (always right, always
wrong, alternating) showing the assisted stream equals the unassisted greedy stream id for id. It is
not wired into any shipped path.

**Why the gate is identity, not a tolerance.** Greedy decoding is a function of the row: the target's
argmax at a position *is* the id an unassisted loop would emit there. So an accepted draft equals the
unassisted id because it equals it, and at the first disagreement the round emits the target's id for
that same position. The assisted stream is the unassisted stream position for position — the same
discipline that caught the embedding-staging nondeterminism, and it is checkable without a GPU.

**Deployment shape in layer-split.** The draft layer lives wholly on **rank 3** — the tail stage already
owns the final mixer, `lm_head`, and the hidden state `h_t` the draft consumes, so a draft pass needs
no cross-rank hop and no residual exchange at all. (Splitting it 4-way would save 2.0 GB of a single
card's VRAM at the cost of a per-draft collective, which the layout numbers in `mtp-feasibility.md` §8
price at 20 µs/layer × 4.)

---

## 3. MTP — the cost, in today's measured terms

Per round, on the measured layer-split step:

| term | cost today | basis |
|---|---:|---|
| **fixed per round**: the step's non-row-scaling work (route readback 18.0 + layer rest 14.5 + relay 3.7) | **36.2 ms** | measured §1.1; identical for any row count, because the readback is per layer, not per row |
| device work for the first verified row (10 routed experts) | 2.4 ms | MoE lap remainder, measured |
| each additional verified row (~9.8 more distinct expert slabs/layer × 48 layers = 1.3 GB of VRAM reads, plus its attention/indexer row) | ~3.0 ms | 1.3 GB / 427 GB/s per card, serially across the four stages |
| **one draft pass** (its own layer ≈ 0.73 ms incl. 0.37 ms readback + the shared `lm_head` GEMV ≈ 1.5 ms at FP8 637 MB + `fc_embedding`/`fc_hidden`/mixer 0.05 ms) | **~2.5 ms** | per-layer cost measured (§1.1) + `lm_head` read at the measured roofline; the head is 73 % of a draft pass (`mtp-feasibility.md` §3) |
| **resident register**: 2.698 GB on rank 3 = **974 slabs** | displaces **21 %** of rank 3's 16 k-context pool (4,535 slots for 6,144 tier slabs) | `shard.zig` slab stride 2,768,896 B; pools from the load print; `mtp-feasibility.md` §8 |

So a round of `k` drafts costs `≈ 38.6 + 5.5 k` ms, and its **expected tokens** at per-draft acceptance
`p` (independent positions) is `1 + p + … + p^k`. At basalt's reported `p = 0.86`:

| k | tokens/round | round ms | ms/token | t/s | vs the 25.9 t/s baseline |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.86** | 44.1 | 23.7 | 42 | **1.63×** |
| 2 | **2.60** | 49.6 | 19.1 | 52 | **2.02×** |
| 3 | **3.23** | 55.1 | 17.1 | 59 | **2.26×** |
| 4 | **3.78** | 60.6 | 16.0 | 62 | **2.41×** |

**Prediction to falsify (at `past` 16).** At `p = 0.86` and `k = 3`, layer-split decode with MTP
reaches **~59 t/s** (2.26× the 2,472.5 ms / 38.633 ms/token baseline). **Falsified** if a measured
round at k = 3 exceeds 55 ms, or if the teacher-forced acceptance `α̂` is below
`(C_verify + k·C_draft)/C_step − 1` computed from the same run.

**The same arithmetic at a 4,000-token history is a much smaller number, and by construction.** The
22.4 ms/token the history adds is attention over the history for **one query row** (§1.2) — a
`k + 1`-row verify pays it `k + 1` times, so speculation cannot amortise it. Re-using §1.2's split
(fixed per round = route readback 18.2 + layer rest 14.5 + relay 3.7 = 36.4 ms; per verified row =
attention 22.4 + MoE remainder 2.4 = 24.8 ms; draft 2.5 ms):

| k | tokens/round | round ms | ms/token | t/s | vs the 16.39 t/s long-history baseline |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.86 | 88.5 | 47.6 | 21.0 | **1.28×** |
| 2 | 2.60 | 115.8 | 44.5 | 22.5 | **1.37×** |
| 3 | 3.23 | 143.1 | 44.3 | 22.6 | **1.38×** |
| 4 | 3.78 | 170.4 | 45.1 | 22.2 | **1.35×** |

So the published gain of MTP here is **1.3–1.4× at a 4 k history against 1.6–2.4× at `past` 16**, and
the difference is exactly the per-row context work. The two levers are separable and both measured:
the 18.2 ms of route readback divides by tokens/round; the 22.4 ms of attention does not.

**What this cannot do.** Even at 2.26×, 59 t/s is far from basalt's 167.8 t/s raw decode. Speculation
multiplies a 38.6 ms/token step by tokens/round; the term that sets that step is the 18.0 ms/token of
host-blocked route readback (47 % of the step) — device-side route consumption or one-layer-ahead
readback is the lever that moves it, and it must land for decode to reach the bar. MTP alone cannot.

**Prerequisite for the verify to be the unassisted rows.** The step is `tokens == 1`-gated today
(`exec.zig`: `recurrent_form = tokens == 1 and past > 0`; three further `tokens == 1` fast paths), so a
`k + 1`-row verify currently takes the *prefill* form of attention — it is not the unassisted rows and
the identity cannot hold until that path is decode-form at small token counts (`mtp-feasibility.md` §6
prices it at 115 → 102 ms on the replica path).

---

## 4. The gate (before any acceptance number means anything)

1. **Byte-identical tokens**: the assisted path and the unassisted path, same prompt, same greedy
   (seed-irrelevant) settings, same deployment, emit the **same id sequence, id for id**. The rule in
   `host/src/engine/speculate.rs` makes this exact; the GPU test compares the two streams on a fixed
   prompt and asserts the sequence is equal.
2. **State after a rejection**: after a round whose first disagreement is at draft `j`, the sequence's
   position, KV rows and indexer/GDN state equal an unassisted run at the same position — the KV
   rollback check `mtp-feasibility.md` M3 names.
3. **Oracle for the draft layer**: the MTP layer has no HF reference. Its arithmetic is pinned against
   an fp32 CPU oracle before any acceptance number is quoted.
4. **Quality is not a speed gate here**: speculative decoding with this rule is exactly the
   unassisted model's greedy stream, so the KLD gate does not apply; the acceptance `α̂` is a
   *measurement* (teacher-forced, Wilson lower bound, reported per prompt — `mtp-feasibility.md` §7),
   not a quality tolerance.

---

## 5. What was built, and the single next step

**Built (this lane, code commit):**
- `host/src/bin/perfbench.rs` — the decode burst on **four ranks**: one sequence per rank opened
  before the start gate, `--steps` single-token steps, each next id relayed from the tail rank
  (`lm_head`'s owner: rank 3 in layer-split, rank 0 in tp4); per-rank decode lines with the per-token
  terms. `--scenario decode` was previously refused for a four-rank mode (and the four-rank path
  measured a 16-token forward, not decode).
- `core/src/model/loaded.zig` — the loaded sequence pool is now `placement.rank_count` slots (was 2)
  and claims/issues/releases a slot under a pool mutex: four rank threads opening at once shared a
  slot, and the second close reset the first model's state; the teardown then asserted on a gate with
  a slice still in flight.
- `host/src/engine/speculate.rs` — the acceptance rule, `expected_tokens_per_round`, and tests
  including the byte-identity property. `host/src/engine/mod.rs` registers it.

**Next step (one):** teacher-forced acceptance `α̂` (`mtp-feasibility.md` §7 M1/M2) on this tree — it
is the one unmeasured input to both prediction tables, and it decides whether either stands. The
4,000-id-prompt arm it needs is now in the baseline (§1.2).

**Not reached, named:** decode over a 16 k history (the 4 k arm took 6 minutes; a 16 k prompt at
`--context 16384` is the same shape), and tp4 decode (voided twice on the load fingerprint).
