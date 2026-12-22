# W21-LIKEFORLIKE — basalt's own decode fixtures through our engine: our served decode is **23.7–28.2 t/s** on all three, assisted or not, against basalt's **104.5 / 161.1 / 102.7** (spec 8) and **60.3–61.3** (raw)

Lane W21-LIKEFORLIKE (measurement lane, slot-15), branch `lane/w21-likeforlike`
off trunk `cfaa437`, 2026-12-22. **New harness** `server/tests/mtp_fixture_throughput.rs`
(commits `41774d2`, `c23d448`); no engine, kernel, config or default touched.

## 0. Verdict

* **The served comparison is not like-for-like, and fixing it does not favour us.**
  Feeding basalt's own `data/bench/{conv,struct,prose}.ids` straight to
  `LocalEngine::submit` at basalt's lengths and sampling, our served decode is:

  | arm | conv (1,200) | prose (1,200) | struct (8,192) |
  |---|---:|---:|---:|
  | off/raw (T 0) | **25.67** | **27.81** | **25.68** |
  | off/sampled (T 0.6, top_k 20) | 23.72 | 27.95 | — (greedy) |
  | auto + `INFERNO_SAMPLED_SPEC=1` | 25.24 | *not reached* | 25.56 |
  | adaptive + `INFERNO_SAMPLED_SPEC=1` | 27.30 | 28.20 | 25.47 |
  | **basalt spec 0 (raw)** | 60.3–61.3 | 60.4–60.8 | 60.3 |
  | **basalt `--spec 8`** | **104.52** | **102.72** | **161.05** |

* **Structured is not close, and the prompt shape was never the reason.** On
  basalt's own struct fixture our best arm reads **25.56 t/s = 0.16×** of their
  161.05 and **0.43×** of their raw 60.3. Our own 32-token structured prompt
  (W21-SERVED6: 89.18 t/s = 0.55×) was the **more** favourable comparison, not
  the less.
* **The suffix drafter fires and still buys nothing.** `auto` on struct reaches
  **T 3.755, accept 0.846, depth 3.26, p5–p8 = 1.000, k8 = 392 rounds** — the
  periodic array is exactly what it is built for — but its round wall is
  **147.02 ms** (verify 143.45) for 4.26 verified rows = **33.7 ms a row**
  against 39.0 ms for an unassisted step. The multi-row verify shares almost
  nothing at this context, so T = 3.755 returns **1.06×**.
* **The term is context scaling, and it is the recorded W3-E term.** A
  perfbench decode burst on conv's own ids (positions 38 → 102, same 8,320-token
  plan) reads **18.2 ms/forward** with 0 slabs and 0.0 MB moved — the same
  18.0–18.2 ms every served table we have ever quoted measures at positions
  < 60. The harness's conv run averages **38.96 ms/token** over positions
  38 → 1,092. W3-E (2026-12-17) measured that curve: past 4,000 = **+22.4
  ms/token**, 98 % of the delta in `attn_prefill` at `rows == 1` — our decode
  attention over the 8,803-key union masked down to the selection.
* **Consequence for every served number in the ledger:** W16/W17/W19/W21-SERVED6
  replies are 24/24/32 tokens off 16–100-token prompts — all of them inside the
  past < 60 regime where the step is 18.2 ms. Basalt's fixtures run 1,054–7,229
  tokens, so they pay the context term and we pay ours (2.1× by ~1,100 rows,
  and the verify loses its amortisation on top). **Our served table is not a
  measurement of the regime the competitor quotes.**

## 1. What was run

### 1.1 The harness (`server/tests/mtp_fixture_throughput.rs`, new)

* **Input**: the fixture id lines verbatim (`conv.ids` 38 ids, `prose.ids` 19,
  `struct.ids` 98), fed to `LocalEngine::submit` as `prompt_tokens` — no
  tokenizer, no chat template, no HTTP. That is the level basalt's bench calls
  its engine at (`eng.request(keys, max_new, ids, done)`).
* **Sampling**, basalt's own (`kDecode[]` + `sampling_keys`): conv/prose
  1,200 new tokens at **T 0.6, top_p 0.95, top_k 20**; struct up to **8,192**
  greedy; **seed 42** (`seed_given`, so a sampled request runs the comparing
  rule); stop on the template's eos (248046); `max_context` 8,320 covers
  basalt's own need (98 + 8,192 + 16 = 8,306).
* **Timing**: submit → first token (`TTFT`), first token → last counted token
  (`decode wall`), `t/s = (tokens − 1) / wall`. Basalt reports
  `generated / decode_ms` where `decode_ms` also pays the first token's step;
  under a uniform step the two are the same number (`1 / step`).
* **Per-run counters**: the engine's `inferno_gpu_local_spec_*` deltas over the
  timed samples (never the discarded warm-up): rounds, drafts, accepted,
  emitted, accept, depth, T, and the round/draft/verify walls.
* **Arms**: `off/raw` (T 0, the raw number), `off/sampled` (basalt's T 0.6
  unassisted — the sampled control), `auto` and `adaptive` with
  `INFERNO_SAMPLED_SPEC=1` (W20-SAMP merged default-off; a sampled request is
  refused without it).
* **Protocol**: 1 discarded warm-up + 6 timed samples for conv/prose; struct is
  the natural full generation (7,229 tokens), 2 full runs, both reported.

### 1.2 Windows (three lock sessions, one at a time)

| session | UTC | what | outcome |
|---|---|---|---|
| 1 | 11:19:20 → 12:08:05 | perfbench warm-up 6×64 @4,096 (18.1 ms/token, exit 0), plan probe 6×4 @8,320 (18.0 ms, exit 0), then the harness | harness **cut by its 2,700 s timeout** after `off/raw`, `off/sampled` and `auto/conv`; exit 124 |
| 2 | 12:09:38 → 12:49:57 | perfbench warm-up 6×64 @4,096 (exit 0); **perfbench decode on conv's own ids** (64 steps, 18.2 ms); `auto`/struct; `adaptive` all three; the `off/raw` conv control | everything ran except the control, whose engine load **aborted** (`barrier_timeout` in the load warm-up, exit 134) |
| 3 | queued 12:51:15, **cancelled 13:04** | the `auto`/prose cell + the `off/raw` conv control + a perfbench 128/512-step curve | **blocked**: another lane (slot-20, `w20-longctx`, `--scenario stream --context 262144`) held the box lock for 13 min and was still running; the queue was cancelled so a finished lane does not hold the box. Script kept for a follow-up (§5.1) |

Binaries: window-1 harness `845c228f3c793fa463e30618b6d26df3a46ffa01726532fdcd2e39db62ecc817`
(head `41774d2`), window-2/3 harness
`3861ad1ccdac00e4e66ff4e8ba02c5846ab30d20a9ab1e796e649ec42cd1b8f4` (head
`c23d448` — the same file plus `INFERNO_FIXTURE_ARMS` / `INFERNO_FIXTURE_ONLY`),
perfbench `d0d2e237769736c7d2b9d9a72ae44d260ce020f5ddece1806dbd7818d6f141fd`.
Loads: 1.02–2.03 through the timed samples (harness start 1.51).

## 2. The table

Medians of 6 samples (struct: both full runs quoted). `tokens` is what we
generated; basalt's conv reps ran 1,169 / 967 and prose 1,200 / 1,200, struct
7,230 / 7,230.

| arm | fixture | tokens | TTFT ms | ms/token | t/s | T | accept | depth | round ms | draft / verify ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| off/raw | conv | 1,054 | 719.2 | 38.959 | **25.67** | — | — | — | — | — |
| off/raw | prose | 1,111 | 631.3 | 35.960 | **27.81** | — | — | — | — | — |
| off/raw | struct | 7,229 | 1,249.0 | 39.010 | **25.68** | — | — | — | — | — |
| off/sampled | conv | 1,117 | 718.9 | 42.153 | **23.72** | — | — | — | — | — |
| off/sampled | prose | 1,200 | 506.1 | 35.782 | **27.95** | — | — | — | — | — |
| auto | conv | 1,117 | 764.2 | 39.627 | **25.24** | 1.698 | .562 | 1.24 | 67.46 | 1.94 / 60.91 |
| auto | struct | 7,229 | 4,657.6 | 39.177 | **25.56** | 3.755 | .846 | 3.26 | 147.02 | 3.33 / 143.45 |
| adaptive | conv | 1,117 | 763.3 | 36.629 | **27.30** | 1.695 | .694 | 1.00 | 62.02 | 2.26 / 55.25 |
| adaptive | prose | 1,200 | 645.3 | 35.458 | **28.20** | 1.663 | .662 | 1.00 | 58.97 | 2.28 / 52.26 |
| adaptive | struct | 7,229 | 1,684.5 | 39.261 | **25.47** | 1.920 | .919 | 1.00 | 75.37 | 3.33 / 71.82 |

Against basalt (`.agents/tasks/BASALT-MEASURED-2026-12-19.md` §4, §6; two reps,
mean; their pack/config, not ours):

| fixture | basalt spec 0 | basalt spec 8 | ours raw | ours best assisted | best / spec 8 | best / raw |
|---|---:|---:|---:|---:|---:|---:|
| conv | 16.32–21.31 ms (61.3 warm) | **104.52** | 25.67 | 27.30 (adaptive) | **0.26×** | 0.45× |
| prose | 16.44–16.55 ms (60.4–60.8) | **102.72** | 27.81 | 28.20 (adaptive) | **0.27×** | 0.46× |
| struct | 16.57 ms (60.3) | **161.05** | 25.68 | 25.56 (auto) | **0.16×** | 0.43× |

**Against its own unassisted control in the same window** (`off/sampled` for
conv/prose, `off/raw` for struct): auto conv **+6.4 %**, auto struct **−0.5 %**,
adaptive conv **+15.1 %**, adaptive prose **+0.9 %**, adaptive struct
**−0.8 %**. One cell of the ten is a real gain (adaptive conv); the two struct
cells are flat to slightly negative, which is the whole verdict.

**Per-run spread** (noise floor): conv off/raw 24.94–25.86 t/s (1.8 %), prose
26.94–29.51 (4 %), struct off/raw 24.64 / 26.71, auto 24.63 / 26.49, adaptive
25.23 / 25.72. Every arm's stream is identical across its own runs
(`streams_agree=true`).

**Depth histograms and positions** (timed samples: `auto`/`adaptive` struct are
2 requests, the rest 6):

| arm | fixture | depth rounds | positions | refills | suffix |
|---|---|---|---:|---:|---:|
| auto | conv | k1=3462 k2=36 k3=444 k6=6 | p1 .652 p2 .583 p3 .529 | 1512 | 546/3948 |
| auto | struct | k1=702 k2=154 k3=2287 k4=77 k5=210 k6=26 k7=4 **k8=392** | p1 .901 p2 .885 p3 .874 p4 .968 **p5–p8 1.000** | 1036 | 2086/3852 |
| adaptive | conv | k1=3948 k2=6 | p1 .695 | 1212 | 0/3954 |
| adaptive | prose | k1=4308 k2=12 | p1 .664 | 1458 | 0/4326 |
| adaptive | struct | k1=7518 k2=12 | p1 .919 p2 .667 | 612 | 0/7530 |

## 3. Why the assisted arms are flat — and why the step is 39 ms, not 18.2

### 3.1 The verify does not amortise at this context

Solve `round = F + rows · c` from each row's own readings (rows a round
verifies = depth + 1; a single unassisted step is `F + c`):

| row | single step | round | rows | c (ms/row) | F (ms) | T | gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| our own structured prompt, W21-SERVED6 (positions ~100) | 19.1 | 34.76 | 3.51 | **6.2** | 12.9 | 3.100 | 1.9×/row |
| auto struct, this window (positions ~100 → 7,330) | 39.0 | 147.02 | 4.26 | **33.7** | 5.9 | 3.755 | 1.06× |
| adaptive struct (positions ~100 → 7,330) | 39.0 | 75.37 | 2.00 | 37.7 | ≈0 | 1.920 | 1.03× |
| auto conv (T 0.6) | 42.2 | 67.46 | 2.24 | 30.1 | 7.2 | 1.698 | 1.05× |

At past < 60 a verified row costs 6.2 ms against a 19.1 ms step, so four rows
share most of the forward. At the fixtures' context a verified row costs as
much as a whole step, so T = 1.7–3.8 buys 3–6 % — the W21-SERVED6 gains
(89.18 t/s on a 32-token structured reply, T 3.100; 99.19 on prompt A) are
**not** in this regime.

### 3.2 The step itself: 18.2 ms at past 40 → 39 ms on the fixture average

| reading | positions | ms/token | slabs / MB |
|---|---:|---:|---|
| perfbench decode, published 16 ids, @4,096 (session-1 warm-up, median 1,165.110 ms / 64 steps) | 16 → 80 | **18.205** (`whole forward 18.1`) | 0 / 0.0 |
| perfbench decode, published 16 ids, @8,320 (session-1 probe, 75.073 ms / 4 steps) | 16 → 20 | **18.0** | 0 / 0.0 |
| perfbench decode, published 16 ids, @4,096 (session-2 warm-up, 1,166.415 ms / 64 steps) | 16 → 80 | **18.169** | 0 / 0.0 |
| **perfbench decode on conv's own ids**, @8,320 (session 2) | 38 → 102 | **18.2** | **0 / 0.0** |
| harness off/raw conv (this window) | 38 → 1,092 | **38.96** | decode steps: median 0–1 slab, 0.00 GB |
| harness off/raw prose (this window) | 19 → 1,130 | **35.96** | — |
| harness off/raw struct (this window) | 98 → 7,327 | **39.01** | decode steps: median 0–1 slab, 0.00 GB |

Two things follow, both measured rather than inferred:

* **The serve loop is not the difference** — `sequence.step(token)` is the same
  call perfbench's decode burst makes, and the per-step barrier accounting is
  the same (both read ~10.0 ms of host-blocked copies per 1-token forward over
  18–24 barriers, ~350 µs each on `route_ids`).
* **The expert tier is not the difference** — the median decode step moves
  **0–1 slab (0.00 GB)** on every rank; the 0.07–0.16 GB readings belong to the
  *prompt prefill* (`for 16 tokens` / `for 38 tokens`), not to a decode step.
  So the +21 ms is **device work that grows with the row count**, which is
  W3-E's `attn_prefill` at `rows == 1` (+22.4 ms/token at past 4,000, 98 % of
  its audited delta, `.agents/tasks/w3e-long-context-decode-2026-12-17.md` §1–2).
  Today's short-context baseline is 18.2 ms (W3-E read 22.8 against a step that
  has since got 4.6 ms cheaper) and the fixture average is 39.0 ms — the same
  curve, one tree later.

## 4. Controls

* **Identity (streams)**: with `seed_given` the drafted sampled arms run the
  comparing rule, so their stream must be the unassisted one. Measured: conv
  `a334d2cd0a31ae72` on all three arms that ran it (`off/sampled`, `auto`,
  `adaptive`; 1,117 ids each); prose `6efc57bffdc557e4` (`off/sampled`,
  `adaptive`; 1,200 ids); struct greedy `9a04593e660a148f` (`off/raw`, `auto`,
  `adaptive`; 7,229 ids). `auto`/conv printed the explicit
  `FIXTURE-IDENTITY … IDENTICAL` line; the other cells were compared by
  fingerprint across the window files.
* **Non-vacuity**: both `off` arms ran 0 drafted rounds; `auto` and `adaptive`
  ran 7,800+ (conv 3,948 + struct 3,852; adaptive 3,954 + 4,326 + 7,530).
* **The forward control** (perfbench on conv's own ids) separates "our forward
  is 18.2 ms on this text" from "our serve path is 39 ms/token".
* **The tier accounting** (decode-step slabs/MB) refutes the first hypothesis
  this lane formed — cold expert fetches over PCIe — which was the *prefill's*
  0.16 GB reading, not a decode step's.
* **Engine-load flake (not a measurement)**: window 2's `off/raw` conv control
  aborted at engine load (`loaded: forward: stage_timeout` /
  `barrier_timeout` in the load warm-up, then a Zig `unreachable` panic, exit
  134). The four arms before it loaded and ran clean. Cumulative: the
  cross-arm `off/raw` conv control therefore **has no second reading** (rule
  16 is met only within the arm's own six samples: 24.94–25.86 t/s, 1.8 %).

## 5. Limits and open items

1. **`auto`/prose is missing** (window 1's timeout cut it; `adaptive` prose
   28.20 and `off/sampled` prose 27.95 bracket it) and the **cross-window
   control** never ran. Session 3 was scripted for both plus a perfbench
   128/512-step curve and was **blocked on the box lock** by `w20-longctx`
   (slot-20, `--scenario stream --context 262144`) for the rest of this lane's
   budget. Reproduce with `/tmp/w21-likeforlike/session3.sh` (saved in
   `.agents/notes/w21-likeforlike/`).
2. **basalt's numbers are its own pack and configuration** (`Qwen3.8-FN-NVFP4-DQ8.basalt`,
   expert-tier default, 2026-12-19, two reps). The like-for-like here is the
   **prompt, the length and the sampling**, not the weight pack; our numbers
   are the NVFP4 checkpoint with `INFERNO_SHARD_LOAD=1` and the 4-rank layer
   split at an 8,320-token plan.
3. **Two runs for struct**, not six: 7,229 tokens a run, and basalt itself runs
   `-r 2` (their two reps agree to ±18 % on struct). Our two runs agree to
   4–5 % (auto 24.63 / 26.49).
4. **We did not re-run the served `mtp_server_throughput` table** in this
   window: no code the shipped table measures changed, and the harness is a new
   file only.
5. **Nothing here is a KLD or digest arm**: no arithmetic, kernel, config or
   default changed.
6. **The 1,100 → 4,000-point curve is quoted from W3-E, not re-measured today**
   (session 3's 128/512-step perfbench arms were to be the direct reading).

## 6. Reproductions and files

```
# build (before any lock)
cargo build --workspace --release
env INFERNO_SHARD_LOAD=1 cargo test --release -p inferno-server \
    --test mtp_fixture_throughput --no-run
cp target/release/build/inferno-server/<hash>/out/mtp_fixture_throughput-<hash> /tmp/w21-likeforlike/

# windows (one lock each; warm-up exit 0 gates the harness)
INFERNO_GPU_WAIT=3000 timeout 4200 tools/gpu-lock.sh bash /tmp/w21-likeforlike/session.sh
INFERNO_GPU_WAIT=2000 timeout 4200 tools/gpu-lock.sh bash /tmp/w21-likeforlike/session2.sh
INFERNO_GPU_WAIT=2000 timeout 4200 tools/gpu-lock.sh bash /tmp/w21-likeforlike/session3.sh   # blocked

# the harness alone, one arm / one fixture (the filters are commits c23d448)
env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=$HOME/models/qwen38-flash-next-nvfp4 \
    INFERNO_FIXTURE_DIR=/home/gary/opt/basalt/git/data/bench \
    INFERNO_FIXTURE_ARMS=auto INFERNO_FIXTURE_ONLY=struct \
    /tmp/w21-likeforlike/s2/mtp_fixture_throughput --nocapture
```

Evidence, `.agents/notes/w21-likeforlike/`:

* `session.sh`, `session2.sh`, `session3.sh`, `prediction.md` (written before
  the lock), `parse.py`
* `rows.txt` — every FIXTURE / FIXTURE-SUMMARY / FIXTURE-COUNTERS /
  FIXTURE-IDENTITY line of windows 1 and 2
* the raw logs stay at `/tmp/w21-likeforlike/logs/` (295 MB `harness.log`,
  97 MB `s2-adaptive.log`, 24 MB `s2-auto-struct.log`, the two perfbench
  warm-ups and the conv-ids control); the summary lines are committed because
  the raw logs are machine-local
