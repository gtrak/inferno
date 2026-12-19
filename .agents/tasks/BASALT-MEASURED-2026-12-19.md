# BASALT-MEASURED — 2026-12-19 (raw decode spec 0, decode timing, spec 8, same-session control)

Lane W13-BMEAS, slot-19, branch `lane/w13-bmeas` (from `lane/w13-relay-4x` @ `194de85`).
Purpose: replace the inferred basalt side of `.agents/tasks/COMPONENT-VS-BASALT-2026-12-19.md`
with numbers measured on this box today, in the same whole-box `tools/gpu-lock.sh` session as
one of our control bursts.

## 0. What was run (provenance)

| item | value |
|---|---|
| session (one `tools/gpu-lock.sh` hold, whole box) | 2026-12-19 11:52:16–12:09:06 UTC |
| basalt bench | `/home/gary/opt/basalt/bin/basalt-bench` (file mtime 2026-11-02 17:17) |
| basalt engine (bench default) | `/home/gary/opt/basalt/bin/basalt` (mtime 2026-11-02 18:35); JSON `engine_version` 0.1.0, `commit` `ebe016fc30` (`git describe`: `v0.2.0-14-gebe016fc`, 2026-11-02 16:18) |
| model | `/home/gary/opt/basalt/models/Qwen3.8-FN-NVFP4-DQ8.basalt` (132.37 GB; Q8_0 dense + hc8 hyper) |
| fixtures | `--fixtures /home/gary/opt/basalt/git/data/bench` (added: the bench default `data/bench` beside `/home/gary/opt/basalt/bin` does not exist; md5 conv `295de9d4b188f8c015324ffb5a53a8fc`, struct `a986163a48728ca84a9d731a7f61c787`, prose `84dfdcee814b3b96430f79c0d92f9ca3`) |
| GPUs / power | 4× RTX 5060 Ti 16 GB, all `power_limit_w` 180 W (`power_max_w` 220/198/180/180), driver 610.57.04, CUDA driver 13.3 / toolkit 13.2.86 |
| clocks | idle/start SM 2640/2685/2595/2595 MHz, mem 15501 MHz; JSON `sm_mhz_after` 2985–2992, `mem_mhz_after` 15301 |
| load average | 1.05 / 1.15 / 1.09 at session start (after control1: 2.25 / 1.51 / 1.22; buff/cache ≈ 56 GB) |
| our control binary | `/home/gary/dev/inferno/.agents/worktrees/slot-20/target/release/perfbench` (as directed). Note: the ledger's `git` field is computed from the **cwd worktree**, not the executable (run from slot-19's logs dir it logged head `194de85`, core tree `7d052ee8e120`, host tree `f1b7ebc4ff33`; run from slot-20 it logged `322da93`, `62633f141c02`, `24e93ce1b613`) — same binary in both runs, and the two controls agree to 0.18 % |
| logs dir | `/home/gary/dev/inferno/.agents/worktrees/slot-19/.agents/tasks/w13-bmeas-logs/` (session snapshots `/tmp/w13bmeas-session.out`, script `/tmp/w13bmeas-session.sh`) |

Exact commands (all inside the single lock hold):

```bash
# basalt raw decode, speculation OFF (11:53:14–11:59:47 UTC; engine ready 48 s)
timeout 3600 /home/gary/opt/basalt/bin/basalt-bench \
  --model /home/gary/opt/basalt/models/Qwen3.8-FN-NVFP4-DQ8.basalt \
  --gpu 0,1,2,3 -t conv,struct,prose --spec 0 --seed 42 -r 2 -o json \
  --fixtures /home/gary/opt/basalt/git/data/bench \
  --logs <logs>/basalt-spec0 -- --decode-timing \
  > <logs>/basalt-spec0.json 2> <logs>/basalt-spec0.stderr

# basalt spec-on sanity (12:01:06–12:09:06 UTC; engine ready 334 s — page cache was cold after spec0)
timeout 3600 /home/gary/opt/basalt/bin/basalt-bench \
  --model /home/gary/opt/basalt/models/Qwen3.8-FN-NVFP4-DQ8.basalt \
  --gpu 0,1,2,3 -t conv,struct,prose --spec 8 --seed 42 -r 2 -o json \
  --fixtures /home/gary/opt/basalt/git/data/bench \
  --logs <logs>/basalt-spec8 -- --decode-timing \
  > <logs>/basalt-spec8.json 2> <logs>/basalt-spec8.stderr

# our control, same session (11:52:16–11:53:13 UTC), cwd = logs dir
INFERNO_MODEL_DIR=$HOME/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 INFERNO_GUARD_BANDS=0 \
  timeout 3600 /home/gary/dev/inferno/.agents/worktrees/slot-20/target/release/perfbench \
  --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1 \
  > <logs>/ours-control1.log 2>&1
```

Engine args recorded in JSON: `--model ... --spec 0 --decode-timing --gpu 0,1,2,3 --max-context 8306 --draft-log <logs>/basalt-spec0/draft.log`.

## 1. Mechanism the default command actually picked (not a layer split)

The command has no `--layer-split`; the engine's auto plan chose the **expert tier** across the
four cards (engine.log lines, verbatim):

```
basalt: gpus: RTX 5060 Ti (nvidia-smi 0) main, RTX 5060 Ti (nvidia-smi 1) expert tier, RTX 5060 Ti (nvidia-smi 2) expert tier, RTX 5060 Ti (nvidia-smi 3) expert tier
basalt: peer access: 12 of 12 ordered pairs enabled
basalt: multi-gpu: 4 cards alike; ms per window: expert tier 24.4, layer split 28.3, tensor parallel 22.8 (not built); picked expert tier
basalt generate: PCIe probe: 7.2 GB/s host->device (best of 7.2 7.2 7.2 7.2) -> pcie_frac 0.20 (default 0.55)
basalt generate: experts live in VRAM 8.5 GiB (13%), peer GPU 42.5 GiB (67%), RAM 3.0 GiB + 0.1 GiB topped up (5%), file (SSD) 9.2 GiB (15%); 63.3 GiB in all
basalt: warning: 15% of the experts (9.2 GiB) are only in the file: decode reads them from the SSD and may be much slower. To fit them: a smaller quant, more RAM
```

Spec 8 placement was similar: `experts live in VRAM 8.7 GiB (14%), peer GPU 43.9 GiB (69%), RAM 1.3 GiB + 1.7 GiB topped up (5%), file (SSD) 7.7 GiB (12%)`.

The engine also reports a **captured 1-token window** (spec 0, engine.log):
`basalt verify: captured the 1-token window (upload no error, sync no error), 225 programmatic dependent launches`
(and the 2-token window, 225 launches; `window up to 2 tokens, 53.6 MiB of device buffers`).
So their 1-token step is a replayed CUDA graph of 225 programmatic-dependent launches.

## 2. Basalt raw decode — `--spec 0 --seed 42 -r 2` (t/s, ms/token)

At `--spec 0` every window is T=1: `windows == tokens`, `mean_t == 1.000`, `tokens_per_window
== 1.000`, so **ms/window == ms/token**. JSON `verify_ms_by_t` is the median verify ms (draft
log `dt_run` ms) at T=1, and `mix_verify_ms` is the same at spec 0.

| fixture | rep 1 t/s | rep 1 ms/tok (=ms/win) | rep 2 t/s | rep 2 ms/tok | mean ± sd t/s | mean ms/tok | tokens r1/r2 | verify median r1/r2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| conv | 46.935 | 21.306 | 61.259 | 16.324 | 54.10 ± 10.13 | 18.815 | 1177 / 1107 | 16.690 / 14.478 |
| struct | 56.007 | 17.855 | 60.343 | 16.572 | 58.17 ± 3.07 | 17.214 | 7230 / 7230 | 14.933 / 14.591 |
| prose | 60.434 | 16.547 | 60.847 | 16.435 | 60.64 ± 0.29 | 16.491 | 1200 / 1200 | 14.583 / 14.723 |

- The **settled (rep 2) raw step is 16.3–16.6 ms/token** across all three fixtures: conv 16.324,
  struct 16.572, prose 16.435 ms; prose r1 16.547.
- Rep 1 is cold for the sample fixtures (conv 21.31, struct 17.86) — the first request of the
  run; rep 1 prose is already warm (16.55). This is the `-r 2` "first repetition is cold" the
  bench help documents.
- JSON per-rep detail (all `drafted: 0, accepted: 0, tokens_per_pass: 1, mean_t: 1,
  tokens_per_window: 1, window_share_by_t: {"1": 1}`): conv r1 `decode_ms` 25077.3 over 1177
  windows; conv r2 18070.8 / 1107; struct r1 129092 / 7230; struct r2 119816 / 7230; prose r1
  19856.5 / 1200; prose r2 19721.6 / 1200. Finish: conv/struct `stop` (struct `checksum_ok: true`),
  prose `length`.
- JSON summary means ± sd: conv **54.097 ± 10.1287**, struct **58.1746 ± 3.06612**, prose
  **60.6403 ± 0.292303** t/s.

## 3. Their `--decode-timing` at spec 0 (T=1) — the split this build exposes

Verbatim engine.log "basalt decode timing" lines (one per request; `<logs>/basalt-spec0/engine.log`
lines 837, 843, 849, 855, 861, 867):

```
# conv r1 (1177 windows)
21.31 ms/window = verify 20.50 (GPU-reach wait 12.51 + per-layer host 4.61 [plan 0.09 actq 0.01 jobs 0.01 CPU 4.47] + stage 2.34) + commit/emit 0.00 + draft 0.02; per layer-window: CPU experts 0.15 (0.15 entries), VRAM hits 3.42, PCIe 0.00, peer GPU 2.17 (the pool waits 0.00 ms/window for it)
# struct r1 (7230 windows)
17.86 ms/window = verify 17.09 (GPU-reach wait 11.97 + per-layer host 3.83 [plan 0.08 actq 0.02 jobs 0.01 CPU 3.69] + stage 0.28) + commit/emit 0.00 + draft 0.02; per layer-window: CPU experts 0.44 (0.44 entries), VRAM hits 1.42, PCIe 0.00, peer GPU 3.34 (the pool waits 0.00 ms/window for it)
# prose r1 (1200 windows)
16.55 ms/window = verify 15.70 (GPU-reach wait 12.26 + per-layer host 1.99 [plan 0.08 actq 0.01 jobs 0.01 CPU 1.87] + stage 0.43) + commit/emit 0.00 + draft 0.01; per layer-window: CPU experts 0.21 (0.21 entries), VRAM hits 3.02, PCIe 0.00, peer GPU 2.35 (the pool waits 0.00 ms/window for it)
# conv r2 (1107 windows)
16.32 ms/window = verify 15.49 (GPU-reach wait 12.33 + per-layer host 1.84 [plan 0.07 actq 0.01 jobs 0.01 CPU 1.73] + stage 0.30) + commit/emit 0.00 + draft 0.01; per layer-window: CPU experts 0.21 (0.21 entries), VRAM hits 3.23, PCIe 0.00, peer GPU 2.21 (the pool waits 0.00 ms/window for it)
# struct r2 (7230 windows)
16.57 ms/window = verify 15.83 (GPU-reach wait 12.10 + per-layer host 2.66 [plan 0.07 actq 0.01 jobs 0.01 CPU 2.55] + stage 0.08) + commit/emit 0.00 + draft 0.01; per layer-window: CPU experts 0.39 (0.39 entries), VRAM hits 1.50, PCIe 0.00, peer GPU 3.31 (the pool waits 0.00 ms/window for it)
# prose r2 (1200 windows)
16.43 ms/window = verify 15.58 (GPU-reach wait 12.19 + per-layer host 1.74 [plan 0.09 actq 0.01 jobs 0.01 CPU 1.61] + stage 0.62) + commit/emit 0.00 + draft 0.02; per layer-window: CPU experts 0.20 (0.20 entries), VRAM hits 2.95, PCIe 0.00, peer GPU 2.43 (the pool waits 0.00 ms/window for it)
```

The prose settled split (r1/r2): **verify 15.70/15.58 = GPU-reach wait 12.26/12.19 +
per-layer host 1.99/1.74 [plan 0.08/0.09, actq 0.01, jobs 0.01, CPU 1.87/1.61] + stage
0.43/0.62**, commit/emit 0.00, draft 0.01/0.02; per layer-window CPU experts 0.21/0.20
entries, VRAM hits 3.02/2.95, PCIe 0.00, peer GPU 2.35/2.43 (entries; the pool waits 0.00
ms/window for it). "GPU-reach wait" is the single largest term: **~12.2 ms of the 16.4 ms
window is the main card's GPU waiting for the host/ring to reach it** in this expert-tier
configuration; per-layer host is 1.7–2.0 ms and stage 0.4–0.6 ms in the settled requests
(4.6 ms host + 2.3 ms stage in the cold conv r1).

**What is NOT available from this build — the pp4 `st0..st3` per-stage lines.** The installed
binary is `v0.2.0-14-gebe016fc30`; the per-stage report ("GPU work per stage (ms/window):
st0 …, all stages …") is commit `37c3163d` on branch `pp4` (2026-11-02 23:17), which is not an
ancestor of this build and is absent from the binary (no such string). Also, this run is the
expert-tier configuration, not the 4-stage layer split, so there are no `st0..st3` stages in
the measured window at all. pp4.md's stage table is from the pp4-branch build on the older
`Qwen3.8-FN-NVFP4.basalt` pack at cut 8,20,34 (layers 8/12/14/14), fitted from T=2.33/7.78;
it cannot be re-measured with `/home/gary/opt/basalt/bin/basalt-bench` as installed.
A follow-up `--layer-split 8,20,34` run is queued to measure the split configuration itself
(section 7).

## 4. Spec-on sanity — `--spec 8 --seed 42 -r 2` (default mechanism)

| fixture | t/s mean ± sd | rep 1 / rep 2 t/s | tokens/window | mean T | accept % (mean) | ms/window (mean) | ms/token |
|---|---:|---:|---:|---:|---:|---:|---:|
| conv | **104.52 ± 5.96** | 100.305 / 108.727 | 2.827 / 2.571 | 3.50 | 67.64 | 25.68 | 9.58 |
| struct | **161.05 ± 18.51** | 147.959 / 174.139 | 7.433 / 7.661 | 7.74 | 97.11 | 47.05 | 6.25 |
| prose | **102.72 ± 0.43** | 103.024 / 102.417 | 2.333 / 2.279 | 3.05 | 63.44 | 22.32 | 9.74 |

Per-rep accept: conv 69.55 / 65.74 %, struct 96.95 / 97.26 %, prose 63.83 / 63.04 %; drafted
conv 1087 / 899, struct 6457 / 6466, prose 1070 / 1066; tokens conv 1169 / 967, struct
7230 / 7230 (`checksum_ok: true`), prose 1200 / 1200. JSON `verify_ms_by_t` (medians):
prose r1 `{1:14.230, 2:16.383, 3:18.632, 4:22.810, 5:26.306, 6:29.312, 7:34.870, 8:35.437}`,
prose r2 `{1:14.278, 2:16.340, 3:18.662, 4:22.280, 5:25.625, 6:28.422, 7:32.545, 8:35.628}`;
struct is 99 % T=8 in both reps; conv spreads T=1..8.

Against the "~102/113/192" sanity expectation from pp4.md (cut 8,20,34, older pack): **prose
matches (102.72 vs 102)**; conv is 104.5 (−7.5 %) and struct 161.0 (−16 %) on this installed
v0.2.0 default expert-tier build/pack. (The later served-config PACK-COMPARISON row on DQ8,
`--layer-split 9,21,35 --split-device 2,3,1 --resident-budget-gib 37 --spec 8`, records
121 / 203 / 102 — a different build and cut.)

## 5. Our same-session control (no speculation)

Command in §0; log `<logs>/ours-control1.log.gz`, ledger `<logs>/.agents/perf/ledger.jsonl`
(line 1, outcome `reported`):

| quantity | value |
|---|---:|
| median over 6 samples | **1299.102 ms / 64 steps = 20.298 ms/token = 49.27 t/s** |
| p10 / p90 | 1297.278 / 1304.691 ms → 20.270 / 20.386 ms/token |
| 6 sample walls (ms) | 1299.291, 1307.044, 1296.998, 1297.559, 1298.912, 1302.339 |
| per-rank burst lines (slowest rank 3) | 20.188 / 20.190 / 20.189 / 20.207 ms/token (rank 0..3; 20.13 ms/token median of the six rank-0 bursts) |
| outcome / fingerprints | `reported`, `ff41238319f8f4be` before = after, `core_stamp ad90ac8fb36ba412` |
| peak RSS / VRAM | 26.53 GB RSS, 16.66 GB VRAM (per the ledger) |
| load average / caches | 1.05 → 2.25 (1-min) across the control; buff/cache ≈ 56 GB |
| kernel/ledger notes | 0 cold fetches, 0 PCIe slabs, 0 slabs moved; MoE lap 3.4 ms; whole forward 20.2 ms |

`ours-control2` (taken immediately after the basalt spec-0 run, still inside the same lock)
**failed exit=2 by perfbench's own fingerprint guard**: `outcome=Void code=fingerprint-changed:
fingerprint changed: load_average.one changed: 6.080 -> 5.250`. It is not a stale binary: the
basalt model load had driven the 1-minute load average to 12.55, and it was still decaying
during the 64-step burst, so the harness voided the arm; its samples are not quoted (rule 12).
A clean post-basalt control is queued in session 2 (§7).

## 6. Same-session comparison and the corrected comparison sentence

Ours 20.298 ms/token vs basalt raw settled 16.324–16.572 (prose 16.435–16.547):
**gap 3.73–3.87 ms/token, ratio 1.23×** (prose-settled gap 3.75–3.86 ms; baseline 16.49 mean →
3.81 ms, 1.231×). Compare the inferred row in COMPONENT-VS-BASALT: 19.94 vs 15.3–16.1
(3.8–4.6 ms). The low end survives, the high end does not, and the range is now measured.

The "15.3–16.1 ms/token / 62.2–65.2 t/s (0.3.0 no-spec)" pair traces to
`/home/gary/opt/basalt/git/docs/changelog/0.3.0.md:28-29`, which is inside the
**DeepSeek-V4.1-Flash** section ("code 82.6 tok/s against 62.2 plain, a conversation 78.1
against 64.7, prose 69.6 against 65.2") — not a Flash-Next/this-pack measurement. It should
not be used for this model's row.

**Corrected sentence for `.agents/tasks/COMPONENT-VS-BASALT-2026-12-19.md` (measured, 2026-12-19):**

> Measured on this box today (180 W, 4× RTX 5060 Ti; installed `/home/gary/opt/basalt/bin/basalt-bench`
> + engine `v0.2.0-14-gebe016fc30`, served `Qwen3.8-FN-NVFP4-DQ8.basalt`; default auto mechanism =
> expert tier, 15 % of experts SSD-backed): basalt raw decode (`--spec 0 --seed 42 -r 2`) settles at
> **16.3–16.6 ms/token** across the three fixtures — prose 60.4/60.8 t/s (16.55/16.44 ms), struct
> 60.3 t/s warm (16.57; first rep 56.0/17.86), conv 61.3 t/s warm (16.32; first rep 46.9/21.31) —
> **not 15.3–16.1 ms/token (62.2–65.2 t/s)**, which is the 0.3.0 changelog's DeepSeek-V4.1-Flash
> row. Same-session our control (no spec) is **20.30 ms/token** (1,299.102 ms / 64 steps), so the
> measured raw gap is **3.7–3.9 ms/token (1.23×)**, not 3.8–4.6. Their `--decode-timing` at T=1
> splits the settled prose window as **verify 15.58–15.70 ms (GPU-reach wait 12.19–12.26 +
> per-layer host 1.74–1.99 [CPU 1.61–1.87, plan 0.08–0.09, actq/jobs 0.01] + stage 0.43–0.62) +
> commit/emit 0.00 + draft 0.01–0.02**, with per layer-window CPU experts 0.20–0.21, VRAM hits
> 2.95–3.02, PCIe 0.00, peer GPU 2.35–2.43; **their `st0..st3` per-stage GPU-work lines are not
> available**: this installed build predates pp4 commit `37c3163d` and the default command picks
> the expert tier (auto plan: expert tier 24.4 vs layer split 28.3 ms/window), and pp4.md's stage
> table is from a pp4-branch build on the earlier `Qwen3.8-FN-NVFP4.basalt` pack at cut 8,20,34.
> Spec-on sanity (`--spec 8`, default mechanism): conv 104.5 ± 6.0, struct 161.0 ± 18.5, prose
> 102.7 ± 0.4 t/s (T 3.50 / 7.74 / 3.05; accept 67.6 / 97.1 / 63.4 %) — prose reproduces pp4's
> 102; conv/struct sit below pp4's cut-8,20,34 113/192.

Residual caveats to keep on the row: (a) their installed build defaults to the expert tier with
15 % of experts in the file (SSD), so the 16.3–16.6 ms is that configuration, not the later
served `--layer-split 9,21,35` config; (b) their 1-token window is a captured graph of 225
programmatic-dependent launches (not a host launch stream), so the "non-kernel gaps" column
cannot be read across directly; (c) the per-stage fixed/per-token fit in pp4.md (16.14 + 2.80·T
at cut 8,20,34) is still that document's number, not re-measured here.

**Session-2 addendum to the sentence (layer-split 8,20,34 at spec 0, measured 12:24–12:30 UTC):**
the same installed bench with `--layer-split 8,20,34` (forced by the flag; the engine's price
model picks expert tier, `layer split forced on`) keeps **all 63.3 GiB resident — VRAM 49.0 GiB
(77 %) + RAM 14.3 GiB (23 %), file (SSD) 0.0 GiB, 0 blob reads from the file in decode** — and
measures **16.51–16.84 ms/token (59.8–60.2 t/s)** across conv/struct/prose at `--spec 0 --seed 42
-r 2` (mean 16.663 / 16.733 / 16.625), i.e. the same **~16.5–16.8 ms/token** band as the settled
expert-tier default (16.32–16.57). Its captured 1-token window is one graph per stage (29 / 55 /
61 / 68 programmatic-dependent launches; 213 total), and its `--decode-timing` at T=1 reads
verify 15.74–16.16 (GPU-reach wait **0.00**, per-layer host **0.00** [plan 0.02–0.03, actq 0.01,
jobs 0.00, CPU 0.45–1.04], stage 0.00–0.29) + commit/emit 0.00 + draft 0.50–0.52 ms/window;
per layer-window CPU experts 0.12–0.28, VRAM hits 8.05–8.21, PCIe 0.00 — still with no `st0..st3`
per-stage line. Our post-basalt same-session control is **20.262 ms/token** (clean), so the
measured raw gap across both basalt mechanisms and both controls is **3.5–3.9 ms/token
(1.21–1.24×)**; `20.26–20.30` vs `16.44–16.84`.

**Served-config update (session 3, §8) — the headline number:** basalt's production layer split
(`--layer-split 9,21,35 --split-device 2,3,1 --resident-budget-gib 37 ... --suffix-draft 8`,
`v0.5.6-14-g009e501a`) at `--spec 0 --seed 42 -r 2` settles at **16.78–17.03 ms/token (58.7–59.6 t/s;
means 17.02–17.20 ms, 58.2–58.8 t/s)**, and our same-session control is **20.167–20.171 ms/token**
(49.58–49.59 t/s), so the gap to the served config is **3.14–3.39 ms/token (1.18–1.20×)**. The
served `--spec 8` sanity is **101.8 / 184.5 / 86.2 t/s mean (105.7 / 197.8 / 93.5 warm)** vs the
published 121 / 203 / 102. See §8 for the tables, the SSD-spill finding at 37 GiB, and caveats.

## 7. Session 2 — post-basalt control + basalt `--layer-split 8,20,34` at spec 0 (12:22:12–12:30:33 UTC)

Queued once behind W13-OMEAS on `tools/gpu-lock.sh` (lock acquired 12:22:12, released 12:30:33);
script `/tmp/w13bmeas-session2.sh`, snapshots `/tmp/w13bmeas-session2.out`.

### (a) Clean post-basalt control (same session)

`slot-20` binary, run from `/home/gary/dev/inferno/.agents/worktrees/slot-20` with the exact
command of §0; 90 s settle after lock acquire (load 3.07/3.41/4.27 at start → 1.57/2.84/3.99 at
t+90; control 12:23:43–12:24:38):

- `decode: median 1296.766 ms, p10 1294.692 ms, p90 1301.183 ms over 6 samples` → **20.262
  ms/token = 49.35 t/s**; p10/p90 20.230 / 20.331 ms/token; samples 1296.322, 1300.870,
  1297.210, 1293.601, 1295.783, 1297.497 ms.
- outcome `reported` (no void). Log `<logs>/ours-control-post-slot20.log.gz`, ledger line 3 of
  `<logs>/ours-control-post-slot20.ledger.jsonl`.
- Reproduces `ours-control1` (20.298 ms/token) to 0.18 %: **our control this session is 20.26–20.30
  ms/token (49.3–49.4 t/s)**, inside the recorded session-control band (20.1–20.4).

### (b) Basalt layer-split 8,20,34, spec 0 (`-- --layer-split 8,20,34 --decode-timing`)

Run 12:24:38–12:30:33, engine ready 31 s; log `<logs>/basalt-split0/engine.log`.

- Mechanism (engine.log): `basalt: multi-gpu: 4 cards alike; ms per window: expert tier 24.4,
  layer split 28.3, tensor parallel 22.8 (not built); picked expert tier` then `basalt: layer split
  forced on (the price model picked expert tier)`; `layer split across 4 GPUs: CUDA0, then
  CUDA1,2,3 (split 8,20,34)`; `layer split: layers 0-7 (CUDA0), 8-19 (CUDA1), 20-33 (CUDA2),
  34-47 (CUDA3), one hand-off per window`.
- Placement: **VRAM 49.0 GiB (77 %) + RAM 14.3 GiB (23 %), peer GPU 0.0, file (SSD) 0.0 GiB
  (0 %) — 63.3 GiB in all**; cache slots CUDA0 4096, CUDA1 5121/6144, CUDA2 5037/7168, CUDA3
  4787/7168 (`19041 resident experts`, `resident RAM mode: 25.68 GiB of experts in RAM`); decode
  `0 blob reads from the file` (11.1 MB startup only).
- Captured 1-token windows per stage: **29 / 55 / 61 / 68 programmatic dependent launches** (one
  per stage; 213 total); `basalt verify: window up to 2 tokens, 53.6 MiB of device buffers (100%
  VRAM resident: zero-doorbell graph)`.

| fixture | rep 1 t/s / ms/tok | rep 2 t/s / ms/tok | mean ± sd t/s | mean ms/tok | verify median r1/r2 | tokens r1/r2 |
|---|---:|---:|---:|---:|---:|---:|
| conv | 60.177 / 16.618 | 59.852 / 16.708 | 60.01 ± 0.23 | 16.663 | 15.794 / 15.722 | 991 / 1128 |
| struct | 59.410 / 16.832 | 60.121 / 16.633 | 59.77 ± 0.50 | 16.733 | 16.083 / 15.944 | 7230 / 7230 |
| prose | 59.742 / 16.739 | 60.568 / 16.511 | 60.15 ± 0.58 | 16.625 | 15.791 / 15.669 | 1193 / 1200 |

(`drafted: 0, accepted: 0, mean_t: 1, tokens_per_window: 1` throughout, `windows == tokens`.)
`--decode-timing` at T=1 (prose r2 verbatim; the other five requests have the same shape):

```
16.51 ms/window = verify 15.74 (GPU-reach wait 0.00 + per-layer host 0.00 [plan 0.02 actq 0.01 jobs 0.00 CPU 0.55] + stage 0.19) + commit/emit 0.00 + draft 0.50; per layer-window: CPU experts 0.17 (0.17 entries), VRAM hits 8.16, PCIe 0.00
```

Range over the six requests: verify 15.74–16.16, GPU-reach wait 0.00, per-layer host 0.00, plan
0.02–0.03, actq 0.01, jobs 0.00, CPU 0.45–1.04, stage 0.00–0.29, commit/emit 0.00, draft
0.50–0.52; per layer-window CPU experts 0.12–0.28 (entries same), VRAM hits 8.05–8.21, PCIe
0.00. The itemised terms sum to ~0.7–1.2 ms of verify; the remaining ~14.5–15.3 ms is the four
stages' own GPU work, un-itemised by this build (no `st0..st3` lines; same binary as §3). The
~0.5 ms `draft` term at spec 0 appears only in split mode (0.01–0.02 in expert tier).

**Raw decode under both mechanisms (spec 0, settled):** expert tier 16.32–16.57 ms/token (prose
16.44–16.55); layer split 8,20,34 16.51–16.84 ms/token (means 16.663 / 16.733 / 16.625). Both sit
in **16.4–16.8 ms/token (~60 t/s)**; the 15.3–16.1 inferred range is not reproduced by either.

**Same-session gap (updated):** our control 20.26–20.30 ms/token vs basalt raw 16.44–16.84
(prose 16.44–16.74): **3.5–3.9 ms/token, 1.21–1.24×** (20.28 − 16.49 = 3.79 ms / 1.23× expert
tier; 20.28 − 16.63 = 3.66 ms / 1.22× split).

## 8. Served layer-split 9,21,35 config — session 3 (12:38:24–12:53:02 UTC)

### (a) What was run, and the binary substitution (forced)

The task named `/home/gary/opt/basalt/bin/basalt-bench` with the PACK-COMPARISON served flags. That
bench's default engine, `/home/gary/opt/basalt/bin/basalt` (`v0.2.0-14-gebe016fc30`), **rejects
`--split-device`**: `basalt: error: unknown argument: --split-device` (the flag was wired into `main`
on 2026-11-23, commit `5261049d`; the Nov-2 `bin/` predates it). The only pair that accepts the served
flag set is the matching v0.5.6 tree under `/home/gary/opt/basalt/git/bin/`:

| item | value |
|---|---|
| bench | `/home/gary/opt/basalt/git/bin/basalt-bench` (mtime 2026-12-10 20:16, 738 KB) |
| engine | `/home/gary/opt/basalt/git/bin/basalt` (mtime 2026-12-10 21:06, 163 MB); JSON `engine_version` 0.5.6, `commit` `009e501afc`, engine_info `commit` `009e501afc-dirty`; `git describe` `v0.5.6-14-g009e501a` (HEAD 009e501a, 2026-11-23 14:57); the live `basalt-ctl` uses `REPO=/home/gary/opt/basalt/git`, `BIN=${REPO}/bin/basalt` |
| dirty-tree note | the uncommitted diff is the `--prefill-profile` measurement flag (options/flags/help) plus files under `src/models/qwen4exp/prefill/`; decode arithmetic/placement is HEAD. This is the only built v0.5.6 binary on the box; recorded as-is |
| model / fixtures | `/home/gary/opt/basalt/models/Qwen3.8-FN-NVFP4-DQ8.basalt` (132.37 GB); `--fixtures /home/gary/opt/basalt/git/data/bench` (md5 conv `295de9d4b188f8c015324ffb5a53a8fc`, struct `a986163a48728ca84a9d731a7f61c787`, prose `84dfdcee814b3b96430f79c0d92f9ca2`, same as §0) |
| profile loaded | shipped `git/data/profiles/qwen4exp-48x512.prof` (24576 ranked pairs) — no `--expert-profile`/`--expert-profile-save` was passed (the live server's `extra-args` passes `--expert-profile-save models/expert-profile.txt`, which would load that learned profile and write on QUIT; deliberately omitted, never write under `/home/gary/opt/basalt`) |
| lock / session | one whole-box hold `tools/gpu-lock.sh`, 12:38:24–12:53:02 UTC (878 s); nothing else ran; `find /home/gary/opt/basalt -newermt '2026-12-19 12:38:00 UTC'` is empty (no writes under the basalt tree) |
| load / caches | loadavg 0.25/2.25/4.15 at start → 1.35/5.58/6.05 at end; Cached 29,958,460 kB (28.6 GiB) → 58,433,568 kB (55.7 GiB); MemAvailable 60.9 → 61.7 GB; disk 48 GB free; GPUs 2 MiB idle at start, power limits 180 W; JSON `sm_mhz_after` 2730–2745, `mem_mhz_after` 15301 |
| runs | control 1 12:38:24–12:39:50 (86 s) · basalt spec 0 12:39:50–12:46:56 (426 s; engine ready 87 s, weights load 79 s) · basalt spec 8 12:46:56–12:49:55 (179 s; engine ready 37 s, weights load 27 s, page cache warm) · settle 110 s · control 2 12:51:45–12:53:02 (77 s) |

The exact commands (inside the single lock hold; cwd for controls was
`/home/gary/dev/inferno/.agents/worktrees/slot-20`, basalt run from the logs dir):

```bash
# control 1 / control 2
INFERNO_MODEL_DIR=/home/gary/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 INFERNO_GUARD_BANDS=0 \
  timeout 3600 /home/gary/dev/inferno/.agents/worktrees/slot-20/target/release/perfbench \
  --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1

# basalt served config, spec 0 (12:39:50–12:46:56; spec 8 identical but --spec 8 and --logs basalt-served-spec8)
timeout 3600 /home/gary/opt/basalt/git/bin/basalt-bench \
  --model /home/gary/opt/basalt/models/Qwen3.8-FN-NVFP4-DQ8.basalt \
  --gpu 0,1,2,3 -t conv,struct,prose --spec 0 --seed 42 -r 2 -o json \
  --fixtures /home/gary/opt/basalt/git/data/bench --logs <logs>/basalt-served-spec0 -- \
  --layer-split 9,21,35 --split-device 2,3,1 --resident-budget-gib 37 --short-read 64 \
  --ple-io direct --kv fp16 --max-context 262144 --adapt-swaps 96 --resident-experts \
  --suffix-draft 8 --vram-reserve-mib 320 --peer-reserve-mib 320 --decode-timing
```

(`--prefill` was not given in the task's flag list; the engine's auto default is one chunk ≤16384 for
all three prompts, the same as the PACK-COMPARISON `--prefill 16384`. The task's flag set is **not**
the live server's full config: `configs/qwen38-fn-nvfp4-dq8/extra-env` sets `BASALT_RESIDENT_GIB=44`
(clamped to 43.53 per REBASE-STATE), `BASALT_ADAPT_SWAPS=32`, `BASALT_VRAM_RESERVE_MIB=320`,
`BASALT_PEER_RESERVE_MIB=320`, `BASALT_PROMPT_CACHE=4`, and `extra-args` adds
`--expert-profile-save /home/gary/opt/basalt/models/expert-profile.txt`; extra-env's mtime
(Nov 18 17:11) is after PACK-COMPARISON.md (Nov 18 05:52). We measured the PACK-COMPARISON/task
flag set as directed.)

### (b) Mechanism and placement — the served config as flagged spills to SSD

Engine.log (spec 0, verbatim):

```
basalt: multi-gpu: 4 cards alike; ms per window: expert tier 24.4, layer split 28.3, tensor parallel 22.8 (not built); picked expert tier
basalt: layer split forced on (the price model picked expert tier)
basalt generate: layer split across 4 GPUs: CUDA0, then CUDA2,3,1 (split 9,21,35)
basalt generate: profile /home/gary/opt/basalt/git/data/profiles/qwen4exp-48x512.prof: 24576 ranked pairs, built for 24576 slots
basalt generate: layer split: CUDA2 runs layers 9-20, expert cache 4640 slots (11.95 GiB), 4640 of its 6144 profiled pairs; slot 0 verified
basalt generate: layer split: CUDA3 runs layers 21-34, expert cache 4556 slots (11.73 GiB), 4556 of its 7168 profiled pairs; slot 0 verified
basalt generate: layer split: CUDA1 runs layers 35-47, expert cache 4156 slots (10.70 GiB), 4156 of its 6656 profiled pairs; slot 0 verified
basalt generate: layer split: CUDA0 runs layers 0-8
basalt generate: expert cache 4608 slots, 11.87 GiB of VRAM; policy is PROFILE, ranked by routing frequency, no eviction.
basalt: FileExpertSource: RAM budget 37.00 GiB: 14369 of the 41.28 GiB of experts the GPU cache does not hold, by profile rank; the rest are read from the files
basalt: FileExpertSource: 3935 experts held only by another GPU are not kept here (read from the file when needed)
basalt generate: resident RAM mode: 37.99 GiB of experts in RAM (page-locked), 4608 in the GPU cache; adaptive swaps exchange them with the GPU cache (no file reads)
basalt generate: experts live in VRAM 46.2 GiB (73%), peer GPU 0.0 GiB (0%), RAM 12.8 GiB (20%), file (SSD) 4.3 GiB (7%); 63.3 GiB in all
basalt: warning: 1664 experts on SSD (4.3 GiB) · free 4.3 GiB RAM, or a smaller quant, --gpu 0,1
basalt serve: layer split: layers 0-8 (CUDA0), 9-20 (CUDA2), 21-34 (CUDA3), 35-47 (CUDA1), one hand-off per window
basalt verify: window up to 2 tokens, 54.0 MiB of device buffers (100% VRAM resident: zero-doorbell graph)
```

JSON `engine_info` records the spill exactly: `spill_bytes 4,600,653,824`, `spill_experts 1664`,
`spill_total 24576`, `ram_experts_mib 38899`, `expert_cache_mib 47359` (46.2 GiB), `expert_slots 17960`,
`expert_slots_primary 4608`, `arena_mib 38899`, `vram_free_mib 1099`.

The full-context KV reserve is one visible difference from §7(b): at
`--max-context 262144 --kv fp16` the engine logs `basalt load: kv cuda0 1241651456 262144`,
`cuda1 2389570560`, `cuda2 1818879744`, `cuda3 1825416960` (7.28 GB in all), versus §7(b)'s ctx-8306
run (`expert_cache_mib 50209` = 49.0 GiB VRAM); the served spec-0 expert cache is `expert_cache_mib
47359` (46.2 GiB). At the 37 GiB RAM budget the complement does not cover the rest of the 63.3 GiB of
experts: **1,664 experts (4.3 GiB) start on SSD** and are read from the pack file during decode. File-read counter (`resident RAM: ... blob reads from the file` /
`expert tiers: ... since the start ... files ... MB read`) and cache hit rate per request:

| after request | blob reads (cumulative) | MB read (cumulative) | cache hit rate |
|---|---:|---:|---:|
| conv r1 | 1,092 | 3,019.2 | 97.8% (387,906 / 396,630) |
| struct r1 | 22,057 | 60,983.5 | 95.6% (2,694,629 / 2,819,700) |
| prose r1 | 23,268 | 64,331.7 | 96.8% (453,116 / 468,000) |
| conv r2 | 24,154 | 66,781.4 | 96.6% (413,462 / 428,220) |
| struct r2 | 33,270 | 91,985.4 | 96.0% (2,707,852 / 2,819,700) |
| prose r2 | 33,741 | 93,287.7 | 97.0% (453,882 / 468,000) |

**This contradicts PACK-COMPARISON's "all keep 63.3 GiB ... fully resident: 0 bytes read from the pack
file while decoding" for the flag set as given** (`--resident-budget-gib 37`): 4.3 GiB is on SSD and
the spec-0 run reads 93.3 GB from the pack file while decoding (the engine's own warning says so at
start). `adapt-swaps 96` (`384 free places for the adaptive swaps`) exchanged 193→4,483 entries
with the VRAM tier over the run, yet the spill persists. (The live server's extra-env has raised the
budget to 44 since PACK-COMPARISON was written; that arm is untested here.)

### (c) Served config, `--spec 0` (raw decode; 12:39:50–12:46:56 UTC)

At `--spec 0` every window is T=1 (`windows == tokens`, `mean_t 1`, `tokens_per_window 1`, `drafted 0`,
`accepted 0`), so ms/window == ms/token; `mix_verify_ms` is the median verify ms at T=1.

| fixture | rep 1 t/s | rep 1 ms/tok | rep 2 t/s | rep 2 ms/tok | mean ± sd t/s | mean ms/tok | tokens r1/r2 | verify median r1/r2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| conv | 57.2529 | 17.4664 | 59.0859 | 16.9245 | 58.1694 ± 1.29618 | 17.195 | 1017 / 1098 | 15.768 / 15.747 |
| struct | 57.0786 | 17.5197 | 59.5980 | 16.7791 | 58.3383 ± 1.78150 | 17.149 | 7230 / 7230 | 16.040 / 15.922 |
| prose | 58.7866 | 17.0107 | 58.7346 | 17.0258 | 58.7606 ± 0.03683 | 17.018 | 1200 / 1200 | 15.793 / 16.079 |

`decode_ms`: conv 17,763.3 / 18,583.1; struct 126,668 / 121,313; prose 20,412.8 / 20,430.9. Finish:
conv/struct `stop` (struct `checksum_ok: true`), prose `length`. JSON summary means ± sd: conv
**58.1694 ± 1.29618**, struct **58.3383 ± 1.78150**, prose **58.7606 ± 0.036826** t/s. Window
capture: one 1-token graph per stage, 31 / 55 / 61 / 65 programmatic dependent launches (212;
§7(b)'s v0.2.0 had 29/55/61/68 = 213), `window up to 2 tokens, 54.0–54.1 MiB of device buffers
(100% VRAM resident: zero-doorbell graph)`.

`--decode-timing` at T=1, all six requests verbatim:

```
# conv r1 (1017 windows)
17.47 ms/window = verify 16.78 (GPU-reach wait 0.00 + per-layer host 0.00 [plan 0.02 actq 0.01 jobs 0.00 CPU 1.50] + stage 0.32) + commit/emit 0.00 + draft 0.51; per layer-window: CPU experts 0.18 (0.18 entries), VRAM hits 7.95, PCIe 0.00
# struct r1 (7230 windows)
17.52 ms/window = verify 16.85 (GPU-reach wait 0.00 + per-layer host 0.00 [plan 0.03 actq 0.01 jobs 0.00 CPU 1.86] + stage 0.04) + commit/emit 0.00 + draft 0.50; per layer-window: CPU experts 0.36 (0.36 entries), VRAM hits 7.76, PCIe 0.00
# prose r1 (1200 windows)
17.01 ms/window = verify 16.19 (GPU-reach wait 0.00 + per-layer host 0.00 [plan 0.03 actq 0.01 jobs 0.00 CPU 1.08] + stage 0.23) + commit/emit 0.00 + draft 0.51; per layer-window: CPU experts 0.26 (0.26 entries), VRAM hits 7.87, PCIe 0.00
# conv r2 (1098 windows)
16.92 ms/window = verify 16.11 (GPU-reach wait 0.00 + per-layer host 0.00 [plan 0.02 actq 0.01 jobs 0.00 CPU 1.10] + stage 0.15) + commit/emit 0.00 + draft 0.50; per layer-window: CPU experts 0.28 (0.28 entries), VRAM hits 7.84, PCIe 0.00
# struct r2 (7230 windows)
16.78 ms/window = verify 16.17 (GPU-reach wait 0.00 + per-layer host 0.00 [plan 0.03 actq 0.01 jobs 0.00 CPU 1.11] + stage 0.09) + commit/emit 0.00 + draft 0.50; per layer-window: CPU experts 0.32 (0.32 entries), VRAM hits 7.80, PCIe 0.00
# prose r2 (1200 windows)
17.03 ms/window = verify 16.28 (GPU-reach wait 0.00 + per-layer host 0.00 [plan 0.02 actq 0.01 jobs 0.00 CPU 0.83] + stage 0.66) + commit/emit 0.00 + draft 0.50; per layer-window: CPU experts 0.25 (0.25 entries), VRAM hits 7.88, PCIe 0.00
```

Range over the six: verify 16.11–16.85, GPU-reach wait 0.00, per-layer host 0.00, plan 0.02–0.03,
actq 0.01, jobs 0.00, CPU 0.83–1.86, stage 0.04–0.66, commit/emit 0.00, draft 0.50–0.51; per
layer-window CPU experts 0.18–0.36 (entries same), VRAM hits 7.76–7.95, PCIe 0.00. The copyable
timing line per fixture (settled rep 2) is in the block above; the per-rep split is: settled verify
16.11–16.28 ms vs §7(b) v0.2.0 split 15.74–16.16, CPU 0.83–1.11 vs 0.45–1.04, stage 0.09–0.66 vs
0.00–0.29, draft 0.50 both, VRAM hits 7.80–7.88 vs 8.05–8.21 — the extra SSD reads are visible as
lower VRAM-hit counts. As in §7(b), there are no `st0..st3` per-stage lines in this build.

### (d) Served config, `--spec 8` sanity (12:46:56–12:49:55 UTC)

| fixture | t/s mean ± sd | rep 1 / rep 2 t/s | tokens/window r1/r2 | mean T r1/r2 | accept % (mean; r1/r2) | ms/window r1/r2 | ms/token (mean) |
|---|---:|---:|---:|---:|---:|---:|---:|
| conv | **101.809 ± 5.56094** | 97.877 / 105.741 | 2.764 / 2.845 | 3.588 / 3.692 | 68.18 (68.00 / 68.37) | 28.06 / 26.68 | 9.82 |
| struct | **184.478 ± 18.8896** | 171.121 / 197.834 | 7.827 / 7.814 | 7.941 / 7.934 | 98.32 (98.36 / 98.27) | 45.68 / 39.47 | 5.42 |
| prose | **86.219 ± 10.2477** | 78.973 / 93.465 | 2.388 / 2.114 | 3.071 / 2.797 | 64.28 (66.83 / 61.74) | 30.09 / 22.45 | 11.60 |

Detail: drafted r1/r2 conv 1125/1138, struct 6414/6415, prose 1040/1022; accepted conv 765/778, struct
6309/6304, prose 695/631; `decode_ms` 12,260.3 / 11,339.0 (conv), 42,250.9 / 36,545.7 (struct),
15,195.1 / 12,839.0 (prose); tokens conv 1200/1199, struct 7230/7230 (`checksum_ok: true`), prose
1200/1200; finish conv length/stop, struct stop, prose length. `verify_ms_by_t` (medians): prose r2
`{1:15.621, 2:17.964, 3:20.329, 4:22.637, 5:25.973, 6:27.378, 7:31.165, 8:33.616}`; struct is 96.9–97.0%
T=8; conv spreads T=1..8. JSON summary means ± sd: conv 101.809 ± 5.56094, struct 184.478 ± 18.8896,
prose 86.219 ± 10.2477 t/s; mean draft lengths 2.626 / 6.931 / 1.923.

Placement at spec 8 is slightly worse than at spec 0 because the drafter takes CUDA0 VRAM: engine.log
`expert cache auto: 11.19 GiB free, 320 MiB reserved (+39 MiB for the draft head, +201 MiB for what
loads after) -> 4130 slots` (vs 4608 at spec 0), `basalt load: kv draft cuda0 570691008 262144`,
`FileExpertSource: RAM budget 37.00 GiB: 14369 of the 42.51 GiB ...`, `experts live in VRAM 45.0 GiB
(71%), peer GPU 0.0 GiB (0%), RAM 12.8 GiB (20%), file (SSD) 5.5 GiB (9%); 63.3 GiB in all`,
`warning: 2142 experts on SSD (5.5 GiB)`; JSON `spill_experts 2142`, `spill_bytes 5,922,235,872`,
`expert_cache_mib 46098`, `expert_slots 17482`, `expert_slots_primary 4130`, `vram_free_mib 311`.
Cumulative file reads: 1,997 / 5,521.3 MB after conv r1 → 24,267 / 67,093.8 MB after prose r2; cache
hit rates 98.3 / 98.1 / 97.5 / 97.4 / 98.4 / 97.8% over the six requests.

`--decode-timing` at spec 8, all six requests verbatim:

```
# conv r1 (437 windows, avg T 3.59)
28.06 ms/window = verify 25.79 (GPU-reach wait 3.50 + per-layer host 1.20 [plan 0.05 actq 0.03 jobs 0.01 CPU 5.60] + stage 0.05) + commit/emit 0.00 + draft 1.62; per layer-window: CPU experts 0.53 (0.62 entries), VRAM hits 35.26, PCIe 0.00
# struct r1 (925 windows, avg T 7.94)
45.68 ms/window = verify 41.46 (GPU-reach wait 5.93 + per-layer host 0.98 [plan 0.07 actq 0.05 jobs 0.02 CPU 10.79] + stage 0.02) + commit/emit 0.00 + draft 3.28; per layer-window: CPU experts 1.40 (1.54 entries), VRAM hits 77.87, PCIe 0.00
# prose r1 (505 windows, avg T 3.07)
30.09 ms/window = verify 27.44 (GPU-reach wait 3.10 + per-layer host 0.91 [plan 0.04 actq 0.02 jobs 0.02 CPU 8.38] + stage 0.48) + commit/emit 0.00 + draft 1.64; per layer-window: CPU experts 0.63 (0.76 entries), VRAM hits 29.95, PCIe 0.00
# conv r2 (425 windows, avg T 3.69)
26.68 ms/window = verify 23.83 (GPU-reach wait 3.44 + per-layer host 1.12 [plan 0.05 actq 0.03 jobs 0.01 CPU 3.97] + stage 0.19) + commit/emit 0.00 + draft 1.77; per layer-window: CPU experts 0.78 (0.96 entries), VRAM hits 35.95, PCIe 0.00
# struct r2 (926 windows, avg T 7.93)
39.47 ms/window = verify 35.65 (GPU-reach wait 6.08 + per-layer host 0.59 [plan 0.06 actq 0.04 jobs 0.02 CPU 4.61] + stage 0.01) + commit/emit 0.00 + draft 3.28; per layer-window: CPU experts 1.18 (1.28 entries), VRAM hits 78.06, PCIe 0.00
# prose r2 (572 windows, avg T 2.80)
22.45 ms/window = verify 20.52 (GPU-reach wait 3.23 + per-layer host 0.45 [plan 0.04 actq 0.02 jobs 0.01 CPU 2.11] + stage 0.08) + commit/emit 0.00 + draft 1.32; per layer-window: CPU experts 0.53 (0.63 entries), VRAM hits 27.34, PCIe 0.00
```

Range over the six: verify 20.52–41.46, GPU-reach wait 3.10–6.08 (at spec 0 this is 0.00), per-layer
host 0.45–1.20, plan 0.04–0.07, actq 0.02–0.05, jobs 0.01–0.02, CPU 2.11–10.79, stage 0.01–0.48,
commit/emit 0.00, draft 1.32–3.28; per layer-window CPU experts 0.53–1.40 (entries 0.62–1.54), VRAM
hits 27.34–78.06, PCIe 0.00. (In v0.5.6's line the bracketed CPU term is not a partition of the
printed per-layer host term; quoted verbatim.)

Against PACK-COMPARISON's published served row **121 / 203 / 102** t/s: warm (rep 2) is **105.74 /
197.83 / 93.47 t/s (−12.6% / −2.5% / −8.4%)**, mean is **101.81 / 184.48 / 86.22 t/s (−15.9% /
−9.1% / −15.5%)**. Against §4's v0.2.0 default-expert-tier spec-8 sanity (104.52 / 161.05 / 102.72
mean), conv is −2.6%, struct +14.5%, prose −16.1% (warm: 105.74 vs 108.73, 197.83 vs 174.14, 93.47 vs
102.42). Acceptance is similar to §4 (68.2 / 98.3 / 64.3% vs 67.6 / 97.1 / 63.4%); the lower prose
and conv throughput sits in ms/window with a nonzero GPU-reach wait and the SSD spill.

### (e) Our control in the same lock hold (before and after basalt)

| control | wall (UTC) | median ms / 64 steps | ms/token | t/s | p10 / p90 ms | loadavg 1-min start→end | outcome |
|---|---|---:|---:|---:|---|---|---|---|
| served1 | 12:38:24–12:39:50 | 1290.687 | **20.167** | 49.59 | 1289.751 / 1292.528 (20.152 / 20.195 ms/tok) | 0.25 → 1.30 | reported |
| served2 | 12:51:45–12:53:02 | 1290.938 | **20.171** | 49.58 | 1290.270 / 1298.260 (20.161 / 20.285 ms/tok) | 1.71 → 1.35 | reported |

Six samples: served1 1293.297, 1290.017, 1291.029, 1289.484, 1291.759, 1290.345 ms; served2 1305.390,
1291.130, 1290.826, 1290.026, 1290.513, 1291.050 ms. Both `outcome=reported`, fingerprint
`13dffb592bcc235b` before = after, `core_stamp ad90ac8fb36ba412`, git for the slot-20 binary/cwd
`head 322da93`, engine `62633f141c02`, host `24e93ce1b613` (binary mtime 2026-12-19 02:54, no source
newer than the binary in slot-20). Peak VRAM 16,657,678,336 B; peak RSS 26.52 GB (c1) / 26.50 GB (c2);
notes: 0 slabs, 0.0 MB moved, exposed 0.0 ms, MoE lap 3.4 ms, whole forward 20.0 ms. They reproduce
§7(a)'s 20.262 ms/token to **−0.47% / −0.45%** (within the 1% control requirement) and §5's 20.298
to −0.63% / −0.65%; the two controls agree to 0.02%.

### (f) Comparison to §3–§7 and the headline update

| basalt run | engine / mechanism | placement (VRAM / RAM / SSD) | spec-0 settled ms/tok (rep 2) | spec-0 mean ms/tok | spec-0 mean t/s |
|---|---|---|---:|---|---:|
| §2 | v0.2.0-14, auto expert tier | 8.5 VRAM + 42.5 peer / 3.1 RAM / 9.2 file | 16.324 / 16.572 / 16.435 | 18.815 / 17.214 / 16.491 | 54.10 / 58.17 / 60.64 |
| §7(b) | v0.2.0-14, forced split 8,20,34 (ctx 8306) | 49.0 VRAM / 14.3 RAM / 0 file | 16.708 / 16.633 / 16.511 | 16.663 / 16.733 / 16.625 | 60.01 / 59.77 / 60.15 |
| **§8(c)** | **v0.5.6-14, served split 9,21,35, cards 0+2,3,1 (ctx 262144)** | **46.2 VRAM / 12.8 RAM / 4.3 file (1664 experts; 93.3 GB read)** | **16.925 / 16.779 / 17.026** | **17.195 / 17.149 / 17.018** | **58.17 / 58.34 / 58.76** |

(rows per fixture are conv / struct / prose; §8(c) settled range 16.78–17.03 ms/token = 58.7–59.6 t/s,
mean-of-settled 16.910 ms = 59.14 t/s.) The served config is **2.4–3.2% slower than §7(b)'s v0.2.0
split 8,20,34** in mean ms/token (settled: +1.3% conv, +0.9% struct, +3.1% prose) and **1.3–3.7%
slower than §2's v0.2.0 expert-tier settled steps** — with the SSD spill (93.3 GB read from the pack
file, hit rate 95.6–97.8%) present in the served run but absent in both v0.2.0 runs. The decode-timing
deltas vs §7(b) are lower VRAM hits (7.80–7.88 vs 8.05–8.21), higher CPU bracket (0.83–1.11 vs
0.45–1.04) and higher stage (0.09–0.66 vs 0.00–0.29); GPU-reach wait stays 0.00, draft 0.50. Spec 8:
served **101.8 / 184.5 / 86.2 mean (105.7 / 197.8 / 93.5 warm)** vs published 121 / 203 / 102; §4's
v0.2.0 expert-tier default was 104.5 / 161.0 / 102.7 mean.

**Gap with the served config as the baseline:** our control 20.167–20.171 ms/token vs basalt served
settled 16.779–17.026 (mean 16.910): **3.14–3.39 ms/token, 1.18–1.20×** (conv 3.244 / 1.192×, struct
3.390 / 1.202×, prose 3.143 / 1.185×; against the means 17.018–17.195: 2.97–3.15 ms, 1.17–1.19×).
This replaces §6–§7's "3.5–3.9 ms/token (1.21–1.24×)" when the comparison is with basalt's served
production layer split: the served config is ~2–3% slower than the old forced split (likely the 4.3 GiB
SSD spill at 37 GiB, but that attribution is not tested here) and our control is 0.45% faster than
session 2's.

**Update sentence for the headline (the basalt production-layer-split raw number):**

> **Measured on this box today (180 W, 4× RTX 5060 Ti; one whole-box lock 12:38:24–12:53:02 UTC;
> installed served bench/engine `/home/gary/opt/basalt/git/bin/basalt-bench` + `basalt`
> `v0.5.6-14-g009e501a`; served `Qwen3.8-FN-NVFP4-DQ8.basalt`): basalt's production layer-split
> config (`--layer-split 9,21,35 --split-device 2,3,1 --resident-budget-gib 37 --short-read 64
> --ple-io direct --kv fp16 --max-context 262144 --adapt-swaps 96 --resident-experts --suffix-draft 8
> --vram-reserve-mib 320 --peer-reserve-mib 320`) at `--spec 0 --seed 42 -r 2` settles at
> 16.78–17.03 ms/token (58.7–59.6 t/s; means 17.02–17.20 ms, 58.2–58.8 t/s; conv 16.925/59.09,
> struct 16.779/59.60, prose 17.026/58.73) — this is **the** production-layer-split raw number
> (not the older v0.2.0 expert-tier 16.32–16.57 ms, nor its forced split 8,20,34 16.51–16.84 ms). Our
> same-session control is 20.167–20.171 ms/token (49.58–49.59 t/s; reproduces 20.262 to 0.45–0.47%), so
> the measured raw gap is **3.14–3.39 ms/token (1.18–1.20×)**. The served `--spec 8` sanity reads
> 101.8 / 184.5 / 86.2 t/s mean (105.7 / 197.8 / 93.5 warm) against PACK-COMPARISON's published
> 121 / 203 / 102 (−12.6% / −2.5% / −8.4% warm). At `--resident-budget-gib 37` this build does not
> keep all 63.3 GiB expert bytes resident: 1,664 experts (4.3 GiB) sit on SSD at spec 0 (2,142 /
> 5.5 GiB at spec 8) and decode reads 93.3 GB (67.1 GB at spec 8) from the pack file, so
> PACK-COMPARISON's "0 bytes read from the pack file while decoding" is not reproduced at 37 GiB.

Caveats to keep on the row: (a) the served config is the task/PACK-COMPARISON flag set; the live
`basalt-ctl` in `/home/gary/opt/basalt` currently runs `BASALT_RESIDENT_GIB=44` (clamped 43.53),
`BASALT_ADAPT_SWAPS=32`, prompt-cache 4, plus `--expert-profile-save
/home/gary/opt/basalt/models/expert-profile.txt` (which loads that learned profile when present) —
those knobs were not in the served flag set measured here, and `extra-env` post-dates
PACK-COMPARISON.md by 11 hours; a 44 GiB (and/or learned-profile) spec-8 arm is the next measurement
to explain the 121/203/102 gap. (b) The `git/bin/basalt` binary reports `009e501afc-dirty`: the
dirty diff is `--prefill-profile` + prefill instrumentation only. (c) No `st0..st3` per-stage lines
in this build either (would need branch `pp4` commit `37c3163d`), so of the spec-0 split only
verify 16.11–16.85 + draft 0.50 is itemised; the rest of verify (≈15.5–16.8 ms across the six,
16.0–16.2 settled) is the four stages' GPU work.
(d) As in §7, comparing a captured 1-token graph per stage against our engine is a throughput
comparison at spec 0, not a like-for-like launch-count comparison.

## 9. Follow-ups / open

- The pp4 per-stage line would require a build from branch `pp4` (commit `37c3163d`; not
  `/home/gary/opt/basalt/bin` and not `git/bin`); not built/run here (never write under
  `/home/gary/opt/basalt`). The served v0.5.6 build has no `st0..st3` line either.
- The served config is now measured in §8 (`v0.5.6-14-g009e501a`, spec 0 16.78–17.03 ms/token settled,
  spec 8 101.8/184.5/86.2 mean). Open: at `--resident-budget-gib 37` the build spills 4.3 GiB (spec 0)
  / 5.5 GiB (spec 8) to SSD and reads 93.3 / 67.1 GB from the pack file; test the live server's
  `BASALT_RESIDENT_GIB=44` (clamped 43.53) and/or `--expert-profile
  /home/gary/opt/basalt/models/expert-profile.txt` (read-only) to see if the spill and the published
  121/203/102 are restored.
- `/home/gary/opt/basalt/bin/basalt-bench` (engine v0.2.0-14-gebe016fc30) cannot run the served flag
  set: it rejects `--split-device` (`unknown argument: --split-device`). Only the `git/bin` pair can.

## 10. Logs (paths, sizes; total 3.5 MB)

`/home/gary/dev/inferno/.agents/worktrees/slot-19/.agents/tasks/w13-bmeas-logs/`
- `basalt-spec0.json` (4.5 KB), `basalt-spec0.stderr` (978 B), `basalt-spec0/engine.log` (46 KB), `basalt-spec0/draft.log` (651 KB)
- `basalt-spec8.json` (5.7 KB), `basalt-spec8.stderr` (1.0 KB), `basalt-spec8/engine.log` (48 KB), `basalt-spec8/draft.log` (314 KB)
- `basalt-split0.json` (4.5 KB), `basalt-split0.stderr` (1.5 KB), `basalt-split0/engine.log` (54 KB), `basalt-split0/draft.log` (645 KB)
- `basalt-served-spec0.json` (5.2 KB), `basalt-served-spec0.stderr` (1.3 KB), `basalt-served-spec0/engine.log` (28 KB), `basalt-served-spec0/draft.log` (645 KB)
- `basalt-served-spec8.json` (6.3 KB), `basalt-served-spec8.stderr` (1.0 KB), `basalt-served-spec8/engine.log` (28 KB), `basalt-served-spec8/draft.log` (315 KB)
- `ours-control1.log.gz` (147 KB), `ours-control2.log.gz` (143 KB, voided), `ours-control-post-slot20.log.gz` (145 KB), `ours-control-served1.log.gz` (135 KB, reported), `ours-control-served2.log.gz` (133 KB, reported); ledger snapshots `.agents/perf/ledger.jsonl`, `ours-control-post-slot20.ledger.jsonl`, `ours-control-served1.ledger.jsonl`, `ours-control-served2.ledger.jsonl`
- session environment snapshots in `/tmp/w13bmeas-session.out`, `/tmp/w13bmeas-session2.out`, `/tmp/w13bmeas2-session.out`; scripts `/tmp/w13bmeas-session.sh`, `/tmp/w13bmeas-session2.sh`, `/tmp/w13bmeas2-session.sh`; pre-run prediction `/tmp/w13bmeas2-prediction.md`

