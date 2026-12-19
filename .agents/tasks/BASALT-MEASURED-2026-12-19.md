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

## 8. Follow-ups / open

- The pp4 per-stage line would require a build from branch `pp4` (commit `37c3163d`; not
  `/home/gary/opt/basalt/bin` and not `git/bin`); not built/run here (never write under
  `/home/gary/opt/basalt`).
- The served `--layer-split 9,21,35 --split-device 2,3,1 --resident-budget-gib 37` config and the
  newer `/home/gary/opt/basalt/git/bin/basalt` (v0.5.6-14-g009e501a) were not measured; this lane
  measured the binary the task named (`/home/gary/opt/basalt/bin/basalt-bench`, engine
  `v0.2.0-14-gebe016fc30`).

## 9. Logs (paths, sizes; total 2.2 MB)

`/home/gary/dev/inferno/.agents/worktrees/slot-19/.agents/tasks/w13-bmeas-logs/`
- `basalt-spec0.json` (4.5 KB), `basalt-spec0.stderr` (978 B), `basalt-spec0/engine.log` (46 KB), `basalt-spec0/draft.log` (651 KB)
- `basalt-spec8.json` (5.7 KB), `basalt-spec8.stderr` (1.0 KB), `basalt-spec8/engine.log` (48 KB), `basalt-spec8/draft.log` (314 KB)
- `basalt-split0.json` (4.5 KB), `basalt-split0.stderr` (1.5 KB), `basalt-split0/engine.log` (54 KB), `basalt-split0/draft.log` (645 KB)
- `ours-control1.log.gz` (147 KB), `ours-control2.log.gz` (143 KB, voided), `ours-control-post-slot20.log.gz` (145 KB); ledger snapshots `.agents/perf/ledger.jsonl` and `ours-control-post-slot20.ledger.jsonl`
- session environment snapshots in `/tmp/w13bmeas-session.out` and `/tmp/w13bmeas-session2.out`; scripts `/tmp/w13bmeas-session.sh`, `/tmp/w13bmeas-session2.sh`

