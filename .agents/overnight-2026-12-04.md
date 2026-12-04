# Overnight 2026-12-04 — plan of attack

**Where the night starts (all measured, stage 67, main `9eb9756`):**

```
75.7 ms/token = 42.27 kernels + 17.3 fetch exposed + ~16 host work the device does not cover
                                                             └── 13.4 ms = the tier's host-side assembly
```

Two things are *not* on this list because the measurement removed them: the per-layer route readback (a wait **inside** the device span; sync < span on 47 of 48
layers) and MTP as a free multiplier (a draft pass is 867 MB, 73 % of it the second `lm_head` read, ceiling 1.27×).

## The queue, in order, re-ranked after every result

| # | lane | target | why now | acceptance |
|---|---|---|---|---|
| **1** | **BW** | fix `INFERNO_KERNEL_AUDIT_HOST`, then cut the **13.4 ms tier assembly** | the 16 ms is currently **inferred** (`75.7 − 42.27 − 17.3`), and it is the largest exposed term graphs cannot touch | the 16 ms **measured directly**; the assembly term reduced with a **wall** number from a clean run; ids exact; gate |
| 2 | **BX** | **CUDA graph capture of the inter-readback segment** | the skill ranks decode graphs **first** (2x c1 on three other engines) and we have **never captured one**. It was demoted to #4 earlier tonight on an *inference* — "launch issue is only a few ms" — which is the same unmeasured reasoning that produced the readback error. 2,382 launches/token at even 2 us each is ~5 ms of the 16 ms host term | a captured segment with a **wall** number from a clean run, **and** graph-vs-eager **bit-identical ids and logits** — a graph that changes an answer is worse than no graph |
| 3 | BX2 | **the 17.3 ms exposed fetch** | third-largest now, and the single-card half of EP=4's win | exposed fetch down with wall evidence, or a measured reason it cannot be overlapped at batch 1 |
| 4 | BY | **MTP §7 M2** (adjacent-token route union) | decides the break-even α for MTP *arithmetically*, one decode run, no new bindings | a measured union distribution → the break-even α, and a go/no-go against `M(α̂) × base ≥ 150` |
| 5 | BZ | 262,144 (I-042 layer-sharded KV) | "make it big"; blocked on ~1.03 GB at 262k | a load at 262,144, or a named refusal with the byte shortfall |

Rungs 1–3 are the *fast* half; 5 is the *big* half. **Do not start 5 before 1–3 report** — it is the most expensive and the least measured.

## Standing rules for every lane tonight (all earned, most of them the hard way)

1. **One measuring lane at a time. Nothing else on the box.** Not a gate, not a build, not an analysis lane. Tonight two clean runs were **voided** by a sibling
   analysis lane moving the 1-minute load average by 0.58 and 0.79 against the harness's **0.5** tolerance. If a lane is measuring, every other lane is idle.
2. **A measurement starts only when load average < ~1.5** — check it, do not sleep a fixed time and hope.
3. **A voided run is reported, not quoted.** The fingerprint guard exists because a run measured in a changed environment is not evidence.
4. **Every wall number carries its id list count + FNV-1a-64 hash**, and **both sides of any rate state their scope** (per rank vs aggregate; resident vs per
   token — that distinction has now produced three wrong numbers in this project).
5. **A delta under ~10 ms is not evidence.** Nulls are reported as nulls.
6. **An instrument that perturbs what it measures is a trap.** `INFERNO_KERNEL_AUDIT_HOST=1` costs ~200 % CPU, so a run with it on is **attribution only** —
   never a wall number.
7. `tools/gate.sh --fast` (1.5 s) while iterating; the **full gate** (≈300 s) once at the end, **foreground**, with the box otherwise idle.
8. **Verification runs in RELEASE**; the core is ReleaseSafe in every profile.
9. `perfbench` refuses a stale binary (exit 2); pass `--vram-cap-gib 15.9` rather than being killed.
10. **Do not commit.** Preserve the patch to `/tmp/lane<XX>-<topic>.patch` and report. The orchestrator commits.
11. **90-minute budget.** If short: the measurement plus a named reason beats an untested change.
12. `INFERNO_MODEL_DIR=$HOME/models/qwen38-flash-next-nvfp4`, `INFERNO_SHARD_LOAD=1` for the real suite.

## Stop conditions

- **Three consecutive nulls on the same term** → stop attacking it and write the reason, the way stage 51 and I-096 ended.
- **A gate failure not caused by the lane's diff** → report it, do not chase it (I-041's shard flake is known: signal 6 at `c.free`, ~1 run in 3).
- **Any `driver_out_of_memory`** → check `CUDA_VISIBLE_DEVICES` and co-tenancy before suspecting code (10 false failures once came from exactly this).
- **Disk**: >10 % free change or a build tree over 90 GB → stop and report.

## What I expect to be true in the morning

Best case: the 16 ms is **measured** (not inferred) and the 13.4 ms assembly is halved, which is **~7 ms of a 75.7 ms step** — about **8 tok/s → 14.6 tok/s**.
Second lane takes the exposed fetch down and the two together are the difference between "kernel work is done and nothing moved" and "the step finally got
shorter". MTP's go/no-go is decided on arithmetic rather than hope.

Worst case: both are nulls and the record says the step is device-bound at 42 ms with 33 ms of fetch+host that no single-card change reaches — which is exactly
the case for EP=4 (I-097) and for the long-context work, and worth knowing before spending a night on it.
