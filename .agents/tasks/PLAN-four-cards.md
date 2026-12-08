# PLAN — four cards, zero-copy experts, TP4 dense (base `3e68c51`, 2026-12-08)

**Audience: a fresh context with no memory of the session that wrote this.** Everything below is
measured on this box; nothing is projected unless it says so. Read `plan-to-2000.md` for the audit
trail of how each number was obtained and which hypotheses died on the way.

## Mission

Serve Qwen3.8-Flash-Next-NVFP4 (48 layers, 512 experts/layer, top-10, hidden 2,560) faster than
basalt **on this box**, without losing quality.

**Done means:** `perfbench` forward wall below **435 µs/token (2,298 t/s)** at a pinned 16,384-token
chunk, with `qualitygate --chunks 100` **≤ 0.05568 KLD**, and `tools/gate.sh` green (`tier FULL`).

## Where we are (`3e68c51`, measured)

| | ms/4,096 tokens | µs/token | t/s |
|---|---:|---:|---:|
| wall | 9,566.0 | **2,335** | **428** |
| audited kernels | 5,474.6 | 1,337 | |
| fetch gate | | 1,353 | |
| route readback (absorbed) | | 680 | |
| attention/GDN block | | 254 | |
| products chain (silu→down→scatter) | | 29 | |

Quality **KLD 0.05462** against basalt's 0.05568 bar, top-1 92.26 % (tie), `tier FULL` exit 0.

**Two independent instruments, 1 % apart**, say the wall is the expert fetch:
`INFERNO_FETCH_AUDIT=1` → `14,704 moves in 1,496 batches … 40.5 GB per forward at 6.79 GB/s`,
**4.86 s of a 9.56 s chunk**, `exposed 2.40 s`; the host-clock phase bracket → fetch gate
1,353 = bounce-slot wait 884 + assembly 441 + issue 13.

## The floor, and why every number above is a one-card number

| | µs/token | |
|---|---:|---|
| compute, 4.78 GFLOP at 72 TFLOP/s (4 cards) | 66 | expert 3.78 + dense 1.0 |
| wire at a 16k chunk, 4.16 MB/token over 4 links | 153 | 6.79 GB/s each |
| **floor** | **219** | **4,562 t/s** |
| basalt, measured on this box | 435 | 2,298 t/s = 50 % of floor |
| **us** | **2,335** | **10.7× the floor** |

Kernels 1,337 and fetch 1,353 are both **single-card** numbers. The second, third and fourth card
are idle for compute, and three of them are idle for weight traffic too.

Expert bytes per token as the chunk grows (512 experts, top-10, 2.77 MB a slab):

| chunk | experts/layer hit | GB/chunk | MB/token |
|---:|---:|---:|---:|
| 4,096 | 306 | 40.7 | 9.93 |
| 16,384 | 512 | 68.1 | 4.16 |
| 65,536 | 512 | 68.1 | 1.04 |

## What already exists in the tree (do not rebuild these)

- **`placement.DenseMode{ .replica, .expert_parallel, .tensor_parallel }`** — the state grid's test
  sweeps all three at every context ("the state grid holds at every context"), and
  `weights/shard.zig` already assigns `lm_head`/`linear_attn` → `.tensor_parallel` and
  `expert` → `.expert_parallel`. **The forward loads `.replica` today**; the other two are
  reservation-and-sharding-complete, forward-empty. This is the machinery the plan uses.
- `expert_parallel`'s own comment: *"dense replicated, experts computed by their owner and exchanged
  by expert id"*.
- Grouped MoE launches + device pointer tables (`moe_grouped_tables`, `GroupedBatch.table_index`).
- Fetch transport behind a flag (`ExpertTier.transport`, `.copy_engine` default, `.sm_kernel`).
- Pinned-host mapping for cold slabs: **24,096 of 24,576 slabs are already read from DRAM**.

## The plan

### Phase 0 — three measurements, no code (gate for everything after)

1. **Zero-copy read bandwidth per card**, at the expert access pattern: read a 2.77 MB slab from a
   pinned host mapping *inside a kernel*, versus the 6.79 GB/s staged copy. Also at 410 KiB and
   205 KiB. **Decides Phase 2**: if in-place reads are ≪6.79 GB/s, expert-parallel streaming is a
   mirage and the wire must be attacked by residency instead.
2. **PLE's real footprint and the cost of reading it from disk.** Basalt runs `--ple-io dir`. Ours:
   `loaded: PLE layer 1 open: 16 heads, 2,500,012 rows per shard, 128 shards` — measure what it
   costs per token, and what it holds resident. **Decides Phase 3** (PLE must leave VRAM to make a
   16k chunk fit).
3. **The arena breakdown per rank** — `loaded:` prints arena 9.7 GiB (state 3.24 + forward 3.1 + kv
   + dense) and a 4.9 GiB fetch pool. Forward arena is **892,928 B/token**; a 16,384-token chunk
   needs **14.6 GB**. **Decides whether Phase 3 is arena tiling, PLE eviction, or both.**

Run each with the box idle and quote the command. Nothing is committed from Phase 0 except the
numbers.

### Phase 1 — TP4 dense (biggest contained multiplier, ~4× on 715 µs/token)

Move `linear_attn`, `lm_head` and the dense projections to `.tensor_parallel`: each rank owns a K/N
shard, output all-reduced per layer. Today those families are 715 µs/token on one card
(block 254 + hyper 215 + dense 110 + gdn 136).
**Gate:** the per-tensor oracle suites (`kernels.attention.`, `kernels.gdn.`, `kernels.gemv.`),
bit-identity or a stated all-reduce bound, `real_decode`'s chunk-vs-step invariance, then the wall.
**Expected:** −400 to −550 µs/token.

### Phase 2 — expert-parallel experts (the 58 % term, and 4× on it)

Each rank owns ¼ of the tier, reads it **zero-copy from its own DRAM over its own link**, computes
locally, exchanges by expert id. This is `DenseMode.expert_parallel` realised.
**Do not build a dispatcher until Phase 0.1 says in-place reads are fast.** Then: the spike's price
list (per batch: dispatch in 410 KiB, combine out 205 KiB, **combine 348 µs/batch — the risk**) and
the measured ledger: wire 40.5 GB → 11.4 GB per forward, wall 601–694 t/s pessimistic 492.
**Gate:** expert oracle bit-identity, `real_layers` (its routed tolerance is 2e-3 with the reason in
the comment), then the wall.
**Expected:** wire −700 to −900 µs/token and compute ÷4 on the expert term.

### Phase 3 — chunk 16,384

Only after PLE is off VRAM and the copy-pool is gone (both free the 14.6 GB a 16k arena needs).
9.93 → **4.16 MB/token** of expert reads, and every per-chunk fixed cost divides by four.
**Gate:** a 16,384-token chunk loads and forwards correctly, then the wall **at equal tokens**
(compare per token, not per chunk).

### Phase 4 — kernel efficiency (co-equal, not filler)

| family | now | ceiling measured on this card |
|---|---|---|
| expert dequant tile | 10.4 TF | 18.1 bf16 (block-64 and 256-thread both measured **neutral**) |
| `ew_hyper_mma_bf16` | 5.8 TF of `mma` | 18.1; pipelining declined (tile_k 32 substrate costs 11.6 % for 6.7 %) |
| `gdn_prefill` | 0.93 TF = 3.9 % of FFMA | stage E is 1.50× but broke the state invariant at 1.06e-6 vs 5.65e-7 — needs a 2-term split |
| dense staged | 10.4 TF | 18.1 |

**Gate:** each family's own oracle; anything that changes an activation operand owes a 100-chunk
KLD arm.

## Rules of engagement (each earned tonight)

1. **One engine process on the box at a time.** The engine shards across all four cards and refuses
   a restricted `CUDA_VISIBLE_DEVICES`.
2. **No builds, tests or benches while a wall runs** — `perfbench` fingerprints the host and voids
   the run on `load_average.five`.
3. **Walls run in the foreground**: `WALL_TREE=<tree> /tmp/wallrun.sh <name> [ENV=…]` returns the
   median or the failure. Never sleep or poll; `tail --pid=<pid> -f /dev/null` to await a detached
   process.
4. **Quote every number with tree, flags, chunk, samples.** A default and an arm are different
   products — `66b5210` claimed "default on" while the switch defaulted off, and the wall was 343,
   not 393.
5. **A near miss is not a pass.** The bar is 0.05568; we sit at 0.05462; `issue-148` records the
   int8 `Q8_1` arm as **rejected** at 0.05577 with the grid-floor proof so nobody re-derives it.
6. **Diagnostics are deleted before the next commit.** The stale-route probe panics in the first
   forward (the plan consumes the route in the same function that downloads it) — nothing measured
   on a probe may be quoted as a performance result.
7. **Gate before commit**: `env -u INFERNO_MODEL_DIR -u INFERNO_SHARD_LOAD tools/gpu-lock.sh bash -c
   'unset INFERNO_GPU_WAIT; tools/gate.sh'` must print `== gate passed (tier FULL)`. Passing
   `INFERNO_SHARD_LOAD=1` makes `real_quality` refuse by design (its trace rows are Hub-fetched and
   absent); that is not a regression.

## Closed doors — do not re-derive these

| hypothesised lever | measurement that killed it |
|---|---|
| device-side dispatch / host reordering of the route readback | **106:1 absorbed**: +234 µs/token injected at the readback → +2.2 µs/token of wall |
| pipelining the expert fetch | **1.02×**: the wire is 17.9× the batch's compute, nothing to hide it under |
| launch count | 16,384 launches deleted for **0.2 %** — that family was overlapped |
| expert block 32 → 64 rows | **neutral** (+0.11 %, inside p10/p90); not dequantisation-bound |
| expert block 128 threads → 256 | **neutral** (−0.10 %); not occupancy-bound |
| hoisting `moe_scatter_rows` | **impossible**: `moe_down_out` is per-batch reused and unoffset, so a post-loop launch scatters only the last batch |
| persistent MoE kernel | **0.5 µs/token** against a 546 µs/token fill problem |
| int8 `Q8_1` expert arm | KLD **0.05577**, and 16 is the floor of the grid (`m8n8k16` sums 16 products into one int32 accumulator) |
| hyper pipeline (`tile_k` 32) | both halves earn 3.3–3.4 % but the substrate costs 11.6 % |

## Pre-existing reds, not ours

`bench/hw-probe.json` is absent, so the bandwidth gate prints `SKIP` and `inferno-probe` itself
aborts in `bench/stability.zig:131`. `real_logits`' byte count and golden bits were fixed tonight
(`5bb2ebd`, `3a16890`).
