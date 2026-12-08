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

## PHASE 0 RESULTS (2026-12-08, measured — this section supersedes the phase order below it)

Harnesses: `/tmp/p0/zerocopy.cu`, `/tmp/p0/registered.cu` (nvcc 13.2, `-arch=sm_120`).

**0.1 — in-place reads cost the same as copying.** A kernel reading a mapped-pinned host buffer
in place: **6.68 GB/s** at a 2.77 MB slab, 6.53 at 410 KiB, 6.37 at 205 KiB, against **7.21 GB/s**
for the `cudaMemcpyAsync` H2D path — **0.91–0.93×**, i.e. the same link. 64 blocks and 1,024 blocks
give identical bandwidth, so it is link-bound, not latency-bound. The link is **Gen 4 ×4** (7.88 GB/s
theoretical) on all four cards and we sustain **91 %** of it. The engine's own copies already reach
**8.33 GB/s** (`40.5 GB / 4.86 s` fetch span), so **use 8.33 as the link rate**, not the microbench.

**0.1b — `cudaHostRegister` REFUSES a file-backed mapping** (`invalid argument`). So the checkpoint
mapping can never be read in place: in-place reads must come from **anonymous pinned memory**, i.e.
a **pinned-RAM expert cache** filled from the mapping once and reused across forwards — exactly
basalt's expert tier. The page cache cannot be the read path for the device.

**0.2 — PLE is already mapped, never resident** (`loaded.zig:2463`, "the table is mapped, never
read"). The operator's requirement already holds; the only PLE cost is its arena block,
**184,320 B/token**.

**0.3 — chunk 16,384 REFUSES at load**: `load: the checkpoint does not fit: vram_below_resident_set`.
The forward arena is **1,077,248 B/token** (892,928 + the PLE block) = **16.44 GiB at 16,384**
against 16.5 GB per rank in total. To fit, the arena must reach **≤ 630,628 B/token — a 1.7× cut**.
The levers, sized from `bytesOf` with the real dims (hidden 2,560, moe-intermediate 640, 512 experts,
top-10, conv_dim 8,192, value_dim 6,144):

| lever | B/token | how |
|---|---:|---|
| slot-scoped MoE (`gate_up` 51.3k, `act` 25.7k, `down_out` 102.6k, frags, `expert_out`) | **199–281 k** | tile the gather phase over token tiles — they are per-slot, not per-chunk |
| PLE block | **184 k** | tile the same way |
| GDN family (chunk-wide f32: `gdn_qkv` 32.8k, `gdn_value`, `gdn_z`, `gdn_normed_f32`…) | **168 k** | bf16 where the oracle holds, and tile |
| attention family (chunk-wide f32: `attn_query/gate/out/out_f32/gated`) | **98 k** | bf16 halves it |
| stream family (`stream_in/out/mixed` f32) | 36 k | not reducible (residuals) |

Tiling the MoE gather and the PLE block at a 2,048-token tile removes ~407 k B/token; bf16 on the
GDN value buffers and the attention family removes ~86 k → **~584 k B/token, under the 630,628
gate.** That is Phase 1's work.

**0.4 — the consequence that reorders everything.** At 8.33 GB/s the **link alone** costs
**1,193 µs/token** at a 4,096 chunk (40.7 GB) and **499 µs/token** at 16,384 (68.1 GB). Today the
wall is 2,335 with the fetch 4.86 s of 9.56 s. **No amount of overlap fixes a 4k chunk: the wire is
already 51 % of the wall before any compute.** A 16,384 chunk is the single largest lever available
and it costs arena bytes, not new machinery.

### The order is therefore

| phase | what | why now |
|---|---|---|
| **1** | **arena slimming -> chunk 16,384** (tile the MoE gather + PLE block; bf16 the GDN/attention chunk-wide buffers) | the keystone: 1,193 -> 499 µs/token of wire, and every per-chunk cost divides by 4 |
| **2** | **pinned-RAM expert cache + in-place reads** (no bounce, no assembly-per-forward, no VRAM staging) | kills the 884 µs/token bounce wait and 441 of assembly, and lets the link overlap compute |
| **3** | **expert-parallel across ranks** | four links instead of one: 499 -> ~125 µs/token, and 4× the expert compute |
| **4** | **TP4 dense** | ~4× on the block/attention term |
| **5** | kernel efficiency (expert tile 10.4->18 TF, hyper 5.8->12, gdn 0.93->4) | the last 3× |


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
