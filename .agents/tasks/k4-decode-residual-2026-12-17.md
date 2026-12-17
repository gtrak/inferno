# K4 — decode residual kernel families: measured, one swing landed (`moe_dense_f32_gemm_row`, 3.37x)

Lane slot-15, 2026-12-17, tree `8eb0b97` (main HEAD) → commit `d93e34e`. Scope: the decode
(`tokens == 1`) residual families of the 1-token kernel audit, excluding the three sibling
families (routed NVFP4 GEMV, dense Q8 GEMV, hyper up/down/norm/inject).

| | ms/token | t/s |
|---|---:|---:|
| control, recorded on `0a22768` (`DECODE-CAMPAIGN-2026-12-17.md`) | 32.503 | 30.77 |
| **this tree** (`--scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1`, burst median **2,017.904 ms**, p10 2,015.540 / p90 2,020.665) | **31.530** | **31.72** |

Δ **−0.973 ms/token (−3.0 %)**, +0.95 t/s. Per rank: r0 **8.211** (was 8.52), r1 **14.986**
(15.55), r2 **20.808** (21.57), r3 **27.722** (28.72); stage increments −0.31 / −0.27 / −0.22 /
−0.24 ms. 0 cold fetches/token on every timed sample.

Gates: prefill digest **`0fbd2d6b82aea526`** twice, 0 of 248,320 logits differ
(`INFERNO_SHARD_LOAD=1 INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test
real_determinism -- --nocapture`); `zig build test-moe` prints `dense_f32_row … byte-identical to
the fused tile` at all four decode shapes (512×2560, 640×2560, 2560×640, 160×2560); `tools/lane-gate.sh`
**passed (fast)**. The 64-step argmax sequence follows from the kernel being byte-identical, not
from a separate argmax harness (this repo has none on the layer-split path) — the byte comparison
is the stronger statement.

---

## 1. The audit on this tree, and what it can and cannot attribute

`INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1 INFERNO_KERNEL_AUDIT_SKIP=4` on
`perfbench --scenario decode`, rank 0, **475 launches, 9.53-9.62 ms sampled of an 8.52 ms stage**.
The family table reproduces the campaign's numbers, and the **shape table plus the per-launch
order table** are what the campaign table did not have:

| family | launches | shape | ms | each |
|---|---:|---|---:|---:|
| `moe_dense_f32_gemm_row` (**decode router GEMM**) | 14 | grid 16×1 block 32 | **0.485** | 34.7 µs |
| `moe_silu_mul` | 28 | grid 3 / 25, block 256 | 0.294 / 0.046 | 21.0 / 3.3 µs |
| `gdn_decode` | 11 | grid 48 block 1024 | 0.311 | 28.2 µs |
| `indexer_project` | 3 | grid 1×5 block 128 | 0.193 | 64.2 µs |
| `ple_project_bf16` | 2 | grid 1280 / 320 block 256 | 0.149 | 117.9 / 30.8 µs |
| `model_moe_combine` | 14 | grid 1 block 256 | 0.144 | 10.3 µs |
| `moe_convert_f32_rows` | 37 | grid 1 / 10 | 0.144 | 3.7-4.2 µs |
| `gemv_bf16_rows` (GDN 48-wide b/a) | 11 | grid 3 block 256 | 0.109 | 9.9 µs |
| `moe_router_topk` | 14 | grid 1 block 128 | 0.108 | 7.8 µs |
| `model_cast_f32_bf16` | 23 | grid 2-24 | 0.072 | 3.1-3.7 µs |
| `attn_prefill` (**decode** indexed attention) | 3 | grid 6 block 128 | 0.062 | 20.8 µs |
| `model_record_finite` (guard) | 14 | grid 40 block 256 | 0.051 | 3.7 µs |

**The instrument's floor and one artifact, both needed to read that table.** Every tiny kernel sits
at 3.6-3.7 µs; the stage's own wall with the audit off is 8.52 ms against 9.53 ms of sampled device
time over 475 launches, i.e. the event pair costs ~2 µs a launch. And **`moe_silu_mul` grid 3 is
27 µs on layers 1-13 and 3.1 µs on layer 0** — the same kernel, the same three blocks, a 640-element
job. The difference is not the kernel: after the per-layer `route_ids` D2H wait the device queue has
drained, so the launches the host issues next (shared-expert `silu_mul`, then the shared down GEMV)
are bracketed across the host's own issue latency. The 0.294 ms the family table charges to
`moe_silu_mul` is therefore mostly **not** kernel time, and the residual family's real share of the
rank-0 stage is smaller than the 26.4 % the table states. Anything priced off a launch whose
bracket follows a host sync is priced at the host, not at the device.

## 2. Achieved bandwidth of the families that are really on the device

Bytes are the weights + activation one launch must move; the floor is that ÷ the measured 427-448 GB/s.

| family | bytes/launch | engine µs | achieved | vs floor | verdict |
|---|---:|---:|---:|---:|---|
| `ple_project_bf16` (10240×2560 bf16) | 52.4 MB | 117.9 | **444 GB/s** | 1.00x | **at the floor**, nothing to get |
| `ple_project_bf16` (2560×2560) | 13.1 MB | 30.8 | **423 GB/s** | 1.00x | at the floor |
| `moe_dense_f32_gemm_row` (512×2560 bf16) | 2.62 MB | 34.7 | **76 GB/s** | **6x off** | **the swing** (§3) |
| `indexer_project` (640×2560 bf16) | 3.30 MB | 64.2 | **51 GB/s** | **8x off** | same disease, priced §5 |
| `model_moe_combine` (10×2560 f32 + shared) | 135 KB | 10.3 | 13 GB/s | — | one block, 256 threads for 2,560 columns |
| `gdn_decode` (48 heads × 128×128 f32 state r+w) | 6.3 MB | 28.2 | 223 GB/s | 1.5x off *given its grid* | 48 blocks on 36 SMs is a 1.5x wave imbalance by construction |
| `moe_router_topk` (512 logits) | 2 KB | 7.8 | — | — | serial sum (index order) + 10 selection passes |

`gdn_decode` cannot be fixed by occupancy without reassociating: the state is 64 KiB in shared so
one block a head, the block count is the 48 value heads, and the gated norm that closes the kernel
sums over those 128 value columns — a second block per head would break the norm's reduction order.
48 blocks on 36 SMs is 1.5x the parallel time whatever the block does, so its remaining leaf is
~1.3x (≈ −7 µs a launch, −0.08 ms on rank 0).

## 3. The swing: the decode router GEMM is latency-bound, and hoisting is not the fix

`tools/bench/router_row_shape.cu` (new, `#include`s `moe.cu`) times the kernel in the engine's own
regime — **48 weight copies rotated** so each launch reads a 2.62 MB copy untouched for 48 launches
(the layer's own ~118 MB of other reads evicts it from L2). Whole-box lock, 200 iterations:

| arm | µs | GB/s | vs cold ship |
|---|---:|---:|---:|
| ship, warm (same weight every launch) | 16.84 | 156 | — |
| **ship, cold** (the engine's regime; the audit says 34.4) | **31.68** | 83 | 1.00x |
| `hoist32` — 32 `uint4` a lane, 10 trips instead of 20 | 32.66 | 81 | **0.97x** |
| **staged 8 cols × 128 thr × chunk 512 × 2 stages** | **9.41** | **280** | **3.37x** |
| staged 8×128×512×4 | 10.75 | 245 | 2.95x |
| staged 16×128×256×4 | 10.05 | 262 | 3.15x |
| staged 32×128×128×4 | 11.52 | 228 | 2.75x |

All arms' digests identical. **The prediction written before the bench** (hoist32 ~20 µs, staged
~8 µs) was half right: hoisting more loads per lane buys nothing, so the exposed term was never the
trip count — it is that the whole shape is 16 warps (one a column) with nothing else resident. The
staged block widens the *block* without touching a column's chain: 8 columns, 128 threads streaming
those rows into shared with `cp.async`, one thread per column accumulating the previous chunk, the
identical `acc += a[k] * w` in ascending `k`. Two stages beat four and 8 columns beat 16 and 32
because the chain is 2,560 dependent FFMA (~3.4 µs at the 3.015 GHz this box reports) and the copy
wants a chunk that costs about as long as it does.

Landed as `moe_dense_f32_gemm_row_staged` (`core/src/kernels/moe.cu`) and launched by
`launchDenseF32Row` (`core/src/kernels/moe.zig`); the plain one-column-a-thread kernel stays in the
cubin as the form the arithmetic is stated against. **Bit-identity is tested, not argued**:
`zig build test-moe` → `dense_f32_row 512/640/2560/160 columns … byte-identical to the fused tile`.

Wall effect: −0.31 ms on rank 0 (the audit's 14 launches × 22 µs = 0.31 ms, i.e. the bench's 3.37x
transferred 1:1), and −0.97 ms/token over the step because every rank carries the same family.

## 4. What the residual is worth after this, and the order the prices put it in

Per 48 layers (rank-0's audit × 48/14 for the 14-layer families; × 48/12 or 48/36 where the launch
count says so), in ms/token:

| item | ms/token | leaf | price |
|---|---:|---|---:|
| `indexer_project` decode (12 indexed layers) | **0.77** | 51 GB/s, 640 threads, 20 warps on 36 SMs; the staged body applies verbatim (bf16 × bf16, same octet expression) | **~0.4-0.5** |
| `moe_dense_f32_gemm_row` residual | 0.15 | 9.41 µs against a 5.9 µs byte floor / 3.4 µs chain floor | 0.05 |
| `gdn_decode` (36 layers) | 1.00 | 1.5x wave imbalance, 1.3x leaf | 0.23 |
| `model_moe_combine` (48 layers) | 0.49 | grid 1 for 2,560 columns; a column split is bit-identical (the gate dot is re-computed identically per block, or a second kernel does it) | 0.25 |
| `gemv_bf16_rows` GDN 48-wide b/a (36) | 0.36 | 25 GB/s at grid 3 | 0.2 |
| `moe_router_topk` (48) | 0.37 | serial index-order sum + 10 selection passes over 512 | 0.15 |
| `attn_prefill` decode (12) | 0.21 | grid 6 | ? |
| `moe_convert_f32_rows` / `model_cast_f32_bf16` / `model_inject` / `model_record_finite` / `gdn_conv` / `prepare` / `decay` / indexer small kernels (~250 launches) | ~1.0 | **the 3.6 µs event floor** — this is launch count, not kernel work | launch fusion only |

`moe_router_topk`'s 7.8 µs is real (it is measured inside a deep queue, between the router GEMM and
the shared-expert pair, so its bracket is not host-exposed); 0.108 ms of rank-0's 9.53.

`model_record_finite` (3.7 µs × 48) is a guard, not a tax: it replaced 48 host round trips per token.
Not touched.

## 5. Next, in order

1. **`indexer_project` at decode: the staged pattern, verbatim.** 64.2 µs a launch, 51 GB/s, 640
   output columns × 2,560 bf16 — the router's shape with 25 % more columns and a bf16 (not f32)
   activation. `index_dot_octet`'s `sum += a.x * b.x + a.y * b.y` is the chain to preserve; the
   staged block copies weight rows and the activation with `cp.async` and walks octets in ascending
   order, which is a two-term-per-FFMA chain of the same shape. Predicted ~2.5-3x → **−0.4 to
   −0.5 ms/token**; gate is `the decode indexer project is bit-identical to the tiled prefill form`
   (already in `attention.zig`) plus the prefill digest.
2. **`model_moe_combine`: one block for 2,560 columns.** grid 1 → `ceil(hidden / 256) = 10` blocks,
   each recomputing the 2,560-wide gate dot in the same order (24 KB of L2-hot reads) and owning
   its own 256 columns; the per-column slot sum is unchanged, so it is bit-identical. ~−6 µs a
   launch = **−0.25 ms/token**.
3. **`gdn_decode`** is worth 1.3x at best and only through the wave imbalance; leave it unless the
   block count can change (it cannot without the gated norm).
4. **Launch count is the residual floor**: ~250 launches a rank-step at ~1.5 µs of kernel and
   ~2 µs of bracket each. Fusing the per-layer `moe_convert_f32_rows` / `model_cast_f32_bf16` /
   `model_inject` triples is the only lever there and it is a caller-side change in `exec.zig`.
5. `ple_project_bf16` is at 444 GB/s of a 448 GB/s floor: no arm.

## Provenance

| item | command | result |
|---|---|---|
| audit, shape + order tables | `INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1 INFERNO_KERNEL_AUDIT_SKIP=4 [ORDER=480] perfbench --scenario decode --steps 16 --samples 6 --warmup 1` (rank 0) | 475 launches, 9.53 ms, tables §1 |
| router bench | `nvcc -gencode arch=compute_120a,code=sm_120a -O3 -Xptxas -v tools/bench/router_row_shape.cu` then `tools/gpu-lock.sh /tmp/router_row_shape 200` | table §3 |
| kernel bit-identity | `zig build test-moe` | 4/4 shapes byte-identical |
| wall | `tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0,1,2,3 INFERNO_MODEL_DIR=… INFERNO_SHARD_LOAD=1 perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1` | 2,017.904 ms / 31.530 ms/token / 31.72 t/s |
| digest | `INFERNO_SHARD_LOAD=1 INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test real_determinism -- --nocapture` | `0fbd2d6b82aea526` ×2, 0 of 248,320 differ, 56.9 / 46.8 s |
| fast gate | `tools/lane-gate.sh` (under the lock) | passed (fast) |
