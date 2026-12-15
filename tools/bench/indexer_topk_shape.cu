// `indexer_group_topk` at the production shape: what the 48.7 ms (262k) is made
// of, before anything is built (`.agents/tasks/indexer-topk.md`, rule 14).
//
// The shipped kernel is one CTA per score row, 1024 threads, and an exact radix
// select over the row's packed `(score bits, block index)` keys: eight 8-bit
// digits that can break after the fourth when the boundary score does not tie,
// then one collect pass, then a bitonic sort of the survivors. So the row is
// re-scanned once per digit and once to collect - between five and nine times -
// and every one of those passes reads the whole row again.
//
// The instruments, all on the same rows:
//   * `indexer_group_topk`            - the shipped kernel, called at its real
//                                       grid and block size;
//   * `probe_digits`                  - the same loop with the digit count a row
//                                       actually took written out, so the pass
//                                       count in production is a measurement;
//   * `probe_read`                    - one pass over the row, no atomics, no
//                                       sync: the read term alone;
//   * `probe_hist`                    - one pass with one shared-histogram
//                                       atomicAdd an entry: the read term plus
//                                       the histogram term;
//   * `probe_radix`                   - the digit loop and the collect, no
//                                       bitonic sort: the scan term;
//   * `probe_nosort`                  - everything but the bitonic sort.
//
// Build:
//   nvcc -gencode arch=compute_120a,code=sm_120a -O3 -Xptxas -v \
//        -o indexer_topk_shape indexer_topk_shape.cu
// Run:
//   tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0 indexer_topk_shape [blocks] [iters]

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../../core/src/kernels/attention.cu"

namespace {

// The production shape, from `attention.zig`: `groupTopk` launches one CTA a
// (layer-slice, 256-row chunk) with `select_threads` 1024 and the block count is
// what the context decides (`arena_length / compress_ratio`, capped by the
// streaming group width `score_group_blocks` 32768).
constexpr int kRows = 256;
constexpr int kThreads = 1024;  // `select_threads` in attention.zig
constexpr int kCapacity = 32768;
constexpr int kRatio = 4;
constexpr int kBlockTopk = 512;

__nv_bfloat16 *g_queries = nullptr;
__nv_bfloat16 *g_pooled = nullptr;
float *g_scores = nullptr;
int *g_positions = nullptr;
unsigned long long *g_partial = nullptr;
int *g_digits = nullptr;
int *g_sink = nullptr;
unsigned long long *g_partial_host = nullptr;
unsigned long long *g_partial_reference = nullptr;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "indexer-topk: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}

#define CHECK(call) check((call), #call, __LINE__)

// --- probe: one pass over the row, no atomics ------------------------------

extern "C" __global__ void probe_read(const float *scores, int rows,
                                      int capacity, int complete,
                                      int *sink) {
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const float *row_scores = scores + static_cast<long long>(row) * capacity;
    float held = 0.0f;
    for (int block = threadIdx.x; block < complete; block += blockDim.x) {
        held += row_scores[block];
    }
    if (held == 1.0e30f) {
        sink[row] = 1;
    }
}

// --- probe: one histogram pass ---------------------------------------------

extern "C" __global__ void probe_hist(const float *scores, int rows,
                                      int capacity, int complete, int *sink) {
    __shared__ int histogram[radix_bins];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) {
        return;
    }
    if (tid < radix_bins) {
        histogram[tid] = 0;
    }
    __syncthreads();
    const float *row_scores = scores + static_cast<long long>(row) * capacity;
    for (int block = tid; block < complete; block += blockDim.x) {
        const unsigned long long key = select_key(row_scores[block], block);
        atomicAdd(&histogram[static_cast<int>((key >> 56) & 0xff)], 1);
    }
    __syncthreads();
    for (int bin = tid; bin < radix_bins; bin += blockDim.x) {
        if (histogram[bin] == -1) {
            sink[row] = bin;
        }
    }
}

// --- probe: the shipped digit loop, with its pass count written out ---------

__device__ __forceinline__ void select_topk_keys_counted(
    const float *row_scores,
    int complete,
    int take,
    int first_block,
    int *histogram,
    unsigned long long *candidates,
    int *cursor,
    int *digits_out) {
    const int tid = threadIdx.x;
    unsigned long long threshold = 0;
    int rank = take;
    int digit = 0;
    while (digit < radix_digits) {
        const int shift = (radix_digits - 1 - digit) * 8;
        const unsigned long long high_mask =
            (shift + 8 >= 64) ? 0ull : (~0ull << (shift + 8));
        if (tid < radix_bins) {
            histogram[tid] = 0;
        }
        __syncthreads();
        for (int block = tid; block < complete; block += blockDim.x) {
            const unsigned long long key =
                select_key(row_scores[block], first_block + block);
            if ((key & high_mask) == (threshold & high_mask)) {
                atomicAdd(&histogram[static_cast<int>((key >> shift) & 0xff)], 1);
            }
        }
        __syncthreads();
        if (tid < warp_size) {
            select_bin(histogram, rank, &cursor[0], &cursor[1]);
        }
        __syncthreads();
        threshold |= static_cast<unsigned long long>(cursor[0]) << shift;
        rank -= cursor[1];
        const bool resolved =
            digit == score_digits - 1 && histogram[cursor[0]] == rank;
        digit += 1;
        if (resolved) {
            break;
        }
        __syncthreads();
    }
    if (tid == 0 && digits_out != nullptr) {
        digits_out[0] = digit;
    }

    if (tid == 0) {
        cursor[0] = 0;
    }
    __syncthreads();
    for (int block = tid; block < complete; block += blockDim.x) {
        const unsigned long long key =
            select_key(row_scores[block], first_block + block);
        if (key >= threshold) {
            const int slot = atomicAdd(&cursor[0], 1);
            if (slot < select_topk_max) {
                candidates[slot] = key + key_offset;
            }
        }
    }
    __syncthreads();
}

// `mode` 0: digits only (radix + collect, no sort). `mode` 1: the whole kernel.
template <int with_sort>
__global__ void probe_radix(const float *scores, const int *positions,
                            unsigned long long *partial, int rows, int capacity,
                            int first_block, int group_blocks, int ratio,
                            int block_topk, int *digits) {
    __shared__ int histogram[radix_bins];
    __shared__ unsigned long long group_keys[select_topk_max];
    __shared__ unsigned long long merged[merge_keys_max];
    __shared__ int cursor[2];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) {
        return;
    }
    const int visible = positions[row] + 1;
    const int complete = visible / ratio;
    int visible_in_group = complete - first_block;
    if (visible_in_group < 0) {
        visible_in_group = 0;
    }
    if (visible_in_group > group_blocks) {
        visible_in_group = group_blocks;
    }
    const int take = visible_in_group < block_topk
        ? visible_in_group
        : block_topk;
    if (take > 0) {
        select_topk_keys_counted(
            scores + static_cast<long long>(row) * capacity,
            visible_in_group,
            take,
            first_block,
            histogram,
            group_keys,
            cursor,
            digits == nullptr ? nullptr : digits + row);
    }

    for (int slot = tid; slot < block_topk; slot += blockDim.x) {
        merged[slot] = first_block == 0
            ? 0ull
            : partial[static_cast<long long>(row) * block_topk + slot];
    }
    for (int slot = tid; slot < take; slot += blockDim.x) {
        merged[merge_keys_max - take + slot] = group_keys[take - 1 - slot];
    }
    for (int slot = block_topk + tid; slot < merge_keys_max - take;
         slot += blockDim.x) {
        merged[slot] = 0;
    }
    __syncthreads();
    if (with_sort) {
        bitonic_merge_descending(merged, merge_keys_max);
    }

    for (int slot = tid; slot < block_topk; slot += blockDim.x) {
        partial[static_cast<long long>(row) * block_topk + slot] = merged[slot];
    }
}

// --- probe: the 512-key bitonic sort alone ---------------------------------

__global__ void probe_sort(unsigned long long *partial, int rows, int take,
                           int block_topk) {
    __shared__ unsigned long long candidates[select_topk_max];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) {
        return;
    }
    for (int slot = tid; slot < block_topk; slot += blockDim.x) {
        candidates[slot] =
            partial[static_cast<long long>(row) * block_topk + slot];
    }
    __syncthreads();
    int sort_size = 1;
    while (sort_size < take) {
        sort_size <<= 1;
    }
    bitonic_sort_descending(candidates, sort_size);
    for (int slot = tid; slot < block_topk; slot += blockDim.x) {
        partial[static_cast<long long>(row) * block_topk + slot] =
            candidates[slot];
    }
}

// --- probe: 45 barriers, no work ------------------------------------------

__global__ void probe_barrier45(int *sink) {
    __shared__ int cell[4];
    const int tid = threadIdx.x;
    for (int stage = 0; stage < 45; ++stage) {
        __syncthreads();
    }
    if (tid == 0xffff) {
        sink[blockIdx.x] = cell[0];
    }
}

// --- candidate: sort 512 keys inside one warp, registers only --------------
//
// Lane `l` holds keys `r * 32 + l` for `r` in 0..15. A stage of stride `s` is a
// register pair when `s >= 32` (partner register `r ^ (s / 32)`, no shuffle) and
// a lane exchange when `s < 32` (one `__shfl_xor_sync` a register). So the whole
// 45-stage network costs no barrier at all.
__device__ __forceinline__ void warp_sort_descending(
    unsigned long long *keys,
    int lane) {
#pragma unroll 1
    for (int width = 2; width <= select_topk_max; width <<= 1) {
#pragma unroll 1
        for (int stride = width >> 1; stride > 0; stride >>= 1) {
            const bool wide = stride >= warp_size;
            const int partner_register = stride / warp_size;
            const bool mine_lower = (lane & stride) == 0;
#pragma unroll
            for (int at = 0; at < 16; ++at) {
                const bool desc = (((at * warp_size) & width) == 0);
                if (wide) {
                    if ((at & partner_register) != 0) {
                        continue;
                    }
                    const unsigned long long a = keys[at];
                    const unsigned long long b = keys[at ^ partner_register];
                    const unsigned long long hi = a > b ? a : b;
                    const unsigned long long lo = a > b ? b : a;
                    keys[at] = desc ? hi : lo;
                    keys[at ^ partner_register] = desc ? lo : hi;
                } else {
                    const unsigned long long mine = keys[at];
                    const unsigned long long other =
                        __shfl_xor_sync(0xffffffffu, mine, stride);
                    const unsigned long long hi = mine > other ? mine : other;
                    const unsigned long long lo = mine > other ? other : mine;
                    keys[at] = (desc == mine_lower) ? hi : lo;
                }
            }
        }
    }
}

__global__ void probe_sort_warp(unsigned long long *partial, int rows,
                                int take, int block_topk) {
    __shared__ unsigned long long fill[select_topk_max];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) {
        return;
    }
    for (int slot = tid; slot < block_topk; slot += blockDim.x) {
        fill[slot] = partial[static_cast<long long>(row) * block_topk + slot];
    }
    __syncthreads();
    if (tid < warp_size) {
        unsigned long long held[16];
#pragma unroll
        for (int at = 0; at < 16; ++at) {
            held[at] = fill[at * warp_size + tid];
        }
        warp_sort_descending(held, tid);
#pragma unroll
        for (int at = 0; at < 16; ++at) {
            fill[at * warp_size + tid] = held[at];
        }
    }
    __syncthreads();
    for (int slot = tid; slot < block_topk; slot += blockDim.x) {
        partial[static_cast<long long>(row) * block_topk + slot] = fill[slot];
    }
}

// --- candidate: the same bitonic network over R rows a CTA -----------------
//
// The network is fixed at 45 stages whatever the data, and 45 barriers alone
// cost 10.65 us; the rest of its 59.1 us is the stage's load-compare-store with
// half the CTA idle (512 keys over 1024 threads). `R` rows a CTA puts `R` times
// as many independent exchanges in every stage.
template <int rows_per_cta>
__global__ void probe_sort_rows(unsigned long long *partial, int rows,
                                int take, int block_topk) {
    __shared__ unsigned long long fill[rows_per_cta][select_topk_max];
    const int base_row = blockIdx.x * rows_per_cta;
    const int tid = threadIdx.x;
    const int lanes = blockDim.x / rows_per_cta;
    const int at_row = tid / lanes;
    const int local = tid % lanes;
    const int row = base_row + at_row;
    if (row >= rows) {
        return;
    }
    unsigned long long *const mine = fill[at_row];
    for (int slot = local; slot < block_topk; slot += lanes) {
        mine[slot] = partial[static_cast<long long>(row) * block_topk + slot];
    }
    __syncthreads();
    for (int width = 2; width <= select_topk_max; width <<= 1) {
        for (int stride = width >> 1; stride > 0; stride >>= 1) {
            for (int index = local; index < block_topk; index += lanes) {
                const int partner = index ^ stride;
                if (partner <= index) {
                    continue;
                }
                const bool descending = (index & width) == 0;
                const bool swap = descending ? mine[index] < mine[partner]
                                             : mine[index] > mine[partner];
                if (swap) {
                    const unsigned long long held = mine[index];
                    mine[index] = mine[partner];
                    mine[partner] = held;
                }
            }
            __syncthreads();
        }
    }
    __syncthreads();
    for (int slot = local; slot < block_topk; slot += lanes) {
        partial[static_cast<long long>(row) * block_topk + slot] = mine[slot];
    }
}

// --- candidate: one warp a row, fully unrolled register network ------------
//
// `keys[at]` is indexed by the stage only through compile-time constants here,
// which is what keeps the 16 held keys in registers instead of local memory
// (the first form of this probe registered at 206.8 us because it did not).
__device__ __forceinline__ void warp_sort_registers(unsigned long long *keys,
                                                    int lane) {
#pragma unroll
    for (int width = 2; width <= select_topk_max; width <<= 1) {
#pragma unroll
        for (int stride = width >> 1; stride > 0; stride >>= 1) {
            if (stride >= warp_size) {
#pragma unroll
                for (int at = 0; at < 16; ++at) {
                    const int partner = at ^ (stride / warp_size);
                    const bool desc = (((at * warp_size) & width) == 0);
                    if (partner > at) {
                        const unsigned long long a = keys[at];
                        const unsigned long long b = keys[partner];
                        const unsigned long long hi = a > b ? a : b;
                        const unsigned long long lo = a > b ? b : a;
                        keys[at] = desc ? hi : lo;
                        keys[partner] = desc ? lo : hi;
                    }
                }
            } else {
                const bool mine_lower = (lane & stride) == 0;
#pragma unroll
                for (int at = 0; at < 16; ++at) {
                    const bool desc = (((at * warp_size) & width) == 0);
                    const unsigned long long mine = keys[at];
                    const unsigned long long other =
                        __shfl_xor_sync(0xffffffffu, mine, stride);
                    const unsigned long long hi = mine > other ? mine : other;
                    const unsigned long long lo = mine > other ? other : mine;
                    keys[at] = (desc == mine_lower) ? hi : lo;
                }
            }
        }
    }
}

template <int warps_per_cta>
__global__ void probe_sort_registers(unsigned long long *partial, int rows,
                                     int take, int block_topk) {
    const int warp = threadIdx.x / warp_size;
    const int row = blockIdx.x * warps_per_cta + warp;
    if (row >= rows) {
        return;
    }
    // The bench must sort through the engine's own network, or it is measuring
    // and checking a copy that can drift from it.
    sort_survivors(partial + static_cast<long long>(row) * block_topk);
}

// The shipped kernel rebinds its own name only inside attention.cu, so the
// launcher below is the same call `attention.zig`'s `groupTopk` makes.

int g_blocks = 0;
int g_threads = 1024;

void launch_shipped() {
    indexer_group_topk<<<dim3(kRows, 1, 1), dim3(g_threads, 1, 1)>>>(
        g_scores, g_positions, g_partial, kRows, kCapacity, 0, g_blocks,
        kRatio, kBlockTopk);
}

void launch_shipped_256() {
    indexer_group_topk<<<dim3(kRows, 1, 1), dim3(256, 1, 1)>>>(
        g_scores, g_positions, g_partial, kRows, kCapacity, 0, g_blocks,
        kRatio, kBlockTopk);
}

void launch_shipped_512() {
    indexer_group_topk<<<dim3(kRows, 1, 1), dim3(512, 1, 1)>>>(
        g_scores, g_positions, g_partial, kRows, kCapacity, 0, g_blocks,
        kRatio, kBlockTopk);
}

int g_first = 0;
int g_count = 0;

void memset_partial();

void launch_shipped_group() {
    indexer_group_topk<<<dim3(kRows, 1, 1), dim3(1024, 1, 1)>>>(
        g_scores, g_positions, g_partial, kRows, kCapacity, g_first, g_count,
        kRatio, kBlockTopk);
}

void launch_compact_group() {
    indexer_group_topk_compact<<<dim3(kRows, 1, 1),
                                 dim3(compact_threads, 1, 1)>>>(
        g_scores, g_positions, g_partial, kRows, kCapacity, g_first, g_count,
        kRatio, kBlockTopk);
}

void launch_compact() {
    g_first = 0;
    g_count = g_blocks;
    launch_compact_group();
}

void launch_compact_merge() {
    memset_partial();
    g_first = 0;
    g_count = g_blocks / 2;
    launch_compact_group();
    g_first = g_blocks / 2;
    g_count = g_blocks - g_blocks / 2;
    launch_compact_group();
}

void launch_shipped_merge() {
    memset_partial();
    g_first = 0;
    g_count = g_blocks / 2;
    launch_shipped_group();
    g_first = g_blocks / 2;
    g_count = g_blocks - g_blocks / 2;
    launch_shipped_group();
}

void memset_partial() {
    CHECK(cudaMemset(g_partial, 0,
                     static_cast<size_t>(kRows) * kBlockTopk *
                         sizeof(unsigned long long)));
}

// The two kernels must select the same keys in the same order: the compact form
// is a pure move, so the digests are the gate it has to meet.
size_t compare_partial(const char *what) {
    CHECK(cudaMemcpy(g_partial_host, g_partial,
                     static_cast<size_t>(kRows) * kBlockTopk *
                         sizeof(unsigned long long),
                     cudaMemcpyDeviceToHost));
    size_t differ = 0;
    for (size_t at = 0; at < static_cast<size_t>(kRows) * kBlockTopk; ++at) {
        if (g_partial_host[at] != g_partial_reference[at]) {
            ++differ;
        }
    }
    std::printf("%-44s %zu of %zu keys differ\n", what, differ,
                static_cast<size_t>(kRows) * kBlockTopk);
    {
        long violations = 0;
        long missing = 0;
        long extra = 0;
        for (int row = 0; row < kRows; ++row) {
            const size_t base = static_cast<size_t>(row) * kBlockTopk;
            for (int at = 0; at + 1 < kBlockTopk; ++at) {
                if (g_partial_host[base + at] < g_partial_host[base + at + 1]) {
                    ++violations;
                }
            }
            for (int at = 0; at < kBlockTopk; ++at) {
                bool found = false;
                for (int other = 0; other < kBlockTopk && !found; ++other) {
                    found = g_partial_reference[base + other] == g_partial_host[base + at];
                }
                if (!found) {
                    ++extra;
                }
                found = false;
                for (int other = 0; other < kBlockTopk && !found; ++other) {
                    found = g_partial_host[base + other] == g_partial_reference[base + at];
                }
                if (!found) {
                    ++missing;
                }
            }
        }
        std::printf("   descending violations %ld, keys not in the reference set %ld, "
                    "reference keys missing %ld\n", violations, extra, missing);
    }
    std::printf("   reference:");
    for (int at = 0; at < 4; ++at) {
        std::printf(" %016llx", static_cast<unsigned long long>(g_partial_reference[at]));
    }
    std::printf("\n   compact  :");
    for (int at = 0; at < 4; ++at) {
        std::printf(" %016llx", static_cast<unsigned long long>(g_partial_host[at]));
    }
    std::printf("\n   reference tail:");
    for (int at = kBlockTopk - 4; at < kBlockTopk; ++at) {
        std::printf(" %016llx", static_cast<unsigned long long>(g_partial_reference[at]));
    }
    std::printf("\n   compact   tail:");
    for (int at = kBlockTopk - 4; at < kBlockTopk; ++at) {
        std::printf(" %016llx", static_cast<unsigned long long>(g_partial_host[at]));
    }
    std::printf("\n");
    return differ;
}

void launch_barrier45() {
    probe_barrier45<<<dim3(kRows, 1, 1), dim3(1024, 1, 1)>>>(g_sink);
}

void launch_sort_registers8() {
    probe_sort_registers<8><<<dim3(kRows / 8, 1, 1), dim3(256, 1, 1)>>>(
        g_partial, kRows, kBlockTopk, kBlockTopk);
}

void launch_sort_registers32() {
    probe_sort_registers<32><<<dim3(kRows / 32, 1, 1), dim3(1024, 1, 1)>>>(
        g_partial, kRows, kBlockTopk, kBlockTopk);
}

void launch_sort_rows1() {
    probe_sort_rows<1><<<dim3(kRows, 1, 1), dim3(1024, 1, 1)>>>(
        g_partial, kRows, kBlockTopk, kBlockTopk);
}

void launch_sort_rows2() {
    probe_sort_rows<2><<<dim3(kRows / 2, 1, 1), dim3(1024, 1, 1)>>>(
        g_partial, kRows, kBlockTopk, kBlockTopk);
}

void launch_sort_rows4() {
    probe_sort_rows<4><<<dim3(kRows / 4, 1, 1), dim3(1024, 1, 1)>>>(
        g_partial, kRows, kBlockTopk, kBlockTopk);
}

void launch_sort_rows8() {
    probe_sort_rows<8><<<dim3(kRows / 8, 1, 1), dim3(1024, 1, 1)>>>(
        g_partial, kRows, kBlockTopk, kBlockTopk);
}

void launch_sort_warp() {
    probe_sort_warp<<<dim3(kRows, 1, 1), dim3(1024, 1, 1)>>>(
        g_partial, kRows, kBlockTopk, kBlockTopk);
}

void launch_sort_256() {
    probe_sort<<<dim3(kRows, 1, 1), dim3(256, 1, 1)>>>(
        g_partial, kRows, kBlockTopk, kBlockTopk);
}

void launch_sort_512() {
    probe_sort<<<dim3(kRows, 1, 1), dim3(512, 1, 1)>>>(
        g_partial, kRows, kBlockTopk, kBlockTopk);
}

void launch_sort_1024() {
    probe_sort<<<dim3(kRows, 1, 1), dim3(1024, 1, 1)>>>(
        g_partial, kRows, kBlockTopk, kBlockTopk);
}

void launch_probe_read() {
    probe_read<<<dim3(kRows, 1, 1), dim3(kThreads, 1, 1)>>>(
        g_scores, kRows, kCapacity, g_blocks, g_sink);
}

void launch_probe_hist() {
    probe_hist<<<dim3(kRows, 1, 1), dim3(kThreads, 1, 1)>>>(
        g_scores, kRows, kCapacity, g_blocks, g_sink);
}

void launch_probe_radix() {
    probe_radix<0><<<dim3(kRows, 1, 1), dim3(kThreads, 1, 1)>>>(
        g_scores, g_positions, g_partial, kRows, kCapacity, 0, g_blocks,
        kRatio, kBlockTopk, g_digits);
}

void launch_probe_nosort() {
    probe_radix<1><<<dim3(kRows, 1, 1), dim3(kThreads, 1, 1)>>>(
        g_scores, g_positions, g_partial, kRows, kCapacity, 0, g_blocks,
        kRatio, kBlockTopk, nullptr);
}

double time_launches(void (*launch)(), int iterations) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    launch();
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        launch();
    }
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return static_cast<double>(ms) / iterations;
}

uint32_t next(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

float uniform(uint32_t *state) {
    return static_cast<float>(next(state) & 0x00ffffffu) /
               static_cast<float>(0x00800000u) -
           1.0f;
}

// The warp sort must produce the bitonic network's answer exactly, or the
// register form is not the same sort.
void verify_sorts() {
    unsigned long long *left = nullptr;
    unsigned long long *right = nullptr;
    CHECK(cudaMalloc(&left, static_cast<size_t>(kRows) * kBlockTopk * sizeof(unsigned long long)));
    CHECK(cudaMalloc(&right, static_cast<size_t>(kRows) * kBlockTopk * sizeof(unsigned long long)));
    std::vector<unsigned long long> host(static_cast<size_t>(kRows) * kBlockTopk);
    uint32_t state = 0x1234abcdu;
    for (size_t at = 0; at < host.size(); ++at) {
        // Distinct 64-bit keys with the shape the selection produces: a score
        // word and an index word, and a deliberate tie population.
        const unsigned int score = 0x3f000000u + (next(&state) % 7u) * 0x1000u;
        host[at] = (static_cast<unsigned long long>(at % 3 == 0 ? score : next(&state)) << 32) |
            static_cast<unsigned int>(next(&state) & 0xffffu);
    }
    CHECK(cudaMemcpy(left, host.data(), host.size() * sizeof(unsigned long long),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(right, host.data(), host.size() * sizeof(unsigned long long),
                     cudaMemcpyHostToDevice));
    // The warp sort reads its input from `probe_sort_warp`'s own deterministic
    // fill, so compare it against the bitonic network on the same fill.
    probe_sort_registers<8><<<dim3(kRows / 8, 1, 1), dim3(256, 1, 1)>>>(
        right, kRows, kBlockTopk, kBlockTopk);
    probe_sort<<<dim3(kRows, 1, 1), dim3(1024, 1, 1)>>>(left, kRows, kBlockTopk,
                                                        kBlockTopk);
    CHECK(cudaDeviceSynchronize());
    std::vector<unsigned long long> host_left(host.size());
    std::vector<unsigned long long> host_right(host.size());
    CHECK(cudaMemcpy(host_left.data(), left, host.size() * sizeof(unsigned long long),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(host_right.data(), right, host.size() * sizeof(unsigned long long),
                     cudaMemcpyDeviceToHost));
    size_t differ = 0;
    for (size_t at = 0; at < host.size(); ++at) {
        if (host_left[at] != host_right[at]) {
            ++differ;
        }
    }
    std::printf("sort check: the register network and the bitonic network differ "
                "in %zu of %zu keys\n", differ, host.size());
    {
        long first = -1;
        for (size_t at = 0; at < host.size(); ++at) {
            if (host_left[at] != host_right[at]) { first = static_cast<long>(at); break; }
        }
        long unsorted_left = 0;
        long unsorted_right = 0;
        long duplicate_left = 0;
        for (int row = 0; row < kRows; ++row) {
            for (int at = 0; at + 1 < kBlockTopk; ++at) {
                const size_t here = static_cast<size_t>(row) * kBlockTopk + at;
                if (host_left[here] < host_left[here + 1]) ++unsorted_left;
                if (host_right[here] < host_right[here + 1]) ++unsorted_right;
                if (host_left[here] == host_left[here + 1]) ++duplicate_left;
            }
        }
        std::printf("first difference at %ld (row %ld slot %ld); descending violations: "
                    "bitonic %ld, register %ld; equal neighbours in bitonic %ld\n",
                    first, first >= 0 ? first / kBlockTopk : -1,
                    first >= 0 ? first % kBlockTopk : -1, unsorted_left,
                    unsorted_right, duplicate_left);
        if (first >= 0) {
            for (long at = first - 2; at <= first + 2; ++at) {
                std::printf("  [%ld] bitonic %016llx register %016llx\n", at,
                            static_cast<unsigned long long>(host_left[at]),
                            static_cast<unsigned long long>(host_right[at]));
            }
        }
    }
    std::printf("   bitonic :");
    for (int at = 0; at < 6; ++at) {
        std::printf(" %016llx", static_cast<unsigned long long>(host_left[at]));
    }
    std::printf("\n   register:");
    for (int at = 0; at < 6; ++at) {
        std::printf(" %016llx", static_cast<unsigned long long>(host_right[at]));
    }
    std::printf("\n   bitonic  tail:");
    for (int at = kBlockTopk - 3; at < kBlockTopk; ++at) {
        std::printf(" %016llx", static_cast<unsigned long long>(host_left[at]));
    }
    std::printf("\n   register tail:");
    for (int at = kBlockTopk - 3; at < kBlockTopk; ++at) {
        std::printf(" %016llx", static_cast<unsigned long long>(host_right[at]));
    }
    std::printf("\n");
    CHECK(cudaFree(left));
    CHECK(cudaFree(right));
}

}  // namespace

int main(int argc, char **argv) {
    g_blocks = argc > 1 ? std::atoi(argv[1]) : 13312;
    const int iterations = argc > 2 ? std::atoi(argv[2]) : 20;
    if (g_blocks <= 0 || g_blocks > kCapacity) {
        std::fprintf(stderr, "indexer-topk: blocks must be 1..%d\n", kCapacity);
        return 64;
    }
    uint32_t state = 0x51ed270bu;
    const float scale = 1.0f / std::sqrt(128.0f);

    std::vector<__nv_bfloat16> queries(static_cast<size_t>(kRows) * 4 * 128);
    for (size_t i = 0; i < queries.size(); ++i) {
        queries[i] = __float2bfloat16(uniform(&state));
    }
    std::vector<__nv_bfloat16> pooled(static_cast<size_t>(kCapacity) * 128);
    for (size_t i = 0; i < pooled.size(); ++i) {
        pooled[i] = __float2bfloat16(uniform(&state));
    }
    std::vector<int> positions(static_cast<size_t>(kRows));
    for (int row = 0; row < kRows; ++row) {
        positions[row] = g_blocks * kRatio - 1;
    }

    CHECK(cudaMalloc(&g_queries, queries.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&g_pooled, pooled.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&g_scores,
                     static_cast<size_t>(kRows) * kCapacity * sizeof(float)));
    CHECK(cudaMalloc(&g_positions, positions.size() * sizeof(int)));
    CHECK(cudaMalloc(&g_partial,
                     static_cast<size_t>(kRows) * kBlockTopk *
                         sizeof(unsigned long long)));
    CHECK(cudaMalloc(&g_digits, positions.size() * sizeof(int)));
    CHECK(cudaMalloc(&g_sink, positions.size() * sizeof(int)));
    CHECK(cudaMallocHost(&g_partial_host,
                         static_cast<size_t>(kRows) * kBlockTopk *
                             sizeof(unsigned long long)));
    CHECK(cudaMallocHost(&g_partial_reference,
                         static_cast<size_t>(kRows) * kBlockTopk *
                             sizeof(unsigned long long)));
    CHECK(cudaMemcpy(g_queries, queries.data(),
                     queries.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_pooled, pooled.data(),
                     pooled.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_positions, positions.data(),
                     positions.size() * sizeof(int), cudaMemcpyHostToDevice));

    // The real score distribution: the block-scores kernel itself, so the zeros
    // the relu leaves, the exponent spread and the tie population are the ones
    // the selection meets in the engine.
    {
        const int chunks = (g_blocks + scores_per_cta - 1) / scores_per_cta;
        const int row_blocks =
            (kRows + indexer_rows_per_cta - 1) / indexer_rows_per_cta;
        indexer_block_scores<<<dim3(chunks, row_blocks, 1),
                               dim3(4 * warp_size, 1, 1)>>>(
            g_queries, g_pooled, g_scores, kRows, g_blocks, 0, kCapacity, 4, 128,
            scale);
    }
    CHECK(cudaDeviceSynchronize());

    {
        std::vector<float> host(static_cast<size_t>(kRows) * g_blocks);
        std::vector<float> full(static_cast<size_t>(kRows) * kCapacity);
        CHECK(cudaMemcpy(full.data(), g_scores,
                         full.size() * sizeof(float), cudaMemcpyDeviceToHost));
        size_t zeros = 0;
        double sum = 0.0;
        float worst = 0.0f;
        for (int row = 0; row < kRows; ++row) {
            for (int block = 0; block < g_blocks; ++block) {
                const float at = full[static_cast<size_t>(row) * kCapacity + block];
                host[static_cast<size_t>(row) * g_blocks + block] = at;
                if (at == 0.0f) {
                    ++zeros;
                }
                sum += at;
                if (at > worst) {
                    worst = at;
                }
            }
        }
        const double scored = static_cast<double>(kRows) * g_blocks;
        std::printf(
            "scores: %zu of %.0f exactly zero (%.2f %%), mean %.4f, max %.4f\n",
            zeros, scored, 100.0 * static_cast<double>(zeros) / scored,
            sum / scored, worst);
    }

    // How wide the first histogram level has to be: for each digit width, the
    // boundary bin's count at take = 512 - the number of keys a candidate
    // buffer has to hold to finish the selection in shared memory.
    {
        std::vector<float> full(static_cast<size_t>(kRows) * kCapacity);
        CHECK(cudaMemcpy(full.data(), g_scores, full.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));
        std::printf("\ndigit width | bins | boundary bin count at take %d: "
                    "mean / max / rows over cap 1024\n", kBlockTopk);
        for (int width = 8; width <= 14; ++width) {
            const int bins = 1 << width;
            const int shift = 32 - width;
            std::vector<int> hist(static_cast<size_t>(bins));
            double sum = 0.0;
            int worst = 0;
            int over = 0;
            int refused = 0;
            for (int row = 0; row < kRows; ++row) {
                std::fill(hist.begin(), hist.end(), 0);
                const float *row_scores =
                    full.data() + static_cast<size_t>(row) * kCapacity;
                for (int block = 0; block < g_blocks; ++block) {
                    uint32_t bits = 0;
                    std::memcpy(&bits, &row_scores[block], sizeof(bits));
                    ++hist[bits >> shift];
                }
                int rank = kBlockTopk;
                int at = bins - 1;
                int count = 0;
                for (; at >= 0; --at) {
                    if (rank - hist[at] <= 0) {
                        count = hist[at];
                        break;
                    }
                    rank -= hist[at];
                }
                if (rank < 0) {
                    ++refused;
                }
                sum += count;
                if (count > worst) {
                    worst = count;
                }
                if (count > 1024) {
                    ++over;
                }
            }
            std::printf("%11d | %5d | %8.1f / %5d / %d\n", width, bins,
                        sum / kRows, worst, over);
        }
    }

    cudaDeviceProp properties{};
    int device = 0;
    CHECK(cudaGetDevice(&device));
    CHECK(cudaGetDeviceProperties(&properties, device));
    const double row_bytes = static_cast<double>(kRows) * g_blocks * 4.0;
    std::printf(
        "device %s, %d SMs | rows %d, blocks %d, threads %d | score buffer "
        "%.2f MB, %d gap-bin digits max\n\n",
        properties.name, properties.multiProcessorCount, kRows, g_blocks,
        kThreads, row_bytes / 1e6, radix_digits);

    CHECK(cudaMemset(g_partial, 0,
                     static_cast<size_t>(kRows) * kBlockTopk *
                         sizeof(unsigned long long)));
    launch_shipped();
    CHECK(cudaDeviceSynchronize());

    const double shipped = time_launches(launch_shipped, iterations);
    const double read = time_launches(launch_probe_read, iterations);
    const double hist = time_launches(launch_probe_hist, iterations);
    const double radix = time_launches(launch_probe_radix, iterations);
    const double nosort = time_launches(launch_probe_nosort, iterations);
    // equality first: the compact form has to select the shipped keys exactly
    memset_partial();
    g_first = 0;
    g_count = g_blocks;
    launch_shipped_group();
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(g_partial_reference, g_partial,
                     static_cast<size_t>(kRows) * kBlockTopk *
                         sizeof(unsigned long long),
                     cudaMemcpyDeviceToDevice));
    memset_partial();
    launch_compact();
    {
        const cudaError_t at_launch = cudaGetLastError();
        std::printf("compact launch error: %s\n", cudaGetErrorString(at_launch));
        cudaGetLastError();
    }
    CHECK(cudaDeviceSynchronize());
    compare_partial("one group: compact vs shipped");
    launch_shipped_merge();
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(g_partial_reference, g_partial,
                     static_cast<size_t>(kRows) * kBlockTopk *
                         sizeof(unsigned long long),
                     cudaMemcpyDeviceToDevice));
    launch_compact_merge();
    CHECK(cudaDeviceSynchronize());
    compare_partial("two groups merged: compact vs shipped");
    verify_sorts();
    const double compact = time_launches(launch_compact, iterations);
    const double compact_again = time_launches(launch_compact, iterations);
    const double barrier45 = time_launches(launch_barrier45, iterations);
    const double sort_registers32 =
        time_launches(launch_sort_registers32, iterations);
    const double sort_registers8 =
        time_launches(launch_sort_registers8, iterations);
    const double sort_rows8 = time_launches(launch_sort_rows8, iterations);
    const double sort_rows4 = time_launches(launch_sort_rows4, iterations);
    const double sort_rows2 = time_launches(launch_sort_rows2, iterations);
    const double sort_warp = time_launches(launch_sort_warp, iterations);
    const double sort_1024 = time_launches(launch_sort_1024, iterations);
    const double sort_512 = time_launches(launch_sort_512, iterations);
    const double sort_256 = time_launches(launch_sort_256, iterations);
    const double shipped_512 = time_launches(launch_shipped_512, iterations);
    const double shipped_256 = time_launches(launch_shipped_256, iterations);
    const double shipped_again = time_launches(launch_shipped, iterations);

    std::vector<int> digits(static_cast<size_t>(kRows));
    CHECK(cudaMemcpy(digits.data(), g_digits, digits.size() * sizeof(int),
                     cudaMemcpyDeviceToHost));
    int histogram[radix_digits + 2] = {0};
    long long total = 0;
    for (int row = 0; row < kRows; ++row) {
        const int at = digits[row];
        histogram[at >= 0 && at <= radix_digits + 1 ? at : radix_digits + 1] += 1;
        total += at;
    }
    std::printf("digits a row actually ran:");
    for (int at = 0; at <= radix_digits + 1; ++at) {
        if (histogram[at] != 0) {
            std::printf(" %d:%d", at, histogram[at]);
        }
    }
    std::printf("  (mean %.2f digits + 1 collect = %.2f passes)\n",
                static_cast<double>(total) / kRows,
                static_cast<double>(total) / kRows + 1.0);

    const double best = shipped < shipped_again ? shipped : shipped_again;
    const double per_pass = static_cast<double>(total) / kRows + 1.0;
    std::printf("\n%-30s %9.4f ms  %8.2f us a launch\n",
                "indexer_group_topk (shipped)", best * 768.0, best * 1000.0);
    std::printf("%-30s %9.4f ms  %8.2f us a launch  (twice: %.4f / %.4f)\n",
                "", shipped_again * 768.0, shipped_again * 1000.0, shipped,
                shipped_again);
    std::printf("%-30s %9.4f ms  %8.2f us a launch\n", "probe_read (1 pass)",
                read * 768.0, read * 1000.0);
    std::printf("%-30s %9.4f ms  %8.2f us a launch\n", "probe_hist (1 pass)",
                hist * 768.0, hist * 1000.0);
    std::printf("%-30s %9.4f ms  %8.2f us a launch\n",
                "probe_radix (digits + collect)", radix * 768.0,
                radix * 1000.0);
    std::printf("%-30s %9.4f ms  %8.2f us a launch\n", "probe_nosort (+merge)",
                nosort * 768.0, nosort * 1000.0);
    std::printf(
        "\nper pass: read %.3f us, histogram %.3f us, shipped/%.2f passes "
        "%.3f us,\n          radix pass %.3f us, bitonic merge %.3f us\n",
        read * 1e3, hist * 1e3, per_pass, best * 1e3 / per_pass,
        radix * 1e3 / per_pass, (nosort - radix) * 1e3);
    std::printf("read rate: %.1f GB/s a pass (score buffer %.1f MB)\n",
                row_bytes / (read * 1e-3) / 1e9, row_bytes / 1e6);
    std::printf("\n%-30s %9.4f ms  %8.2f us a launch  (twice: %.4f / %.4f)\n",
                "indexer_group_topk_compact",
                (compact < compact_again ? compact : compact_again) * 768.0,
                (compact < compact_again ? compact : compact_again) * 1000.0,
                compact, compact_again);
    std::printf("%-30s %9.2fx\n", "verdict",
                best / (compact < compact_again ? compact : compact_again));
    std::printf("\n45 barriers, no work:                    %8.2f us a launch\n",
                barrier45 * 1e3);
    std::printf(
        "sort in one warp (512 keys, 0 barriers):  %8.2f us a launch\n",
        sort_warp * 1e3);
    std::printf(
        "sort, register network, 8/32 rows a CTA:  %8.2f / %.2f us a launch\n",
        sort_registers8 * 1e3, sort_registers32 * 1e3);
    std::printf(
        "sort, 1024 threads, rows a CTA 1/2/4/8:   %8.2f / %.2f / %.2f / %.2f"
        " us a launch\n",
        sort_rows2 * 1e3 * 0.0 + 0.0, sort_rows2 * 1e3, sort_rows4 * 1e3,
        sort_rows8 * 1e3);
    std::printf(
        "sort alone (512 keys, 45 stages + write): %8.2f us at 1024 threads,"
        " %8.2f at 512, %8.2f at 256\n",
        sort_1024 * 1e3, sort_512 * 1e3, sort_256 * 1e3);
    std::printf(
        "shipped at 256/512/1024 threads:                                 "
        " %8.2f, %8.2f, %8.2f us a launch\n",
        shipped_256 * 1e3, shipped_512 * 1e3, best * 1e3);

    CHECK(cudaFree(g_queries));
    CHECK(cudaFree(g_pooled));
    CHECK(cudaFree(g_scores));
    CHECK(cudaFree(g_positions));
    CHECK(cudaFree(g_partial));
    CHECK(cudaFree(g_digits));
    CHECK(cudaFree(g_sink));
    return 0;
}
