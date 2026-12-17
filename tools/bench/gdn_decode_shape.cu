// `gdn_decode` at the production shape: why is 6.3 MB taking 28 us?
//
// The 1-token kernel audit on rank 0 measures **28.2 us a launch** over 11
// launches (0.3105 ms = 4.0 % of the sampled rank-0 device time, `K4`'s table).
// Bytes: 48 value heads x 128 x 128 fp32 recurrent state read + written =
// 6.29 MB, so the byte floor at the 448 GB/s this box measured is **14.0 us**
// and the kernel is at 223 GB/s.
//
// Two mechanisms are in play and this bench separates them:
//
//   * **the wave.** 48 blocks on a 36-SM card, and the state tile is 64 KiB of
//     dynamic shared against 100 KiB a multiprocessor offers, so exactly one
//     block is resident per SM: 36 blocks then 12, i.e. 1.5x the parallel time
//     by construction, whatever the block does;
//   * **the copy loop.** the shipped kernel moves the state with a scalar
//     `index += blockDim.x` loop and one thread per value column, so 128 of the
//     1024 threads do the delta rule and the rest idle at the barrier.
//
// Arms, all bit-identical (the same ascending `dim` chain, the same operands and
// the same norm reduction tree - which is why the state moves to registers
// rather than to a second block per head: splitting the 128 columns of a head
// across two blocks would break the gated norm's single-block sum):
//
//   ship   the shipped `gdn_decode`, 48 blocks x 1024 threads, 64 KiB shared
//   reg    the same arithmetic with the state in registers, 48 blocks x 128
//          threads and 1.7 KiB of shared: three blocks fit a multiprocessor, so
//          all 48 are resident at once
//
// Build: nvcc -gencode arch=compute_120a,code=sm_120a -O3 -Xptxas -v \
//            -o /tmp/gdn_decode_shape tools/bench/gdn_decode_shape.cu
// Run  : tools/gpu-lock.sh /tmp/gdn_decode_shape [iterations]
//
// # Prediction, written before the arm (rule 14)
//
//   ship   28.2 us in the engine, ~14 us byte floor, one block a SM and two
//          waves => 223 GB/s
//   reg    one wave with three blocks a SM => 2x the shipped rate at best;
//          bar 1.4x = <= 20 us. If it lands at <= 18 us the wave was the term.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../../core/src/kernels/gdn.cu"

namespace {

constexpr int kHeads = 48;
constexpr int kKeyHeads = 16;
constexpr int kHead = 128;
constexpr int kKeyDim = kKeyHeads * kHead;
constexpr int kValueDim = kHeads * kHead;
constexpr int kStateFloats = kHeads * kHead * kHead;
constexpr float kEps = 1e-6f;
constexpr int kActivationSigmoid = 2;

/// State copies rotated over, so no launch reads a state the previous launch
/// left in L2 - the engine's regime, where a layer's ~118 MB of other reads
/// evicts the 3.1 MB state between two decode steps.
constexpr int kCopies = 24;

void check(cudaError_t status, const char *what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(status));
        std::exit(1);
    }
}

uint64_t digest(const void *bytes, size_t count) {
    const unsigned char *p = static_cast<const unsigned char *>(bytes);
    uint64_t hash = 1469598103934665603ull;
    for (size_t index = 0; index < count; ++index) {
        hash ^= p[index];
        hash *= 1099511628211ull;
    }
    return hash;
}

/// The shipped state copy loop (`gdn.cu`) is scalar; this is the same load and
/// store through `float4`. Frozen out as its own arm so the copy loop and the
/// wave imbalance are priced apart: it keeps the shipped geometry and only
/// changes how the state moves.
extern "C" __global__ void gdn_decode_vec(
    const float *__restrict__ query,
    const float *__restrict__ key,
    const float *__restrict__ value,
    const float *__restrict__ beta,
    const float *__restrict__ decay,
    float *__restrict__ state,
    const __nv_bfloat16 *__restrict__ gate,
    const float *__restrict__ norm_weight,
    __nv_bfloat16 *__restrict__ out,
    int num_k_heads,
    int k_head,
    int v_head,
    float epsilon,
    int activation) {
    extern __shared__ float shared[];
    float *state_shared = shared;
    float *query_shared = state_shared + k_head * v_head;
    float *key_shared = query_shared + k_head;
    float *core_shared = key_shared + k_head;
    float *scratch = core_shared + v_head;

    const int head = blockIdx.x;
    const int group = (int)gridDim.x / num_k_heads;
    const int key_head = head / group;
    const long state_base = (long)head * k_head * v_head;
    const long source = (long)key_head * k_head;

    const int vectors = (k_head * v_head) / 4;
    const float4 *source4 = reinterpret_cast<const float4 *>(state + state_base);
    float4 *tile4 = reinterpret_cast<float4 *>(state_shared);
    for (int index = threadIdx.x; index < vectors; index += blockDim.x) {
        tile4[index] = source4[index];
    }
    if (threadIdx.x < k_head) {
        query_shared[threadIdx.x] = query[source + threadIdx.x];
        key_shared[threadIdx.x] = key[source + threadIdx.x];
    }
    __syncthreads();

    if (threadIdx.x < v_head) {
        const int column = threadIdx.x;
        const float step_decay = expf(decay[head]);
        const float learning_rate = beta[head];
        float memory = 0.0f;
        float decayed_output = 0.0f;
        float key_query = 0.0f;
        for (int dim = 0; dim < k_head; ++dim) {
            const float decayed = state_shared[dim * v_head + column] * step_decay;
            state_shared[dim * v_head + column] = decayed;
            memory += decayed * key_shared[dim];
            decayed_output += decayed * query_shared[dim];
            key_query += key_shared[dim] * query_shared[dim];
        }
        const float expected = value[(long)head * v_head + column];
        const float delta = (expected - memory) * learning_rate;
        for (int dim = 0; dim < k_head; ++dim) {
            state_shared[dim * v_head + column] += key_shared[dim] * delta;
        }
        core_shared[column] = decayed_output + delta * key_query;
    }
    __syncthreads();

    gdn_gate_norm_row(core_shared, gate + (long)head * v_head, norm_weight,
                      out + (long)head * v_head, v_head, epsilon, activation,
                      scratch, static_cast<int>(threadIdx.x),
                      static_cast<int>(blockDim.x));
    __syncthreads();

    float4 *destination4 = reinterpret_cast<float4 *>(state + state_base);
    for (int index = threadIdx.x; index < vectors; index += blockDim.x) {
        destination4[index] = tile4[index];
    }
}

/// The register arm: one block per value head, one thread per value column,
/// and the head's 128 x 128 state held in that thread's registers between the
/// two passes instead of in 64 KiB of shared.
///
/// The block is 128 threads, not 1024: the state is a register a column thread
/// owns, so no other thread can help move it, and the four warps are enough to
/// put 128 loads in flight per thread. With 1.7 KiB of shared and ~160
/// registers a thread, three blocks are resident per SM, so all 48 heads are
/// resident at once instead of 36 + 12.
///
/// Arithmetic: every expression is the shipped kernel's, in the shipped order -
/// `decayed = state * step_decay`, then the three ascending `dim` chains, then
/// the update - with the `dim` bound compile-time (`kHead`) and the runtime
/// `k_head` a predicate, so the chain is the same 128 additions in the same
/// order at the production shape and the same `k_head` of them elsewhere.
extern "C" __global__ void __launch_bounds__(kHead) gdn_decode_reg(
    const float *__restrict__ query,
    const float *__restrict__ key,
    const float *__restrict__ value,
    const float *__restrict__ beta,
    const float *__restrict__ decay,
    float *__restrict__ state,
    const __nv_bfloat16 *__restrict__ gate,
    const float *__restrict__ norm_weight,
    __nv_bfloat16 *__restrict__ out,
    int num_k_heads,
    int k_head,
    int v_head,
    float epsilon,
    int activation) {
    extern __shared__ float shared[];
    float *query_shared = shared;
    float *key_shared = query_shared + k_head;
    float *core_shared = key_shared + k_head;
    float *scratch = core_shared + v_head;

    const int head = blockIdx.x;
    const int group = (int)gridDim.x / num_k_heads;
    const int key_head = head / group;
    const long state_base = (long)head * k_head * v_head;
    const long source = (long)key_head * k_head;

    if (threadIdx.x < k_head) {
        query_shared[threadIdx.x] = query[source + threadIdx.x];
        key_shared[threadIdx.x] = key[source + threadIdx.x];
    }

    const int column = threadIdx.x;
    const bool live = column < v_head;
    float state_reg[kHead];
    #pragma unroll
    for (int dim = 0; dim < kHead; ++dim) {
        state_reg[dim] = 0.0f;
        if (live && dim < k_head) {
            state_reg[dim] = state[state_base + (long)dim * v_head + column];
        }
    }
    __syncthreads();

    if (live) {
        const float step_decay = expf(decay[head]);
        const float learning_rate = beta[head];
        float memory = 0.0f;
        float decayed_output = 0.0f;
        float key_query = 0.0f;
        #pragma unroll
        for (int dim = 0; dim < kHead; ++dim) {
            if (dim < k_head) {
                const float decayed = state_reg[dim] * step_decay;
                state_reg[dim] = decayed;
                memory += decayed * key_shared[dim];
                decayed_output += decayed * query_shared[dim];
                key_query += key_shared[dim] * query_shared[dim];
            }
        }
        const float expected = value[(long)head * v_head + column];
        const float delta = (expected - memory) * learning_rate;
        #pragma unroll
        for (int dim = 0; dim < kHead; ++dim) {
            if (dim < k_head) {
                state_reg[dim] += key_shared[dim] * delta;
            }
        }
        core_shared[column] = decayed_output + delta * key_query;
        #pragma unroll
        for (int dim = 0; dim < kHead; ++dim) {
            if (dim < k_head) {
                state[state_base + (long)dim * v_head + column] = state_reg[dim];
            }
        }
    }
    __syncthreads();

    gdn_gate_norm_row(core_shared, gate + (long)head * v_head, norm_weight,
                      out + (long)head * v_head, v_head, epsilon, activation,
                      scratch, static_cast<int>(threadIdx.x),
                      static_cast<int>(blockDim.x));
}

struct Buffers {
    float *query;
    float *key;
    float *value;
    float *beta;
    float *decay;
    float *state;
    __nv_bfloat16 *gate;
    float *norm_weight;
    __nv_bfloat16 *out;
};

struct Arm {
    const char *name;
    int threads;
    int dynamic;
    void (*launch)(const Buffers &, int);
};

// One launch of one arm on state copy `state_index`: the copy rotation is what
// keeps the state out of L2, the way a layer's own weight reads do in the
// engine.
struct LaunchArgs {
    const float *query;
    const float *key;
    const float *value;
    const float *beta;
    const float *decay;
    float *state;
    const __nv_bfloat16 *gate;
    const float *norm_weight;
    __nv_bfloat16 *out;
    int num_k_heads;
    int k_head;
    int v_head;
    float epsilon;
    int activation;
};

void run(const void *function, int threads, int dynamic, const Buffers &b, int state_index) {
    LaunchArgs a{};
    a.query = b.query;
    a.key = b.key;
    a.value = b.value;
    a.beta = b.beta;
    a.decay = b.decay;
    a.state = b.state + (long)state_index * kStateFloats;
    a.gate = b.gate;
    a.norm_weight = b.norm_weight;
    a.out = b.out;
    a.num_k_heads = kKeyHeads;
    a.k_head = kHead;
    a.v_head = kHead;
    a.epsilon = kEps;
    a.activation = kActivationSigmoid;
    void *args[] = {&a.query, &a.key, &a.value, &a.beta, &a.decay, &a.state,
                    &a.gate, &a.norm_weight, &a.out, &a.num_k_heads, &a.k_head,
                    &a.v_head, &a.epsilon, &a.activation};
    cudaError_t status =
        cudaLaunchKernel(function, dim3(kHeads), dim3(threads), args, dynamic, nullptr);
    if (status != cudaSuccess) {
        std::fprintf(stderr, "launch: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

void launchShip(const Buffers &b, int state_index) {
    const int dynamic = (kHead * kHead + 2 * kHead + kHead + 32) * (int)sizeof(float);
    run((const void *)gdn_decode, 1024, dynamic, b, state_index);
}

void launchVec(const Buffers &b, int state_index) {
    const int dynamic = (kHead * kHead + 2 * kHead + kHead + 32) * (int)sizeof(float);
    run((const void *)gdn_decode_vec, 1024, dynamic, b, state_index);
}

void launchReg(const Buffers &b, int state_index) {
    const int dynamic = (2 * kHead + kHead + 32) * (int)sizeof(float);
    run((const void *)gdn_decode_reg, kHead, dynamic, b, state_index);
}

}  // namespace

int main(int argc, char **argv) {
    int iterations = 200;
    for (int i = 1; i < argc; ++i) {
        if (std::atoi(argv[i]) > 0) {
            iterations = std::atoi(argv[i]);
        }
    }

    int multiprocessors = 0;
    cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, 0);

    Buffers b{};
    check(cudaMalloc(&b.query, (size_t)kKeyDim * sizeof(float)), "query");
    check(cudaMalloc(&b.key, (size_t)kKeyDim * sizeof(float)), "key");
    check(cudaMalloc(&b.value, (size_t)kValueDim * sizeof(float)), "value");
    check(cudaMalloc(&b.beta, (size_t)kHeads * sizeof(float)), "beta");
    check(cudaMalloc(&b.decay, (size_t)kHeads * sizeof(float)), "decay");
    check(cudaMalloc(&b.state, (size_t)kCopies * kStateFloats * sizeof(float)), "state");
    check(cudaMalloc(&b.gate, (size_t)kValueDim * sizeof(__nv_bfloat16)), "gate");
    check(cudaMalloc(&b.norm_weight, (size_t)kHead * sizeof(float)), "norm_weight");
    check(cudaMalloc(&b.out, (size_t)kValueDim * sizeof(__nv_bfloat16)), "out");

    std::vector<float> host_query(kKeyDim), host_key(kKeyDim), host_value(kValueDim);
    std::vector<float> host_beta(kHeads), host_decay(kHeads), host_weight(kHead);
    std::vector<__nv_bfloat16> host_gate(kValueDim);
    std::vector<float> host_state((size_t)kStateFloats);
    for (size_t i = 0; i < host_query.size(); ++i) {
        host_query[i] = (float)((i * 37) % 251) * 0.0078125f - 1.0f;
        host_key[i] = (float)((i * 53) % 241) * 0.0078125f - 1.0f;
    }
    for (size_t i = 0; i < host_value.size(); ++i) {
        host_value[i] = (float)((i * 29) % 257) * 0.0078125f - 1.0f;
    }
    for (size_t i = 0; i < host_beta.size(); ++i) {
        host_beta[i] = 0.05f + 0.01f * (float)(i % 7);
        host_decay[i] = -0.02f - 0.003f * (float)(i % 11);
    }
    for (size_t i = 0; i < host_weight.size(); ++i) {
        host_weight[i] = 0.5f + 0.004f * (float)(i % 17);
    }
    for (size_t i = 0; i < host_gate.size(); ++i) {
        host_gate[i] = __float2bfloat16((float)((i * 13) % 101) * 0.03125f - 1.5f);
    }
    for (size_t i = 0; i < host_state.size(); ++i) {
        host_state[i] = (float)((i * 17) % 251) * 0.00390625f - 0.5f;
    }

    // Every state copy starts as the same bytes, so two arms launched once each
    // on copies 0 and 1 must end byte-identical.
    std::vector<float> host_states((size_t)kCopies * kStateFloats);
    for (int copy = 0; copy < kCopies; ++copy) {
        std::memcpy(&host_states[(size_t)copy * kStateFloats], host_state.data(),
                    host_state.size() * sizeof(float));
    }
    check(cudaMemcpy(b.query, host_query.data(), host_query.size() * sizeof(float),
                     cudaMemcpyHostToDevice), "upload query");
    check(cudaMemcpy(b.key, host_key.data(), host_key.size() * sizeof(float),
                     cudaMemcpyHostToDevice), "upload key");
    check(cudaMemcpy(b.value, host_value.data(), host_value.size() * sizeof(float),
                     cudaMemcpyHostToDevice), "upload value");
    check(cudaMemcpy(b.beta, host_beta.data(), host_beta.size() * sizeof(float),
                     cudaMemcpyHostToDevice), "upload beta");
    check(cudaMemcpy(b.decay, host_decay.data(), host_decay.size() * sizeof(float),
                     cudaMemcpyHostToDevice), "upload decay");
    check(cudaMemcpy(b.state, host_states.data(), host_states.size() * sizeof(float),
                     cudaMemcpyHostToDevice), "upload state");
    check(cudaMemcpy(b.gate, host_gate.data(), host_gate.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice), "upload gate");
    check(cudaMemcpy(b.norm_weight, host_weight.data(), host_weight.size() * sizeof(float),
                     cudaMemcpyHostToDevice), "upload norm_weight");

    const int ship_dynamic = (kHead * kHead + 2 * kHead + kHead + 32) * (int)sizeof(float);
    const int reg_dynamic = (2 * kHead + kHead + 32) * (int)sizeof(float);
    check(cudaFuncSetAttribute(gdn_decode, cudaFuncAttributeMaxDynamicSharedMemorySize, ship_dynamic),
          "ship attribute");
    check(cudaFuncSetAttribute(gdn_decode_vec, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               ship_dynamic), "vec attribute");

    const Arm arms[] = {
        {"ship", 1024, ship_dynamic, launchShip},
        {"vec", 1024, ship_dynamic, launchVec},
        {"reg", 128, reg_dynamic, launchReg},
    };

    std::printf("# gdn_decode: %d heads x %d x %d f32 state = %.3f MB r+w, %d SMs\n", kHeads, kHead,
                kHead, 2.0 * kStateFloats * sizeof(float) / 1e6, multiprocessors);
    const double bytes = 2.0 * (double)kStateFloats * sizeof(float);

    uint64_t reference_out = 0;
    uint64_t reference_state = 0;
    for (const Arm &arm : arms) {
        const void *function = nullptr;
        if (std::strcmp(arm.name, "ship") == 0) {
            function = (const void *)gdn_decode;
        } else if (std::strcmp(arm.name, "vec") == 0) {
            function = (const void *)gdn_decode_vec;
        } else {
            function = (const void *)gdn_decode_reg;
        }
        int blocks_per_sm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, function, arm.threads,
                                                      arm.dynamic);
        cudaFuncAttributes attributes{};
        cudaFuncGetAttributes(&attributes, function);
        const int waves = (kHeads + multiprocessors * blocks_per_sm - 1) /
                          (multiprocessors * blocks_per_sm);

        // Bit-identity: one launch on a fresh state copy, then read both out.
        check(cudaMemcpy(b.state, host_states.data(), host_states.size() * sizeof(float),
                         cudaMemcpyHostToDevice), "reset state");
        arm.launch(b, 0);
        check(cudaDeviceSynchronize(), "identity launch");
        std::vector<__nv_bfloat16> host_out(kValueDim);
        std::vector<float> host_after((size_t)kStateFloats);
        check(cudaMemcpy(host_out.data(), b.out, host_out.size() * sizeof(__nv_bfloat16),
                         cudaMemcpyDeviceToHost), "read out");
        check(cudaMemcpy(host_after.data(), b.state, host_after.size() * sizeof(float),
                         cudaMemcpyDeviceToHost), "read state");
        const uint64_t out_digest = digest(host_out.data(), host_out.size() * sizeof(__nv_bfloat16));
        const uint64_t state_digest = digest(host_after.data(), host_after.size() * sizeof(float));
        if (reference_out == 0) {
            reference_out = out_digest;
            reference_state = state_digest;
        }
        const bool identical = out_digest == reference_out && state_digest == reference_state;

        // Timing: launch i reads state copy i % kCopies, so the previous launch
        // left a different copy in L2 (the engine's cold-state regime).
        check(cudaMemcpy(b.state, host_states.data(), host_states.size() * sizeof(float),
                         cudaMemcpyHostToDevice), "reset state for timing");
        cudaEvent_t start, stop;
        check(cudaEventCreate(&start), "event");
        check(cudaEventCreate(&stop), "event");
        std::vector<float> per_launch;
        float total = 0.0f;
        // Warm-up, then the timed loop.
        for (int i = 0; i < 8; ++i) {
            arm.launch(b, i % kCopies);
        }
        check(cudaDeviceSynchronize(), "warm-up");
        check(cudaEventRecord(start), "record");
        for (int i = 0; i < iterations; ++i) {
            arm.launch(b, i % kCopies);
        }
        check(cudaEventRecord(stop), "record");
        check(cudaEventSynchronize(stop), "sync");
        check(cudaEventElapsedTime(&total, start, stop), "elapsed");
        const double ms = total / iterations;

        // Per-launch event pairs: the audit's own bracket, for comparability.
        for (int i = 0; i < 64; ++i) {
            cudaEvent_t a, z;
            check(cudaEventCreate(&a), "event");
            check(cudaEventCreate(&z), "event");
            check(cudaEventRecord(a), "record");
            arm.launch(b, i % kCopies);
            check(cudaEventRecord(z), "record");
            check(cudaEventSynchronize(z), "sync");
            float single = 0.0f;
            check(cudaEventElapsedTime(&single, a, z), "elapsed");
            per_launch.push_back(single);
            cudaEventDestroy(a);
            cudaEventDestroy(z);
        }
        float sorted[64];
        std::memcpy(sorted, per_launch.data(), sizeof(float) * 64);
        for (int i = 0; i < 64; ++i) {
            for (int j = i + 1; j < 64; ++j) {
                if (sorted[j] < sorted[i]) {
                    const float t = sorted[i];
                    sorted[i] = sorted[j];
                    sorted[j] = t;
                }
            }
        }

        std::printf("%-5s %5d thr  %6d B shared  %3d regs  %2d blocks/SM  %d wave(s)  "
                    "queue %.2f us  bracket median %.2f us  %.1f GB/s  %s\n",
                    arm.name, arm.threads, arm.dynamic, attributes.numRegs, blocks_per_sm, waves,
                    ms * 1e3, sorted[32] * 1e3, bytes / (ms * 1e6),
                    identical ? "byte-identical" : "DIFFERS");
        if (!identical) {
            std::printf("      out %016llx vs %016llx, state %016llx vs %016llx\n",
                        (unsigned long long)out_digest, (unsigned long long)reference_out,
                        (unsigned long long)state_digest, (unsigned long long)reference_state);
        }
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
    return 0;
}
