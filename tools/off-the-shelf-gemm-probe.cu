// Lane DG microbenchmark (I-138): cuDNN-frontend (primary) vs cuBLASLt (control)
// at inferno's prefill GEMM shapes, plus cuDNN fused attention and the per-row
// scale post-pass priced as its own term.
//
// Modes:
//   gemm_cudnn  <bf16|fp8> <M> <N> <K>
//   gemm_cublas <bf16|fp8> <M> <N> <K>
//   sdpa        <bf16|fp16> <seq> <heads> <kv_heads> <head_dim>
//   scale       <M> <N>
//   refcheck    <cudnn|cublas> <bf16|fp8> <M> <N> <K> <out_dir>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <cublas_v2.h>

#include "cudnn_frontend.h"

namespace fe = cudnn_frontend;

static const int WARMUP = 12;
static const int ITERS = 50;

#define CK(x)                                                              \
    do {                                                                   \
        cudaError_t e_ = (x);                                              \
        if (e_ != cudaSuccess) {                                           \
            fprintf(stderr, "%d cuda %s\n", __LINE__, cudaGetErrorString(e_)); \
            exit(2);                                                       \
        }                                                                  \
    } while (0)

#define CL(x)                                                              \
    do {                                                                   \
        cublasStatus_t s_ = (x);                                           \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                 \
            fprintf(stderr, "%d cublas %d\n", __LINE__, (int)s_);          \
            exit(2);                                                       \
        }                                                                  \
    } while (0)

#define CUD(x)                                                             \
    do {                                                                   \
        auto st_ = (x);                                                    \
        if (st_.is_bad()) {                                                \
            fprintf(stderr, "%d cudnn: %s\n", __LINE__,                    \
                    st_.get_message().c_str());                            \
            exit(2);                                                       \
        }                                                                  \
    } while (0)

static const double PEAK_BF16 = 32.9e12;  // stage 89, this box, register-resident
static const double PEAK_FP8 = 45.9e12;   // stage 89, this box

// ------------------------------------------------------------------ e4m3/f32

static float e4m3_decode(unsigned c) {
    unsigned s = c >> 7, e = (c >> 3) & 0xf, m = c & 0x7;
    float v;
    if (e == 0)
        v = ldexpf((float)m / 8.0f, -6);
    else if (m == 7 && e == 15)
        v = NAN;
    else
        v = ldexpf(1.0f + (float)m / 8.0f, (int)e - 7);
    return s ? -v : v;
}

// round-to-nearest-even encode into e4m3 (float8_e4m3fn)
static unsigned e4m3_encode(float x) {
    unsigned sign = std::signbit(x) ? 0x80u : 0u;
    float a = std::fabs(x);
    if (a != a) return sign | 0x7f;
    if (a > 448.0f) a = 448.0f;
    int e;
    float frac = std::frexp(a, &e);  // a = frac * 2^e, frac in [0.5,1)
    int exp_field;
    if (a == 0.0f) return sign;
    // value = 1.m * 2^(exp_field-7);  a in [2^(e-1), 2^e)
    exp_field = e - 1 + 7;
    if (exp_field <= 0) {  // subnormal
        float scaled = a / ldexpf(1.0f, -6) * 8.0f;
        int m = (int)std::nearbyint(scaled);
        if (m > 7) m = 7;
        return sign | (unsigned)m;
    }
    if (exp_field >= 16) {  // saturate to max finite
        return sign | 0x7e;
    }
    float mant = (a / ldexpf(1.0f, exp_field - 7) - 1.0f) * 8.0f;
    int m = (int)std::nearbyint(mant);
    if (m >= 8) {
        m = 0;
        exp_field += 1;
        if (exp_field >= 16) return sign | 0x7e;
    }
    return sign | ((unsigned)exp_field << 3) | (unsigned)m;
}

static float bf16_round(float x) {
    __nv_bfloat16 b = __float2bfloat16(x);
    return __bfloat162float(b);
}

// ------------------------------------------------------------------ row scale

__global__ void row_scale_bf16_out(const float* __restrict__ c, const float* __restrict__ s,
                                   __nv_bfloat16* __restrict__ out, int rows, int cols) {
    const int r = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cols; i += blockDim.x * gridDim.x)
        out[(size_t)r * cols + i] = __float2bfloat16(c[(size_t)r * cols + i] * s[i]);
}

__global__ void row_scale_f32_out(const float* __restrict__ c, const float* __restrict__ s,
                                  float* __restrict__ out, int rows, int cols) {
    const int r = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cols; i += blockDim.x * gridDim.x)
        out[(size_t)r * cols + i] = c[(size_t)r * cols + i] * s[i];
}

// ------------------------------------------------------------------ timers

struct Timer {
    cudaEvent_t a, b;
    float ms = 0.f;
    Timer() {
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
    }
    ~Timer() {
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    void start() { CK(cudaEventRecord(a, 0)); }
    void stop() {
        CK(cudaEventRecord(b, 0));
        CK(cudaEventSynchronize(b));
        CK(cudaEventElapsedTime(&ms, a, b));
    }
};

// ------------------------------------------------------------------ cuBLASLt

struct Lt {
    cublasLtHandle_t handle;
    void* ws;
    size_t ws_bytes;
    Lt() {
        CL(cublasLtCreate(&handle));
        ws_bytes = size_t(32) << 20;
        CK(cudaMalloc(&ws, ws_bytes));
    }
    ~Lt() {
        cudaFree(ws);
        cublasLtDestroy(handle);
    }
};

// out[M,N] row-major = act[M,K] (x) W[N,K]^T, i.e. cuBLASLt's
// C(N,M) col-major with op(A)=T over W and op(B)=N over act -- the TN layout.
static float time_cublas(int M, int N, int K, bool fp8, void* act, void* w, void* c) {
    Lt lt;
    cublasLtMatmulDesc_t desc;
    CL(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    CL(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    CL(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
    float* d_one = nullptr;
    CK(cudaMalloc(&d_one, sizeof(float)));
    float one = 1.0f;
    CK(cudaMemcpy(d_one, &one, sizeof(float), cudaMemcpyHostToDevice));
    if (fp8) {
        CL(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_one,
                                          sizeof(d_one)));
        CL(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_one,
                                          sizeof(d_one)));
    }
    bool mixed = getenv("MIXED_AB") != nullptr;  // W fp8, activation bf16
    cudaDataType_t ab = fp8 ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
    cublasLtMatrixLayout_t la, lb, lc;
    CL(cublasLtMatrixLayoutCreate(&la, ab, K, N, K));                        // W: K x N col-major (ld K)
    CL(cublasLtMatrixLayoutCreate(&lb, mixed ? CUDA_R_16BF : ab, K, M, K));  // act: K x M col-major (ld K)
    CL(cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, N, M, N));
    cublasLtMatmulPreference_t pref;
    CL(cublasLtMatmulPreferenceCreate(&pref));
    CL(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                            &lt.ws_bytes, sizeof(lt.ws_bytes)));
    cublasLtMatmulHeuristicResult_t h[8];
    int found = 0;
    CL(cublasLtMatmulAlgoGetHeuristic(lt.handle, desc, la, lb, lc, lc, pref, 8, h, &found));
    if (found == 0) {
        fprintf(stderr, "cublas: no algo M=%d N=%d K=%d fp8=%d\n", M, N, K, (int)fp8);
        exit(3);
    }
    float alpha = 1.f, beta = 0.f;
    int best = 0;
    float best_ms = 1e30f;
    for (int i = 0; i < found; ++i) {
        for (int w_ = 0; w_ < 4; ++w_)
            CL(cublasLtMatmul(lt.handle, desc, &alpha, w, la, act, lb, &beta, c, lc, c, lc,
                              &h[i].algo, lt.ws, lt.ws_bytes, 0));
        CK(cudaDeviceSynchronize());
        Timer t;
        t.start();
        for (int it = 0; it < 5; ++it)
            CL(cublasLtMatmul(lt.handle, desc, &alpha, w, la, act, lb, &beta, c, lc, c, lc,
                              &h[i].algo, lt.ws, lt.ws_bytes, 0));
        t.stop();
        if (t.ms / 5.f < best_ms) {
            best_ms = t.ms / 5.f;
            best = i;
        }
    }
    for (int w_ = 0; w_ < WARMUP; ++w_)
        CL(cublasLtMatmul(lt.handle, desc, &alpha, w, la, act, lb, &beta, c, lc, c, lc, &h[best].algo,
                          lt.ws, lt.ws_bytes, 0));
    CK(cudaDeviceSynchronize());
    Timer t;
    t.start();
    for (int it = 0; it < ITERS; ++it)
        CL(cublasLtMatmul(lt.handle, desc, &alpha, w, la, act, lb, &beta, c, lc, c, lc, &h[best].algo,
                          lt.ws, lt.ws_bytes, 0));
    t.stop();
    float ms = t.ms / ITERS;
    cublasLtMatrixLayoutDestroy(la);
    cublasLtMatrixLayoutDestroy(lb);
    cublasLtMatrixLayoutDestroy(lc);
    cublasLtMatmulDescDestroy(desc);
    cublasLtMatmulPreferenceDestroy(pref);
    cudaFree(d_one);
    return ms;
}

// ------------------------------------------------------------------ cuDNN

struct Cudnn {
    cudnnHandle_t h;
    Cudnn() {
        if (cudnnCreate(&h) != CUDNN_STATUS_SUCCESS) {
            fprintf(stderr, "cudnnCreate failed\n");
            exit(2);
        }
    }
    ~Cudnn() { cudnnDestroy(h); }
};

struct Plan {
    std::shared_ptr<fe::graph::Graph> graph;
    std::shared_ptr<fe::graph::Tensor_attributes> A, B, C;
    fe::graph::Tensor_attributes::uid_t ua, ub, uc;
    void* ws = nullptr;
    int64_t ws_bytes = 0;
};

static Plan make_matmul_plan(cudnnHandle_t h, int M, int N, int K, bool fp8, int heur_modes) {
    Plan p;
    p.graph = std::make_shared<fe::graph::Graph>();
    fe::DataType_t ab = fp8 ? fe::DataType_t::FP8_E4M3 : fe::DataType_t::BFLOAT16;
    p.graph->set_io_data_type(ab)
        .set_intermediate_data_type(fe::DataType_t::FLOAT)
        .set_compute_data_type(fe::DataType_t::FLOAT);
    bool rank4 = getenv("CUDNN_RANK4") != nullptr;
    bool rank3a = getenv("CUDNN_RANK3") != nullptr;
    p.A = p.graph->tensor(rank3a ? fe::graph::Tensor_attributes()
                                      .set_name("A")
                                      .set_dim({1, M, K})
                                      .set_stride({(int64_t)M * K, K, 1})
                                      .set_data_type(ab)
                                : rank4 ? fe::graph::Tensor_attributes()
                                      .set_name("A")
                                      .set_dim({1, 1, M, K})
                                      .set_stride({(int64_t)M * K, (int64_t)M * K, K, 1})
                                      .set_data_type(ab)
                                : fe::graph::Tensor_attributes()
                                      .set_name("A")
                                      .set_dim({M, K})
                                      .set_stride({K, 1})
                                      .set_data_type(ab));
    // W is stored [N,K] row-major; as the right operand it is the (K,N) view.
    bool b_rowmajor = getenv("CUDNN_B_ROWMAJOR") != nullptr;
    bool rank3 = getenv("CUDNN_RANK3") != nullptr;
    if (rank3) {
        p.B = p.graph->tensor(fe::graph::Tensor_attributes()
                                  .set_name("B")
                                  .set_dim({1, K, N})
                                  .set_stride({(int64_t)K * N, 1, K})
                                  .set_data_type(ab));
    } else if (rank4) {
        p.B = p.graph->tensor(fe::graph::Tensor_attributes()
                                  .set_name("B")
                                  .set_dim({1, 1, K, N})
                                  .set_stride({(int64_t)K * N, (int64_t)K * N, 1, K})
                                  .set_data_type(ab));
    } else {
        p.B = p.graph->tensor(b_rowmajor
                                  ? fe::graph::Tensor_attributes()
                                        .set_name("B")
                                        .set_dim({K, N})
                                        .set_stride({N, 1})
                                        .set_data_type(ab)
                                  : fe::graph::Tensor_attributes()
                                        .set_name("B")
                                        .set_dim({K, N})
                                        .set_stride({1, K})
                                        .set_data_type(ab));
    }
    p.C = p.graph->tensor(rank3a ? fe::graph::Tensor_attributes()
                                      .set_name("C")
                                      .set_dim({1, M, N})
                                      .set_stride({(int64_t)M * N, N, 1})
                                      .set_data_type(getenv("CUDNN_C_SAME") ? ab : fe::DataType_t::FLOAT)
                                : rank4 ? fe::graph::Tensor_attributes()
                                      .set_name("C")
                                      .set_dim({1, 1, M, N})
                                      .set_stride({(int64_t)M * N, (int64_t)M * N, N, 1})
                                      .set_data_type(getenv("CUDNN_C_SAME") ? ab : fe::DataType_t::FLOAT)
                                : fe::graph::Tensor_attributes()
                                      .set_name("C")
                                      .set_dim({M, N})
                                      .set_stride({N, 1})
                                      .set_data_type(getenv("CUDNN_C_SAME") ? ab : fe::DataType_t::FLOAT));
    auto attrs = fe::graph::Matmul_attributes();
    auto O = p.graph->matmul(p.A, p.B, attrs);
    O->set_output(true);
    p.C = O;
    CUD(p.graph->validate());
    fprintf(stderr, "step: validate ok\n");
    CUD(p.graph->build_operation_graph(h));
    fprintf(stderr, "step: build_operation_graph ok\n");
    std::vector<fe::HeurMode_t> modes;
    if (heur_modes & 1) modes.push_back(fe::HeurMode_t::A);
    if (heur_modes & 2) modes.push_back(fe::HeurMode_t::B);
    if (heur_modes & 4) modes.push_back(fe::HeurMode_t::FALLBACK);
    CUD(p.graph->create_execution_plans(modes));
    fprintf(stderr, "step: create_execution_plans ok (%lld plans)\n", (long long)p.graph->get_execution_plan_count());
    CUD(p.graph->check_support());
    fprintf(stderr, "step: check_support ok\n");
    CUD(p.graph->build_plans());
    fprintf(stderr, "step: build_plans ok\n");
    p.ws_bytes = p.graph->get_workspace_size();
    if (p.ws_bytes > 0) CK(cudaMalloc(&p.ws, (size_t)p.ws_bytes));
    p.ua = p.A->get_uid();
    p.ub = p.B->get_uid();
    p.uc = p.C->get_uid();
    return p;
}

static float time_cudnn_gemm(cudnnHandle_t h, int M, int N, int K, bool fp8, void* act, void* w,
                             void* c, std::string* engine_note) {
    Plan p = make_matmul_plan(h, M, N, K, fp8, 1);
    std::unordered_map<int64_t, void*> map = {{p.ua, act}, {p.ub, w}, {p.uc, c}};
    CUD(p.graph->execute(h, map, p.ws));
    CK(cudaDeviceSynchronize());
    Timer t;
    for (int w_ = 0; w_ < WARMUP; ++w_) CUD(p.graph->execute(h, map, p.ws));
    CK(cudaDeviceSynchronize());
    t.start();
    for (int it = 0; it < ITERS; ++it) CUD(p.graph->execute(h, map, p.ws));
    t.stop();
    if (engine_note) *engine_note = std::to_string(p.graph->get_execution_plan_count()) + " plans";
    if (p.ws) cudaFree(p.ws);
    return t.ms / ITERS;
}

static float time_cudnn_sdpa(cudnnHandle_t h, int seq, int heads, int kvh, int dim, bool fp16) {
    auto graph = std::make_shared<fe::graph::Graph>();
    auto dt = fp16 ? fe::DataType_t::HALF : fe::DataType_t::BFLOAT16;
    graph->set_io_data_type(dt)
        .set_intermediate_data_type(fe::DataType_t::FLOAT)
        .set_compute_data_type(fe::DataType_t::FLOAT);
    auto Q = graph->tensor(fe::graph::Tensor_attributes()
                               .set_name("Q")
                               .set_dim({1, heads, seq, dim})
                               .set_stride({heads * seq * dim, seq * dim, dim, 1})
                               .set_data_type(dt));
    auto Kt = graph->tensor(fe::graph::Tensor_attributes()
                                .set_name("K")
                                .set_dim({1, kvh, seq, dim})
                                .set_stride({kvh * seq * dim, seq * dim, dim, 1})
                                .set_data_type(dt));
    auto Vt = graph->tensor(fe::graph::Tensor_attributes()
                                .set_name("V")
                                .set_dim({1, kvh, seq, dim})
                                .set_stride({kvh * seq * dim, seq * dim, dim, 1})
                                .set_data_type(dt));
    auto attrs = fe::graph::SDPA_attributes()
                     .set_name("sdpa")
                     .set_is_inference(true)
                     .set_causal_mask(true)
                     .set_attn_scale(1.0f / std::sqrt((float)dim));
    std::shared_ptr<fe::graph::Tensor_attributes> O, Stats;
    try {
        auto outs = graph->sdpa(Q, Kt, Vt, attrs);
        O = outs[0];
        Stats = outs[1];
    } catch (std::exception const& e) {
        fprintf(stderr, "sdpa build threw: %s\n", e.what());
        exit(4);
    }
    O->set_dim({1, heads, seq, dim})
        .set_stride({heads * seq * dim, seq * dim, dim, 1})
        .set_data_type(dt)
        .set_output(true);
    CUD(graph->validate());
    CUD(graph->build_operation_graph(h));
    CUD(graph->create_execution_plans({fe::HeurMode_t::A}));
    CUD(graph->check_support());
    CUD(graph->build_plans());
    int64_t ws_bytes = graph->get_workspace_size();
    void* ws = nullptr;
    if (ws_bytes > 0) CK(cudaMalloc(&ws, (size_t)ws_bytes));

    size_t q_elems = (size_t)heads * seq * dim;
    size_t kv_elems = (size_t)kvh * seq * dim;
    void *dq, *dk, *dv, *do_;
    CK(cudaMalloc(&dq, q_elems * 2));
    CK(cudaMalloc(&dk, kv_elems * 2));
    CK(cudaMalloc(&dv, kv_elems * 2));
    CK(cudaMalloc(&do_, q_elems * 2));
    CK(cudaMemset(dq, 0x3c, q_elems * 2));
    CK(cudaMemset(dk, 0x3c, kv_elems * 2));
    CK(cudaMemset(dv, 0x3c, kv_elems * 2));
    std::unordered_map<int64_t, void*> map = {{Q->get_uid(), dq}, {Kt->get_uid(), dk},
                                              {Vt->get_uid(), dv}, {O->get_uid(), do_}};
    CUD(graph->execute(h, map, ws));
    CK(cudaDeviceSynchronize());
    Timer t;
    for (int w_ = 0; w_ < WARMUP; ++w_) CUD(graph->execute(h, map, ws));
    CK(cudaDeviceSynchronize());
    t.start();
    for (int it = 0; it < ITERS; ++it) CUD(graph->execute(h, map, ws));
    t.stop();
    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(do_);
    if (ws) cudaFree(ws);
    return t.ms / ITERS;
}

// ------------------------------------------------------------------ main

static void report(const char* lib, const char* dt, int M, int N, int K, float ms) {
    double tflops = 2.0 * (double)M * (double)N * (double)K / (ms * 1e-3) / 1e12;
    double peak = (strcmp(dt, "fp8") == 0) ? PEAK_FP8 : PEAK_BF16;
    printf("gemm,%s,%s,%d,%d,%d,%.4f,%.2f,%.1f\n", lib, dt, M, N, K, ms, tflops,
           100.0 * tflops / (peak / 1e12));
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: bench <mode> ...\n");
        return 1;
    }
    std::string mode = argv[1];

    if (mode == "sdpa") {
        if (argc < 7) return 1;
        bool fp16 = strcmp(argv[2], "fp16") == 0;
        int seq = atoi(argv[3]), heads = atoi(argv[4]), kvh = atoi(argv[5]), dim = atoi(argv[6]);
        Cudnn cn;
        float ms = time_cudnn_sdpa(cn.h, seq, heads, kvh, dim, fp16);
        double flops = 4.0 * heads * (double)seq * seq * dim;  // 2 matmuls, causal counted full
        printf("sdpa,cudnn,%s,%d,%d,%d,%d,%.4f,%.2f\n", argv[2], seq, heads, kvh, dim, ms,
               flops / (ms * 1e-3) / 1e12);
        return 0;
    }

    if (mode == "scale") {
        int M = atoi(argv[2]), N = atoi(argv[3]);
        float *c, *s;
        __nv_bfloat16* o;
        CK(cudaMalloc(&c, (size_t)M * N * 4));
        CK(cudaMalloc(&s, (size_t)N * 4));
        CK(cudaMalloc(&o, (size_t)M * N * 2));
        CK(cudaMemset(c, 0x3c, (size_t)M * N * 4));
        CK(cudaMemset(s, 0x3c, (size_t)N * 4));
        dim3 grid(std::min<int>(64, (N + 255) / 256), M);
        for (int w = 0; w < WARMUP; ++w)
            row_scale_bf16_out<<<grid, 256>>>(c, s, o, M, N);
        CK(cudaDeviceSynchronize());
        Timer t;
        t.start();
        for (int it = 0; it < 200; ++it) row_scale_bf16_out<<<grid, 256>>>(c, s, o, M, N);
        t.stop();
        double bytes = (double)M * N * (4.0 + 2.0);
        printf("scale,f32row_to_bf16,%d,%d,%.4f,%.1f\n", M, N, t.ms / 200.0,
               bytes / (t.ms / 200.0 * 1e-3) / 1e9);
        Timer t2;
        for (int w = 0; w < WARMUP; ++w) row_scale_f32_out<<<grid, 256>>>(c, s, c, M, N);
        CK(cudaDeviceSynchronize());
        t2.start();
        for (int it = 0; it < 200; ++it) row_scale_f32_out<<<grid, 256>>>(c, s, c, M, N);
        t2.stop();
        printf("scale,f32row_to_f32,%d,%d,%.4f,%.1f\n", M, N, t2.ms / 200.0,
               (double)M * N * 8.0 / (t2.ms / 200.0 * 1e-3) / 1e9);
        return 0;
    }

    if (mode == "gemm_cublas" || mode == "gemm_cudnn" || mode == "refcheck") {
        bool refcheck = (mode == "refcheck");
        int base = 2;
        std::string lib = refcheck ? argv[base++] : (mode == "gemm_cudnn" ? "cudnn" : "cublas");
        std::string dtype = argv[base++];
        int M = atoi(argv[base++]), N = atoi(argv[base++]), K = atoi(argv[base++]);
        bool fp8 = (dtype == "fp8");
        std::string out_dir = refcheck && argc > base ? argv[base] : "";

        // Host operands: N(0,1) activations, N(0,0.02) weights, per-row scales.
        std::vector<float> ha((size_t)M * K), hw((size_t)N * K), hs((size_t)N);
        uint64_t seed = 0x1234'5678'9abcULL;
        auto next = [&]() {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            return (float)((int32_t)(seed >> 33) / 2147483648.0);
        };
        for (auto& v : ha) v = next();
        for (auto& v : hw) v = next() * 0.02f;
        for (auto& v : hs) hs[&v - hs.data()] = 0.05f * (1.0f + 0.1f * next());

        size_t a_bytes = (size_t)M * K * (fp8 ? 1 : 2);
        size_t w_bytes = (size_t)N * K * (fp8 ? 1 : 2);
        std::vector<uint8_t> ha_dev(a_bytes), hw_dev(w_bytes);
        std::vector<float> ha_w((size_t)M * K), hw_w((size_t)N * K);  // exact widened values
        if (fp8) {
            for (size_t i = 0; i < ha.size(); ++i) {
                unsigned c = e4m3_encode(ha[i]);
                ha_dev[i] = (uint8_t)c;
                ha_w[i] = e4m3_decode(c);
            }
            for (size_t i = 0; i < hw.size(); ++i) {
                unsigned c = e4m3_encode(hw[i]);
                hw_dev[i] = (uint8_t)c;
                hw_w[i] = e4m3_decode(c);
            }
        } else {
            __nv_bfloat16* a16 = (__nv_bfloat16*)ha_dev.data();
            __nv_bfloat16* w16 = (__nv_bfloat16*)hw_dev.data();
            for (size_t i = 0; i < ha.size(); ++i) {
                a16[i] = __float2bfloat16(ha[i]);
                ha_w[i] = __bfloat162float(a16[i]);
            }
            for (size_t i = 0; i < hw.size(); ++i) {
                w16[i] = __float2bfloat16(hw[i]);
                hw_w[i] = __bfloat162float(w16[i]);
            }
        }

        void *dA, *dW, *dC;
        CK(cudaMalloc(&dA, a_bytes));
        CK(cudaMalloc(&dW, w_bytes));
        CK(cudaMalloc(&dC, (size_t)M * N * 4));
        CK(cudaMemcpy(dA, ha_dev.data(), a_bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dW, hw_dev.data(), w_bytes, cudaMemcpyHostToDevice));

        CK(cudaMemset(dC, 0x7e, (size_t)M * N * 4));  // distinguishable garbage
        float ms;
        if (lib == "cudnn") {
            Cudnn cn;
            CK(cudaSetDevice(0));
            std::string note;
            ms = time_cudnn_gemm(cn.h, M, N, K, fp8, dA, dW, dC, &note);
        } else {
            ms = time_cublas(M, N, K, fp8, dA, dW, dC);
        }
        float* hc = (float*)malloc((size_t)M * N * 4);
        CK(cudaMemcpy(hc, dC, (size_t)M * N * 4, cudaMemcpyDeviceToHost));
        CK(cudaGetLastError());

        if (!refcheck) {
            report(lib.c_str(), dtype.c_str(), M, N, K, ms);
            free(hc);
            return 0;
        }

        // ref/: f32 accumulation, k increasing, operands at their stored values.
        std::vector<float> ref((size_t)M * N);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                float acc = 0.f;
                for (int k = 0; k < K; ++k) acc += ha_w[(size_t)m * K + k] * hw_w[(size_t)n * K + k];
                ref[(size_t)m * N + n] = acc * hs[n];
            }
        double max_abs = 0, max_rel = 0, ref_rms = 0, err_rms = 0;
        for (size_t i = 0; i < (size_t)M * N; ++i) {
            double got = hc[i] * hs[i % N];
            double d = std::fabs(got - ref[i]);
            double denom = std::fabs(ref[i]) + 1e-30;
            if (d > max_abs) max_abs = d;
            if (d / denom > max_rel) max_rel = d / denom;
            ref_rms += ref[i] * ref[i];
            err_rms += d * d;
        }
        ref_rms = std::sqrt(ref_rms / ((size_t)M * N));
        err_rms = std::sqrt(err_rms / ((size_t)M * N));
        printf("refcheck,%s,%s,%d,%d,%d,max_abs=%.3e,max_rel=%.3e,rel_rms=%.3e,ref_rms=%.3e\n",
               lib.c_str(), dtype.c_str(), M, N, K, max_abs, max_rel, err_rms / ref_rms, ref_rms);
        if (!out_dir.empty()) {
            FILE* f = fopen((out_dir + "/cublas_out.f32").c_str(), "wb");
            if (f) {
                for (size_t i = 0; i < (size_t)M * N; ++i) {
                    float v = hc[i] * hs[i % N];
                    fwrite(&v, 4, 1, f);
                }
                fclose(f);
            }
            f = fopen((out_dir + "/act_in.f32").c_str(), "wb");
            if (f) {
                fwrite(ha_w.data(), 4, ha_w.size(), f);
                fclose(f);
            }
            f = fopen((out_dir + "/weight_in.f32").c_str(), "wb");
            if (f) {
                fwrite(hw_w.data(), 4, hw_w.size(), f);
                fclose(f);
            }
            f = fopen((out_dir + "/row_scale.f32").c_str(), "wb");
            if (f) {
                fwrite(hs.data(), 4, hs.size(), f);
                fclose(f);
            }
            f = fopen((out_dir + "/meta.txt").c_str(), "w");
            if (f) {
                fprintf(f, "%d %d %d %s\n", M, N, K, dtype.c_str());
                fclose(f);
            }
            f = fopen((out_dir + "/ref_out.f32").c_str(), "wb");
            if (f) {
                fwrite(ref.data(), 4, ref.size(), f);
                fclose(f);
            }
        }
        free(hc);
        return 0;
    }

    fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 1;
}
