// W19-GRAPH2 probe: the graph + PDL ceiling on the decode step's launch
#include <chrono>
// population.  The chain is the W18 base audit's 1,083 launches with their
// measured grid/block and net duration (room table), in a layer order; each
// kernel spins on %globaltimer for its measured duration and reads/writes a
// ping-pong buffer so consecutive kernels have a real data dependence.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <string>

struct LaunchSpec { int gx,gy,gz,bx,by,bz; unsigned long long ns; };

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

extern "C" __global__ void spin_plain(unsigned long long ns, const float* __restrict__ in, float* __restrict__ out, int n) {
  unsigned long long end = gtimer() + ns;
  while (gtimer() < end) { }
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i] * 1.0000001f;
}
extern "C" __global__ void spin_pdl(unsigned long long ns, const float* __restrict__ in, float* __restrict__ out, int n) {
  pdl_trigger();
  pdl_wait();
  unsigned long long end = gtimer() + ns;
  while (gtimer() < end) { }
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i] * 1.0000001f;
}

#include "chain.h"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)

struct Arm {
  const char* name;
  bool graph;
  bool attr;
  bool pdl_kernel;
  cudaGraph_t g = nullptr;
  cudaGraphExec_t exec = nullptr;
  int nodes = 0;
};

static void launch_one(const LaunchSpec& s, bool attr, bool pdl_kernel, cudaStream_t st,
                       const float* in, float* out, int nvals) {
  dim3 g(s.gx, s.gy, s.gz), b(s.bx, s.by, s.bz);
  unsigned long long ns = s.ns;
  if (attr) {
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = 0; cfg.stream = st;
    cfg.attrs = at; cfg.numAttrs = 1;
    if (pdl_kernel) CK(cudaLaunchKernelEx(&cfg, spin_pdl, ns, in, out, nvals));
    else            CK(cudaLaunchKernelEx(&cfg, spin_plain, ns, in, out, nvals));
  } else {
    if (pdl_kernel) spin_pdl<<<g, b, 0, st>>>(ns, in, out, nvals);
    else            spin_plain<<<g, b, 0, st>>>(ns, in, out, nvals);
    CK(cudaGetLastError());
  }
}

static void run_eager(const LaunchSpec* specs, int n, bool attr, bool pdl_kernel,
                      cudaStream_t st, const float* b0, float* b1, int nvals) {
  for (int i = 0; i < n; ++i) {
    // first launch plain: it follows the timing event, not a programmatic kernel
    bool a = attr && i > 0;
    const float* in = (i & 1) ? b1 : b0;
    float* out = (i & 1) ? const_cast<float*>(b0) : b1;
    launch_one(specs[i], a, pdl_kernel, st, in, out, nvals);
  }
}

static void build_graph(Arm& arm, const LaunchSpec* specs, int n,
                        cudaStream_t st, const float* b0, float* b1, int nvals) {
  CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < n; ++i) {
    bool a = arm.attr && i > 0;
    const float* in = (i & 1) ? b1 : b0;
    float* out = (i & 1) ? const_cast<float*>(b0) : b1;
    cudaError_t e;
    {
      dim3 g(specs[i].gx, specs[i].gy, specs[i].gz), b(specs[i].bx, specs[i].by, specs[i].bz);
      unsigned long long ns = specs[i].ns;
      if (a) {
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = 0; cfg.stream = st;
        cfg.attrs = at; cfg.numAttrs = 1;
        if (arm.pdl_kernel) e = cudaLaunchKernelEx(&cfg, spin_pdl, ns, in, out, nvals);
        else                e = cudaLaunchKernelEx(&cfg, spin_plain, ns, in, out, nvals);
      } else {
        if (arm.pdl_kernel) { spin_pdl<<<g, b, 0, st>>>(ns, in, out, nvals); e = cudaGetLastError(); }
        else                { spin_plain<<<g, b, 0, st>>>(ns, in, out, nvals); e = cudaGetLastError(); }
      }
    }
    if (e != cudaSuccess) {
      cudaGraph_t junk = nullptr;
      cudaStreamEndCapture(st, &junk);
      if (junk) cudaGraphDestroy(junk);
      fprintf(stderr, "graph capture failed at kernel %d (%s): %s\n", i, arm.name, cudaGetErrorString(e));
      exit(1);
    }
  }
  cudaError_t ce = cudaStreamEndCapture(st, &arm.g);
  if (ce != cudaSuccess) { fprintf(stderr, "endCapture %s: %s\n", arm.name, cudaGetErrorString(ce)); exit(1); }
  size_t nn = 0; CK(cudaGraphGetNodes(arm.g, nullptr, &nn)); arm.nodes = (int)nn;
  cudaError_t ie = cudaGraphInstantiateWithFlags(&arm.exec, arm.g, 0);
  if (ie != cudaSuccess) { fprintf(stderr, "instantiate %s: %s\n", arm.name, cudaGetErrorString(ie)); exit(1); }
  CK(cudaGraphUpload(arm.exec, st));
  CK(cudaStreamSynchronize(st));
}

static double med(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  size_t m = v.size() / 2;
  return (v.size() % 2) ? v[m] : 0.5 * (v[m-1] + v[m]);
}

struct Result { double med_ms; double p10_ms; double p90_ms; double host_us; double nodes; };

static Result measure_population(const char* pop, const LaunchSpec* specs, int n,
                                 unsigned long long sum_ns) {
  const int nvals = 65536;
  std::vector<float> h(nvals, 0.001f);
  float *d0, *d1;
  CK(cudaMalloc(&d0, nvals * sizeof(float)));
  CK(cudaMalloc(&d1, nvals * sizeof(float)));
  CK(cudaMemcpy(d0, h.data(), nvals * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d1, h.data(), nvals * sizeof(float), cudaMemcpyHostToDevice));
  cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  cudaEvent_t ev0, ev1; CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));

  std::vector<Arm> arms = {
    {"eager",              false, false, false},
    {"graph",              true,  false, false},
    {"eager+pdl",          false, true,  true },
    {"graph+pdl",          true,  true,  true },
    {"eager+attr(plainK)", false, true,  false},
    {"graph+attr(plainK)", true,  true,  false},
  };
  for (auto& a : arms) {
    if (a.graph) build_graph(a, specs, n, st, d0, d1, nvals);
  }
  // warm-up: two full rounds of every arm, then make sure the buffers are sane
  for (int r = 0; r < 2; ++r) {
    for (auto& a : arms) {
      if (a.graph) CK(cudaGraphLaunch(a.exec, st));
      else run_eager(specs, n, a.attr, a.pdl_kernel, st, d0, d1, nvals);
      CK(cudaStreamSynchronize(st));
    }
  }
  std::vector<double> buf[6];
  std::vector<double> host[6];
  const int R = 15;
  for (int r = 0; r < R; ++r) {
    for (int k = 0; k < 6; ++k) {
      int idx = (k + r) % 6;
      Arm& a = arms[idx];
      CK(cudaEventRecord(ev0, st));
      auto h0 = std::chrono::steady_clock::now();
      if (a.graph) CK(cudaGraphLaunch(a.exec, st));
      else run_eager(specs, n, a.attr, a.pdl_kernel, st, d0, d1, nvals);
      auto h1 = std::chrono::steady_clock::now();
      CK(cudaEventRecord(ev1, st));
      CK(cudaEventSynchronize(ev1));
      double host_us = std::chrono::duration<double, std::micro>(h1 - h0).count();
      float ms = 0; CK(cudaEventElapsedTime(&ms, ev0, ev1));
      buf[idx].push_back(ms);
      host[idx].push_back(host_us);
    }
  }
  printf("\n== population %s: %d launches, profile sum %.3f ms ==\n", pop, n, sum_ns / 1e6);
  printf("%-22s %10s %10s %10s %12s %10s\n", "arm", "median ms", "p10 ms", "p90 ms", "host issue us", "nodes");
  std::vector<Result> res(6);
  for (int k = 0; k < 6; ++k) {
    auto v = buf[k]; std::sort(v.begin(), v.end());
    res[k] = {med(buf[k]), v[v.size()/10], v[(v.size()*9)/10], med(host[k]), (double)arms[k].nodes};
    printf("%-22s %10.4f %10.4f %10.4f %12.1f %10.0f\n",
           arms[k].name, res[k].med_ms, res[k].p10_ms, res[k].p90_ms, res[k].host_us, res[k].nodes);
  }
  auto delta = [&](int arm, int base, const char* label) {
    double d = res[arm].med_ms - res[base].med_ms;
    printf("  %-28s %8.4f ms  (%7.1f ns/transition over %d)\n", label, d, d * 1e6 / (n - 1), n - 1);
  };
  delta(1, 0, "graph - eager");
  delta(2, 0, "eager+pdl - eager");
  delta(3, 1, "graph+pdl - graph");
  delta(3, 0, "graph+pdl - eager");
  delta(4, 0, "eager+attr(plainK) - eager");
  delta(5, 1, "graph+attr(plainK) - graph");
  for (auto& a : arms) {
    if (a.exec) { cudaGraphExecDestroy(a.exec); cudaGraphDestroy(a.g); }
  }
  CK(cudaStreamDestroy(st));
  CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
  CK(cudaFree(d0)); CK(cudaFree(d1));
  return res[0];
}

int main() {
  int dev = 0; cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, dev));
  printf("device: %s sm_%d%d\n", p.name, p.major, p.minor);
  measure_population("mixed (real 1083-launch parent)", mixed_chain, mixed_chain_n, mixed_chain_sum_ns);
  measure_population("mixed shuffled", mixed_chain_shuf, mixed_chain_shuf_n, mixed_chain_shuf_sum_ns);
  {
    std::vector<LaunchSpec> small(1024);
    for (auto& s : small) { s = {4,1,1, 256,1,1, 1000ULL}; }
    measure_population("uniform 1us grid4x256", small.data(), (int)small.size(), 1024ULL*1000ULL);
  }
  {
    std::vector<LaunchSpec> medp(1024);
    for (auto& s : medp) { s = {320,1,1, 256,1,1, 5700ULL}; }
    measure_population("uniform 5.7us grid320x256", medp.data(), (int)medp.size(), 1024ULL*5700ULL);
  }
  {
    std::vector<LaunchSpec> tiny(1024);
    for (auto& s : tiny) { s = {1,1,1, 32,1,1, 500ULL}; }
    measure_population("uniform 0.5us grid1x32", tiny.data(), (int)tiny.size(), 1024ULL*500ULL);
  }
  return 0;
}
