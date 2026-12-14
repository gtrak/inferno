// What does the driver say each shipped kernel's occupancy is?
//
// `DEVICE-REGIONS.md`'s first occupancy table computed `blocks/SM` as
// `floor(102,400 / (static + dynamic))` capped by `floor(65,536 / (regs x threads))`,
// with the dynamic term *guessed from the source* instead of read from the launcher.
// The guess was wrong for the two fp4x2 MoE kernels - it applied
// `dequant_shared_bytes` (45,056 B), which belongs to the dequant-HMMA rung, to
// kernels that request no dynamic shared memory at all - and the resulting
// "60.9 % of device time is in the one-block regime" reading was withdrawn on
// 2026-12-14. This file is the instrument that replaced the arithmetic: it asks
// `cuOccupancyMaxActiveBlocksPerMultiprocessor` at the block size and dynamic
// request the launcher actually uses.
//
// Build:
//   nvcc -arch=sm_120a -O2 tools/bench/occupancy_probe.cu -o /tmp/occupancy_probe -lcuda
// Run:
//   # cubins at the build's own flags, one per kernel family
//   for f in gdn moe gemv elementwise attention; do
//     nvcc -arch=sm_120a --cubin -O3 -lineinfo core/src/kernels/$f.cu -o /tmp/$f.cubin
//   done
//   tools/gpu-lock.sh --card 0 /tmp/occupancy_probe
//
// A row's `threads` and `dynamic` are the launcher's, not the kernel's: a kernel
// whose `extern __shared__` is unused passes 0 even if `ptxas -v` prints a static
// tile. Both numbers below are copied from the launch sites named in each row, and
// a launch site that moves makes this table wrong in exactly the way the old one
// was wrong - so keep the citation with the row.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda.h>

namespace {

struct Row {
    const char *cubin;
    const char *kernel;
    const char *launch_site;
    int threads;
    int dynamic;
};

}  // namespace

int main() {
    CUdevice device;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&device, 0) != CUDA_SUCCESS) {
        std::fprintf(stderr, "occupancy: no device 0\n");
        return 1;
    }
    CUctxCreateParams params;
    std::memset(&params, 0, sizeof(params));
    CUcontext context;
    if (cuCtxCreate(&context, &params, 0, device) != CUDA_SUCCESS) {
        std::fprintf(stderr, "occupancy: no context\n");
        return 1;
    }

    int shared_per_sm = 0;
    int registers_per_sm = 0;
    int multiprocessors = 0;
    int shared_per_block = 0;
    cuDeviceGetAttribute(&shared_per_sm,
                         CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, device);
    cuDeviceGetAttribute(&registers_per_sm,
                         CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR, device);
    cuDeviceGetAttribute(&multiprocessors, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device);
    cuDeviceGetAttribute(&shared_per_block,
                         CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device);
    std::printf("# %s: %d B shared/SM, %d B shared/block opt-in, %d regs/SM, %d SMs\n",
                "sm_120a", shared_per_sm, shared_per_block, registers_per_sm, multiprocessors);

    // The shipped engine's hot kernels, in `DEVICE-REGIONS.md`'s region order.
    const Row rows[] = {
        {"/tmp/gdn.cubin", "gdn_prefill", "gdn.zig:468", 512, 100608},
        {"/tmp/gdn.cubin", "gdn_conv", "gdn.zig launchConv", 256, 0},
        {"/tmp/gdn.cubin", "gdn_decode", "gdn.zig launchDecode", 1024, 0},
        {"/tmp/moe.cubin", "moe_grouped_gemm_inplace_pair", "moe.zig:2104", 64, 0},
        {"/tmp/moe.cubin", "moe_grouped_gemm_inplace", "moe.zig:1985", 64, 0},
        {"/tmp/moe.cubin", "moe_grouped_dequant_hmma", "moe.zig:1239", 128, 45056},
        {"/tmp/moe.cubin", "moe_quantize_gathered_f32", "moe.zig launchQuantizeGatheredF32", 128, 0},
        {"/tmp/moe.cubin", "moe_dense_f32_gemm", "moe.zig router launch", 256, 0},
        {"/tmp/gemv.cubin", "gemv_q8_rows_mma32_staged", "gemv.zig:2528", 128, 0},
        {"/tmp/gemv.cubin", "gemv_q8_rows_mma32_staged_f32x", "gemv.zig launchGemvQ8RowsMma32StagedF32x",
         128, 0},
        {"/tmp/gemv.cubin", "gemv_q8_quantize_rows_bf16", "gemv.zig launchQ8QuantizeRowsBf16", 128, 0},
        {"/tmp/gemv.cubin", "gemv_q8_quantize_rows_f32", "gemv.zig launchQ8QuantizeRowsF32", 128, 0},
        {"/tmp/elementwise.cubin", "ew_hyper_mma_bf16", "elementwise.zig:408", 256, 48384},
        {"/tmp/attention.cubin", "attn_prefill_rows", "attention.zig:1264", 256, 0},
        {"/tmp/attention.cubin", "indexer_block_scores", "attention.zig indexer launch", 128, 0},
    };

    printf("%-36s %-30s %5s %5s %8s %8s %6s %9s %7s\n",
           "kernel", "launcher", "thr", "regs", "static", "dynamic", "blocks", "warps/48", "waves");
    for (const Row &row : rows) {
        FILE *file = std::fopen(row.cubin, "rb");
        if (file == nullptr) {
            std::printf("%-36s %-30s cannot open %s\n", row.kernel, row.launch_site, row.cubin);
            continue;
        }
        std::fseek(file, 0, SEEK_END);
        const long size = std::ftell(file);
        std::fseek(file, 0, SEEK_SET);
        std::vector<char> image(static_cast<size_t>(size));
        if (std::fread(image.data(), 1, image.size(), file) != image.size()) {
            std::fclose(file);
            return 1;
        }
        std::fclose(file);

        CUmodule module;
        if (cuModuleLoadData(&module, image.data()) != CUDA_SUCCESS) {
            std::printf("%-36s %-30s cubin does not load\n", row.kernel, row.launch_site);
            continue;
        }
        CUfunction function;
        if (cuModuleGetFunction(&function, module, row.kernel) != CUDA_SUCCESS) {
            std::printf("%-36s %-30s no such symbol\n", row.kernel, row.launch_site);
            cuModuleUnload(module);
            continue;
        }

        int registers = 0;
        int shared_static = 0;
        int local = 0;
        cuFuncGetAttribute(&registers, CU_FUNC_ATTRIBUTE_NUM_REGS, function);
        cuFuncGetAttribute(&shared_static, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function);
        cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, function);
        // A request above the 48 KiB default is a launch that fails unless the
        // kernel opts in; the engine does that once at load, so this does too.
        if (row.dynamic > 48 * 1024) {
            cuFuncSetAttribute(function,
                               CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, row.dynamic);
        }
        int blocks = 0;
        cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, function, row.threads,
                                                    static_cast<size_t>(row.dynamic));
        // Which of the two constraints bound it, so a future change knows which
        // number to move.
        const int by_smem = (shared_static + row.dynamic) > 0
            ? shared_per_sm / (shared_static + row.dynamic)
            : blocks;
        const int by_regs = row.threads > 0 ? registers_per_sm / (registers * row.threads) : 0;
        printf("%-36s %-30s %5d %5d %8d %8d %6d %9d", row.kernel, row.launch_site, row.threads,
               registers, shared_static, row.dynamic, blocks, blocks * (row.threads / 32));
        printf("  %s%s%s\n",
               by_smem <= blocks ? "smem" : "", by_smem <= blocks && by_regs <= blocks ? "+" : "",
               by_regs <= blocks ? "regs" : "");
        if (local != 0) {
            std::printf("    %-30s %d B of local memory a thread\n", "", local);
        }
        cuModuleUnload(module);
    }
    return 0;
}
