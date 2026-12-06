// Device-initiated expert streaming: the copy that puts a slab in VRAM is a
// kernel, not a host-issued `cuMemcpyHtoDAsync`.
//
// The measured structure this replaces: every layer's fetched slabs are
// assembled by the host into pinned bounces and then queued by the host on four
// fetch lanes, so the link rate is whatever the host can refill (measured 7.11
// GB/s against a Gen4 x4 rate of 7.9). The host is the fetch engine, and a fetch
// engine the host runs is a fetch engine the host must be *told* about - which is
// why `exec.zig:4223` has to synchronise the compute stream once per layer to
// read the route back and hand it to `TierProvider.prepare`.
//
// `slab_fetch` is the first half of taking that back: a device work queue of
// (source, destination, bytes) items, read and executed on the device in one
// launch, with the source in **device-mapped pinned host memory** (see
// `cuda_context.MappedHostBuffer`). Nothing about the copy needs the host once
// the items exist, and an item array is something a routing kernel can write.
//
// **Why not `cudaMemcpyAsync` in a loop**: a copy engine per direction is a
// fixed resource shared with the tier's own copies, it cannot be made conditional
// on a device-side value, and it cannot be recorded as part of a captured graph
// whose participants are decided on the device. A kernel can do all three. What
// it cannot do is exceed the link, so which of the two actually reaches the rate
// is a measurement and not an argument - `fetch.zig`'s test prints both.
//
// **The completion signal is a device-side count, not a host event.** Each block
// records its stripe through `__threadfence()` and then one atomic increment of
// the item's arrival counter, so a consumer that spins on `arrived[item]` sees
// every byte of that item. That is what lets the compute stream wait on the
// fetch without the host reading a status word back.

#if !defined(__CUDA_ARCH_SPECIFIC__)
#error "inferno kernels must be compiled with -arch=sm_120a"
#endif

#include <cstdint>

// Threads per copy block. One `uint4` per thread per step, so a 256-thread block
// moves 4 KiB a step and the grid below gives every block a long stripe: the
// link is saturated by outstanding 16-byte reads, not by issue rate.
static constexpr int fetch_threads = 256;

// The work item: one slab, from a device-mapped pinned host image into its VRAM
// slot. `bytes` is the slab stride, not the image, because the destination slot
// is a strided view of the tier's pool and the padding past the image is part of
// the slot (the loader zeroes it, and a fetch that shortened the copy would leave
// the previous occupant's bytes there).
//
// `item` is carried so a block that finds its item can name its arrival counter
// without relying on `blockIdx.y` after a grid change. `pad` keeps the record 32
// bytes, which `fetch.zig` asserts on both sides of the ABI.
// `src` and `dst` are **integers**, not pointers, on both sides of the ABI: the
// host's `DevicePtr` is a `u64` and a device address is not a host pointer, so a
// record that spelled them as pointers would need a cast in one direction or the
// other. A device address is 8 bytes in either spelling and the kernel casts once.
struct SlabFetchWork {
    unsigned long long src;
    unsigned long long dst;
    unsigned long long bytes;
    unsigned int item;
    unsigned int pad;
};

static_assert(sizeof(SlabFetchWork) == 32, "the fetch work item is 32 bytes");

extern "C" __global__ void __launch_bounds__(fetch_threads)
slab_fetch(const SlabFetchWork *__restrict__ work,
           unsigned int items,
           unsigned int *__restrict__ arrived) {
    const unsigned int item = blockIdx.y;
    if (item >= items) {
        return;
    }
    const SlabFetchWork entry = work[item];
    // `bytes` is a multiple of 16 by contract (a slab stride is page aligned),
    // so the copy is whole `uint4`s and needs no tail path.
    const size_t words = static_cast<size_t>(entry.bytes) >> 4;
    const uint4 *__restrict__ src =
        reinterpret_cast<const uint4 *>(entry.src);
    uint4 *__restrict__ dst = reinterpret_cast<uint4 *>(entry.dst);
    const size_t stride =
        static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t word = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         word < words; word += stride) {
        dst[word] = src[word];
    }
    // Every byte this block wrote is visible before the counter moves; the
    // consumer's read of the counter is the acquire side.
    __threadfence();
    if (threadIdx.x == 0) {
        atomicAdd(&arrived[item], 1u);
    }
    // The count a consumer waits for is `gridDim.x`, which it was given at the
    // launch (`slab_fetch_wait`'s `expected` array), so the kernel does not need
    // to carry it.
}

// The consumer side of the same protocol: `slab_fetch_wait` parks a grid until
// every item it names has arrived, so a product launch can follow the fetch in
// the same stream without the host ordering them.
//
// It spins with a `__nanosleep` backoff rather than a bare busy loop: the wait is
// a PCIe copy's duration, and a warp that hammers the counter competes with the
// copy for the same memory system.
//
// **One block, one thread per item.** This is a barrier, not work; a wider grid
// would idle. `spin_limit` bounds the loop so a wrong counter is a reported
// timeout the caller can see rather than a hung forward - the refusal is the
// returned flag, never an `assert` (this code is reachable from the C ABI).
extern "C" __global__ void __launch_bounds__(fetch_threads)
slab_fetch_wait(const unsigned int *__restrict__ arrived,
                const unsigned int *__restrict__ expected,
                unsigned int items,
                unsigned long long spin_limit,
                unsigned int *__restrict__ timed_out) {
    const unsigned int item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= items) {
        return;
    }
    unsigned long long spins = 0;
    while (atomicAdd(const_cast<unsigned int *>(&arrived[item]), 0u) <
           expected[item]) {
        if (spins >= spin_limit) {
            atomicAdd(timed_out, 1u);
            __threadfence();
            return;
        }
        spins += 1;
        __nanosleep(64);
    }
    __threadfence();
}

// One slab, from a device-mapped pinned bounce into its VRAM slot, with the
// operands as kernel **arguments** rather than as a work item.
//
// `slab_fetch` above is the work-queue form: a device buffer of items, so a
// routing kernel can build the list and the host never reads it. This is the
// same copy for a caller that already holds the two addresses - the tier's
// `prefetch`, which assembles each slab into a lane's bounce and knows exactly
// which slot it is going to. There is no work list and therefore no upload: the
// only thing that changes relative to `cuMemcpyHtoDAsync` is *who* performs the
// bytes.
//
// **No arrival counter, deliberately.** The tier already records a `landed`
// event on the lane stream after the copy, and the compute stream waits that
// event (`awaitPending`). A kernel launched on the same stream is ordered by
// exactly the same event, so adding a counter here would be a second, weaker
// spelling of a protocol the tier already has.
extern "C" __global__ void __launch_bounds__(fetch_threads)
slab_fetch_one(unsigned long long src, unsigned long long dst,
               unsigned long long bytes) {
    const size_t words = static_cast<size_t>(bytes) >> 4;
    const uint4 *__restrict__ source = reinterpret_cast<const uint4 *>(src);
    uint4 *__restrict__ target = reinterpret_cast<uint4 *>(dst);
    const size_t stride =
        static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t word = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         word < words; word += stride) {
        target[word] = source[word];
    }
}
