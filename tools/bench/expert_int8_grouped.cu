// The grouped prefill expert kernel, measured and checked against the fp32
// oracle on the checkpoint's own weights. (lane DQ)
//
// The question, in one line: the priced int8 MMA is 0.2777 ms for
// `C[4096x640] = A[4096x2560] @ W[640x2560]^T` and 0.3199 s for the expert
// family of a 4,096-token chunk - so what does the family cost once the kernel
// carries the widening, the per-16-block scale epilogue and the *real* grouped
// shape, where an expert has ~64 rows rather than a full 4,096?
//
// Three arms, all the same total FLOP (4,096 tokens x 8 routed experts x 3
// projections x 2*640*2560), all on real checkpoint weights:
//
//   priced    8 slots x 4,096 rows each: the shape `mma_price.cu` priced, so the
//             delta against 0.3199 s is the widening + the epilogue alone.
//   grouped   512 slots x ~64 rows: what a 4,096-token chunk with top-8 routing
//             over 512 experts actually produces. The delta against `priced` is
//             the cost of the grouping - i.e. of tiles that are not full.
//   balanced  512 slots x exactly 64 rows: the same grouping with the padding
//             removed, which is the upper bound on what a better dispatch could
//             buy.
//
// Correctness is not a tolerance on the fast arm. The integer path is
// bit-identical to `core/src/weights/expert_int8.zig`'s `dotInt8Row` on the same
// `Q8_1` input - same int32 accumulator per 16-element block, same one scale
// multiply after it, same order of f32 adds - and the harness compares the f32
// *bit patterns* of every output element of a sample to say so. The only lossy
// step is the activation quantisation, and its size is measured against the
// bound the grid implies (`amax / 254` per element) rather than against a
// tolerance somebody chose.
//
// Build (in the worktree root):
//   nvcc -arch=sm_120a -O3 -Xcompiler -ffp-contract=off \
//        -o /tmp/laneDQ/expert_int8_grouped tools/bench/expert_int8_grouped.cu
// Run:
//   /tmp/laneDQ/gpu-lock.sh /tmp/laneDQ/expert_int8_grouped [--tokens N]
//
// `-ffp-contract=off` is load-bearing: the host reference must not fuse
// `q * scale + total` into an FMA, because the device kernel does not.

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// The kernel under test is the shipped source, not a copy of it. The override
// hook exists so a *control* arm can be measured from the same harness: the
// epilogue control (the shipped kernel with the per-block scale epilogue
// deleted, which separated the price's 48.33 TFLOP/s from the 1.14x the
// epilogue costs) was built that way and its numbers are recorded in
// `.agents/design/regime-change.md`. That copy was written against the
// pre-pointer-table signature, so re-deriving it is a build against the same
// commit the measurement quotes, not against this file's current call sites.
#ifndef EXPERT_INT8_KERNEL_SOURCE
#define EXPERT_INT8_KERNEL_SOURCE "../../core/src/kernels/expert_int8_mma.cu"
#endif
#include EXPERT_INT8_KERNEL_SOURCE

namespace {

// The expert shapes, from the checkpoint (`core/src/ref/layer.zig` and the
// tensor headers): gate/up are [640, 2560], down is [2560, 640].
constexpr int kIntermediate = 640;
constexpr int kHidden = 2560;

// Contracted elements per weight block and per activation scale, from
// `expert_int8.block_size` and `expert_int8.activation_block_size`.
constexpr int kWeightScaleBlock = 16;
constexpr int kActivationScaleBlock = 16;
// Activation elements one quantiser warp covers: two scales per warp, because
// the half-warp shuffle in `quantizeCluster` reduces one block per half.
constexpr int kWarpActivationElements = 2 * kActivationScaleBlock;

// The routed experts per token the price was measured at.
constexpr int kTopK = 8;

// The slab image this harness builds: gate, up then down, each projection's
// packed pairs followed by its per-16 scales. **The harness owns this layout**
// now - the shipped kernel takes resolved pointers, because the engine's expert
// slabs are tier pool slots at a stride the kernel has no business knowing - and
// the byte counts below are checked against the checkpoint's own tensor lengths
// before a single launch, so a layout drift is a refusal and not a wrong arm.
constexpr long kGatePackedOffset = 0;
constexpr long kGateScaleOffset = 819'200;
constexpr long kUpPackedOffset = 921'600;
constexpr long kUpScaleOffset = 1'740'800;
constexpr long kDownPackedOffset = 1'843'200;
constexpr long kDownScaleOffset = 2'662'400;
constexpr long kExpertBlobBytes = 2'764'800;

// Layer 0's experts all live in the first shard, which is why one file is
// enough and no index parse is needed.
constexpr const char* kShard = "model-00001-of-00010.safetensors";
constexpr const char* kExpertPrefix =
    "model.language_model.layers.0.mlp.experts";
constexpr const char* kProjections[3] = {"gate_proj", "up_proj", "down_proj"};

// One launch's per-layer cost is multiplied by the layer count to give the
// family: all 48 layers are the same shapes and the same bytes.
constexpr int kLayers = 48;

void check(cudaError_t status, const char* what, int line) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "expert-int8-grouped: line %d %s: %s\n", line, what,
                 cudaGetErrorString(status));
    std::exit(2);
  }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void fail(const char* what) {
  std::fprintf(stderr, "expert-int8-grouped: %s\n", what);
  std::exit(3);
}

// ---------------------------------------------------------------------------
// The oracle, mirrored from core/src/ref/ and core/src/weights/.
//
// These are the reference's arithmetic spelled again in the harness's own
// translation unit, because the claim they hold the device to is bit equality
// and a library call would hide which operations produced the bits.

/// `quant.f8_e4m3_to_f32`: `(1 + m/8) * 2^(e-7)`, `m * 2^-9` subnormal.
float e4m3ToF32(uint8_t bits) {
  const bool negative = (bits & 0x80u) != 0;
  const uint32_t exponent = (bits >> 3) & 0x0fu;
  const uint32_t mantissa = bits & 0x07u;
  if (exponent == 0x0fu && mantissa == 0x07u) {
    return std::nanf("");
  }
  float magnitude = 0.0f;
  if (exponent == 0) {
    magnitude = static_cast<float>(mantissa) * 0x1p-9f;
  } else {
    // `2^(exponent - 7)`, exact: the biased exponent of an f32 is the value's
    // exponent plus 127, and the mantissa is the block's three bits.
    const uint32_t powers = (127u - 7u + exponent) << 23;
    const float scale = *reinterpret_cast<const float*>(&powers);
    magnitude = (1.0f + static_cast<float>(mantissa) / 8.0f) * scale;
  }
  return negative ? -magnitude : magnitude;
}

/// `expert_int8.blockScale`: the E4M3 block scale times the halved tensor
/// scale. The halving is what pays for the doubled weight values.
float blockScale(uint8_t scale_byte, float scale_2) {
  return e4m3ToF32(scale_byte) * (scale_2 / 2.0f);
}

/// `expert_int8.values_by_code`: the E2M1 magnitude doubled, in int8.
int8_t encodeCode(uint32_t code) {
  static const int8_t magnitudes[8] = {0, 1, 2, 3, 4, 6, 8, 12};
  const uint32_t magnitude = magnitudes[code & 0x07u];
  return code < 8 ? static_cast<int8_t>(magnitude)
                  : static_cast<int8_t>(-static_cast<int>(magnitude));
}

/// `quant.fp4_e2m1_decode`, the FP4 value the int8 layout stands for.
float fp4Value(uint32_t code) {
  static const float magnitudes[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float magnitude = magnitudes[code & 0x07u];
  return code < 8 ? magnitude : -magnitude;
}

/// `expert_int8.dotInt8Row`: an integer dot per 16-element weight block, the
/// block's scale and the activation's own block scale applied after it, summed
/// in f32 in increasing block order. This is the arithmetic the kernel must
/// reproduce bit for bit.
float dotInt8Row(const int8_t* activation, const float* activation_scales,
                 const int8_t* values, const uint8_t* scales, float scale_2,
                 int contracted) {
  float total = 0.0f;
  for (int block = 0; block < contracted / kWeightScaleBlock; ++block) {
    const int first = block * kWeightScaleBlock;
    int32_t partial = 0;
    for (int offset = 0; offset < kWeightScaleBlock; ++offset) {
      partial += static_cast<int32_t>(values[first + offset]) *
                 static_cast<int32_t>(activation[first + offset]);
    }
    const float combined =
        blockScale(scales[block], scale_2) *
        activation_scales[first / kActivationScaleBlock];
    total += static_cast<float>(partial) * combined;
  }
  return total;
}

/// `ops.dot`: eight lane accumulators, folded in lane order - the fp32 oracle's
/// own reassociation, recorded as a budget in `ref/ops.zig`.
float oracleDot(const float* left, const float* right, int length) {
  float lanes[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  int offset = 0;
  while (offset + 8 <= length) {
    for (int lane = 0; lane < 8; ++lane) {
      lanes[lane] += left[offset + lane] * right[offset + lane];
    }
    offset += 8;
  }
  float total = 0.0f;
  for (int lane = 0; lane < 8; ++lane) {
    total += lanes[lane];
  }
  for (; offset < length; ++offset) {
    total += left[offset] * right[offset];
  }
  return total;
}

/// `expert_int8.quantizeActivationRow`: one f32 scale per activation block,
/// `amax / 127`, `round(x / scale)` half away from zero, a zero block gets 1.
void quantizeActivationRow(const float* activation, int8_t* values,
                           float* scales, int length) {
  for (int block = 0; block < length / kActivationScaleBlock; ++block) {
    const int start = block * kActivationScaleBlock;
    float largest = 0.0f;
    for (int offset = 0; offset < kActivationScaleBlock; ++offset) {
      largest = std::fmax(largest, std::fabs(activation[start + offset]));
    }
    const float scale = largest > 0.0f ? largest / 127.0f : 1.0f;
    scales[block] = scale;
    for (int offset = 0; offset < kActivationScaleBlock; ++offset) {
      const float scaled = activation[start + offset] / scale;
      const float clamped =
          std::fmin(127.0f, std::fmax(-127.0f, std::round(scaled)));
      values[start + offset] = static_cast<int8_t>(clamped);
    }
  }
}

/// `ops.silu`: `x / (1 + exp(-x))`, a division and not a reciprocal multiply.
float silu(float value) { return value / (1.0f + std::exp(-value)); }

// ---------------------------------------------------------------------------
// A safetensors shard, read-only: the header is one JSON blob and the tensors
// are byte ranges inside the mapped file.

struct Shard {
  uint8_t* mapped = nullptr;
  size_t size = 0;
  std::string header;
  size_t data_start = 0;

  bool open(const std::string& path) {
    const int handle = ::open(path.c_str(), O_RDONLY);
    if (handle < 0) {
      return false;
    }
    struct stat info {};
    if (::fstat(handle, &info) != 0) {
      ::close(handle);
      return false;
    }
    size = static_cast<size_t>(info.st_size);
    mapped = static_cast<uint8_t*>(
        ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, handle, 0));
    ::close(handle);
    if (mapped == MAP_FAILED) {
      mapped = nullptr;
      return false;
    }
    uint64_t header_length = 0;
    std::memcpy(&header_length, mapped, sizeof(header_length));
    header.assign(reinterpret_cast<const char*>(mapped + 8), header_length);
    data_start = 8 + header_length;
    return true;
  }

  /// One tensor's byte range, by name. The header is JSON but every object has
  /// `"name":{"dtype":..,"shape":..,"data_offsets":[a,b]}`, so the three fields
  /// is all the scan has to see.
  bool find(const std::string& name, size_t* begin, size_t* end) const {
    const std::string key = "\"" + name + "\"";
    const size_t at = header.find(key);
    if (at == std::string::npos) {
      return false;
    }
    const size_t offsets = header.find("\"data_offsets\":", at);
    if (offsets == std::string::npos) {
      return false;
    }
    const size_t open = header.find('[', offsets);
    const size_t comma = header.find(',', open);
    const size_t close = header.find(']', comma);
    if (open == std::string::npos || comma == std::string::npos ||
        close == std::string::npos) {
      return false;
    }
    *begin = data_start +
             static_cast<size_t>(std::strtoull(header.c_str() + open + 1, nullptr, 10));
    *end = data_start +
           static_cast<size_t>(std::strtoull(header.c_str() + comma + 1, nullptr, 10));
    return true;
  }
};

// ---------------------------------------------------------------------------
// One run's configuration.

struct Options {
  int tokens = 4096;
  int iters = 20;
  int warmups = 5;
  int experts = 512;
  int priced_slots = 0;   // > 0: that many slots, each with `tokens` rows
  int balanced_rows = 0;  // > 0: exactly that many rows per slot
  int sampled_slots = 2;
  int accuracy_rows = 4;
  int accuracy_columns = 320;
  bool reference = true;
};

/// xorshift32, so the run is reproducible without a library's RNG.
struct Rng {
  uint32_t state;
  uint32_t next() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
  }
  float normal() {
    // Box-Muller from two uniforms; the distribution only sets the size of the
    // activation-quantisation error, never whether the integer path is exact.
    const float u1 = (static_cast<float>(next() >> 8) + 0.5f) / 16777216.0f;
    const float u2 = static_cast<float>(next() >> 8) / 16777216.0f;
    return std::sqrt(-2.0f * std::log(u1)) *
           std::cos(6.283185307179586f * u2);
  }
};

/// Milliseconds for `iters` launches after `warmups` untimed ones.
template <typename Launch>
double timeLaunches(Launch launch, int iters, int warmups) {
  for (int it = 0; it < warmups; ++it) {
    launch();
  }
  CHECK(cudaDeviceSynchronize());
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  CHECK(cudaEventRecord(start));
  for (int it = 0; it < iters; ++it) {
    launch();
  }
  CHECK(cudaEventRecord(stop));
  CHECK(cudaEventSynchronize(stop));
  float milliseconds = 0.0f;
  CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(stop));
  return static_cast<double>(milliseconds) / iters;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  for (int arg = 1; arg < argc; ++arg) {
    const char* name = argv[arg];
    const bool has_value = arg + 1 < argc;
    if (std::strcmp(name, "--tokens") == 0 && has_value) {
      options.tokens = std::atoi(argv[++arg]);
    } else if (std::strcmp(name, "--iters") == 0 && has_value) {
      options.iters = std::atoi(argv[++arg]);
    } else if (std::strcmp(name, "--warmups") == 0 && has_value) {
      options.warmups = std::atoi(argv[++arg]);
    } else if (std::strcmp(name, "--experts") == 0 && has_value) {
      options.experts = std::atoi(argv[++arg]);
    } else if (std::strcmp(name, "--priced-slots") == 0 && has_value) {
      options.priced_slots = std::atoi(argv[++arg]);
    } else if (std::strcmp(name, "--balanced-rows") == 0 && has_value) {
      options.balanced_rows = std::atoi(argv[++arg]);
    } else if (std::strcmp(name, "--no-reference") == 0) {
      options.reference = false;
    } else {
      std::fprintf(stderr,
                   "usage: expert-int8-grouped [--tokens N] [--iters N] "
                   "[--warmups N] [--experts N] [--priced-slots N] "
                   "[--balanced-rows N] [--no-reference]\n");
      return 1;
    }
  }

  const char* directory = std::getenv("INFERNO_MODEL_DIR");
  if (directory == nullptr || directory[0] == '\0') {
    std::fprintf(stderr,
                 "expert-int8-grouped: set INFERNO_MODEL_DIR to the checkpoint "
                 "(the real weights are the point; there are no drawn ones)\n");
    return 1;
  }
  const std::string shard_path = std::string(directory) + "/" + kShard;

  Shard shard;
  if (!shard.open(shard_path)) {
    std::fprintf(stderr, "expert-int8-grouped: cannot map %s\n",
                 shard_path.c_str());
    return 1;
  }

  int devices = 0;
  CHECK(cudaGetDeviceCount(&devices));
  CHECK(cudaSetDevice(0));
  cudaDeviceProp properties{};
  CHECK(cudaGetDeviceProperties(&properties, 0));
  std::printf("expert-int8-grouped: device 0 of %d: %s, %d SMs\n", devices,
              properties.name, properties.multiProcessorCount);

  // -- the expert slab: every expert's three projections, uniform stride -----
  const int experts = options.experts;
  const size_t blob_bytes = static_cast<size_t>(kExpertBlobBytes);
  std::vector<uint8_t> slab(blob_bytes * static_cast<size_t>(experts), 0);
  std::vector<float> tensor_scales(static_cast<size_t>(experts) * 3, 0.0f);
  const long packed_offsets[3] = {kGatePackedOffset, kUpPackedOffset,
                                  kDownPackedOffset};
  const long packe_scale_offsets[3] = {kGateScaleOffset, kUpScaleOffset,
                                       kDownScaleOffset};
  const int output_rows[3] = {kIntermediate, kIntermediate, kHidden};
  const int contracted_columns[3] = {kHidden, kHidden, kIntermediate};
  for (int expert = 0; expert < experts; ++expert) {
    for (int projection = 0; projection < 3; ++projection) {
      const std::string base = std::string(kExpertPrefix) + "." +
                               std::to_string(expert) + "." +
                               kProjections[projection];
      size_t packed_begin = 0;
      size_t packed_end = 0;
      size_t scale_begin = 0;
      size_t scale_end = 0;
      size_t tensor_begin = 0;
      size_t tensor_end = 0;
      if (!shard.find(base + ".weight", &packed_begin, &packed_end) ||
          !shard.find(base + ".weight_scale", &scale_begin, &scale_end) ||
          !shard.find(base + ".weight_scale_2", &tensor_begin, &tensor_end)) {
        std::fprintf(stderr, "expert-int8-grouped: missing %s\n", base.c_str());
        return 1;
      }
      const size_t packed_bytes =
          static_cast<size_t>(output_rows[projection]) *
          static_cast<size_t>(contracted_columns[projection] / 2);
      const size_t scale_bytes = static_cast<size_t>(output_rows[projection]) *
                                 static_cast<size_t>(contracted_columns[projection] /
                                                     kWeightScaleBlock);
      if (packed_end - packed_begin != packed_bytes ||
          scale_end - scale_begin != scale_bytes || tensor_end - tensor_begin != 4) {
        std::fprintf(stderr,
                     "expert-int8-grouped: %s has the wrong byte count, the "
                     "slab layout would not hold it\n",
                     base.c_str());
        return 1;
      }
      uint8_t* destination = &slab[static_cast<size_t>(expert) * blob_bytes];
      std::memcpy(destination + packed_offsets[projection],
                  shard.mapped + packed_begin, packed_bytes);
      std::memcpy(destination + packe_scale_offsets[projection],
                  shard.mapped + scale_begin, scale_bytes);
      float scale_2 = 0.0f;
      std::memcpy(&scale_2, shard.mapped + tensor_begin, sizeof(scale_2));
      tensor_scales[static_cast<size_t>(expert) * 3 + projection] = scale_2;
    }
  }
  std::printf("slab: %d experts x %.2f MB = %.3f GB of real checkpoint weights\n",
              experts, static_cast<double>(blob_bytes) / 1e6,
              static_cast<double>(slab.size()) / 1e9);

  // -- the routing: a device-resident expert list, and its row ranges --------
  // A trained router over 4,096 tokens and 512 experts gives counts near
  // 4,096 * 8 / 512 = 64 with roughly Poisson spread, and that is what is drawn
  // here: the checkpoint holds no routing trace, so the *shape* of the
  // imbalance is the measurement and the draw is stated rather than hidden.
  // `--balanced-rows` and `--priced-slots` replace it with the two controls.
  Rng rng{0x9e3779b9u};
  std::vector<int> slot_experts;
  std::vector<int32_t> slot_offsets;
  std::vector<int> row_token;
  int slot_count = 0;
  int gathered_rows = 0;
  if (options.priced_slots > 0) {
    // The shape `mma_price.cu` priced: `priced_slots` experts, each with every
    // token of the chunk. Same total FLOP as the grouped shape.
    slot_count = options.priced_slots;
    gathered_rows = slot_count * options.tokens;
    slot_experts.resize(static_cast<size_t>(slot_count));
    row_token.resize(static_cast<size_t>(gathered_rows));
    for (int slot = 0; slot < slot_count; ++slot) {
      slot_experts[static_cast<size_t>(slot)] = slot;
    }
    for (int row = 0; row < gathered_rows; ++row) {
      row_token[static_cast<size_t>(row)] = row % options.tokens;
    }
  } else if (options.balanced_rows > 0) {
    // The grouping's upper bound: every expert's row count a multiple of the
    // tile, so no MMA is spent on padding.
    slot_count = experts;
    gathered_rows = slot_count * options.balanced_rows;
    slot_experts.resize(static_cast<size_t>(slot_count));
    row_token.resize(static_cast<size_t>(gathered_rows));
    for (int row = 0; row < gathered_rows; ++row) {
      row_token[static_cast<size_t>(row)] =
          static_cast<int>(rng.next() % static_cast<uint32_t>(options.tokens));
    }
    for (int slot = 0; slot < slot_count; ++slot) {
      slot_experts[static_cast<size_t>(slot)] = slot;
    }
  } else {
    // Every token picks `kTopK` distinct experts, as the router does, and the
    // pairs are sorted by expert: that sorted list *is* the gathered activation
    // order the dispatch produces.
    std::vector<std::pair<int, int>> pairs;
    pairs.reserve(static_cast<size_t>(options.tokens) * kTopK);
    int picked[kTopK];
    for (int token = 0; token < options.tokens; ++token) {
      for (int rank = 0; rank < kTopK; ++rank) {
        int expert = 0;
        bool unique = false;
        while (!unique) {
          expert = static_cast<int>(rng.next() % static_cast<uint32_t>(experts));
          unique = true;
          for (int seen = 0; seen < rank; ++seen) {
            unique = unique && picked[seen] != expert;
          }
        }
        picked[rank] = expert;
        pairs.emplace_back(expert, token);
      }
    }
    std::sort(pairs.begin(), pairs.end());
    gathered_rows = static_cast<int>(pairs.size());
    row_token.resize(static_cast<size_t>(gathered_rows));
    slot_offsets.assign(1, 0);
    int index = 0;
    while (index < gathered_rows) {
      const int expert = pairs[static_cast<size_t>(index)].first;
      int count = 0;
      while (index + count < gathered_rows &&
             pairs[static_cast<size_t>(index + count)].first == expert) {
        row_token[static_cast<size_t>(index + count)] =
            pairs[static_cast<size_t>(index + count)].second;
        count += 1;
      }
      slot_experts.push_back(expert);
      slot_offsets.push_back(slot_offsets.back() + count);
      index += count;
    }
    slot_count = static_cast<int>(slot_experts.size());
  }
  if (static_cast<int>(slot_offsets.size()) != slot_count + 1) {
    slot_offsets.assign(static_cast<size_t>(slot_count) + 1, 0);
    for (int slot = 0; slot < slot_count; ++slot) {
      const int rows = options.priced_slots > 0
                           ? options.tokens
                           : options.balanced_rows > 0 ? options.balanced_rows : 0;
      if (rows == 0) {
        fail("the routing produced no slot row ranges");
      }
      slot_offsets[static_cast<size_t>(slot) + 1] =
          slot_offsets[static_cast<size_t>(slot)] + rows;
    }
  }
  // The slot order is not the expert order in the sorted routing case: the list
  // is what the kernel obeys, so permuting it must change nothing but the
  // output's row order.
  std::vector<int> slot_rows(static_cast<size_t>(slot_count), 0);
  for (int slot = 0; slot < slot_count; ++slot) {
    slot_rows[static_cast<size_t>(slot)] =
        slot_offsets[static_cast<size_t>(slot) + 1] -
        slot_offsets[static_cast<size_t>(slot)];
  }
  int filled_capacity = 0;
  int largest_slot = 0;
  for (int slot = 0; slot < slot_count; ++slot) {
    filled_capacity +=
        ((slot_rows[static_cast<size_t>(slot)] + kRowsPerTile - 1) / kRowsPerTile) *
        kRowsPerTile;
    largest_slot = std::max(largest_slot, slot_rows[static_cast<size_t>(slot)]);
  }
  if (slot_offsets.back() != gathered_rows) {
    fail("the slot row ranges do not sum to the gathered row count");
  }

  // -- the activations: token rows, quantised, then gathered -----------------
  // The draw is a Gaussian with one outlier per 32-block: the shape that makes a
  // block's amax dominate its rms, which is the worst case for a quantiser and
  // the shape `expert_int8.zig`'s own arms use. It is drawn, not captured - a
  // capture of the engine's MoE input is a forward this lane does not own - and
  // what that costs is stated in the report: the integer path is exact for *any*
  // int8 activation, so the draw can move the size of the quantisation error and
  // never whether the fast arm reproduces the reference.
  std::vector<float> token_floats(static_cast<size_t>(options.tokens) * kHidden);
  std::vector<int8_t> token_values(static_cast<size_t>(options.tokens) * kHidden);
  std::vector<float> token_scales(static_cast<size_t>(options.tokens) *
                                  (kHidden / kActivationScaleBlock));
  for (int token = 0; token < options.tokens; ++token) {
    float* drawn = &token_floats[static_cast<size_t>(token) * kHidden];
    for (int column = 0; column < kHidden; ++column) {
      drawn[column] = rng.normal();
    }
    for (int start = 0; start < kHidden; start += kActivationScaleBlock) {
      drawn[start + rng.next() % kActivationScaleBlock] *= 6.0f;
    }
    quantizeActivationRow(drawn,
                          &token_values[static_cast<size_t>(token) * kHidden],
                          &token_scales[static_cast<size_t>(token) *
                                        (kHidden / kActivationScaleBlock)],
                          kHidden);
  }

  std::vector<int8_t> gathered(static_cast<size_t>(gathered_rows) * kHidden);
  std::vector<float> gathered_scales(static_cast<size_t>(gathered_rows) *
                                     (kHidden / kActivationScaleBlock));
  std::vector<float> gathered_floats(static_cast<size_t>(gathered_rows) * kHidden);
  for (int row = 0; row < gathered_rows; ++row) {
    const int token = row_token[static_cast<size_t>(row)];
    const size_t source = static_cast<size_t>(token) * kHidden;
    const size_t destination = static_cast<size_t>(row) * kHidden;
    std::memcpy(&gathered[destination], &token_values[source], kHidden);
    std::memcpy(&gathered_floats[destination], &token_floats[source],
                sizeof(float) * kHidden);
    std::memcpy(&gathered_scales[static_cast<size_t>(row) *
                                 (kHidden / kActivationScaleBlock)],
                &token_scales[static_cast<size_t>(token) *
                              (kHidden / kActivationScaleBlock)],
                sizeof(float) * (kHidden / kActivationScaleBlock));
  }

  // -- upload ---------------------------------------------------------------
  uint8_t* device_slab = nullptr;
  float* device_tensor_scales = nullptr;
  int8_t* device_activations = nullptr;
  float* device_activation_scales = nullptr;
  float* device_gate_up = nullptr;
  int8_t* device_down_activations = nullptr;
  float* device_down_activation_scales = nullptr;
  float* device_down = nullptr;
  int32_t* device_expert_ids = nullptr;
  int32_t* device_slot_offsets = nullptr;
  CHECK(cudaMalloc(&device_slab, slab.size()));
  CHECK(cudaMalloc(&device_tensor_scales, tensor_scales.size() * sizeof(float)));
  CHECK(cudaMalloc(&device_activations, gathered.size()));
  CHECK(cudaMalloc(&device_activation_scales, gathered_scales.size() * sizeof(float)));
  const size_t gate_up_elements = static_cast<size_t>(gathered_rows) * 2 * kIntermediate;
  const size_t down_elements = static_cast<size_t>(gathered_rows) * kHidden;
  CHECK(cudaMalloc(&device_gate_up, gate_up_elements * sizeof(float)));
  CHECK(cudaMalloc(&device_down_activations,
                   static_cast<size_t>(gathered_rows) * kIntermediate));
  CHECK(cudaMalloc(&device_down_activation_scales,
                   static_cast<size_t>(gathered_rows) *
                       (kIntermediate / kActivationScaleBlock) * sizeof(float)));
  CHECK(cudaMalloc(&device_down, down_elements * sizeof(float)));
  CHECK(cudaMalloc(&device_expert_ids, slot_experts.size() * sizeof(int32_t)));
  CHECK(cudaMalloc(&device_slot_offsets, slot_offsets.size() * sizeof(int32_t)));
  CHECK(cudaMemcpy(device_slab, slab.data(), slab.size(), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(device_tensor_scales, tensor_scales.data(),
                   tensor_scales.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(device_activations, gathered.data(), gathered.size(),
                   cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(device_activation_scales, gathered_scales.data(),
                   gathered_scales.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(device_expert_ids, slot_experts.data(),
                   slot_experts.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(device_slot_offsets, slot_offsets.data(),
                   slot_offsets.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

  // -- launch ---------------------------------------------------------------
  // One launch per expert per phase, which is the shape the engine issues: the
  // tier's expert slabs are pool slots resolved by pointer, so a grouped launch
  // over the whole list would need a device pointer table. `--priced-slots` and
  // `--balanced-rows` keep the same loop, so every arm below is per-expert and
  // the numbers are comparable with the forward's family time.
  const int row_tiles = (largest_slot + kRowsPerTile - 1) / kRowsPerTile;
  const dim3 gate_up_grid(row_tiles, 2 * (kIntermediate / 64), 1);
  const dim3 down_grid(row_tiles, kHidden / 64, 1);

  auto launch_gate_up = [&]() {
    for (int slot = 0; slot < slot_count; ++slot) {
      const int expert = slot_experts[static_cast<size_t>(slot)];
      const int first_row = slot_offsets[static_cast<size_t>(slot)];
      const int rows = slot_offsets[static_cast<size_t>(slot) + 1] - first_row;
      const uint8_t* blob = device_slab + static_cast<size_t>(expert) * blob_bytes;
      expert_int8_mma_gate_up<<<gate_up_grid, 128>>>(
          device_activations + static_cast<long>(first_row) * kHidden,
          device_activation_scales +
              static_cast<long>(first_row) * (kHidden / kActivationScaleBlock),
          nullptr, blob + kGatePackedOffset, blob + kGateScaleOffset,
          tensor_scales[static_cast<size_t>(expert) * 3 + 0], blob + kUpPackedOffset,
          blob + kUpScaleOffset, tensor_scales[static_cast<size_t>(expert) * 3 + 1],
          device_gate_up + static_cast<long>(first_row) * 2 * kIntermediate,
          kHidden, kIntermediate, rows);
    }
  };
  auto launch_silu = [&]() {
    const int blocks = (kIntermediate / kWarpActivationElements) / 4;
    expert_int8_silu_mul_quantize<<<gathered_rows * blocks, 128>>>(
        device_gate_up, device_down_activations, device_down_activation_scales,
        kIntermediate, kIntermediate, gathered_rows);
  };
  auto launch_down = [&]() {
    for (int slot = 0; slot < slot_count; ++slot) {
      const int expert = slot_experts[static_cast<size_t>(slot)];
      const int first_row = slot_offsets[static_cast<size_t>(slot)];
      const int rows = slot_offsets[static_cast<size_t>(slot) + 1] - first_row;
      const uint8_t* blob = device_slab + static_cast<size_t>(expert) * blob_bytes;
      expert_int8_mma_down<<<down_grid, 128>>>(
          device_down_activations +
              static_cast<long>(first_row) * kIntermediate,
          device_down_activation_scales +
              static_cast<long>(first_row) * (kIntermediate / kActivationScaleBlock),
          nullptr, blob + kDownPackedOffset, blob + kDownScaleOffset,
          tensor_scales[static_cast<size_t>(expert) * 3 + 2],
          device_down + static_cast<long>(first_row) * kHidden, nullptr, kIntermediate,
          kHidden, rows);
    }
  };
  auto launch_family = [&]() {
    launch_gate_up();
    launch_silu();
    launch_down();
  };

  launch_family();
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());

  // -- correctness ----------------------------------------------------------
  std::vector<float> host_gate_up(gate_up_elements);
  std::vector<float> host_down(down_elements);
  CHECK(cudaMemcpy(host_gate_up.data(), device_gate_up,
                   gate_up_elements * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(host_down.data(), device_down, down_elements * sizeof(float),
                   cudaMemcpyDeviceToHost));

  uint64_t gate_up_compared = 0;
  uint64_t gate_up_mismatch = 0;
  uint64_t down_compared = 0;
  uint64_t down_mismatch = 0;
  double worst_error_over_bound = 0.0;
  double oracle_squares = 0.0;
  double error_squares = 0.0;
  double quantiser_compared = 0.0;
  uint64_t quantiser_mismatch = 0;
  int worst_quantum = 0;
  double scale_compared = 0.0;
  uint64_t scale_mismatch = 0;

  // I-148's non-vacuity counter: how many compared slots had more than one row
  // tile. Declared before the block because the exit code reads it too, and a
  // gate that compared only the easy shape must not exit zero.
  int sampled_rows_beyond_one_tile = 0;

  if (options.reference) {
    // The down projection's activation as the device produced it: the integer
    // path is checked on the bytes the kernel actually consumed, so silu's
    // transcendental (whose expf is not the host's) cannot hide inside the
    // comparison.
    std::vector<int8_t> down_values(static_cast<size_t>(gathered_rows) * kIntermediate);
    std::vector<float> down_scales(static_cast<size_t>(gathered_rows) *
                                   (kIntermediate / kActivationScaleBlock));
    CHECK(cudaMemcpy(down_values.data(), device_down_activations,
                     down_values.size(), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(down_scales.data(), device_down_activation_scales,
                     down_scales.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // The quantiser on its own, fed the f32 the device produced: this isolates
    // the `Q8_1` step (which must be bit-identical) from `expf` (which cannot
    // be, since the device's and the host's implementations differ in the last
    // bit).
    std::vector<int8_t> expected_values(down_values.size());
    std::vector<float> expected_scales(down_scales.size());
    std::vector<float> row_floats(kIntermediate);
    for (int row = 0; row < gathered_rows; ++row) {
      const float* gate =
          &host_gate_up[static_cast<size_t>(row) * 2 * kIntermediate];
      for (int column = 0; column < kIntermediate; ++column) {
        row_floats[column] = silu(gate[column]) * gate[kIntermediate + column];
      }
      quantizeActivationRow(
          row_floats.data(),
          &expected_values[static_cast<size_t>(row) * kIntermediate],
          &expected_scales[static_cast<size_t>(row) *
                           (kIntermediate / kActivationScaleBlock)],
          kIntermediate);
    }
    for (size_t index = 0; index < down_values.size(); ++index) {
      quantiser_compared += 1.0;
      const int difference = down_values[index] == expected_values[index]
                                 ? 0
                                 : std::abs(static_cast<int>(down_values[index]) -
                                            static_cast<int>(expected_values[index]));
      quantiser_mismatch += difference == 0 ? 0 : 1;
      worst_quantum = std::max(worst_quantum, difference);
    }
    for (size_t index = 0; index < down_scales.size(); ++index) {
      scale_compared += 1.0;
      scale_mismatch +=
          std::memcmp(&down_scales[index], &expected_scales[index], sizeof(float)) == 0
              ? 0
              : 1;
    }

    // The bit-identical claim, on real weights: every output element of the
    // sampled slots, for both launches. The accuracy arm rides in the same loop
    // over a small window of rows and columns, because the FP4 reference it
    // needs is the expensive part and its size is not the claim.
    //
    // **The sample is the widest slot, not the first two, and every row of it.**
    // I-148: this loop used to cap each compared slot at `kRowsPerTile` rows, so
    // no compared slot could ever hold a second row tile - and a store that
    // wrote tile-local rows into an unoffset pointer was green here for hours
    // while it corrupted every expert with more than 64 rows. A gate that
    // samples the easy case is worse than no gate, so the slot with the most
    // rows is always one of the compared slots and all of its rows are compared.
    std::vector<int> sampled_slots;
    int widest_slot = 0;
    for (int slot = 1; slot < slot_count; ++slot) {
      if (slot_rows[static_cast<size_t>(slot)] >
          slot_rows[static_cast<size_t>(widest_slot)]) {
        widest_slot = slot;
      }
    }
    sampled_slots.push_back(widest_slot);
    for (int slot = 0;
         slot < slot_count &&
         static_cast<int>(sampled_slots.size()) < options.sampled_slots;
         ++slot) {
      if (slot != widest_slot) {
        sampled_slots.push_back(slot);
      }
    }
    std::vector<int8_t> weight_values(static_cast<size_t>(kHidden));
    std::vector<uint8_t> weight_scales(static_cast<size_t>(kHidden / kWeightScaleBlock));
    std::vector<float> weight_oracle(static_cast<size_t>(kHidden));
    std::vector<float> activation_floats(static_cast<size_t>(kHidden));
    for (const int slot : sampled_slots) {
      const int expert = slot_experts[static_cast<size_t>(slot)];
      // Every row the slot has: the second tile is the case under test, so
      // capping this at one tile is exactly the blindness I-148 found.
      const int rows = slot_rows[static_cast<size_t>(slot)];
      if (rows > kRowsPerTile) {
        sampled_rows_beyond_one_tile += 1;
      }
      const int first_row = slot_offsets[static_cast<size_t>(slot)];
      for (int projection = 0; projection < 3; ++projection) {
        const int contracted = contracted_columns[projection];
        const int outputs = output_rows[projection];
        const uint8_t* blob = &slab[static_cast<size_t>(expert) * blob_bytes];
        const uint8_t* packed = blob + packed_offsets[projection];
        const uint8_t* scales = blob + packe_scale_offsets[projection];
        const float scale_2 =
            tensor_scales[static_cast<size_t>(expert) * 3 + projection];
        const int scale_ld = contracted / kWeightScaleBlock;
        const int block_count = contracted / kWeightScaleBlock;
        for (int output = 0; output < outputs; ++output) {
          for (int half = 0; half < contracted / 2; ++half) {
            const uint8_t pair =
                packed[static_cast<size_t>(output) * (contracted / 2) + half];
            weight_values[static_cast<size_t>(half) * 2] = encodeCode(pair & 0x0f);
            weight_values[static_cast<size_t>(half) * 2 + 1] = encodeCode(pair >> 4);
          }
          for (int block = 0; block < block_count; ++block) {
            weight_scales[static_cast<size_t>(block)] =
                scales[static_cast<size_t>(output) * scale_ld + block];
          }
          // The FP4/f32 reference: the weights the checkpoint holds,
          // dequantised, ready for the oracle dot.
          for (int column = 0; column < contracted; ++column) {
            const uint8_t pair =
                packed[static_cast<size_t>(output) * (contracted / 2) + column / 2];
            const uint32_t code = (column % 2 == 0) ? (pair & 0x0f) : (pair >> 4);
            weight_oracle[static_cast<size_t>(column)] =
                fp4Value(code) *
                e4m3ToF32(weight_scales[static_cast<size_t>(column / kWeightScaleBlock)]) *
                scale_2;
          }
          for (int index = 0; index < rows; ++index) {
            const int row = first_row + index;
            const int8_t* activation = nullptr;
            const float* activation_scale = nullptr;
            if (projection < 2) {
              activation = &gathered[static_cast<size_t>(row) * kHidden];
              activation_scale = &gathered_scales[static_cast<size_t>(row) *
                                                  (kHidden / kActivationScaleBlock)];
            } else {
              activation = &down_values[static_cast<size_t>(row) * kIntermediate];
              activation_scale = &down_scales[static_cast<size_t>(row) *
                                              (kIntermediate / kActivationScaleBlock)];
            }
            const float want = dotInt8Row(activation, activation_scale,
                                          weight_values.data(),
                                          weight_scales.data(), scale_2, contracted);
            const float got = projection < 2
                                  ? host_gate_up[static_cast<size_t>(row) *
                                                     (2 * kIntermediate) +
                                                 projection * kIntermediate + output]
                                  : host_down[static_cast<size_t>(row) * kHidden +
                                              output];
            if ((projection < 2 ? gate_up_mismatch : down_mismatch) < 4 &&
                std::memcmp(&want, &got, sizeof(float)) != 0) {
              std::printf("    mismatch slot %d expert %d projection %d output %d"
                          " index %d: got %.9g want %.9g (got bits %08x want "
                          "bits %08x)\n",
                          slot, expert, projection, output, index, got, want,
                          *reinterpret_cast<const uint32_t*>(&got),
                          *reinterpret_cast<const uint32_t*>(&want));
              std::printf("      scale_2 %.9g  w[0..3] %d %d %d %d  s[0..1] %u %u"
                          "  e4m3(s0) %.9g  a[0..3] %d %d %d %d  as[0] %.9g\n",
                          scale_2, weight_values[0], weight_values[1],
                          weight_values[2], weight_values[3],
                          static_cast<unsigned>(weight_scales[0]),
                          static_cast<unsigned>(weight_scales[1]),
                          e4m3ToF32(weight_scales[0]), activation[0],
                          activation[1], activation[2], activation[3],
                          activation_scale[0]);
            }
            if (projection < 2) {
              gate_up_compared += 1;
              gate_up_mismatch +=
                  std::memcmp(&want, &got, sizeof(float)) == 0 ? 0 : 1;
            } else {
              down_compared += 1;
              down_mismatch +=
                  std::memcmp(&want, &got, sizeof(float)) == 0 ? 0 : 1;
            }

            // Accuracy against the oracle, on the drawn f32 activation the
            // quantiser saw: gate and up only, because the down projection's
            // reference needs the silu chain in f32 and it is the same
            // arithmetic - the integer path is bit-checked above on the
            // device's own activation.
            if (projection < 2 && index < options.accuracy_rows &&
                output < options.accuracy_columns) {
              for (int column = 0; column < contracted; ++column) {
                activation_floats[static_cast<size_t>(column)] =
                    gathered_floats[static_cast<size_t>(row) * kHidden + column];
              }
              const float oracle = oracleDot(activation_floats.data(),
                                             weight_oracle.data(), contracted);
              oracle_squares += static_cast<double>(oracle) *
                                static_cast<double>(oracle);
              const double difference =
                  static_cast<double>(got) - static_cast<double>(oracle);
              error_squares += difference * difference;
              // Every activation element is off by at most its own block's
              // `amax / 254`, so one output moves by at most
              // `sum |w| * amax / 254` summed over 32-element blocks.
              double bound = 0.0;
              for (int start = 0; start < contracted; start += kActivationScaleBlock) {
                double largest = 0.0;
                double block_magnitude = 0.0;
                for (int offset = 0; offset < kActivationScaleBlock; ++offset) {
                  const int column = start + offset;
                  largest = std::fmax(
                      largest,
                      std::fabs(static_cast<double>(
                          gathered_floats[static_cast<size_t>(row) * kHidden + column])));
                  block_magnitude += std::fabs(static_cast<double>(
                      weight_oracle[static_cast<size_t>(column)]));
                }
                bound += block_magnitude * largest / (2.0 * 127.0);
              }
              const double ratio = std::fabs(difference) / bound;
              worst_error_over_bound =
                  ratio > worst_error_over_bound ? ratio : worst_error_over_bound;
            }
          }
        }
      }
    }
  }

  const double gate_up_ms = timeLaunches(launch_gate_up, options.iters, options.warmups);
  const double silu_ms = timeLaunches(launch_silu, options.iters, options.warmups);
  const double down_ms = timeLaunches(launch_down, options.iters, options.warmups);
  const double family_ms = timeLaunches(launch_family, options.iters, options.warmups);
  const double layer_wall_ms = family_ms;
  const double family_per_chunk_s = layer_wall_ms * kLayers / 1000.0;
  const double per_token_us = family_per_chunk_s * 1e6 / options.tokens;
  const double ms_per_token = family_per_chunk_s * 1000.0 / options.tokens;

  const double real_flops = static_cast<double>(gathered_rows) * 3.0 * 2.0 *
                            kIntermediate * kHidden;
  const double padded_flops = static_cast<double>(filled_capacity) * 3.0 * 2.0 *
                              kIntermediate * kHidden;
  const double achieved = padded_flops / (layer_wall_ms * 1e9);

  std::printf("\n--- %s ---------------------------------------------\n",
              options.priced_slots > 0 ? "priced shape"
              : options.balanced_rows > 0 ? "balanced grouping"
                                          : "grouped shape");
  std::printf("chunk %d tokens, %d top-k, %d slots, %d gathered rows, "
              "largest slot %d rows\n",
              options.tokens, kTopK, slot_count, gathered_rows, largest_slot);
  std::printf("tile fill: %d of %d rows = %.1f %%\n", gathered_rows,
              filled_capacity,
              100.0 * gathered_rows / static_cast<double>(filled_capacity));
  std::printf("launches per layer: 3 (gate+up, silu-mul+Q8_1, down); "
              "%d per chunk of 4096 tokens\n",
              3 * kLayers);
  std::printf("  gate+up   %9.4f ms per layer\n", gate_up_ms);
  std::printf("  silu+Q8_1 %9.4f ms per layer\n", silu_ms);
  std::printf("  down      %9.4f ms per layer\n", down_ms);
  std::printf("  family    %9.4f ms per layer (event-timed sequence)\n",
              family_ms);
  std::printf("family x %d layers = %.4f s/chunk(%d) = %.2f us/token = "
              "%.4f ms/token\n",
              kLayers, family_per_chunk_s, options.tokens, per_token_us,
              ms_per_token);
  std::printf("  priced bar: 0.3199 s/chunk(4096) = 78.1 us/token; this run is "
              "%.2fx it\n",
              per_token_us / 78.1);
  std::printf("  today's expert family: 8.00 ms/token; this is %.1fx cheaper\n",
              8.00 / ms_per_token);
  std::printf("  MMA throughput on the padded FLOP: %.2f TFLOP/s "
              "(%.0f GFLOP real, %.0f GFLOP padded)\n",
              achieved, real_flops / 1e9, padded_flops / 1e9);

  if (options.reference) {
    std::printf("\ncorrectness\n");
    std::printf("  int8 x Q8_1 bit-identical to expert_int8.dotInt8Row: "
                "gate/up %llu of %llu differ, down %llu of %llu differ\n",
                static_cast<unsigned long long>(gate_up_mismatch),
                static_cast<unsigned long long>(gate_up_compared),
                static_cast<unsigned long long>(down_mismatch),
                static_cast<unsigned long long>(down_compared));
    std::printf("  Q8_1 quantiser on the device's own f32: %llu of %.0f values "
                "differ, by at most %d quantum; %llu of %.0f scales differ\n",
                static_cast<unsigned long long>(quantiser_mismatch),
                quantiser_compared, worst_quantum,
                static_cast<unsigned long long>(scale_mismatch), scale_compared);
    std::printf("  W4A8 against the FP4/f32 oracle: rel rms %.3e, worst "
                "|error|/bound %.1f %%\n",
                std::sqrt(error_squares / oracle_squares),
                100.0 * worst_error_over_bound);
    // I-148's non-vacuity guard: a comparison in which no slot had a second row
    // tile cannot see a per-tile store origin, which is the class it is here
    // for. Refuse rather than report a pass over the easy shape.
    if (sampled_rows_beyond_one_tile == 0) {
      std::printf(
          "  VACUOUS SAMPLE: no compared slot had more than %d rows, so the "
          "second row tile was never compared (I-148)\n",
          kRowsPerTile);
    }
  }

  std::printf(
      "\nprovenance: real layer-0 expert weights from %s, drawn activations "
      "(no capture of the\n  engine's MoE input exists in this lane), %d timing "
      "iterations, %d warm-ups, CUDA events,\n  one card, weights VRAM-resident "
      "- no fetch, single-buffered shared, plain 64x64x32 tile.\n",
      kShard, options.iters, options.warmups);

  CHECK(cudaFree(device_slab));
  CHECK(cudaFree(device_tensor_scales));
  CHECK(cudaFree(device_activations));
  CHECK(cudaFree(device_activation_scales));
  CHECK(cudaFree(device_gate_up));
  CHECK(cudaFree(device_down_activations));
  CHECK(cudaFree(device_down_activation_scales));
  CHECK(cudaFree(device_down));
  CHECK(cudaFree(device_expert_ids));
  CHECK(cudaFree(device_slot_offsets));
  if (options.reference && sampled_rows_beyond_one_tile == 0) {
    std::printf("expert-int8-grouped: the correctness sample compared no row "
                "beyond the first tile, so it cannot see a per-tile store "
                "origin; exiting non-zero (I-148)\n");
    return 3;
  }
  return 0;
}
