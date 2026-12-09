//! The public hardware boundary: the one `hw/` file the rest of the engine
//! may import.
//!
//! `tools/invariants.py` (G1) forbids every other directory from importing
//! `hw/cuda_driver.zig` or `hw/cuda_context.zig`. The point is not ceremony:
//! those two files expose the raw driver entry-point table (`functions`,
//! `check_result`) and the ABI types behind it. Keeping them private to `hw/`
//! means engine code cannot reach a raw `cuMemAlloc`/`cuLaunchKernel` even by
//! accident, and the typed handles below are the only door.
//!
//! The re-exports are intentionally explicit, not `pub const cuda_driver =
//! @import(...)`: a whole-module alias would re-export `functions` too and the
//! boundary would again exist in name only (I-028, G1).

const raw_context = @import("cuda_context.zig");
const raw_driver = @import("cuda_driver.zig");
const raw_load_session = @import("load_session.zig");
const raw_staging = @import("staging.zig");
const raw_typed_buffer = @import("typed_buffer.zig");

/// Typed driver-resource handles. Each owns exactly one driver resource.
pub const cuda_context = struct {
    pub const Context = raw_context.Context;
    pub const DeviceBuffer = raw_context.DeviceBuffer;
    pub const PinnedHostBuffer = raw_context.PinnedHostBuffer;
    pub const MappedHostBuffer = raw_context.MappedHostBuffer;
    pub const Stream = raw_context.Stream;
    pub const Event = raw_context.Event;
    pub const DriverError = raw_context.DriverError;
};

/// Device enumeration and version queries. The raw symbol table is absent.
pub const cuda_driver = struct {
    pub const Device = raw_driver.Device;
    pub const DevicePtr = raw_driver.DevicePtr;
    pub const DriverError = raw_driver.DriverError;
    pub const DriverVersion = raw_driver.DriverVersion;
    pub const device_count_max = raw_driver.device_count_max;
    pub const device_name_bytes_max = raw_driver.device_name_bytes_max;
    pub const driver_version_bytes_max = raw_driver.driver_version_bytes_max;
    pub const pci_bus_id_bytes_max = raw_driver.pci_bus_id_bytes_max;

    /// Enumerates the devices this process can use, into `devices`.
    pub const query_devices = raw_driver.query_devices;

    /// Whether `from` can reach `to`'s memory through peer access.
    pub const can_access_peer = raw_driver.can_access_peer;

    /// The CUDA API version the driver implements.
    pub const cuda_api_version = raw_driver.cuda_api_version;

    /// The display-driver version, read from procfs.
    pub const display_driver_version = raw_driver.display_driver_version;
};

/// The device half of the weight-load pipeline (I-038 pass 1b): one arena, one
/// stream, a 64 MiB staging buffer and the copy itself, because a driver call
/// may only happen inside `hw/`. Rust owns the mapping and lends it for the
/// call; nothing here retains a pointer the caller lends.
pub const load_session = struct {
    pub const Extent = raw_load_session.Extent;
    pub const Session = raw_load_session.Session;

    pub const chunk_bytes = raw_load_session.chunk_bytes;
    pub const witness_prime = raw_load_session.witness_prime;

    pub const code_ok = raw_load_session.code_ok;
    pub const code_invalid_argument = raw_load_session.code_invalid_argument;
    pub const code_out_of_range = raw_load_session.code_out_of_range;
    pub const code_refused = raw_load_session.code_refused;
    pub const code_no_devices = raw_load_session.code_no_devices;
    pub const code_capacity = raw_load_session.code_capacity;
};

/// A pinned host window a caller copies **through**. The loop, the copy and the
/// wait for it are the window's, so "refill the window before its copy landed"
/// - defect `9ebe28f` - is not a statement this API can express.
pub const staging = struct {
    pub const StagingWindow = raw_staging.StagingWindow;
    pub const Lease = raw_staging.Lease;
    pub const Moved = raw_staging.Moved;
};

/// Device buffers that carry their element dtype (I-079). `Buffer(f32)` and
/// `Buffer(bf16)` are different types, so a kernel wrapper that declares one
/// cannot be handed the other: the `moe_quantize_gathered` defect — an f32
/// buffer read as bf16 — is a compile error at the call site.
pub const typed_buffer = struct {
    pub const Bf16 = raw_typed_buffer.Bf16;
    pub const Fp4Pair = raw_typed_buffer.Fp4Pair;
    pub const Ue4m3 = raw_typed_buffer.Ue4m3;
    pub const ElementType = raw_typed_buffer.ElementType;
    pub const Buffer = raw_typed_buffer.Buffer;
    pub const elementOf = raw_typed_buffer.elementOf;
    pub const requireElementUnits = raw_typed_buffer.requireElementUnits;
};

test {
    _ = @import("cuda_context.zig");
    _ = @import("cuda_driver.zig");
    _ = @import("epochs.zig");
    _ = @import("load_session.zig");
    _ = @import("staging.zig");
    _ = @import("typed_buffer.zig");
}
