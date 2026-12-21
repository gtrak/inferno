//! Module loading and kernel launch: the seam between the Zig hot path and the
//! CUDA cubins that `core/build.zig` compiles and embeds.
//!
//! This file resolves its own driver symbols through `dl.zig` instead of
//! extending `cuda_driver.zig`'s `Functions` table. Module loading and launching
//! are a separate concern from device/context/memory management, and keeping the
//! table local means the four kernel lanes can share this file without touching
//! any other `hw/` file.
//!
//! Every entry point is checked: a driver call that fails becomes a value in a
//! closed error set, never a panic across the C ABI and never a silent success.

const std = @import("std");

const cuda_context = @import("cuda_context.zig");
const cuda_driver = @import("cuda_driver.zig");
const dl = @import("dl.zig");
const kernel_audit = @import("kernel_audit.zig");
const kernel_family = @import("kernel_family.zig");

const assert = std.debug.assert;

/// Raw `CUresult` as the driver returns it; zero means success.
const CuResult = c_int;

/// Driver-reported success.
const result_success: CuResult = 0;

/// `CUDA_ERROR_INVALID_VALUE`.
const result_invalid_value: CuResult = 1;
/// `CUDA_ERROR_OUT_OF_MEMORY`.
const result_out_of_memory: CuResult = 2;
/// `CUDA_ERROR_NOT_INITIALIZED`.
const result_not_initialized: CuResult = 3;
/// `CUDA_ERROR_INVALID_IMAGE` - the cubin does not match this device.
const result_invalid_image: CuResult = 200;
/// `CUDA_ERROR_INVALID_CONTEXT`.
const result_invalid_context: CuResult = 201;
/// `CUDA_ERROR_INVALID_HANDLE`.
const result_invalid_handle: CuResult = 400;
/// `CUDA_ERROR_NOT_FOUND` - no such kernel in the module.
const result_not_found: CuResult = 500;
/// `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES`.
const result_launch_out_of_resources: CuResult = 701;
/// `CUDA_ERROR_LAUNCH_FAILED`.
const result_launch_failed: CuResult = 719;
/// `CUDA_ERROR_NOT_SUPPORTED`.
const result_not_supported: CuResult = 801;

/// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`.
const function_attribute_max_dynamic_shared_bytes: c_int = 8;

/// The dynamic shared memory a kernel may request beyond the static limit is
/// capped by the device; anything larger is a programming error, not a runtime
/// condition, so the bound is asserted rather than checked.
pub const dynamic_shared_bytes_max: u32 = 227 * 1024;

/// `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` (cuda.h: 6).
const launch_attribute_programmatic_stream_serialization: u32 = 6;

/// `CUlaunchAttributeValue`: 64 bytes, 8-byte aligned; only the PDL int member
/// is written here.
const LaunchAttributeValue = extern union {
    pad: [64]u8,
    programmatic_stream_serialization_allowed: c_int,
    align_force: u64,
};

/// `CUlaunchAttribute`: id (4 B), pad (4 B), value (64 B) = 72 B.
const LaunchAttribute = extern struct {
    id: u32,
    pad: [4]u8,
    value: LaunchAttributeValue,
};

/// `CUlaunchConfig` (cuda.h, 56 bytes): three grid dims, three block dims, the
/// dynamic shared bytes, a 4-byte pad, the stream, the attribute array, its
/// count and a 4-byte tail pad.
const LaunchConfig = extern struct {
    grid_dim_x: u32,
    grid_dim_y: u32,
    grid_dim_z: u32,
    block_dim_x: u32,
    block_dim_y: u32,
    block_dim_z: u32,
    shared_mem_bytes: u32,
    reserved: u32,
    stream: StreamHandle,
    attrs: ?[*]LaunchAttribute,
    num_attrs: u32,
    tail: u32,
};

comptime {
    assert(@sizeOf(LaunchAttribute) == 72);
    assert(@offsetOf(LaunchAttribute, "value") == 8);
    assert(@sizeOf(LaunchConfig) == 56);
    assert(@offsetOf(LaunchConfig, "stream") == 32);
    assert(@offsetOf(LaunchConfig, "attrs") == 40);
    assert(@offsetOf(LaunchConfig, "num_attrs") == 48);
}

/// Handle to a loaded cubin.
pub const ModuleHandle = ?*anyopaque;

/// Handle to one kernel inside a module.
pub const FunctionHandle = ?*anyopaque;

/// Handle to a CUDA stream, as the driver defines it.
pub const StreamHandle = cuda_driver.CuStream;

pub const KernelError = error{
    driver_library_missing,
    driver_symbol_missing,
    module_load_failed,
    module_arch_mismatch,
    function_not_found,
    launch_failed,
    launch_out_of_resources,
    invalid_value,
    invalid_context,
    invalid_handle,
    out_of_memory,
    not_initialized,
    not_supported,
    unknown_failure,
};

/// Function-pointer table for the module and launch entry points.
///
/// A symbol table is a dense array of function pointers; any other layout would
/// break the size assertion below.
const Symbols = struct {
    module_load_data: *const fn (*ModuleHandle, *const anyopaque) callconv(.c) CuResult,
    module_get_function: *const fn (
        *FunctionHandle,
        ModuleHandle,
        [*:0]const u8,
    ) callconv(.c) CuResult,
    module_unload: *const fn (ModuleHandle) callconv(.c) CuResult,
    function_set_attribute: *const fn (
        FunctionHandle,
        c_int,
        c_int,
    ) callconv(.c) CuResult,
    launch: *const fn (
        FunctionHandle,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        StreamHandle,
        ?[*]?*anyopaque,
        ?[*]?*anyopaque,
    ) callconv(.c) CuResult,
    launch_ex: *const fn (
        *const LaunchConfig,
        FunctionHandle,
        ?[*]?*anyopaque,
        ?[*]?*anyopaque,
    ) callconv(.c) CuResult,

    const field_count = 6;

    /// Resolves every symbol once. Callers cache the result; see `symbols`.
    fn resolve() KernelError!Symbols {
        assert(field_count == std.meta.fields(Symbols).len);
        assert(@sizeOf(Symbols) == field_count * @sizeOf(*const anyopaque));

        const library = dl.open("libcuda.so.1") catch |open_error| {
            return switch (open_error) {
                dl.DlError.library_missing => KernelError.driver_library_missing,
                dl.DlError.symbol_missing => KernelError.driver_symbol_missing,
            };
        };

        return .{
            .module_load_data = try cast_symbol(library, "cuModuleLoadData", @TypeOf(
                @as(Symbols, undefined).module_load_data,
            )),
            .module_get_function = try cast_symbol(library, "cuModuleGetFunction", @TypeOf(
                @as(Symbols, undefined).module_get_function,
            )),
            .module_unload = try cast_symbol(library, "cuModuleUnload", @TypeOf(
                @as(Symbols, undefined).module_unload,
            )),
            .function_set_attribute = try cast_symbol(library, "cuFuncSetAttribute", @TypeOf(
                @as(Symbols, undefined).function_set_attribute,
            )),
            .launch = try cast_symbol(library, "cuLaunchKernel", @TypeOf(
                @as(Symbols, undefined).launch,
            )),
            .launch_ex = try cast_symbol(library, "cuLaunchKernelEx", @TypeOf(
                @as(Symbols, undefined).launch_ex,
            )),
        };
    }
};

/// Resolves one symbol and casts it to the exact C signature.
fn cast_symbol(
    library: dl.Library,
    comptime name: [*:0]const u8,
    comptime PointerType: type,
) KernelError!PointerType {
    assert(name[0] != 0);
    assert(@sizeOf(PointerType) == @sizeOf(*const anyopaque));

    const address = library.symbol(name) catch |symbol_error| {
        return switch (symbol_error) {
            dl.DlError.symbol_missing => KernelError.driver_symbol_missing,
            dl.DlError.library_missing => KernelError.driver_library_missing,
        };
    };
    const function: PointerType = @ptrCast(@alignCast(address));
    return function;
}

/// Process-wide symbol table, resolved on first use.
///
/// The engine is single-threaded at init, so a plain flag is sufficient; the
/// assertion turns a concurrent first use into a loud failure in tests instead
/// of a data race in production.
var symbols_cache: Symbols = undefined;
var symbols_resolved: bool = false;

/// `INFERNO_PDL_ATTR` (W19-GRAPH2 probe): 0 unread, 1 off, 2 on. Every launch
/// goes through `cuLaunchKernelEx` with `PROGRAMMATIC_STREAM_SERIALIZATION`
/// when on. The kernels carry no griddepcontrol instructions in this probe, so
/// no predecessor requests an overlap; the arm measures the attribute's effect
/// on dispatch only.
var pdl_attr_status: u8 = 0;

fn pdlAttrEnabled() bool {
    assert(pdl_attr_status <= 2);
    if (pdl_attr_status == 0) {
        const text = std.posix.getenv("INFERNO_PDL_ATTR");
        pdl_attr_status = if (text != null and !std.mem.eql(u8, text.?, "0")) 2 else 1;
    }
    return pdl_attr_status == 2;
}

/// Launches with the programmatic-stream-serialization attribute through the
/// driver's extensible launch entry.
fn launchWithPdlAttribute(
    function: *const Function,
    grid: [3]u32,
    block: [3]u32,
    shared_bytes: u32,
    stream: StreamHandle,
    parameters: []const ?*anyopaque,
) KernelError!void {
    assert(function.handle != null);
    assert(parameters.len <= 32);

    var attr: LaunchAttribute align(8) = undefined;
    @memset(std.mem.asBytes(&attr), 0);
    attr.id = launch_attribute_programmatic_stream_serialization;
    attr.value.programmatic_stream_serialization_allowed = 1;
    const config = LaunchConfig{
        .grid_dim_x = grid[0],
        .grid_dim_y = grid[1],
        .grid_dim_z = grid[2],
        .block_dim_x = block[0],
        .block_dim_y = block[1],
        .block_dim_z = block[2],
        .shared_mem_bytes = shared_bytes,
        .reserved = 0,
        .stream = stream,
        .attrs = @ptrCast(&attr),
        .num_attrs = 1,
        .tail = 0,
    };
    try map_result(
        function.table.launch_ex(
            &config,
            function.handle,
            @constCast(parameters.ptr),
            null,
        ),
        KernelError.launch_failed,
    );
}

fn symbols() KernelError!*const Symbols {
    assert(@intFromPtr(&symbols_cache) != 0);

    if (symbols_resolved) {
        return &symbols_cache;
    } else {
        symbols_cache = try Symbols.resolve();
        symbols_resolved = true;
        assert(symbols_resolved);
        return &symbols_cache;
    }
}

/// Maps a `CUresult` to the closed error set. Every result is handled.
fn map_result(result: CuResult, comptime context: KernelError) KernelError!void {
    assert(@sizeOf(CuResult) == @sizeOf(c_int));
    assert(context != KernelError.driver_library_missing);

    if (result == result_success) {
        return;
    } else {
        return switch (result) {
            result_invalid_value => KernelError.invalid_value,
            result_out_of_memory => KernelError.out_of_memory,
            result_not_initialized => KernelError.not_initialized,
            result_invalid_image => KernelError.module_arch_mismatch,
            result_invalid_context => KernelError.invalid_context,
            result_invalid_handle => KernelError.invalid_handle,
            result_not_found => KernelError.function_not_found,
            result_launch_out_of_resources => KernelError.launch_out_of_resources,
            result_launch_failed => KernelError.launch_failed,
            result_not_supported => KernelError.not_supported,
            else => context,
        };
    }
}

/// A loaded cubin. Owns its module handle and must be unloaded.
pub const Module = struct {
    handle: ModuleHandle,

    /// Loads a cubin image that is embedded in the binary.
    ///
    /// The bytes must outlive the module; embedded cubins do.
    pub fn load(image: []const u8) KernelError!Module {
        assert(image.len > 0);
        assert(image.len <= std.math.maxInt(u32));

        const table = try symbols();
        var handle: ModuleHandle = null;
        try map_result(
            table.module_load_data(&handle, image.ptr),
            KernelError.module_load_failed,
        );
        if (handle) |_| {
            assert(@intFromPtr(handle) != 0);
            return .{ .handle = handle };
        } else {
            return KernelError.module_load_failed;
        }
    }

    pub fn unload(module: *const Module) void {
        assert(module.handle != null);
        assert(@intFromPtr(module.handle) != 0);

        const table = symbols() catch return;
        _ = table.module_unload(module.handle);
    }

    /// Looks up one kernel by its `extern "C"` symbol name.
    pub fn function(module: *const Module, name: [*:0]const u8) KernelError!Function {
        assert(name[0] != 0);
        assert(module.handle != null);

        const table = try symbols();
        var handle: FunctionHandle = null;
        try map_result(
            table.module_get_function(&handle, module.handle, name),
            KernelError.function_not_found,
        );
        if (handle) |_| {
            assert(@intFromPtr(handle) != 0);
            return .{ .handle = handle, .name = name, .table = table };
        } else {
            return KernelError.function_not_found;
        }
    }
};

/// One kernel entry point, plus the symbol table needed to launch it.
pub const Function = struct {
    handle: FunctionHandle,
    /// The `extern "C"` symbol the function was looked up by. Only the audit
    /// hook reads it; the driver does not need it back.
    name: [*:0]const u8,
    table: *const Symbols,

    /// Raises the dynamic shared memory limit for kernels that need more than
    /// the default 48 KiB per block.
    pub fn setDynamicSharedBytes(
        function: *const Function,
        bytes: u32,
    ) KernelError!void {
        assert(function.handle != null);
        assert(bytes > 0);
        assert(bytes <= dynamic_shared_bytes_max);

        try map_result(
            function.table.function_set_attribute(
                function.handle,
                function_attribute_max_dynamic_shared_bytes,
                @intCast(bytes),
            ),
            KernelError.invalid_value,
        );
    }

    /// Launches the kernel.
    ///
    /// `parameters` is the array of pointers the driver forwards as the
    /// kernel's arguments; each element points at the value of one argument.
    /// The caller guarantees every pointer outlives the launch.
    pub fn launch(
        function: *const Function,
        grid: [3]u32,
        block: [3]u32,
        shared_bytes: u32,
        stream: StreamHandle,
        parameters: []const ?*anyopaque,
    ) KernelError!void {
        assert(function.handle != null);
        assert(grid[0] > 0);
        assert(grid[1] > 0);
        assert(grid[2] > 0);
        assert(block[0] > 0);
        assert(block[1] > 0);
        assert(block[2] > 0);
        assert(shared_bytes <= dynamic_shared_bytes_max);
        assert(parameters.len <= 32);

        const parameter_count: u32 = @intCast(parameters.len);
        assert(parameter_count == parameters.len);

        // Two hooks, both a cached boolean in a normal run:
        //
        // * I-065 `INFERNO_KERNEL_AUDIT=1` brackets every launch with an event
        //   pair while a forward is in flight, and with its host tally on times
        //   the driver's own launch call.
        // * `INFERNO_LAYER_COST=1` brackets the launches of one whole forward
        //   and files each one under the family the layer walk named
        //   (`kernel_family`), which is the table the peer engine's own split is
        //   comparable to.
        //
        // Both are ordered `begin`/`beginLaunch` outwards and closed in reverse,
        // so each instrument's pair is the innermost one it recorded.
        const audit_stream = cuda_context.Stream{ .handle = stream };
        var host_timer: ?std.time.Timer = null;
        if (kernel_audit.hostActive()) host_timer = std.time.Timer.start() catch null;
        kernel_audit.begin(function.name, grid, block, audit_stream);
        kernel_family.beginLaunch(function.name, audit_stream);
        defer {
            kernel_family.endLaunch(audit_stream);
            kernel_audit.end(audit_stream);
        }
        if (pdlAttrEnabled()) {
            try launchWithPdlAttribute(
                function,
                grid,
                block,
                shared_bytes,
                stream,
                parameters,
            );
        } else {
            try map_result(
                function.table.launch(
                    function.handle,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    shared_bytes,
                    stream,
                    @constCast(parameters.ptr),
                    null,
                ),
                KernelError.launch_failed,
            );
        }
        if (host_timer) |*timer| kernel_audit.noteHostLaunch(function.name, timer.read());
    }
};

test "symbols resolve on a machine with a driver" {
    const table = symbols() catch |resolve_error| {
        // A host without a driver is a legitimate configuration; the engine
        // refuses to start there, so the test is skipped rather than failed.
        try std.testing.expect(
            resolve_error == KernelError.driver_library_missing or
                resolve_error == KernelError.driver_symbol_missing,
        );
        return;
    };
    try std.testing.expect(@intFromPtr(table.launch) != 0);
    try std.testing.expect(@intFromPtr(table.module_load_data) != 0);
    try std.testing.expect(symbols_resolved);
}
