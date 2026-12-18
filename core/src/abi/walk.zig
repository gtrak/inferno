//! The ABI walk (I-079 part 2): `@typeInfo` over the 27 ABI `extern struct`s and
//! the `inferno_*` exports, rendered as two kinds of artifact.
//!
//! * the **Zig pin** (`core/src/abi/generated.zig`): every record's size,
//!   alignment and field offsets as literals, plus each export's arity, calling
//!   convention, return type and parameter type names. It is compiled into the
//!   core's tests, so a record that changes shape fails the build as well as the
//!   gate's regenerate-and-diff.
//! * the **Rust pins** (`host/src/load/abi_generated.rs`,
//!   `host/src/engine/loaded_abi_generated.rs`): `#[repr(C)]` mirrors hold the
//!   *declarations* on that side, and nothing on the Rust side checks them
//!   against Zig. Each generated pin is a `const` item comparing the mirror's
//!   size, alignment and every field offset against the numbers this walk
//!   measured, plus a field-type pin and an `extern "C" fn` pointer coercion, so
//!   a Rust declaration that drifts from the Zig one fails `cargo build` — not a
//!   test, the build.
//!
//! What the direction of each check buys, precisely:
//!
//! * the Rust pins are **live**: they compile against the hand-written
//!   declarations, so a Rust field renamed, reordered, retyped or a signature
//!   changed fails at the declaration.
//! * the Zig pin is **stale-detecting**, not discovery: it is generated from the
//!   same struct, so at generation time it always holds. It earns its place the
//!   moment someone edits a Zig record: the checked-in literals stop matching
//!   and the core build fails, naming the field, before anyone runs the gate.
//! * the gate step **regenerate-and-diff** is what catches the case where
//!   nobody edited anything yet but the artifact is no longer what the walk
//!   would emit — i.e. drift in either language since the artifact was blessed.

const std = @import("std");

const manifest = @import("manifest.zig");

const assert = std.debug.assert;

const load_api = @import("../weights/load_api.zig");
const load_session = @import("../hw/load_session.zig");
const loaded = @import("../model/loaded.zig");
const checkpoint = @import("../model/checkpoint.zig");

/// Named ABI types that are not records: opaque handles, whose Rust spelling is
/// a pointer to a Rust type of its own name.
const Opaque = struct {
    zig_type: type,
    rust_path: []const u8,
};

/// The handles and sessions the exports pass by pointer. Rust never looks
/// inside any of them, so their Rust spelling is a name, not a layout.
const opaques = [_]Opaque{
    .{ .zig_type = load_api.Session, .rust_path = "crate::load::ffi::inferno_load_session" },
    .{ .zig_type = load_session.Session, .rust_path = "crate::load::ffi::inferno_load_device" },
    .{ .zig_type = loaded.Model, .rust_path = "crate::load::ffi::inferno_loaded_model" },
    .{ .zig_type = loaded.Sequence, .rust_path = "crate::engine::loaded::inferno_loaded_sequence" },
    .{ .zig_type = checkpoint.Checkpoint, .rust_path = "crate::engine::loaded::inferno_loaded_checkpoint" },
};

/// One field of a record, as the walk found it.
const Field = struct {
    name: []const u8,
    type: type,
    offset: u64,
    size: u64,
};

/// One `extern struct`, as the walk found it.
const Layout = struct {
    size: u64,
    alignment: u64,
    fields: []const Field,
};

/// Renders one artifact by appending to a comptime string.
const Emitter = struct {
    text: []const u8 = "",

    /// Appends a formatted line.
    fn add(self: *Emitter, comptime format: []const u8, args: anytype) void {
        self.text = self.text ++ std.fmt.comptimePrint(format, args);
    }

    /// Appends text verbatim, for blocks whose braces are the artifact's own
    /// (Rust's `macro_rules!` bodies are not format strings).
    fn raw(self: *Emitter, comptime text: []const u8) void {
        self.text = self.text ++ text;
    }
};

/// The layout of one `extern struct`: every number below is the compiler's
/// answer, not a restatement.
fn layoutOf(comptime T: type) Layout {
    assert(@sizeOf(T) > 0);
    const info = @typeInfo(T);
    if (info != .@"struct") {
        @compileError(@typeName(T) ++ " is not a struct");
    }
    if (info.@"struct".layout != .@"extern") {
        @compileError(@typeName(T) ++ " is not an extern struct");
    }
    const fields = info.@"struct".fields;
    assert(fields.len > 0);
    comptime var described: [fields.len]Field = undefined;
    comptime var index: usize = 0;
    inline for (fields) |field| {
        described[index] = .{
            .name = field.name,
            .type = field.type,
            .offset = @offsetOf(T, field.name),
            .size = @sizeOf(field.type),
        };
        index += 1;
    }
    return .{ .size = @sizeOf(T), .alignment = @alignOf(T), .fields = &described };
}

/// The Rust spelling of a Zig type, as `host/`'s hand-written declarations have
/// it. The compiler holds every answer honest: a spelling that is wrong makes
/// the generated pin fail to compile against the declaration it pins.
fn rustSpelling(comptime T: type) []const u8 {
    assert(T != void);
    assert(T != noreturn);
    if (T == u8) return "u8";
    if (T == i8) return "i8";
    if (T == u16) return "u16";
    if (T == u32) return "u32";
    if (T == u64) return "u64";
    if (T == i32) return "i32";
    if (T == f32) return "f32";
    if (T == f64) return "f64";
    const info = @typeInfo(T);
    switch (info) {
        // A nullable pointer is a raw pointer in Rust: the `null` and the
        // address are the same field.
        .optional => return rustSpelling(info.optional.child),
        .pointer => |pointer| return std.fmt.comptimePrint(
            "{s}{s}",
            .{
                if (pointer.is_const) "*const " else "*mut ",
                rustSpelling(pointer.child),
            },
        ),
        .array => |array| return std.fmt.comptimePrint(
            "[{s}; {d}]",
            .{ rustSpelling(array.child), array.len },
        ),
        else => return rustNameOf(T),
    }
}

/// The Rust path of a named ABI type.
fn rustNameOf(comptime T: type) []const u8 {
    assert(@sizeOf(T) > 0);
    assert(manifest.records.len > 0);

    // The handles first: some are records in their own file (`loaded.Sequence`
    // is the cell Rust gets a pointer to) and the pointer, not the layout, is
    // what crosses.
    for (opaques) |handle| {
        if (handle.zig_type == T) {
            return handle.rust_path;
        }
    }
    for (manifest.records) |record| {
        if (record.zig_type == T) {
            return record.rust_path orelse @compileError(
                @typeName(T) ++ " has no Rust mirror, so it cannot be pinned there",
            );
        }
    }
    @compileError("no Rust spelling for " ++ @typeName(T));
}

/// One exported C function, as the walk found it.
const Export = struct {
    name: []const u8,
    /// The file the export lives in, as the artifact's `@import`s spell it.
    zig_module: []const u8,
    /// The Rust module that declares the mirror.
    rust_module: []const u8,
    /// Parameter type names, as `@typeName` answered them.
    params: []const []const u8,
    /// Return type name, or null for `void`.
    returns: ?[]const u8,
    /// Whether the export uses the C calling convention.
    is_c: bool,
};

/// Every `inferno_*` export of the three load-path files, in declaration order.
fn exportsOf(comptime namespace: type, comptime zig_module: []const u8) []const Export {
    assert(zig_module.len > 0);
    assert(@typeInfo(namespace) == .@"struct");

    comptime var found: []const Export = &.{};
    for (std.meta.declarations(namespace)) |declaration| {
        if (!std.mem.startsWith(u8, declaration.name, "inferno_")) {
            continue;
        }
        const value = @field(namespace, declaration.name);
        const info = @typeInfo(@TypeOf(value));
        if (info != .@"fn") {
            continue;
        }
        comptime var params: []const []const u8 = &.{};
        inline for (info.@"fn".params) |param| {
            const param_type = param.type orelse @compileError(
                declaration.name ++ " has a generic parameter",
            );
            params = params ++ &[_][]const u8{@typeName(param_type)};
        }
        const returns: ?[]const u8 = if (info.@"fn".return_type) |return_type|
            @typeName(return_type)
        else
            null;
        found = found ++ &[_]Export{.{
            .name = declaration.name,
            .zig_module = zig_module,
            .rust_module = manifest.rustModuleOf(declaration.name),
            .params = params,
            .returns = returns,
            .is_c = std.meta.eql(
                info.@"fn".calling_convention,
                std.builtin.CallingConvention.c,
            ),
        }};
    }
    return found;
}

/// Every export the walk covers, in namespace order.
fn exports() []const Export {
    comptime var all: []const Export = &.{};
    for (manifest.function_namespaces) |entry| {
        all = all ++ exportsOf(entry.namespace, entry.zig_module);
    }
    comptime std.debug.assert(all.len > 0);
    return all;
}

/// The Rust spelling of one parameter, honouring the named exceptions.
fn paramSpelling(comptime exported: Export, comptime index: usize, comptime T: type) []const u8 {
    assert(exported.name.len > 0);
    assert(index < exported.params.len);

    for (manifest.param_overrides) |override| {
        if (std.mem.eql(u8, override.function, exported.name) and override.index == index) {
            return override.rust;
        }
    }
    return rustSpelling(T);
}

/// The Zig type a parameter of an export has, by index.
fn paramTypeOf(comptime exported: Export, comptime index: usize) type {
    assert(index < exported.params.len);
    assert(exported.zig_module.len > 0);

    const namespace = namespaceOf(exported.zig_module);
    const value = @field(namespace, exported.name);
    return @typeInfo(@TypeOf(value)).@"fn".params[index].type.?;
}

/// The return type of an export, or `void`.
fn returnTypeOf(comptime exported: Export) type {
    assert(exported.name.len > 0);
    assert(exported.zig_module.len > 0);

    const namespace = namespaceOf(exported.zig_module);
    const value = @field(namespace, exported.name);
    return @typeInfo(@TypeOf(value)).@"fn".return_type.?;
}

fn namespaceOf(comptime zig_module: []const u8) type {
    assert(zig_module.len > 0);
    assert(manifest.function_namespaces.len > 0);

    for (manifest.function_namespaces) |entry| {
        if (std.mem.eql(u8, entry.zig_module, zig_module)) {
            return entry.namespace;
        }
    }
    @compileError("no namespace called " ++ zig_module);
}

/// The Zig pin artifact: literals the compiler must keep answering.
pub fn renderZig() []const u8 {
    assert(manifest.records.len > 0);
    assert(manifest.enums.len > 0);
    @setEvalBranchQuota(4_000_000);
    comptime var emitter = Emitter{};
    const out = &emitter;

    out.raw(
        \\//! Generated by `zig build abi` from `core/src/abi/manifest.zig` and the
        \\//! ABI types it names: every record's layout and every export's shape, as
        \\//! the Zig compiler answered them (I-079 part 2).
        \\//!
        \\//! Do not edit. The gate regenerates this file and fails when the
        \\//! checked-in bytes differ, so drift between a record and this pin is red
        \\//! rather than a mystery. To accept a layout change, run
        \\//! `zig build abi -Dabi-write=true` and review the diff: the Rust mirror's
        \\//! pins (`host/src/load/abi_generated.rs`) come from the same walk, so a
        \\//! change that crosses the boundary moves both files together.
        \\//!
        \\//! This file is compiled: `c_api.zig` calls `verify` at comptime, so a
        \\//! record that changes shape fails the core build naming the field,
        \\//! whether or not anyone runs the gate.
        \\
        \\const std = @import("std");
        \\const assert = std.debug.assert;
        \\
        \\const load_api = @import("../weights/load_api.zig");
        \\const fp8_verify = @import("../weights/fp8_verify.zig");
        \\const load_session = @import("../hw/load_session.zig");
        \\const handles = @import("../model/handles.zig");
        \\const checkpoint = @import("../model/checkpoint.zig");
        \\const loaded = @import("../model/loaded.zig");
        \\const placement = @import("../mem/placement.zig");
        \\const typed_buffer = @import("../hw/typed_buffer.zig");
        \\
        \\/// True when `name` is the field `spelling` says it is.
        \\fn fieldIs(comptime T: type, comptime name: []const u8, comptime spelling: []const u8) bool {
        \\    return std.mem.eql(u8, @typeName(@FieldType(T, name)), spelling);
        \\}
        \\
        \\/// True when `exported` takes the C calling convention.
        \\fn isC(comptime exported: anytype) bool {
        \\    return std.meta.eql(
        \\        @typeInfo(@TypeOf(exported)).@"fn".calling_convention,
        \\        std.builtin.CallingConvention.c,
        \\    );
        \\}
        \\
        \\/// Number of parameters of one export.
        \\fn arity(comptime exported: anytype) usize {
        \\    return @typeInfo(@TypeOf(exported)).@"fn".params.len;
        \\}
        \\
        \\/// True when `exported` returns `T`.
        \\fn returns(comptime exported: anytype, comptime T: type) bool {
        \\    return @typeInfo(@TypeOf(exported)).@"fn".return_type.? == T;
        \\}
        \\
        \\/// True when parameter `index` of `exported` is `spelling`.
        \\fn paramIs(comptime exported: anytype, comptime index: usize, comptime spelling: []const u8) bool {
        \\    return std.mem.eql(
        \\        u8,
        \\        @typeName(@typeInfo(@TypeOf(exported)).@"fn".params[index].type.?),
        \\        spelling,
        \\    );
        \\}
        \\
        \\/// Asserts every literal below against the type it describes. Called at
        \\/// comptime from `c_api.zig`, so these pins are part of the build.
        \\pub fn verify() void {
        \\    @setEvalBranchQuota(1_000_000);
        \\
        \\    // ---- records -----------------------------------------------------------
        \\
    );

    for (manifest.records) |record| {
        const layout = layoutOf(record.zig_type);
        const qualified = std.fmt.comptimePrint("{s}.{s}", .{ record.zig_module, record.zig_name });
        out.add(
            "    // {s}: {d} bytes, align {d}.\n",
            .{ qualified, layout.size, layout.alignment },
        );
        out.add("    assert(@sizeOf({s}) == {d});\n", .{ qualified, layout.size });
        out.add("    assert(@alignOf({s}) == {d});\n", .{ qualified, layout.alignment });
        for (layout.fields) |field| {
            out.add(
                "    assert(@offsetOf({s}, \"{s}\") == {d});\n",
                .{ qualified, field.name, field.offset },
            );
            out.add(
                "    assert(fieldIs({s}, \"{s}\", \"{s}\"));\n",
                .{ qualified, field.name, @typeName(field.type) },
            );
        }
        out.add("\n", .{});
    }

    out.add(
        \\    // ---- enums -------------------------------------------------------------
        \\
    , .{});
    for (manifest.enums) |entry| {
        const info = @typeInfo(entry.zig_type);
        const qualified = std.fmt.comptimePrint("{s}.{s}", .{ entry.zig_module, entry.zig_name });
        for (info.@"enum".fields) |field| {
            out.add(
                "    // {s}.{s}\n    assert(@intFromEnum({s}.{s}) == {d});\n",
                .{ qualified, field.name, qualified, field.name, field.value },
            );
        }
        out.add("\n", .{});
    }

    out.add(
        \\    // ---- exports -----------------------------------------------------------
        \\
    , .{});
    for (exports()) |exported| {
        const qualified = std.fmt.comptimePrint("{s}.{s}", .{ exported.zig_module, exported.name });
        out.add(
            "    // {s}: {d} parameter{s}, {s}.\n",
            .{
                qualified,
                exported.params.len,
                if (exported.params.len == 1) "" else "s",
                exported.returns orelse "no return value",
            },
        );
        out.add("    assert(isC({s}));\n", .{qualified});
        out.add("    assert(arity({s}) == {d});\n", .{ qualified, exported.params.len });
        if (exported.returns) |returns_name| {
            out.add("    assert(returns({s}, {s}));\n", .{ qualified, returns_name });
        }
        for (exported.params, 0..) |param, index| {
            out.add(
                "    assert(paramIs({s}, {d}, \"{s}\"));\n",
                .{ qualified, index, param },
            );
        }
        out.add("\n", .{});
    }
    // `zig fmt` strips a blank line before a closing brace, so the artifact
    // cannot carry one: the text below is the formatted text.
    emitter.text = std.mem.trimRight(u8, emitter.text, "\n");
    out.add("\n}}\n", .{});
    return emitter.text;
}

/// One generated Rust artifact.
pub fn renderRust(comptime artifact_index: usize) []const u8 {
    @setEvalBranchQuota(4_000_000);
    const artifact = manifest.rust_artifacts[artifact_index];
    comptime var emitter = Emitter{};
    const out = &emitter;

    out.add(
        \\// Generated by `zig build abi` from `core/src/abi/manifest.zig` and the
        \\// ABI types it names: the Rust mirror of every record, constant, enum and
        \\// exported signature, pinned to the numbers the Zig compiler answered
        \\// (I-079 part 2).
        \\//
        \\// Do not edit. The gate regenerates this file and fails when the
        \\// checked-in bytes differ; to accept a change run
        \\// `zig build abi -Dabi-write=true` and review the diff.
        \\//
        \\// This file is `include!`d inside `{s}`, which is why it names that
        \\// module's private items directly: a pin that could not see the
        \\// declaration it pins would be decoration. Every check below is a `const`
        \\// item, so a mismatch is a compile error in every profile.
        \\
    , .{artifact.included_in});

    if (artifact.carries_records) {
        out.raw(
            \\
            \\/// One ABI record: its size and alignment, and every field's name,
            \\/// Rust type and offset.
            \\///
            \\/// The field-type pin matters as much as the offsets: a field whose
            \\/// width changes without moving anything (`u32` -> `i32`) is drift the
            \\/// numbers cannot see.
            \\#[rustfmt::skip]
            \\macro_rules! abi_record {
            \\    ($record:ty, $size:expr, $align:expr, {
            \\        $($field:ident: $field_type:ty = $offset:expr),* $(,)?
            \\    }) => {
            \\        #[rustfmt::skip]
            \\        const _: () = {
            \\            assert!(::core::mem::size_of::<$record>() == $size);
            \\            assert!(::core::mem::align_of::<$record>() == $align);
            \\            $( assert!(::core::mem::offset_of!($record, $field) == $offset); )*
            \\
            \\            #[allow(dead_code)]
            \\            fn field_types(record: &$record) {
            \\                $( let _: &$field_type = &record.$field; )*
            \\            }
            \\            let _ = field_types;
            \\        };
            \\    };
            \\}
            \\
            \\/// One ABI enum: every variant's discriminant as the Zig enum
            \\/// declares it.
            \\#[rustfmt::skip]
            \\macro_rules! abi_enum {
            \\    ($enum:ty, { $($variant:ident = $value:expr),* $(,)? }) => {
            \\        #[rustfmt::skip]
            \\        const _: () = {
            \\            $( assert!(<$enum>::$variant as u32 == $value); )*
            \\        };
            \\    };
            \\}
            \\
            \\// ---- records -------------------------------------------------------------
            \\
        );

        for (manifest.records) |record| {
            const rust_path = record.rust_path orelse {
                out.add(
                    "// {s}.{s} is not mirrored in Rust: {s}.\n\n",
                    .{ record.zig_module, record.zig_name, record.unmirrored },
                );
                continue;
            };
            const layout = layoutOf(record.zig_type);
            out.add(
                "// {s}.{s}: {d} bytes, align {d}.\n",
                .{ record.zig_module, record.zig_name, layout.size, layout.alignment },
            );
            out.add("#[rustfmt::skip]\n", .{});
            out.add(
                "abi_record!({s}, {d}, {d}, {{\n",
                .{ rust_path, layout.size, layout.alignment },
            );
            for (layout.fields) |field| {
                out.add(
                    "    {s}: {s} = {d},\n",
                    .{ field.name, rustSpelling(field.type), field.offset },
                );
            }
            out.add("}});\n\n", .{});
        }

        out.add("// ---- constants -----------------------------------------------------------\n\n", .{});
        for (manifest.constants) |constant| {
            const namespace = namespaceOf(constant.zig_module);
            if (!@hasDecl(namespace, constant.zig_name)) {
                @compileError("no declaration called " ++ constant.zig_name);
            }
            const value = @field(namespace, constant.zig_name);
            out.add(
                "// {s}.{s}.\n#[rustfmt::skip]\nconst _: () = assert!({s} == {d});\n\n",
                .{ constant.zig_module, constant.zig_name, constant.rust_path, value },
            );
        }

        out.add("// ---- enums ---------------------------------------------------------------\n\n", .{});
        for (manifest.enums) |entry| {
            const info = @typeInfo(entry.zig_type);
            out.add(
                "// {s}.{s}.\n#[rustfmt::skip]\nabi_enum!({s}, {{\n",
                .{ entry.zig_module, entry.zig_name, entry.rust_path },
            );
            for (info.@"enum".fields) |field| {
                out.add(
                    "    {s} = {d},\n",
                    .{ upperCamel(field.name), field.value },
                );
            }
            out.add("}});\n\n", .{});
        }
    }

    out.add("// ---- exports -------------------------------------------------------------\n\n", .{});
    for (exports()) |exported| {
        if (!std.mem.eql(u8, exported.rust_module, artifact.function_module)) {
            continue;
        }
        out.add(
            "// {s}.{s}.\n#[rustfmt::skip]\nconst _: unsafe extern \"C\" fn(",
            .{ exported.zig_module, exported.name },
        );
        for (0..exported.params.len) |index| {
            const param_type = paramTypeOf(exported, index);
            out.add(
                "{s}{s}",
                .{ if (index == 0) "" else ", ", paramSpelling(exported, index, param_type) },
            );
        }
        const return_type = returnTypeOf(exported);
        if (return_type == void) {
            out.add(") = {s}::{s};\n\n", .{ exported.rust_module, exported.name });
        } else {
            out.add(
                ") -> {s} = {s}::{s};\n\n",
                .{ rustSpelling(return_type), exported.rust_module, exported.name },
            );
        }
    }

    return emitter.text;
}

/// `tensor_parallel` -> `TensorParallel`, the Rust variant spelling.
fn upperCamel(comptime name: []const u8) []const u8 {
    assert(name.len > 0);
    assert(std.mem.indexOfScalar(u8, name, '_') != 0);

    comptime var out: []const u8 = "";
    comptime var capitalize = true;
    for (name) |byte| {
        if (byte == '_') {
            capitalize = true;
            continue;
        }
        if (capitalize and byte >= 'a' and byte <= 'z') {
            out = out ++ &[_]u8{byte - ('a' - 'A')};
        } else {
            out = out ++ &[_]u8{byte};
        }
        capitalize = false;
    }
    return out;
}

/// How many artifacts the gate must compare, for its own report.
pub fn artifactCount() usize {
    assert(manifest.rust_artifacts.len > 0);
    assert(manifest.zig_artifact_path.len > 0);
    return 1 + manifest.rust_artifacts.len;
}
