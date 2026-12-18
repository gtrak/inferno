//! The name lists the ABI walk cannot derive, and the Rust spellings it cannot
//! guess (I-079 part 2).
//!
//! Two things Zig cannot enumerate are written out here, once:
//!
//! * **which types are ABI records.** `@typeInfo` describes a type, not a
//!   namespace, so the 27 `extern struct`s that cross the C boundary are listed
//!   by type. The walk then derives every number from them, so this file never
//!   restates a size or an offset.
//! * **what the Rust side calls each of them.** Rust's spelling is Rust's
//!   (`CoreLoadFile` here is `inferno_load_file` there, `*const c_char` for a
//!   byte path), and a made-up spelling would be a wrong declaration rather than
//!   a generated one. The spellings below are held honest by the compiler: the
//!   generated artifact in `host/` type-checks each one against the hand-written
//!   declaration it pins, so a spelling that does not match fails the build.
//!
//! Everything else — sizes, alignments, every field offset, every field type,
//! enum values, the exported signatures — comes from `@typeInfo` in `walk.zig`.

const std = @import("std");

const fp8_verify = @import("../weights/fp8_verify.zig");
const load_api = @import("../weights/load_api.zig");
const load_session = @import("../hw/load_session.zig");
const handles = @import("../model/handles.zig");
const checkpoint = @import("../model/checkpoint.zig");
const loaded = @import("../model/loaded.zig");
const typed_buffer = @import("../hw/typed_buffer.zig");
const placement = @import("../mem/placement.zig");

/// One ABI record: the Zig type, the module alias the generated Zig names it
/// through, and the Rust mirror.
pub const Record = struct {
    /// The type the walk describes. Its layout is the artifact's content.
    zig_type: type,
    /// The file it is declared in, as the generated Zig imports it.
    zig_module: []const u8,
    /// Declared name, checked against `@typeName` at generation time so this
    /// list cannot name a type it does not describe.
    zig_name: []const u8,
    /// The Rust mirror, as a path from `crate`, or null when nothing on the
    /// Rust side reads this type.
    rust_path: ?[]const u8 = null,
    /// Why there is no Rust mirror. Required when `rust_path` is null: an
    /// unmirrored record is a finding, not a default.
    unmirrored: []const u8 = "",
};

/// The ABI's `extern struct`s, in the order the generated artifact lists them.
///
/// `typed_buffer.zig`'s three are extern structs too, but they are element tags
/// for `Buffer(T)`, not records: nothing on the Rust side ever sees one.
pub const records = [_]Record{
    // ---- weights/load_api.zig ----------------------------------------------------
    .{
        .zig_type = load_api.inferno_load_file,
        .zig_module = "load_api",
        .zig_name = "inferno_load_file",
        .rust_path = "crate::load::ffi::CoreLoadFile",
    },
    .{
        .zig_type = load_api.inferno_rank_plan,
        .zig_module = "load_api",
        .zig_name = "inferno_rank_plan",
        .rust_path = "crate::load::ffi::CoreRankPlan",
    },
    .{
        .zig_type = load_api.inferno_load_total,
        .zig_module = "load_api",
        .zig_name = "inferno_load_total",
        .rust_path = "crate::load::ffi::CoreLoadTotal",
    },
    .{
        .zig_type = load_api.inferno_load_extent,
        .zig_module = "load_api",
        .zig_name = "inferno_load_extent",
        .rust_path = "crate::load::ffi::Extent",
    },
    // ---- hw/load_session.zig -----------------------------------------------------
    .{
        .zig_type = load_session.Extent,
        .zig_module = "load_session",
        .zig_name = "Extent",
        .rust_path = "crate::load::ffi::CopyExtent",
    },
    .{
        .zig_type = load_session.CopyBaseline,
        .zig_module = "load_session",
        .zig_name = "CopyBaseline",
        .rust_path = "crate::load::ffi::CopyBaseline",
    },
    // ---- weights/fp8_verify.zig --------------------------------------------------
    .{
        .zig_type = fp8_verify.inferno_fp8_verify,
        .zig_module = "fp8_verify",
        .zig_name = "inferno_fp8_verify",
        .rust_path = "crate::load::ffi::Fp8Verify",
    },
    .{
        .zig_type = fp8_verify.inferno_fp8_class,
        .zig_module = "fp8_verify",
        .zig_name = "inferno_fp8_class",
        .rust_path = "crate::load::ffi::Fp8ClassVerify",
    },
    // ---- model/handles.zig -------------------------------------------------------
    .{
        .zig_type = handles.Counts,
        .zig_module = "handles",
        .zig_name = "Counts",
        .rust_path = "crate::engine::handles::HandleCounts",
    },
    .{
        .zig_type = handles.Cell,
        .zig_module = "handles",
        .zig_name = "Cell",
        .unmirrored = "its address is the handle; Rust holds the pointer and " ++
            "never reads a field",
    },
    // ---- model/loaded.zig --------------------------------------------------------
    .{
        .zig_type = loaded.Stats,
        .zig_module = "loaded",
        .zig_name = "Stats",
        .rust_path = "crate::load::ffi::LogitsStats",
    },
    .{
        .zig_type = loaded.TensorReport,
        .zig_module = "loaded",
        .zig_name = "TensorReport",
        .rust_path = "crate::load::ffi::TensorReport",
    },
    .{
        .zig_type = loaded.BlockReport,
        .zig_module = "loaded",
        .zig_name = "BlockReport",
        .rust_path = "crate::load::ffi::BlockReport",
    },
    .{
        .zig_type = loaded.PhaseReport,
        .zig_module = "loaded",
        .zig_name = "PhaseReport",
        .rust_path = "crate::load::ffi::PhaseReport",
    },
    .{
        .zig_type = loaded.PleReport,
        .zig_module = "loaded",
        .zig_name = "PleReport",
        .rust_path = "crate::load::ffi::PleReport",
    },
    .{
        .zig_type = loaded.MixerReport,
        .zig_module = "loaded",
        .zig_name = "MixerReport",
        .rust_path = "crate::load::ffi::MixerReport",
    },
    .{
        .zig_type = loaded.AttentionReport,
        .zig_module = "loaded",
        .zig_name = "AttentionReport",
        .rust_path = "crate::load::ffi::AttentionReport",
    },
    .{
        .zig_type = loaded.MoeReport,
        .zig_module = "loaded",
        .zig_name = "MoeReport",
        .rust_path = "crate::load::ffi::MoeReport",
    },
    .{
        .zig_type = loaded.ColdSlabReport,
        .zig_module = "loaded",
        .zig_name = "ColdSlabReport",
        .rust_path = "crate::load::ffi::ColdSlabReport",
    },
    .{
        .zig_type = loaded.TierSlabReport,
        .zig_module = "loaded",
        .zig_name = "TierSlabReport",
        .rust_path = "crate::load::ffi::TierSlabReport",
    },
    .{
        .zig_type = loaded.LayerTotalReport,
        .zig_module = "loaded",
        .zig_name = "LayerTotalReport",
        .rust_path = "crate::load::ffi::LayerTotalReport",
    },
    .{
        .zig_type = loaded.ForwardReport,
        .zig_module = "loaded",
        .zig_name = "ForwardReport",
        .rust_path = "crate::load::ffi::ForwardReport",
    },
    .{
        .zig_type = loaded.PrefillLimits,
        .zig_module = "loaded",
        .zig_name = "PrefillLimits",
        .rust_path = "crate::load::ffi::PrefillLimits",
    },
    .{
        .zig_type = loaded.SequenceOpenReport,
        .zig_module = "loaded",
        .zig_name = "SequenceOpenReport",
        .rust_path = "crate::engine::loaded::OpenReport",
    },
    .{
        .zig_type = loaded.SequenceStepReport,
        .zig_module = "loaded",
        .zig_name = "SequenceStepReport",
        .rust_path = "crate::engine::loaded::StepReport",
    },
    .{
        .zig_type = loaded.SequenceVerifyReport,
        .zig_module = "loaded",
        .zig_name = "SequenceVerifyReport",
        .rust_path = "crate::engine::loaded::VerifyReport",
    },
    .{
        .zig_type = loaded.SequenceDraftReport,
        .zig_module = "loaded",
        .zig_name = "SequenceDraftReport",
        .rust_path = "crate::engine::loaded::DraftReport",
    },
    .{
        .zig_type = loaded.Sequence,
        .zig_module = "loaded",
        .zig_name = "Sequence",
        .unmirrored = "the caller-visible handle; Rust holds it as an opaque " ++
            "pointer and never looks inside",
    },
    .{
        .zig_type = loaded.BlockBytes,
        .zig_module = "loaded",
        .zig_name = "BlockBytes",
        .rust_path = "crate::engine::loaded::BlockBytes",
    },
    // ---- model/checkpoint.zig ----------------------------------------------------
    .{
        .zig_type = checkpoint.Report,
        .zig_module = "checkpoint",
        .zig_name = "Report",
        .rust_path = "crate::engine::loaded::CheckpointReport",
    },
    .{
        .zig_type = checkpoint.Checkpoint,
        .zig_module = "checkpoint",
        .zig_name = "Checkpoint",
        .unmirrored = "the caller-visible block-checkpoint handle; Rust holds " ++
            "it as an opaque pointer and never looks inside",
    },
    // ---- hw/typed_buffer.zig -----------------------------------------------------
    .{
        .zig_type = typed_buffer.Bf16,
        .zig_module = "typed_buffer",
        .zig_name = "Bf16",
        .unmirrored = "an element tag for `Buffer(T)`, not a record: it never " ++
            "crosses the C ABI",
    },
    .{
        .zig_type = typed_buffer.Fp4Pair,
        .zig_module = "typed_buffer",
        .zig_name = "Fp4Pair",
        .unmirrored = "an element tag for `Buffer(T)`, not a record: it never " ++
            "crosses the C ABI",
    },
    .{
        .zig_type = typed_buffer.Ue4m3,
        .zig_module = "typed_buffer",
        .zig_name = "Ue4m3",
        .unmirrored = "an element tag for `Buffer(T)`, not a record: it never " ++
            "crosses the C ABI",
    },
};

/// One namespace whose `inferno_*` exports are part of the checked ABI.
pub const FunctionNamespace = struct {
    /// The file the exports are declared in, as the generated Zig imports it.
    zig_module: []const u8,
    /// The namespace, as `@import` gives it.
    namespace: type,
};

/// The files whose exported functions cross the C boundary, walked in this order.
pub const function_namespaces = [_]FunctionNamespace{
    .{ .zig_module = "load_api", .namespace = load_api },
    .{ .zig_module = "load_session", .namespace = load_session },
    .{ .zig_module = "loaded", .namespace = loaded },
    .{ .zig_module = "fp8_verify", .namespace = fp8_verify },
};

/// One exported function that is declared in a Rust module other than
/// `crate::load::ffi`, so its pin is generated into that module's own artifact.
pub const FunctionHome = struct {
    name: []const u8,
    rust_module: []const u8,
};

/// Where the exports the load artifact does not own are declared.
///
/// The sequence calls — open, step, verify, snapshot, restore, digest and
/// close — are declared in `host/src/engine/loaded.rs`, beside the records they
/// fill; the pin has to be in that module to see the private `extern "C"` item,
/// so they get an artifact of their own.
pub const function_homes = [_]FunctionHome{
    .{ .name = "inferno_model_sequence_open_loaded", .rust_module = "crate::engine::loaded" },
    .{ .name = "inferno_model_sequence_step_loaded", .rust_module = "crate::engine::loaded" },
    .{ .name = "inferno_model_sequence_close_loaded", .rust_module = "crate::engine::loaded" },
    .{ .name = "inferno_model_sequence_verify_loaded", .rust_module = "crate::engine::loaded" },
    .{ .name = "inferno_model_sequence_snapshot_loaded", .rust_module = "crate::engine::loaded" },
    .{ .name = "inferno_model_sequence_restore_loaded", .rust_module = "crate::engine::loaded" },
    .{ .name = "inferno_model_sequence_digest_loaded", .rust_module = "crate::engine::loaded" },
    .{ .name = "inferno_model_sequence_restore_row_loaded", .rust_module = "crate::engine::loaded" },
    .{ .name = "inferno_model_sequence_draft_advance_loaded", .rust_module = "crate::engine::loaded" },
    // SRV-3: the prefix cache's device half - the tail re-prefill, the block
    // checkpoints and the parked-KV block pair.
    .{ .name = "inferno_model_sequence_append_loaded", .rust_module = "crate::engine::loaded" },
    .{ .name = "inferno_model_sequence_checkpoint_create_loaded", .rust_module = "crate::engine::loaded" },
    .{ .name = "inferno_model_sequence_checkpoint_capture_loaded", .rust_module = "crate::engine::loaded" },
    .{ .name = "inferno_model_sequence_checkpoint_restore_loaded", .rust_module = "crate::engine::loaded" },
    .{ .name = "inferno_model_sequence_checkpoint_release_loaded", .rust_module = "crate::engine::loaded" },
    .{ .name = "inferno_model_sequence_kv_export_loaded", .rust_module = "crate::engine::loaded" },
    .{ .name = "inferno_model_sequence_kv_import_loaded", .rust_module = "crate::engine::loaded" },
    .{ .name = "inferno_model_block_bytes_loaded", .rust_module = "crate::engine::loaded" },
    .{ .name = "inferno_model_checkpoints_loaded", .rust_module = "crate::engine::loaded" },
    .{ .name = "inferno_model_sequence_draft_seed_loaded", .rust_module = "crate::engine::loaded" },
    .{ .name = "inferno_model_sequence_draft_loaded", .rust_module = "crate::engine::loaded" },
};

/// A parameter whose Rust spelling is not derivable from the Zig type.
pub const ParamOverride = struct {
    /// The exported function.
    function: []const u8,
    /// Parameter index, from zero.
    index: u32,
    /// Rust spelling, as the hand-written declaration has it.
    rust: []const u8,
    /// Why the derivation does not answer this one.
    reason: []const u8,
};

/// `inferno_plan_open`'s directory is a byte length plus a pointer, not a C
/// string: Zig spells it `[*]const u8` and Rust's declaration spells the same
/// pointer `*const c_char`. The two are the same address; naming the exception
/// beats inventing a rule for it.
pub const param_overrides = [_]ParamOverride{
    .{
        .function = "inferno_plan_open",
        .index = 0,
        .rust = "*const ::core::ffi::c_char",
        .reason = "a borrowed path, spelled c_char on the Rust side",
    },
};

/// A Zig declaration a Rust constant mirrors.
pub const Constant = struct {
    /// The Zig declaration, by module alias and name.
    zig_module: []const u8,
    zig_name: []const u8,
    /// The Rust constant's path.
    rust_path: []const u8,
    /// Whether the value is a `u64` rather than an `i32`-width count.
    wide: bool = false,
};

/// The ABI's numbers: the return-code vocabulary and the three counts a client
/// must agree with. Every value below is read from the Zig declaration.
pub const constants = [_]Constant{
    .{ .zig_module = "load_session", .zig_name = "code_ok", .rust_path = "crate::load::ffi::CODE_OK" },
    .{ .zig_module = "load_session", .zig_name = "code_invalid_argument", .rust_path = "crate::load::ffi::CODE_INVALID_ARGUMENT" },
    .{ .zig_module = "load_session", .zig_name = "code_out_of_range", .rust_path = "crate::load::ffi::CODE_OUT_OF_RANGE" },
    .{ .zig_module = "load_api", .zig_name = "code_no_checkpoint", .rust_path = "crate::load::ffi::CODE_NO_CHECKPOINT" },
    .{ .zig_module = "load_session", .zig_name = "code_refused", .rust_path = "crate::load::ffi::CODE_REFUSED" },
    .{ .zig_module = "load_session", .zig_name = "code_no_devices", .rust_path = "crate::load::ffi::CODE_NO_DEVICES" },
    .{ .zig_module = "loaded", .zig_name = "code_offset_mismatch", .rust_path = "crate::load::ffi::CODE_OFFSET_MISMATCH" },
    .{ .zig_module = "load_api", .zig_name = "code_tensor", .rust_path = "crate::load::ffi::CODE_TENSOR" },
    .{ .zig_module = "loaded", .zig_name = "code_device", .rust_path = "crate::load::ffi::CODE_DEVICE" },
    .{ .zig_module = "loaded", .zig_name = "code_sequence_open", .rust_path = "crate::load::ffi::CODE_SEQUENCE_OPEN" },
    .{ .zig_module = "loaded", .zig_name = "code_stale_sequence", .rust_path = "crate::load::ffi::CODE_STALE_SEQUENCE" },
    .{ .zig_module = "loaded", .zig_name = "code_model_closed", .rust_path = "crate::load::ffi::CODE_MODEL_CLOSED" },
    .{ .zig_module = "loaded", .zig_name = "code_empty_prompt", .rust_path = "crate::load::ffi::CODE_EMPTY_PROMPT" },
    .{ .zig_module = "loaded", .zig_name = "code_sequence_state", .rust_path = "crate::load::ffi::CODE_SEQUENCE_STATE" },
    .{ .zig_module = "loaded", .zig_name = "code_checkpoint_unavailable", .rust_path = "crate::load::ffi::CODE_CHECKPOINT_UNAVAILABLE" },
    .{ .zig_module = "loaded", .zig_name = "code_stale_checkpoint", .rust_path = "crate::load::ffi::CODE_STALE_CHECKPOINT" },
    .{ .zig_module = "loaded", .zig_name = "code_kv_rows_not_valid", .rust_path = "crate::load::ffi::CODE_KV_ROWS_NOT_VALID" },
    .{ .zig_module = "load_session", .zig_name = "code_capacity", .rust_path = "crate::load::ffi::CODE_CAPACITY" },
    .{ .zig_module = "load_session", .zig_name = "chunk_bytes", .rust_path = "crate::load::ffi::CHUNK_BYTES", .wide = true },
    .{ .zig_module = "load_session", .zig_name = "witness_prime", .rust_path = "crate::load::WITNESS_PRIME", .wide = true },
};

/// The ABI's one `enum`: the dense placement mode, whose discriminant is a field
/// value in `inferno_rank_plan` and an argument to `inferno_plan_build`.
pub const Enum = struct {
    zig_type: type,
    zig_module: []const u8,
    zig_name: []const u8,
    /// The Rust mirror, as an enum whose variants are the Zig fields camel-cased.
    rust_path: []const u8,
};

pub const enums = [_]Enum{
    .{
        .zig_type = placement.DenseMode,
        .zig_module = "placement",
        .zig_name = "DenseMode",
        .rust_path = "crate::load::ffi::DenseMode",
    },
};

/// The generated Zig artifact, relative to the repository root. It is compiled
/// into the core's tests, so a stale literal fails the build as well as the diff.
pub const zig_artifact_path = "core/src/abi/generated.zig";

/// One generated Rust artifact: a file `include!`d inside the module whose
/// private declarations it pins.
pub const RustArtifact = struct {
    /// Path from the repository root.
    path: []const u8,
    /// The Rust module it is included in, for the file's own header.
    included_in: []const u8,
    /// The module whose exports this artifact pins, as `function_homes` spells
    /// it (`crate::load::ffi` for everything not listed there).
    function_module: []const u8,
    /// Whether this artifact carries the record, constant and enum pins.
    carries_records: bool,
};

pub const rust_artifacts = [_]RustArtifact{
    .{
        .path = "host/src/load/abi_generated.rs",
        .included_in = "host/src/load/ffi.rs",
        .function_module = "crate::load::ffi",
        .carries_records = true,
    },
    .{
        .path = "host/src/engine/loaded_abi_generated.rs",
        .included_in = "host/src/engine/loaded.rs",
        .function_module = "crate::engine::loaded",
        .carries_records = false,
    },
};

/// The Rust module an export is declared in.
pub fn rustModuleOf(name: []const u8) []const u8 {
    std.debug.assert(name.len > 0);
    for (function_homes) |home| {
        if (std.mem.eql(u8, home.name, name)) {
            return home.rust_module;
        }
    }
    return "crate::load::ffi";
}
