//! Device buffers whose **element dtype is part of their type**.
//!
//! `DeviceBuffer` is a byte range: it can say how large it is and nothing about
//! what it holds. That gap is not academic. `moe_quantize_gathered` declares a
//! `__nv_bfloat16 *`; the engine handed it `state.stream_in`, an f32 buffer.
//! Both declarations were right, the value was wrong, and every check in the
//! tree — the C signature, the per-block quantiser tests, the declaration
//! assertions — agreed with itself because they were all fed the dtype the
//! kernel declared. It cost the campaign five lanes and an instrument using the
//! real buffer to find.
//!
//! So the dtype travels with the buffer:
//!
//!   * `Buffer(f32)` and `Buffer(Bf16)` are different types, so a wrapper
//!     declared `*const Buffer(Bf16)` **cannot be called** with `Buffer(f32)`.
//!     The mistake is a compile error at the call site rather than a wrong
//!     answer 48 layers later. That is invariant triage rule 1 (make the
//!     invalid state unrepresentable) and it costs nothing at run time.
//!   * The type is the *only* source of the element size. A size assertion
//!     written `bytes >= k_cols * x.element_bytes` cannot drift from the dtype
//!     the kernel reads, which is what the `* 2` / `* 4` literals did before.
//!
//! There is deliberately no `untyped` member and no conversion from one element
//! type to another: an escape hatch that can be reached is the same bug with
//! extra steps. A reinterpretation that is genuinely needed (a slab view, a
//! handle) belongs at a named entry point that says what it is reinterpreting.
//! `view` is the one that exists, and it preserves the element type.

const std = @import("std");

const cuda_context = @import("cuda_context.zig");
const epochs = @import("epochs.zig");

const assert = std.debug.assert;

/// A bfloat16 element.
///
/// A distinct type rather than `u16`, because `u16` is also this tree's spelling
/// for `short` index arrays and the whole point of this module is that two
/// differently-typed buffers must not be interchangeable. Nothing on the host
/// computes with a `Bf16`; it exists to tag buffers, and `@sizeOf(Bf16) == 2` is
/// the property the size assertions use.
pub const Bf16 = extern struct {
    bits: u16,
};

/// One packed NVFP4 byte: two e2m1 nibbles, as an MMA fragment stores them.
///
/// Not an element anything computes with, but it is the unit the fragment
/// layout is addressed in, and a fragment buffer is an operand of the grouped
/// MMA `moe_quantize_gathered` feeds. Tagging it keeps "an f32 buffer where a
/// fragment belongs" out of the same hole the incidental dtype mismatch came
/// through.
pub const Fp4Pair = extern struct {
    bits: u8,
};

/// One ue4m3 block-scale byte, the companion of `Fp4Pair` in every fragment.
pub const Ue4m3 = extern struct {
    bits: u8,
};

/// The element dtypes that cross a kernel boundary today.
///
/// Short on purpose: every member is a promise that buffers of that dtype are
/// tagged, and a name with no tagged buffer behind it would be decoration. The
/// u32/i32/u64 index, schedule and tile-map buffers are deliberately absent:
/// they are not operands whose dtype has been got wrong, and tagging them would
/// triple the call-site churn for no defect prevented.
pub const ElementType = enum {
    /// 32-bit float.
    f32,
    /// bfloat16.
    bf16,
    /// Two packed NVFP4 nibbles.
    fp4_pair,
    /// One ue4m3 block scale.
    ue4m3,
};

/// Refuses to size a `T` buffer **in elements** when one element is one byte.
///
/// `Fp4Pair` and `Ue4m3` are single bytes, so for them an element count and a
/// byte count are the same number and no arithmetic can say which one a call
/// site meant. The fragment and scale layouts are computed in bytes
/// (`placement.groupedFragmentBytes`, `pack_nvfp4.activationFragmentWords * 4`),
/// so the byte spelling is the true one there, and this makes the ambiguous
/// spelling a compile error instead of a comment. Types wider than a byte are
/// unaffected: a byte count fed to the element spelling is 2x or 4x and is
/// caught by the allocation budget.
pub fn requireElementUnits(comptime T: type) void {
    if (@sizeOf(T) == 0) {
        @compileError("zero-sized element type: " ++ @typeName(T));
    }
    if (@sizeOf(T) == 1) {
        @compileError(
            @typeName(T) ++ " is one byte, so an element count and a byte " ++
                "count are the same number: size this buffer in bytes, with " ++
                "pushTypedBytes / allocateTypedBytes",
        );
    }
}

/// The element dtype a Zig type stands for.
pub fn elementOf(comptime T: type) ElementType {
    return switch (T) {
        f32 => .f32,
        Bf16 => .bf16,
        Fp4Pair => .fp4_pair,
        Ue4m3 => .ue4m3,
        else => @compileError(
            "no element dtype for " ++ @typeName(T) ++
                ": add it to ElementType, or do not tag the buffer",
        ),
    };
}

/// A device buffer of `T` elements.
///
/// `raw` is the byte range every driver entry point and every untagged kernel
/// wrapper still takes; it is public because those call sites exist and naming
/// them is the point (a reader can grep `\.raw` and see exactly where a buffer
/// leaves the typed world). It is also the reason this module is not a
/// reinterpretation free-for-all: `raw` carries no dtype back out, so nothing
/// can *gain* a type by reading it.
pub fn Buffer(comptime T: type) type {
    return struct {
        const Self = @This();

        raw: cuda_context.DeviceBuffer,

        /// The element dtype this buffer attests.
        pub const element: ElementType = elementOf(T);
        /// Bytes one element occupies; the only source of a size stride.
        pub const element_bytes: u64 = @sizeOf(T);

        /// Tags a buffer the allocator just produced.
        ///
        /// The dtype comes from `T`, not from the caller, so the tag cannot
        /// disagree with the type. The byte count must be whole elements: a
        /// buffer whose size is not a multiple of its element size is a
        /// mis-sized allocation, and there is no correct way to read it.
        pub fn fromSealed(sealed: epochs.Sealed) Self {
            assert(@sizeOf(T) > 0);
            const device = sealed.device();
            assert(device.pointer != 0);
            assert(device.bytes > 0);
            assert(device.bytes % element_bytes == 0);
            return .{ .raw = device };
        }

        /// The same bytes with the same element type: a slab, a row, a window.
        ///
        /// `offset` and `bytes` are in bytes because that is how the views in
        /// this tree are computed (address arithmetic over packed layouts). The
        /// element type is *preserved*, never changed, which is what makes this
        /// safe to expose: it cannot manufacture a `Buffer(Bf16)` out of f32
        /// bytes.
        pub fn view(self: *const Self, offset: u64, bytes: u64) Self {
            self.check();
            assert(offset + bytes <= self.raw.bytes);
            assert(bytes > 0);
            assert(bytes % element_bytes == 0);
            assert(offset % element_bytes == 0);

            return .{ .raw = .{
                .pointer = self.raw.pointer + offset,
                .bytes = bytes,
            } };
        }

        /// Elements the buffer holds.
        pub fn elements(self: *const Self) u64 {
            self.check();
            return self.raw.bytes / element_bytes;
        }

        /// Every stated invariant, asserted. Two assertions per function is the
        /// house rule; this is where the meaningful ones live for a buffer that
        /// something is about to use.
        pub fn check(self: *const Self) void {
            assert(self.raw.pointer != 0);
            assert(self.raw.bytes > 0);
            assert(self.raw.bytes % element_bytes == 0);
        }
    };
}

test "the element dtype is part of the buffer type" {
    // Different dtypes are different types, which is the property that makes a
    // mismatched call a compile error rather than a wrong answer. If this ever
    // holds, the compile error follows; that is what the negative-case paste in
    // `.agents/tasks/issue-079-typed-buffers-and-abi-generator.md` shows.
    try std.testing.expect(Buffer(f32) != Buffer(Bf16));
    try std.testing.expectEqual(ElementType.f32, Buffer(f32).element);
    try std.testing.expectEqual(ElementType.bf16, Buffer(Bf16).element);
}

test "the element size comes from the dtype, not from the caller" {
    try std.testing.expectEqual(@as(u64, 4), Buffer(f32).element_bytes);
    try std.testing.expectEqual(@as(u64, 2), Buffer(Bf16).element_bytes);
    try std.testing.expectEqual(@as(usize, 2), @sizeOf(Bf16));
}

test "a one-byte element type is sized in bytes, not in elements" {
    // The predicate the element-count entry points call before they multiply.
    // `Fp4Pair` and `Ue4m3` are the types it refuses and `f32`/`Bf16` the types
    // it accepts, so a lane that flips the rule breaks the build here by name.
    // A lane that *deletes* the guard is not caught by this test — a compile
    // error cannot be asserted after the fact — which is why the two entry
    // points are named for their unit (`pushTyped`/`pushTypedBytes`,
    // `allocateElements`/`allocateTypedBytes`) and the four fragment and scale
    // call sites read as byte-counted.
    try std.testing.expectEqual(@as(usize, 1), @sizeOf(Fp4Pair));
    try std.testing.expectEqual(@as(usize, 1), @sizeOf(Ue4m3));
    requireElementUnits(f32);
    requireElementUnits(Bf16);
}

test "a view keeps the element type and cannot split an element" {
    const sealed_bytes: u64 = 4096;
    // No driver here: the view logic is pure address arithmetic, and the
    // pointer only has to be non-zero for the invariant checks.
    const whole = Buffer(f32){ .raw = .{ .pointer = sealed_bytes, .bytes = 4096 } };
    try std.testing.expectEqual(@as(u64, 1024), whole.elements());

    const half = whole.view(0, 2048);
    try std.testing.expectEqual(ElementType.f32, Buffer(f32).element);
    try std.testing.expectEqual(@as(u64, 512), half.elements());
    try std.testing.expect(half.raw.pointer == sealed_bytes);
}
