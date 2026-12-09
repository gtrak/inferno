//! One address space for one expert-slab arena.
//!
//! A slab arena is addressed `layer * owners + expert`, where `owners` is the
//! experts of one layer **that arena spans**. `48 x 128` (an expert-parallel
//! shard) and `12 x 512` (a layer split's range) are the same 6,144 slabs,
//! numbered by the same formula with different divisors, so a bare `u32`
//! cannot say which of the two numberings it carries.
//!
//! Confusing them is defect `43953a5`: the hot set was admitted with the
//! shard's numbering while the tier addressed its own, and four ranks
//! multiplied another expert's weights (max |d| 9.5) with every aggregate
//! number still healthy. The missing boundary was a type.
//!
//! `SlabAddress` is therefore a **distinct type**, not an alias, and
//! `layerMajor` is its only constructor, so a shard-numbered integer cannot be
//! passed where a tier address is wanted. Its shape is a non-exhaustive enum on
//! purpose: a struct with an `index: u32` field would accept
//! `.{ .index = shard_slab }` anywhere, and an alias would accept the integer
//! itself. `@enumFromInt` is the deliberate escape, and it is greppable.

const std = @import("std");

const assert = std.debug.assert;

/// An address in one slab arena: which slab of which layer, as the arena
/// numbers it.
pub const SlabAddress = enum(u32) {
    _,

    /// An address that names no slab, for the tables whose entries are
    /// optional. No arena of `maxInt(u32)` slabs is allocatable, so no real
    /// address collides with it.
    pub const none: SlabAddress = @enumFromInt(std.math.maxInt(u32));

    /// The one bijection: the address of one expert's slab in an arena that
    /// spans `owners` experts of each layer, with `layer` numbered **in that
    /// arena's own space** - a layer split's range's local layer number, the
    /// schedule's for every other shape.
    pub fn layerMajor(layer: u32, expert: u32, owners: u32) SlabAddress {
        assert(owners > 0);
        assert(expert < owners);
        // An address that wrapped would name another layer's slab, which is
        // the confusion this type exists to prevent.
        assert(layer <= (std.math.maxInt(u32) - expert) / owners);

        const address = layer * owners + expert;
        assert(address % owners == expert);
        return @enumFromInt(address);
    }

    /// The layer an address names, read in an arena of `owners` experts per
    /// layer. Read with a divisor the arena was not addressed by, it names a
    /// different expert of a different layer - which is why the divisor is the
    /// caller's to supply and never stored here: two arenas of one size would
    /// otherwise disagree about what an address means.
    pub fn layerOf(self: SlabAddress, owners: u32) u32 {
        assert(owners > 0);
        assert(self != none);
        return self.index() / owners;
    }

    /// The expert of its layer an address names, in an arena of `owners`
    /// experts per layer.
    pub fn expertOf(self: SlabAddress, owners: u32) u32 {
        assert(owners > 0);
        assert(self != none);
        return self.index() % owners;
    }

    /// The integer the arena's own tables are indexed by. The only way out of
    /// the type, and a value that comes out cannot become an address again
    /// except through `layerMajor`.
    pub fn index(self: SlabAddress) u32 {
        return @intFromEnum(self);
    }

    /// Whether this address names one of an arena's `count` slabs. A
    /// `layerMajor` result is not bounded by the arena's size - it is bounded
    /// by the divisor - so every table lookup checks this, the way it checked
    /// the bare integers before.
    pub fn inside(self: SlabAddress, count: u32) bool {
        assert(count > 0);
        return self.index() < count;
    }
};

comptime {
    // The pin, at the only place a shape can be enforced: an alias would accept
    // a bare `u32` and a struct would accept a literal, so turning
    // `SlabAddress` into either re-opens the boundary with no other edit.
    switch (@typeInfo(SlabAddress)) {
        .@"enum" => |enumeration| {
            if (enumeration.is_exhaustive) {
                @compileError("SlabAddress must stay non-exhaustive: an " ++
                    "exhaustive enum refuses the arena's own addresses");
            }
        },
        else => @compileError(
            "SlabAddress must be a non-exhaustive enum, not an alias or a " ++
                "struct: only that shape refuses a bare u32",
        ),
    }
}

test "one bijection and its inverse" {
    const address = SlabAddress.layerMajor(3, 7, 8);
    try std.testing.expectEqual(@as(u32, 31), address.index());
    try std.testing.expectEqual(@as(u32, 3), address.layerOf(8));
    try std.testing.expectEqual(@as(u32, 7), address.expertOf(8));
    try std.testing.expect(address.inside(32));
    try std.testing.expect(!address.inside(31));

    const first = SlabAddress.layerMajor(0, 0, 8);
    try std.testing.expectEqual(@as(u32, 0), first.index());
}

test "the same 6,144 slabs are two numberings, and the divisor says which" {
    // `48 x 128` and `12 x 512` are both 6,144. Address 131 is the shard's
    // (layer 1, expert 3) and the layer split's (layer 0, expert 131): the
    // number alone cannot say which, which is the defect `43953a5` shipped.
    const shard = SlabAddress.layerMajor(1, 3, 128);
    try std.testing.expectEqual(@as(u32, 131), shard.index());
    try std.testing.expectEqual(@as(u32, 1), shard.layerOf(128));
    try std.testing.expectEqual(@as(u32, 3), shard.expertOf(128));

    const split = SlabAddress.layerMajor(0, 131, 512);
    try std.testing.expectEqual(shard.index(), split.index());
    try std.testing.expectEqual(@as(u32, 0), split.layerOf(512));
    try std.testing.expectEqual(@as(u32, 131), split.expertOf(512));
    try std.testing.expectEqual(@as(u32, 0), shard.layerOf(512));
    try std.testing.expectEqual(@as(u32, 131), shard.expertOf(512));
}

test "an expert outside the divisor is not an address" {
    // The divisor is the whole content of the bijection: an expert index at or
    // beyond it does not name a slot of that arena at all.
    try std.testing.expectEqual(
        @as(u32, 0),
        SlabAddress.layerMajor(1, 0, 128).expertOf(128),
    );
    try std.testing.expect(SlabAddress.layerMajor(47, 127, 128).inside(6_144));
    try std.testing.expect(!SlabAddress.layerMajor(48, 0, 128).inside(6_144));
}
