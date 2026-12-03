//! `zig build abi` — the ABI artifact generator and its drift check (I-079 part 2).
//!
//! Usage: `inferno-abi <repository root> <check|write>`
//!
//! `check` renders every artifact and compares it with the checked-in bytes,
//! naming the first line that differs and exiting non-zero; `write` replaces
//! them. The gate runs `check`, so drift between the ABI types and the artifacts
//! is a red gate rather than a mystery, and accepting a change is one command
//! plus a diff a reviewer can read.
//!
//! The rendering itself is comptime (`walk.zig`), so the binary carries the
//! artifacts as constants: running it never needs the model, a GPU or the CUDA
//! kernel build to have produced anything.

const std = @import("std");

const walk = @import("abi/walk.zig");
const manifest = @import("abi/manifest.zig");

const assert = std.debug.assert;

/// Exit code for a drifted artifact. Anything else is an I/O failure, which
/// `main` reports through the error union.
const exit_drifted: u8 = 1;

/// Arguments: the repository root and the mode.
const argument_count = 3;

pub fn main() !u8 {
    var arguments = std.process.args();
    _ = arguments.next();
    var buffer: [std.fs.max_path_bytes]u8 = undefined;
    const root_argument = arguments.next() orelse return usage();
    const mode_argument = arguments.next() orelse return usage();
    assert(root_argument.len > 0);
    assert(mode_argument.len > 0);
    if (arguments.next() != null) {
        return usage();
    }
    const root = try std.fs.cwd().realpath(root_argument, &buffer);
    const write = std.mem.eql(u8, mode_argument, "write");
    if (!write and !std.mem.eql(u8, mode_argument, "check")) {
        return usage();
    }

    var drifted: u32 = 0;
    drifted += try handle(root, manifest.zig_artifact_path, comptime walk.renderZig(), write);
    comptime var index: usize = 0;
    inline while (index < manifest.rust_artifacts.len) : (index += 1) {
        drifted += try handle(
            root,
            manifest.rust_artifacts[index].path,
            comptime walk.renderRust(index),
            write,
        );
    }

    if (write) {
        std.debug.print("abi: wrote {d} artifacts\n", .{walk.artifactCount()});
        return 0;
    }
    if (drifted != 0) {
        std.debug.print(
            "abi: {d} of {d} artifacts are stale; run `zig build abi -Dabi-write=true` " ++
                "and review the diff\n",
            .{ drifted, walk.artifactCount() },
        );
        return exit_drifted;
    }
    std.debug.print("abi: {d} artifacts up to date\n", .{walk.artifactCount()});
    return 0;
}

fn usage() u8 {
    assert(argument_count == 3);
    std.debug.print("usage: inferno-abi <repository root> <check|write>\n", .{});
    return 2;
}

/// Compares (or writes) one artifact, answering 1 when it had drifted.
fn handle(root: []const u8, path: []const u8, expected: []const u8, write: bool) !u32 {
    assert(root.len > 0);
    assert(path.len > 0);
    assert(expected.len > 0);

    var joined: [std.fs.max_path_bytes]u8 = undefined;
    const full = try std.fmt.bufPrint(&joined, "{s}/{s}", .{ root, path });
    if (write) {
        try std.fs.cwd().writeFile(.{ .sub_path = full, .data = expected });
        return 0;
    }

    const found = std.fs.cwd().readFileAlloc(
        std.heap.page_allocator,
        full,
        expected.len * 4 + 4096,
    ) catch |failure| switch (failure) {
        error.FileNotFound => {
            std.debug.print("abi: {s} is missing: run `zig build abi -Dabi-write=true`\n", .{path});
            return 1;
        },
        else => return failure,
    };
    defer std.heap.page_allocator.free(found);

    if (std.mem.eql(u8, found, expected)) {
        return 0;
    }
    report(path, found, expected);
    return 1;
}

/// Names the first line that differs, so a stale artifact is a place rather than
/// a byte count.
fn report(path: []const u8, found: []const u8, expected: []const u8) void {
    assert(path.len > 0);
    assert(found.len != expected.len or !std.mem.eql(u8, found, expected));

    var line: u32 = 1;
    var index: usize = 0;
    while (index < found.len and index < expected.len) : (index += 1) {
        if (found[index] != expected[index]) {
            break;
        }
        if (found[index] == '\n') {
            line += 1;
        }
    }
    const found_line = lineAt(found, index);
    const expected_line = lineAt(expected, index);
    std.debug.print(
        "abi: {s} is stale at line {d}\n  checked in: {s}\n  generated:  {s}\n",
        .{ path, line, found_line, expected_line },
    );
}

/// The whole line `offset` falls on.
fn lineAt(text: []const u8, offset: usize) []const u8 {
    assert(offset <= text.len);

    const start = if (std.mem.lastIndexOfScalar(u8, text[0..offset], '\n')) |newline|
        newline + 1
    else
        0;
    const end = if (std.mem.indexOfScalar(u8, text[offset..], '\n')) |newline|
        offset + newline
    else
        text.len;
    return text[start..end];
}
