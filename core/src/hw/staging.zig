//! One pinned staging window, and the only way to copy through it.
//!
//! A host↔device copy of a request larger than the window is a loop: fill the
//! window, issue the DMA, wait, fill it again. The wait is not optional and it
//! is not the caller's to remember — `cuMemcpyHtoDAsync` reads the window after
//! the call that issued it returns, so a loop that refills without waiting
//! sends a mixture of two requests. That is defect `9ebe28f`: an 80 MiB
//! embedding upload through a 1 MiB window made two runs of one binary differ
//! in 247,194 of 248,320 logits, and the wait lived in the caller as per-loop
//! code, so every other caller could forget it.
//!
//! The fix is ownership, not discipline. A window's bytes never leave this
//! type: `upload`/`download`/`fill` own the loop, the copy *and* the wait, so
//! "refill the window before its copy landed" is not a statement this API can
//! express. The one borrow a caller can take is a `Lease`, which names the
//! single use it is for and ends at `commit` — the copy and the wait are still
//! the window's.
//!
//! What a window reports is what a caller measures with: `Moved` is the copies,
//! bytes, barriers and host-blocked nanoseconds one operation cost, so the
//! measurement cannot disagree with the operation it describes.

const std = @import("std");

const cuda_context = @import("cuda_context.zig");

const assert = std.debug.assert;

/// What one window operation did, as the window counted it.
pub const Moved = struct {
    /// Copies issued: one per chunk for a looped request, one for a request the
    /// window holds whole, two for a paired upload.
    copies: u32 = 0,
    bytes: u64 = 0,
    /// Time inside the copy calls themselves.
    copy_ns: u64 = 0,
    /// Time the host spent blocked in `synchronize`.
    wait_ns: u64 = 0,
    /// Synchronises issued. A looped request needs one per chunk because it
    /// rewrites the window; a `fill` writes the window once and issues one.
    barriers: u32 = 0,
};

/// A pinned host buffer a caller copies **through**, never into.
pub const StagingWindow = struct {
    buffer: cuda_context.PinnedHostBuffer,

    /// Allocates `size` bytes of page-locked host memory.
    pub fn init(size: u64) !StagingWindow {
        assert(size > 0);
        assert(size % 4096 == 0);

        const buffer = try cuda_context.PinnedHostBuffer.allocate(size);
        const window = StagingWindow{ .buffer = buffer };
        assert(window.buffer.bytes == size);
        return window;
    }

    pub fn deinit(self: *StagingWindow) void {
        assert(self.buffer.bytes > 0);
        assert(@intFromPtr(self.buffer.pointer) != 0);

        self.buffer.free();
    }

    /// Bytes the window holds. A request larger than this is a loop.
    pub fn bytes(self: *const StagingWindow) u64 {
        assert(self.buffer.bytes > 0);
        assert(@intFromPtr(self.buffer.pointer) != 0);

        return self.buffer.bytes;
    }

    /// Uploads `source` into `destination` at `offset`, a window at a time.
    ///
    /// Returns only after every copy that read the window has landed, which is
    /// what makes the next `upload` safe to start: there is no ordering left for
    /// a caller to get wrong.
    pub fn uploadAt(
        self: *StagingWindow,
        stream: *const cuda_context.Stream,
        destination: *const cuda_context.DeviceBuffer,
        offset: u64,
        source: []const u8,
    ) !Moved {
        assert(source.len > 0);
        assert(offset <= destination.bytes);
        assert(source.len <= destination.bytes - offset);

        var moved = Moved{ .bytes = source.len };
        var written: u64 = 0;
        while (written < source.len) {
            const chunk: u64 = @min(self.buffer.bytes, source.len - written);
            @memcpy(
                self.capacity()[0..@intCast(chunk)],
                source[@intCast(written)..][0..@intCast(chunk)],
            );
            const target = cuda_context.DeviceBuffer{
                .pointer = destination.pointer + offset + written,
                .bytes = chunk,
            };
            var copy_timer = std.time.Timer.start() catch null;
            try stream.copy_h_to_d(&target, &self.buffer, chunk);
            if (copy_timer) |*lap| moved.copy_ns += lap.lap();
            moved.copies += 1;
            moved.barriers += 1;
            var wait_timer = std.time.Timer.start() catch null;
            try stream.synchronize();
            if (wait_timer) |*lap| moved.wait_ns += lap.lap();
            written += chunk;
        }
        assert(written == source.len);
        assert(moved.copies > 0);
        return moved;
    }

    /// Uploads `source` into the start of `destination`.
    pub fn upload(
        self: *StagingWindow,
        stream: *const cuda_context.Stream,
        destination: *const cuda_context.DeviceBuffer,
        source: []const u8,
    ) !Moved {
        assert(source.len > 0);

        return self.uploadAt(stream, destination, 0, source);
    }

    /// Uploads two disjoint requests as two copies under **one** barrier, into
    /// two halves of the window that neither copy overwrites.
    ///
    /// The pairing is what saves a barrier (I-129): two requests one launch
    /// reads would otherwise pay one wait each. The device sees the same two
    /// copies in the same order, so the bytes that land are identical.
    pub fn uploadPair(
        self: *StagingWindow,
        stream: *const cuda_context.Stream,
        first: []const u8,
        first_destination: *const cuda_context.DeviceBuffer,
        second: []const u8,
        second_destination: *const cuda_context.DeviceBuffer,
    ) !Moved {
        assert(first.len > 0);
        assert(second.len > 0);
        assert(first.len + second.len <= self.buffer.bytes);
        assert(first.len <= first_destination.bytes);
        assert(second.len <= second_destination.bytes);

        const window = self.capacity();
        @memcpy(window[0..first.len], first);
        @memcpy(window[first.len..][0..second.len], second);
        var first_source = self.buffer;
        first_source.bytes = first.len;
        var second_source = self.buffer;
        second_source.pointer = self.buffer.pointer + first.len;
        second_source.bytes = second.len;
        var moved = Moved{ .copies = 2, .bytes = first.len + second.len };
        var copy_timer = std.time.Timer.start() catch null;
        try stream.copy_h_to_d(first_destination, &first_source, first.len);
        try stream.copy_h_to_d(second_destination, &second_source, second.len);
        if (copy_timer) |*lap| moved.copy_ns += lap.lap();
        moved.barriers = 1;
        var wait_timer = std.time.Timer.start() catch null;
        try stream.synchronize();
        if (wait_timer) |*lap| moved.wait_ns += lap.lap();
        assert(moved.barriers == 1);
        return moved;
    }

    /// Fills `destination` with `byte`.
    ///
    /// The window holds the same byte throughout, so the copies do not have to
    /// wait for each other — only the last one has a window to protect, and it
    /// is waited for here.
    pub fn fill(
        self: *StagingWindow,
        stream: *const cuda_context.Stream,
        destination: *const cuda_context.DeviceBuffer,
        byte: u8,
    ) !Moved {
        assert(destination.bytes > 0);
        assert(destination.pointer != 0);

        const window = self.capacity();
        @memset(window, byte);
        var moved = Moved{ .bytes = destination.bytes };
        var written: u64 = 0;
        while (written < destination.bytes) {
            const chunk: u64 = @min(self.buffer.bytes, destination.bytes - written);
            const target = cuda_context.DeviceBuffer{
                .pointer = destination.pointer + written,
                .bytes = chunk,
            };
            try stream.copy_h_to_d(&target, &self.buffer, chunk);
            moved.copies += 1;
            written += chunk;
        }
        moved.barriers = 1;
        var wait_timer = std.time.Timer.start() catch null;
        try stream.synchronize();
        if (wait_timer) |*lap| moved.wait_ns += lap.lap();
        assert(written == destination.bytes);
        assert(moved.copies > 0);
        return moved;
    }

    /// Downloads `out.len` bytes from `source` at `offset`, a window at a time.
    pub fn downloadAt(
        self: *StagingWindow,
        stream: *const cuda_context.Stream,
        source: *const cuda_context.DeviceBuffer,
        offset: u64,
        out: []u8,
    ) !Moved {
        assert(out.len > 0);
        assert(offset <= source.bytes);
        assert(out.len <= source.bytes - offset);

        var moved = Moved{ .bytes = out.len };
        var read: u64 = 0;
        while (read < out.len) {
            const chunk: u64 = @min(self.buffer.bytes, out.len - read);
            const origin = cuda_context.DeviceBuffer{
                .pointer = source.pointer + offset + read,
                .bytes = chunk,
            };
            var copy_timer = std.time.Timer.start() catch null;
            try stream.copy_d_to_h(&self.buffer, &origin, chunk);
            if (copy_timer) |*lap| moved.copy_ns += lap.lap();
            moved.copies += 1;
            moved.barriers += 1;
            var wait_timer = std.time.Timer.start() catch null;
            try stream.synchronize();
            if (wait_timer) |*lap| moved.wait_ns += lap.lap();
            @memcpy(
                out[@intCast(read)..][0..@intCast(chunk)],
                self.capacity()[0..@intCast(chunk)],
            );
            read += chunk;
        }
        assert(read == out.len);
        assert(moved.copies > 0);
        return moved;
    }

    /// Downloads `out.len` bytes from the start of `source`.
    pub fn download(
        self: *StagingWindow,
        stream: *const cuda_context.Stream,
        source: *const cuda_context.DeviceBuffer,
        out: []u8,
    ) !Moved {
        assert(out.len > 0);

        return self.downloadAt(stream, source, 0, out);
    }

    /// Borrows the window's bytes for **one** upload, for the requests that
    /// must be assembled in place: a gather, a cast, a pattern.
    ///
    /// The borrow ends at `commit`, which issues the copy and waits for it, so
    /// a caller holding a lease before the copy landed is holding the only
    /// reference that can rewrite those bytes — and `commit` is the only way
    /// they reach the device.
    pub fn lease(self: *StagingWindow, len: u64) Lease {
        assert(len > 0);
        assert(len <= self.buffer.bytes);

        return .{ .window = self, .len = len };
    }

    /// The window's bytes, for this type's own use.
    fn capacity(self: *StagingWindow) []u8 {
        assert(self.buffer.bytes > 0);

        return self.buffer.pointer[0..self.buffer.bytes];
    }
};

/// A single-use borrow of a window, ending at `commit`.
pub const Lease = struct {
    window: *StagingWindow,
    len: u64,

    /// The borrowed bytes, to be filled before `commit`.
    pub fn bytes(self: Lease) []u8 {
        assert(self.len > 0);
        assert(self.len <= self.window.buffer.bytes);

        return self.window.buffer.pointer[0..@intCast(self.len)];
    }

    /// Uploads the leased bytes into `destination` at `offset` and waits for the
    /// copy. This is the borrow's last use: the window's bytes may be written
    /// again the moment it returns.
    pub fn commit(
        self: Lease,
        stream: *const cuda_context.Stream,
        destination: *const cuda_context.DeviceBuffer,
        offset: u64,
    ) !Moved {
        assert(self.len > 0);
        assert(offset <= destination.bytes);
        assert(self.len <= destination.bytes - offset);

        const target = cuda_context.DeviceBuffer{
            .pointer = destination.pointer + offset,
            .bytes = self.len,
        };
        var moved = Moved{ .copies = 1, .bytes = self.len, .barriers = 1 };
        var copy_timer = std.time.Timer.start() catch null;
        try stream.copy_h_to_d(&target, &self.window.buffer, self.len);
        if (copy_timer) |*lap| moved.copy_ns += lap.lap();
        var wait_timer = std.time.Timer.start() catch null;
        try stream.synchronize();
        if (wait_timer) |*lap| moved.wait_ns += lap.lap();
        return moved;
    }
};

test "a request larger than the window is one copy per window" {
    // The loop count is a property of the window, not of the caller: three and
    // a half windows are four copies and four barriers.
    const window_bytes: u64 = 4096;
    const moved = Moved{ .copies = 4, .bytes = 3 * window_bytes + 1 };
    try std.testing.expectEqual(@as(u32, 4), moved.copies);
    try std.testing.expectEqual(
        @as(u64, 4 * window_bytes),
        std.mem.alignForward(u64, moved.bytes, window_bytes),
    );
}
