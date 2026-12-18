//! The block hash: how a prefix cache names a block of a prompt.
//!
//! One block is `block_tokens` consecutive prompt ids (default 2,048) and its
//! id is a chain: `id = H(parent_id ‖ the block's token ids ‖ the block's
//! length)`, rooted at `H(the model's identity ‖ the plan's chunk bound ‖ the
//! block size ‖ the request's salt)`. The chain is what makes a hit a *prefix*
//! hit and never a near-miss: a block's id depends on every token before it, so
//! two contexts that differ anywhere in their first `k` blocks cannot share
//! block `k`.
//!
//! **This is content addressing for a local cache, not encryption.** 128 bits
//! in two independent FNV-1a lanes with an avalanche finaliser: a collision
//! cannot serve a wrong prefix unless it lands in both lanes at once. A
//! mismatching block is a miss and the walk falls back to the longest common
//! prefix, which is the cache's own rule (`SPEC-production-server` §6).
//!
//! **What the model identity is.** The host does not hash 132 GB of weights at
//! startup; the seed is the identity the host *has*: the checkpoint directory,
//! its file count, the bytes the load reported, the core's own per-rank
//! `bytes_per_token` answer and the plan's `chunk_tokens`. A different
//! checkpoint, a different chunk grid and a different block size therefore
//! cannot share a block id.

/// A block's identity: 128 bits in two independent 64-bit lanes.
///
/// `Copy` and `Hash`: it is a map key, not a value anyone computes with.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct BlockId {
    /// First lane.
    pub hi: u64,
    /// Second lane.
    pub lo: u64,
}

impl BlockId {
    /// The id the chain starts from (the root's parent slot).
    pub const ZERO: Self = Self { hi: 0, lo: 0 };

    /// The 32-hex-digit spelling a log line or a test failure prints.
    pub fn hex(&self) -> String {
        format!("{:016x}{:016x}", self.hi, self.lo)
    }
}

/// One 64-bit lane's offset basis and prime: FNV-1a's, and a second,
/// independent pair so the two lanes cannot agree by construction.
const LANE_A_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const LANE_A_PRIME: u64 = 0x0000_0100_0000_01b3;
const LANE_B_OFFSET: u64 = 0x9e37_79b9_7f4a_7c15;
const LANE_B_PRIME: u64 = 0xff51_afd7_ed55_8ccd;

/// splitmix64's finaliser: the avalanche that turns a byte-at-a-time FNV
/// accumulator into an id a collision would have to match at every bit.
fn avalanche(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// A streaming 128-bit hash: two FNV-1a lanes over the same bytes.
struct Hasher {
    a: u64,
    b: u64,
}

impl Hasher {
    /// A hasher seeded from an existing id: the chain's parent.
    fn from_id(parent: BlockId) -> Self {
        Self {
            a: LANE_A_OFFSET ^ parent.hi,
            b: LANE_B_OFFSET ^ parent.lo,
        }
    }

    /// Feeds `bytes` to both lanes, each with its own prime.
    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.a = (self.a ^ u64::from(*byte)).wrapping_mul(LANE_A_PRIME);
            self.b = (self.b ^ u64::from(*byte)).wrapping_mul(LANE_B_PRIME);
        }
    }

    /// Feeds one word in little-endian byte order, so the answer does not
    /// depend on the host's endianness.
    fn write_u64(&mut self, value: u64) {
        self.write(&value.to_le_bytes());
    }

    /// Feeds one 32-bit value the same way.
    fn write_u32(&mut self, value: u32) {
        self.write(&value.to_le_bytes());
    }

    /// The finished id: both lanes avalanched, and each mixed with the other
    /// so a change in one lane reaches both.
    fn finish(self) -> BlockId {
        let hi = avalanche(self.a ^ self.b.rotate_left(17));
        let lo = avalanche(self.b ^ self.a.rotate_left(31));
        BlockId { hi, lo }
    }
}

/// A block's span in a prompt: its id, the token it starts at and how many
/// tokens it covers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Span {
    /// The block's chained id.
    pub id: BlockId,
    /// The prompt token this block starts at.
    pub start: u32,
    /// Tokens the block covers: `block_tokens`, or the prompt's remainder.
    pub len: u32,
}

/// What makes two contexts the same cache namespace.
///
/// Built once at load from the values the host has: the checkpoint directory,
/// its file count, the loaded byte total, the core's own per-rank
/// `bytes_per_token` answer and the plan's `chunk_tokens` and `block_tokens`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ModelIdentity {
    /// The checkpoint directory the four ranks were loaded from.
    pub path: String,
    /// Weight files the checkpoint has.
    pub files: usize,
    /// Bytes the load copied into the four cards.
    pub bytes_total: u64,
    /// The plan's chunk bound (`PrefillLimits::chunk_tokens`): a different
    /// chunk grid is a different arithmetic, so it is a different namespace.
    pub chunk_tokens: u32,
    /// Tokens one block covers.
    pub block_tokens: u32,
    /// Per rank, the core's `BlockBytes::bytes_per_token`.
    pub bytes_per_token: Vec<u64>,
}

/// The block hasher for one request's namespace.
///
/// `salt` is everything about the request that must not share a block with
/// another: the client's `cache_key` and — when P4 lands — the content hashes
/// of the request's images. Two requests with the same images share, because
/// the salt is a function of the image bytes; two with different images do not,
/// whatever their token ids say (two different images produce identical
/// `image_pad` ids, so a token-only key would serve the wrong prefix —
/// `PLAN-production-server` §P1 risk 4).
#[derive(Clone, Debug)]
pub struct BlockHasher {
    root: BlockId,
    block_tokens: u32,
}

impl BlockHasher {
    /// Builds the hasher for one request's namespace.
    pub fn new(model: &ModelIdentity, salt: &str) -> Self {
        let mut hasher = Hasher::from_id(BlockId::ZERO);
        hasher.write(model.path.as_bytes());
        hasher.write_u64(model.files as u64);
        hasher.write_u64(model.bytes_total);
        hasher.write_u32(model.chunk_tokens);
        hasher.write_u32(model.block_tokens);
        hasher.write_u64(model.bytes_per_token.len() as u64);
        for bytes in &model.bytes_per_token {
            hasher.write_u64(*bytes);
        }
        hasher.write(salt.as_bytes());
        Self {
            root: hasher.finish(),
            block_tokens: model.block_tokens,
        }
    }

    /// The id a depth-0 block's parent has.
    pub fn root(&self) -> BlockId {
        self.root
    }

    /// Tokens one block covers.
    pub fn block_tokens(&self) -> u32 {
        self.block_tokens
    }

    /// The id of a block `parent`'s child over `tokens`.
    ///
    /// The length is hashed with the ids, so a short block (the prompt's
    /// remainder) can never collide with a full block over the same prefix.
    pub fn block_id(&self, parent: BlockId, tokens: &[u32]) -> BlockId {
        let mut hasher = Hasher::from_id(parent);
        hasher.write_u32(tokens.len() as u32);
        for token in tokens {
            hasher.write_u32(*token);
        }
        hasher.finish()
    }

    /// The prompt's whole block chain: one span per block, the last one short
    /// when the prompt does not end on a block boundary.
    ///
    /// A short trailing span is a *legal* chain member but only ever a leaf:
    /// an id computed over fewer than `block_tokens` tokens chains from its
    /// parent like any other, and nothing can be inserted under it because the
    /// next block would have to start inside it.
    pub fn chain(&self, ids: &[u32]) -> Vec<Span> {
        let width = self.block_tokens as usize;
        assert!(width > 0, "a block holds at least one token");
        let mut spans = Vec::with_capacity(ids.len().div_ceil(width));
        let mut parent = self.root;
        let mut start = 0usize;
        while start < ids.len() {
            let end = (start + width).min(ids.len());
            let id = self.block_id(parent, &ids[start..end]);
            spans.push(Span {
                id,
                start: start as u32,
                len: (end - start) as u32,
            });
            parent = id;
            start = end;
        }
        spans
    }

    /// The longest prefix of `ids` that ends on a whole block boundary, in
    /// tokens: the most any hit may cover when the walk only matches whole
    /// blocks.
    pub fn whole_blocks_tokens(&self, ids_len: usize) -> u32 {
        let width = self.block_tokens as usize;
        (ids_len / width * width) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> ModelIdentity {
        ModelIdentity {
            path: "/models/qwen".to_owned(),
            files: 11,
            bytes_total: 132_640_000_000,
            chunk_tokens: 16_384,
            block_tokens: 2_048,
            bytes_per_token: vec![7_104; 4],
        }
    }

    /// The chain is a function of the token prefix and nothing else: the same
    /// prompt hashes the same twice, and every block's id depends on the ones
    /// before it.
    #[test]
    fn the_chain_is_a_function_of_the_prefix() {
        let hasher = BlockHasher::new(&model(), "");
        let ids: Vec<u32> = (0..5_000).collect();
        let first = hasher.chain(&ids);
        let second = hasher.chain(&ids);
        assert_eq!(first, second);
        assert_eq!(3, first.len(), "5,000 ids is two whole blocks and 904");
        assert_eq!(2_048, first[0].len);
        assert_eq!(2_048, first[1].len);
        assert_eq!(904, first[2].len);
        assert_eq!(0, first[0].start);
        assert_eq!(4_096, first[2].start);

        // One token changed in block 0 changes every id after it, and the
        // token at the same position in a different context hashes differently.
        let mut moved = ids.clone();
        moved[7] = 99;
        let other = hasher.chain(&moved);
        assert_ne!(first[0].id, other[0].id);
        assert_ne!(first[1].id, other[1].id);
        assert_ne!(first[2].id, other[2].id);

        // One token changed in the *last* block leaves the earlier ids alone.
        let mut last = ids.clone();
        last[4_500] = 99;
        let tail = hasher.chain(&last);
        assert_eq!(first[0].id, tail[0].id);
        assert_eq!(first[1].id, tail[1].id);
        assert_ne!(first[2].id, tail[2].id);
    }

    /// A different namespace cannot share a block: the salt, the chunk bound,
    /// the block size, the model and its per-rank row width all enter the root.
    #[test]
    fn a_different_namespace_shares_no_block() {
        let ids: Vec<u32> = (0..2_048).collect();
        let base = BlockHasher::new(&model(), "").chain(&ids);
        assert_ne!(
            base[0].id,
            BlockHasher::new(&model(), "k").chain(&ids)[0].id
        );

        let mut chunk = model();
        chunk.chunk_tokens = 8_192;
        assert_ne!(base[0].id, BlockHasher::new(&chunk, "").chain(&ids)[0].id);

        let mut path = model();
        path.path = "/models/other".to_owned();
        assert_ne!(base[0].id, BlockHasher::new(&path, "").chain(&ids)[0].id);

        let mut rows = model();
        rows.bytes_per_token = vec![7_620; 4];
        assert_ne!(base[0].id, BlockHasher::new(&rows, "").chain(&ids)[0].id);

        // A smaller block size cuts the same prompt differently and hashes it
        // differently: a 1,024 block's first id is not a 2,048 block's.
        let mut small = model();
        small.block_tokens = 1_024;
        let narrow = BlockHasher::new(&small, "").chain(&ids);
        assert_eq!(2, narrow.len());
        assert_ne!(base[0].id, narrow[0].id);
    }

    /// A short trailing block is hashed with its length, so it cannot pass for
    /// the full block over the same prefix.
    #[test]
    fn a_short_block_is_not_a_full_one() {
        let hasher = BlockHasher::new(&model(), "");
        let full: Vec<u32> = (0..2_048).collect();
        let short: Vec<u32> = full[..2_047].to_vec();
        assert_ne!(
            hasher.block_id(hasher.root(), &full),
            hasher.block_id(hasher.root(), &short)
        );
    }

    /// The whole-block bound is the floor to a block, which is the clamp a hit
    /// outside the pinned tail is taken against.
    #[test]
    fn whole_blocks_rounds_down() {
        let hasher = BlockHasher::new(&model(), "");
        assert_eq!(0, hasher.whole_blocks_tokens(2_047));
        assert_eq!(2_048, hasher.whole_blocks_tokens(2_048));
        assert_eq!(2_048, hasher.whole_blocks_tokens(4_095));
        assert_eq!(16_384, hasher.whole_blocks_tokens(17_952));
    }
}
