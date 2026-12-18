//! The parking store: a cached block's bytes, and the budgets they answer to.
//!
//! **The bytes are the core's, never Rust's arithmetic.** A block's payload is
//! one buffer per rank, each exactly `BlockBytes::block_bytes` as
//! `inferno_model_block_bytes_loaded` answers it (shipped split: 7,104 B a token
//! a rank → 13.9 MiB a block a rank, 55.5 MiB across four ranks). Nothing here
//! re-derives a row width, and the parked total is the sum of the buffers
//! actually held.
//!
//! **Two budgets, one physical store** (`PLAN-production-server` §4):
//!
//! * `host_bytes` — the parked blocks held in host RAM, the store this module
//!   owns. LRU eviction, refcounted by the radix: a block a session pinned, or
//!   one a deeper block still chains from, is not a victim.
//! * `device_bytes` — blocks resident in the **live slot's arena**. In P1 there
//!   is one slot and the arena is zeroed by every sequence open (`state.reset`
//!   fills the region), so a block is device-resident only while the sequence
//!   that computed it is open; the engine closes the sequence on every exit
//!   path, so the tier is reported and bounded but holds nothing between
//!   requests. Its accounting is still the core's answer —
//!   `tokens × bytes_per_token` — because the number a later slot table (P2)
//!   charges is the same one.
//!
//! **A device cache is not extra VRAM.** The expert tier sizes itself to every
//! free byte at open, so a cache-resident row costs the same 7,104 B a token the
//! arena pays. The rule the aggregate budget answers to
//! ([`aggregate_fits`]):
//!
//! ```text
//! Σ slot_context + Σ shared_cache_tokens · (7,104 / 7,620) ≤ aggregate_context_tokens
//! ```
//!
//! (7,620 B a token is the arena's own rate, mRoPE rows included; a cached block
//! stores no mRoPE rows, which is why the cache's rate is the smaller one.)

use std::collections::HashMap;
use std::sync::Arc;

use crate::cache::block::BlockId;

/// One block's parked bytes: one buffer per rank, in rank order.
///
/// `ranks[r]` is exactly the `BlockBytes::block_bytes` the core answered for
/// rank `r`, which is what makes the parked total exact. Each buffer is shared
/// behind an `Arc` so an import hands the four rank workers the store's own
/// bytes rather than a copy: a 64 k restore moves 1.8 GB, and a memcpy of it
/// would be most of the restore's own wall.
#[derive(Clone, Debug)]
pub struct BlockPayload {
    /// The per-rank buffers.
    pub ranks: Vec<Arc<Vec<u8>>>,
}

impl BlockPayload {
    /// Bytes held across every rank.
    pub fn total_bytes(&self) -> u64 {
        self.ranks.iter().map(|bytes| bytes.len() as u64).sum()
    }
}

/// Why a block, or a session's chain, could not be cached.
///
/// Both land as a refusal a client can act on: `PLAN-production-server` §4 gate
/// 5 — refuse to admit a session whose blocks cannot fit, with the budget in
/// the detail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BudgetRefusal {
    /// Bytes the request needs, parked.
    pub needed: u64,
    /// The `cache_host_bytes` budget.
    pub budget: u64,
    /// The blocks the chain would need for the whole conversation.
    pub blocks: u32,
}

impl std::fmt::Display for BudgetRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "the session's {} cache block(s) need {} bytes of parked KV against a \
             cache_host_bytes budget of {} bytes (raise cache_host_bytes or drop session_id)",
            self.blocks, self.needed, self.budget
        )
    }
}

/// The bytes a token's KV + indexer rows cost on each rank: the core's own
/// answer (`BlockBytes::bytes_per_token`), one per rank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowBytes {
    /// Per rank, bytes a token costs.
    pub per_token: Vec<u64>,
    /// Per rank, bytes a whole block costs (`BlockBytes::block_bytes`).
    pub per_block: Vec<u64>,
    /// The core's `rows_ratio`: an export or import's `first`/`count` is a
    /// multiple of it, because one pooled indexer row covers that many tokens.
    pub rows_ratio: u32,
}

impl RowBytes {
    /// Bytes `tokens` of rows cost across every rank.
    pub fn total_for_tokens(&self, tokens: u32) -> u64 {
        self.per_token
            .iter()
            .map(|bytes| bytes * u64::from(tokens))
            .sum()
    }

    /// Bytes one whole block costs across every rank.
    pub fn total_for_block(&self) -> u64 {
        self.per_block.iter().sum()
    }

    /// The widest block size every rank can export at once: the answer the
    /// engine may rely on, and the check that the four ranks agree on a row
    /// width (a split whose ranks differ cannot be parked as one block).
    pub fn block_tokens(&self, block_bytes_per_rank: &[u64]) -> Option<u32> {
        if block_bytes_per_rank.len() != self.per_token.len() {
            return None;
        }
        let mut answer: Option<u32> = None;
        for (block, token) in block_bytes_per_rank.iter().zip(&self.per_token) {
            if *token == 0 || block % token != 0 {
                return None;
            }
            let tokens = block / token;
            match answer {
                Some(existing) if existing as u64 != tokens => return None,
                Some(_) => {}
                None => answer = Some(tokens as u32),
            }
        }
        answer
    }
}

/// The parked blocks and their budget.
#[derive(Debug)]
pub struct Store {
    payloads: HashMap<BlockId, BlockPayload>,
    rows: RowBytes,
    host_budget: u64,
    parked_bytes: u64,
    /// Blocks held, for the metrics.
    held: u64,
    /// Blocks dropped to stay inside the budget, since the process started.
    evictions: u64,
}

impl Store {
    /// An empty store answering to `host_budget`.
    pub fn new(rows: RowBytes, host_budget: u64) -> Self {
        Self {
            payloads: HashMap::new(),
            rows,
            host_budget,
            parked_bytes: 0,
            held: 0,
            evictions: 0,
        }
    }

    /// The core's row widths.
    pub fn rows(&self) -> &RowBytes {
        &self.rows
    }

    /// The parked-byte budget.
    pub fn host_budget(&self) -> u64 {
        self.host_budget
    }

    /// Bytes parked right now: the sum of the buffers held.
    pub fn parked_bytes(&self) -> u64 {
        self.parked_bytes
    }

    /// Blocks held.
    pub fn held(&self) -> u64 {
        self.held
    }

    /// Blocks evicted since the process started.
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// An eviction the radix asked for by name (counted with the rest).
    pub fn count_eviction(&mut self) {
        self.evictions += 1;
    }

    /// True when the store holds `id`'s payload.
    pub fn contains(&self, id: &BlockId) -> bool {
        self.payloads.contains_key(id)
    }

    /// One block's payload, if held.
    pub fn get(&self, id: &BlockId) -> Option<&BlockPayload> {
        self.payloads.get(id)
    }

    /// Puts a block's bytes, replacing an existing payload of the same id (the
    /// id is the content, so a replacement holds the same bytes).
    pub fn put(&mut self, id: BlockId, payload: BlockPayload) {
        let bytes = payload.total_bytes();
        if let Some(previous) = self.payloads.insert(id, payload) {
            self.parked_bytes -= previous.total_bytes();
        } else {
            self.held += 1;
        }
        self.parked_bytes += bytes;
        debug_assert_eq!(
            self.parked_bytes,
            self.payloads
                .values()
                .map(BlockPayload::total_bytes)
                .sum::<u64>(),
            "the parked total is the sum of the buffers held"
        );
    }

    /// Removes a block's payload; answers the bytes freed.
    pub fn remove(&mut self, id: &BlockId) -> u64 {
        match self.payloads.remove(id) {
            Some(payload) => {
                let bytes = payload.total_bytes();
                self.parked_bytes -= bytes;
                self.held -= 1;
                bytes
            }
            None => 0,
        }
    }

    /// How many bytes over budget the store is after admitting `needed` more.
    pub fn over_budget(&self, needed: u64) -> u64 {
        (self.parked_bytes + needed).saturating_sub(self.host_budget)
    }

    /// True when a payload of `needed` bytes could be held *at all*: a block
    /// larger than the whole budget is refused, not evicted around.
    pub fn admits(&self, needed: u64) -> bool {
        needed <= self.host_budget
    }
}

/// The aggregate-context rule a cache-resident block answers to.
///
/// `slots` is Σ over the slot table's per-slot context, `shared_tokens` the
/// cached tokens held **outside** any slot's own region (a shared device tier),
/// and both rates are the measured per-token costs of one rank of KV: 7,104 B
/// for a cached block (KV 6,144 + indexer 960, no mRoPE rows) against 7,620 B
/// for an arena row (mRoPE rows included).
///
/// The two integer rates are the rule `PLAN-production-server` §4 states; this
/// function exists so that a configuration which cannot fit is a startup
/// refusal rather than an allocation failure at the first hit.
pub fn aggregate_fits(slots: u64, shared_tokens: u64, aggregate_context_tokens: u64) -> bool {
    /// Arena bytes a token costs a rank (measured, `SPEC` §6).
    const ARENA_BYTES_PER_TOKEN: u64 = 7_620;
    /// Cached bytes a token costs a rank: the core's block-bytes answer.
    const CACHE_BYTES_PER_TOKEN: u64 = 7_104;
    let cached = shared_tokens
        .saturating_mul(CACHE_BYTES_PER_TOKEN)
        .div_ceil(ARENA_BYTES_PER_TOKEN);
    slots.saturating_add(cached) <= aggregate_context_tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows() -> RowBytes {
        RowBytes {
            per_token: vec![7_104; 4],
            per_block: vec![14_548_992; 4],
            rows_ratio: 4,
        }
    }

    fn payload() -> BlockPayload {
        BlockPayload {
            ranks: (0..4).map(|_| Arc::new(vec![0u8; 16])).collect(),
        }
    }

    /// The parked total is the sum of the buffers actually held: a put, a
    /// replace and a remove all leave it exact.
    #[test]
    fn the_parked_total_is_the_bytes_held() {
        let mut store = Store::new(rows(), 1_000);
        assert_eq!(0, store.parked_bytes());
        let id = BlockId { hi: 1, lo: 2 };
        store.put(id, payload());
        assert_eq!(64, store.parked_bytes());
        assert_eq!(1, store.held());
        // The same id again is the same content: counted once.
        store.put(id, payload());
        assert_eq!(64, store.parked_bytes());
        assert_eq!(1, store.held());
        assert_eq!(64, store.remove(&id));
        assert_eq!(0, store.parked_bytes());
        assert_eq!(0, store.held());
        assert_eq!(0, store.remove(&id));
    }

    /// A block is charged the core's own answer: 2,048 tokens at 7,104 B a
    /// rank is 14,548,992 B a rank and 58,195,968 B across the four.
    #[test]
    fn the_charge_is_the_cores_answer() {
        let rows = rows();
        assert_eq!(7_104, rows.per_token[0]);
        assert_eq!(14_548_992, rows.per_block[0]);
        assert_eq!(58_195_968, rows.total_for_block());
        assert_eq!(58_195_968, rows.total_for_tokens(2_048));
        // Four ranks that disagree on the row width cannot be parked as one
        // block: the answer is a refusal, not an average.
        assert_eq!(
            Some(2_048),
            rows.block_tokens(&[14_548_992, 14_548_992, 14_548_992, 14_548_992])
        );
        assert_eq!(None, rows.block_tokens(&[14_548_992, 14_548_992]));
        assert_eq!(None, rows.block_tokens(&[14_548_992, 7_000_000]));
    }

    /// The budget is a refusal when a block cannot fit and an eviction target
    /// when it can.
    #[test]
    fn the_budget_refuses_what_cannot_fit() {
        let mut store = Store::new(rows(), 100);
        assert!(store.admits(64));
        assert!(!store.admits(101));
        store.put(BlockId { hi: 1, lo: 1 }, payload());
        assert_eq!(0, store.over_budget(36));
        assert_eq!(28, store.over_budget(64));
    }

    /// **The aggregate rule.** A cached row is cheaper than an arena row
    /// (7,104 against 7,620 B a token), and a configuration that does not fit
    /// the aggregate budget is refused rather than discovered at the first hit.
    #[test]
    fn the_aggregate_budget_deducts_the_cache() {
        // One 32 k slot and no shared device tier: the whole budget.
        assert!(aggregate_fits(32_768, 0, 32_768));
        // One 262 k slot: no room for a shared device tier at all.
        assert!(!aggregate_fits(262_144, 2_048, 262_144));
        // The documented zero-deficit row: 4 × 32 k slots of 131,072 tokens.
        assert!(aggregate_fits(131_072, 0, 131_072));
        // A 2,048-token shared block costs 2,048 × 7,104 / 7,620 = 1,910
        // tokens of the budget, not 2,048.
        assert!(aggregate_fits(32_768, 2_048, 34_678));
        assert!(!aggregate_fits(32_768, 2_048, 34_677));
    }
}
