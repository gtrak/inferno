//! The prefix cache: the Rust half of P1 (`PLAN-production-server` §4).
//!
//! **Zig is the engine; this is the business logic.** Nothing here touches
//! device memory or re-derives a size: the block bytes come from the core's
//! `BlockBytes` answer, the KV moves through `Sequence::{kv_export, kv_import}`
//! and the recurrence through `Sequence::{checkpoint, capture_checkpoint,
//! restore_checkpoint}`, and the only arithmetic in this module is bookkeeping
//! over those numbers.
//!
//! # What a hit is
//!
//! A prompt's identity is its block chain ([`block::BlockHasher`]): `id =
//! H(parent ‖ the block's token ids ‖ the block's length)`, rooted at the
//! model's identity, the plan's chunk bound, the block size and the request's
//! salt. A hit is the longest prefix of the chain the cache holds, **clamped to
//! the tail**:
//!
//! ```text
//! hit_limit  = whole_blocks(N − prefill_tail_tokens)
//! boundary   = the longest cached prefix ≤ hit_limit
//! restore    = the deepest ladder checkpoint at or below `boundary`
//! ```
//!
//! The clamp is the identity contract (D3, `SPEC-production-server` §12.11):
//! **every prefill ends with a chunk of exactly `prefill_tail_tokens` rows**, so
//! the prompt's last row is computed in the same forward form on the cold and
//! the cached path, and no cached block ever covers a row the tail chunk
//! computed. The blocks below `restore.position` are imported, the recurrence
//! is restored from the checkpoint, and the tail is re-prefilled from there
//! (worst case `prefix_checkpoint_tokens` tokens) — `PLAN` §4's "restore =
//! deepest checkpoint + re-prefill the tail".
//!
//! # What is banked, and what is not
//!
//! Only **prefill-computed** rows, and only below the tail chunk:
//!
//! * a **generated** token's row comes from a decode step, and `gdn_prefill`
//!   and `gdn_decode` agree to a 4e-3 tolerance rather than bit for bit
//!   (`core/src/kernels/gdn.zig`'s `checkValue` chain), so a banked decode row
//!   could not satisfy the identity contract. A session's cached prefix is
//!   therefore its **prompt**, and what the model itself wrote is re-prefilled
//!   next turn;
//! * a row inside the tail chunk was computed in a chunk that starts off the
//!   Gated DeltaNet kernel's 64-token tile grid, so it is not banked either:
//!   `bankable_tokens = whole_blocks(N − prefill_tail_tokens)`.
//!
//! # The ladder
//!
//! A checkpoint is the Gated DeltaNet recurrence, the PLE conv ring and the
//! n-gram stream: 36/29/23/29 MB a rank on the shipped split, **8× a KV block**.
//! That price is why checkpoints are a *ladder* at multiples of
//! `prefix_checkpoint_tokens` and the blocks are the cache. The deployment
//! reserves the sets (`INFERNO_CHECKPOINTS`, the core's `placement` term); this
//! module decides which slot holds which position, LRU with the slots a session
//! relies on pinned, and the engine asks the four ranks to capture or restore.

pub mod block;
pub mod radix;
pub mod session;
pub mod store;

use crate::cache::block::{BlockHasher, BlockId, ModelIdentity, Span};
use crate::cache::radix::Radix;
use crate::cache::session::Sessions;
use crate::cache::store::Store;

pub use crate::cache::store::{BlockPayload, BudgetRefusal, RowBytes, aggregate_fits};

/// The prefix cache's own configuration (`[cache]`, `PLAN` §4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheConfig {
    /// Tokens one cached block covers (`block_tokens`, default 2,048).
    pub block_tokens: u32,
    /// The width every prefill ends with, and the clamp a hit is taken against
    /// (`prefill_tail_tokens`, default 2,048). `0` turns the pin off, which is
    /// the loose identity contract and is not the default.
    pub prefill_tail_tokens: u32,
    /// The checkpoint ladder's spacing on the shared head
    /// (`prefix_checkpoint_tokens`, default 8,192): a hit restores the deepest
    /// checkpoint at or below its boundary and re-prefills from there.
    pub prefix_checkpoint_tokens: u32,
    /// Host-RAM budget for parked blocks (`cache_host_bytes`). `0` is the cache
    /// switched off — the default deployment, byte for byte what it was.
    pub host_bytes: u64,
    /// Device-side budget for cache-resident blocks (`cache_device_bytes`),
    /// deducted from the aggregate context budget. In P1 there is one slot and
    /// no shared device tier, so this is `0`; a non-zero value is refused at
    /// startup with the aggregate rule in the message.
    pub device_bytes: u64,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            block_tokens: 2_048,
            prefill_tail_tokens: 2_048,
            prefix_checkpoint_tokens: 8_192,
            host_bytes: 0,
            device_bytes: 0,
        }
    }
}

impl CacheConfig {
    /// True when the cache is switched on at all: a budget of zero caches
    /// nothing and the engine keeps the pre-cache prompt path exactly.
    pub fn is_enabled(&self) -> bool {
        self.host_bytes > 0
    }
}

/// What the core answers about the cache's shape: the block bytes, the chunk
/// bound and how many checkpoint sets the deployment reserved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheShape {
    /// Per-rank block and token bytes, the core's `BlockBytes` answer.
    pub rows: RowBytes,
    /// The plan's chunk bound (`PrefillLimits::chunk_tokens`).
    pub chunk_tokens: u32,
    /// The context the plan sized (`PrefillLimits::context_tokens`).
    pub context_tokens: u32,
    /// Block-checkpoint sets reserved (`inferno_model_checkpoints_loaded`).
    pub checkpoints: u32,
}

/// A checkpoint a hit restores from: the ladder slot (the engine's index into
/// every rank's handle table) and the position it was captured at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestorePoint {
    /// The ladder slot.
    pub slot: u32,
    /// The position the checkpoint's recurrence assumes.
    pub position: u32,
}

/// What the cache can serve of one prompt.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HitPlan {
    /// The prompt's bankable block chain: whole blocks below the tail chunk.
    pub chain: Vec<Span>,
    /// Tokens the cache matched, clamped outside the tail.
    pub boundary: u32,
    /// Where to restore the recurrence from, when a checkpoint sits at or below
    /// the boundary.
    pub restore: Option<RestorePoint>,
    /// Blocks to import into the sequence, in order from position 0.
    pub import: Vec<Span>,
    /// Tokens the cache served without a forward: the restore point's position
    /// (`0` on a miss). This is what `usage.cached_tokens` reports.
    pub cached_tokens: u32,
}

impl HitPlan {
    /// True when the cache serves nothing: the engine takes the cold path.
    pub fn is_miss(&self) -> bool {
        self.restore.is_none()
    }
}

/// One rung of the checkpoint ladder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LadderSlot {
    /// Tokens the checkpoint assumes: a multiple of `prefix_checkpoint_tokens`.
    position: u32,
    /// Sessions relying on it: not a capture victim.
    pins: u32,
    /// The tick of its last use.
    tick: u64,
    /// True once the four ranks hold a captured set for it.
    captured: bool,
}

/// The admission question in numbers: what a prompt's cache chain costs
/// against the parked budget.
///
/// The engine keeps a copy where the transport can read it, so a session the
/// cache cannot hold is refused **before** a permit is taken and with the
/// budget in the detail (`PLAN` §4 gate 5) rather than as a 500 from inside a
/// generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheBudget {
    /// Tokens one block covers.
    block_tokens: u32,
    /// The pinned tail: what a hit is clamped outside of.
    tail_tokens: u32,
    /// Bytes a token costs across every rank (the core's answer, summed).
    bytes_per_token: u64,
    /// The `cache_host_bytes` budget.
    host_bytes: u64,
}

impl CacheBudget {
    /// The chain a prompt of `prompt_tokens` ids would park: whole blocks below
    /// the pinned tail, the same clamp [`PrefixCache::bankable_tokens`] takes.
    fn bankable(&self, prompt_tokens: u32) -> u32 {
        let tail = self.tail_tokens.min(prompt_tokens);
        let room = prompt_tokens - tail;
        let width = self.block_tokens.max(1);
        room / width * width
    }

    /// The refusal, or `None` when the chain fits.
    pub fn refusal(&self, prompt_tokens: u32) -> Result<(), BudgetRefusal> {
        let tokens = self.bankable(prompt_tokens);
        let needed = u64::from(tokens) * self.bytes_per_token;
        let blocks = tokens / self.block_tokens.max(1);
        if needed > self.host_bytes {
            Err(BudgetRefusal {
                needed,
                budget: self.host_bytes,
                blocks,
            })
        } else {
            Ok(())
        }
    }
}

/// The cache's own counters, for the engine's metrics document.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheSnapshot {
    /// Prompts that found a restore point.
    pub hits: u64,
    /// Prompts that did not.
    pub misses: u64,
    /// Tokens served from the cache over every hit.
    pub cached_tokens: u64,
    /// Wall time the restores took, in nanoseconds.
    pub restore_ns: u64,
    /// Blocks imported.
    pub imported_blocks: u64,
    /// Blocks banked.
    pub banked_blocks: u64,
    /// Bytes parked in host RAM now.
    pub parked_bytes: u64,
    /// Blocks parked now.
    pub parked_blocks: u64,
    /// Blocks evicted since the process started.
    pub evictions: u64,
    /// Sessions pinned now.
    pub sessions: u64,
    /// Ladder slots captured at or below the last hit, for the metrics.
    pub ladder_captured: u64,
}

/// The prefix cache.
#[derive(Debug)]
pub struct PrefixCache {
    config: CacheConfig,
    identity: ModelIdentity,
    radix: Radix,
    store: Store,
    sessions: Sessions,
    ladder: Vec<LadderSlot>,
    tick: u64,
    hits: u64,
    misses: u64,
    cached_tokens: u64,
    restore_ns: u64,
    imported_blocks: u64,
    banked_blocks: u64,
}

impl PrefixCache {
    /// Builds the cache. `checkpoints` is the core's reserve: the ladder holds
    /// at most that many rungs, because a rung *is* one reserved shadow set.
    pub fn new(config: CacheConfig, identity: ModelIdentity, shape: CacheShape) -> Self {
        let host_bytes = config.host_bytes;
        Self {
            config,
            identity,
            radix: Radix::new(),
            store: Store::new(shape.rows, host_bytes),
            sessions: Sessions::new(),
            ladder: Vec::new(),
            tick: 0,
            hits: 0,
            misses: 0,
            cached_tokens: 0,
            restore_ns: 0,
            imported_blocks: 0,
            banked_blocks: 0,
        }
        .with_capacity(shape.checkpoints)
    }

    /// Sizes the ladder to the reserved sets (`INFERNO_CHECKPOINTS`): one rung
    /// per shadow set the plan holds, and not one more.
    fn with_capacity(mut self, checkpoints: u32) -> Self {
        self.ladder = (0..checkpoints)
            .map(|_| LadderSlot {
                position: 0,
                pins: 0,
                tick: 0,
                captured: false,
            })
            .collect();
        self
    }

    /// The cache's configuration.
    pub fn config(&self) -> &CacheConfig {
        &self.config
    }

    /// The hasher for one request's namespace (its salt: `cache_key` and image
    /// content hashes, empty when the request has neither).
    pub fn hasher(&self, salt: &str) -> BlockHasher {
        BlockHasher::new(&self.identity, salt)
    }

    /// Tokens of a prompt the cache may serve: the hit boundary's ceiling.
    ///
    /// `min(boundary, N − prefill_tail_tokens)` in the plan's words, taken down
    /// to a whole block because only whole blocks are cached.
    pub fn hit_limit(&self, prompt_tokens: u32) -> u32 {
        let tail = self.config.prefill_tail_tokens.min(prompt_tokens);
        let room = prompt_tokens - tail;
        let width = self.config.block_tokens.max(1);
        room / width * width
    }

    /// Tokens of a prompt the cache may bank: the same clamp, because a block
    /// that covers a tail-chunk row would hold a row computed off the Gated
    /// DeltaNet's 64-token tile grid.
    pub fn bankable_tokens(&self, prompt_tokens: u32) -> u32 {
        self.hit_limit(prompt_tokens)
    }

    /// **The hit path.** What the cache can serve of a prompt of `prompt_tokens`
    /// ids, in the namespace `salt`.
    ///
    /// Touches the blocks the walk matched (LRU) and reports the import list and
    /// the restore point. A prompt whose matched prefix has no checkpoint at or
    /// below it is a miss: the blocks stay warm, the prompt takes the cold path.
    pub fn plan(&mut self, prompt_tokens: u32, ids: &[u32], salt: &str) -> HitPlan {
        let bankable = self.bankable_tokens(prompt_tokens) as usize;
        let hasher = self.hasher(salt);
        let chain = hasher.chain(&ids[..bankable.min(ids.len())]);
        let limit = self.hit_limit(prompt_tokens);
        let boundary = self.radix.match_prefix(&chain, limit);
        let restore = self.restore_point(boundary);
        let mut plan = HitPlan {
            chain,
            boundary,
            restore,
            import: Vec::new(),
            cached_tokens: 0,
        };
        if let Some(restore) = restore {
            // Import the prefix the checkpoint assumes, and nothing above it:
            // the re-prefill writes those rows again.
            plan.import = plan
                .chain
                .iter()
                .take_while(|span| span.start + span.len <= restore.position)
                .copied()
                .collect();
            plan.cached_tokens = restore.position;
            self.hits += 1;
            self.cached_tokens += u64::from(restore.position);
        } else {
            self.misses += 1;
        }
        plan
    }

    /// Records what the restore cost, for the metrics.
    pub fn observe_restore(&mut self, nanos: u64, blocks: u64) {
        self.restore_ns += nanos;
        self.imported_blocks += blocks;
    }

    /// Refuses a session whose chain cannot fit the parked budget, before any
    /// device work: `PLAN` §4 gate 5's "refuse to admit a session whose blocks
    /// cannot fit, with the budget detail".
    pub fn admit_session(&self, prompt_tokens: u32) -> Result<(), BudgetRefusal> {
        self.budget().refusal(prompt_tokens)
    }

    /// The numbers the admission refusal is computed from, so a thread that
    /// does not own the cache (the transport's) asks the same question the
    /// cache answers.
    pub fn budget(&self) -> CacheBudget {
        CacheBudget {
            block_tokens: self.config.block_tokens,
            tail_tokens: self.config.prefill_tail_tokens,
            bytes_per_token: self.store.rows().per_token.iter().sum(),
            host_bytes: self.store.host_budget(),
        }
    }

    /// Banks one block: its bytes are the core's export, its id the chain's.
    ///
    /// `parent` is the block this one chains from — the hasher's root for a
    /// depth-0 block — and is what makes the trie's links exact. Evicts LRU
    /// leaves to stay inside the budget, and refuses (rather than overshooting)
    /// a block that cannot fit at all.
    pub fn put_block(
        &mut self,
        parent: BlockId,
        span: &Span,
        payload: BlockPayload,
    ) -> Result<(), BudgetRefusal> {
        let needed = payload.total_bytes();
        self.make_room(needed)?;
        self.store.put(span.id, payload);
        self.radix.insert(parent, std::slice::from_ref(span));
        self.banked_blocks += 1;
        Ok(())
    }

    /// Evicts until `needed` more bytes fit, or reports the refusal.
    ///
    /// The order is `PLAN` §4's: LRU over unpinned leaves, and when nothing is
    /// evictable the least recently used *session* is unpinned and its blocks
    /// become leaves. A block larger than the whole budget is refused, never
    /// evicted around.
    fn make_room(&mut self, needed: u64) -> Result<(), BudgetRefusal> {
        if !self.store.admits(needed) {
            return Err(BudgetRefusal {
                needed,
                budget: self.store.host_budget(),
                blocks: 1,
            });
        }
        // Bounded by the store's contents plus the sessions: every pass either
        // evicts a block or unpins a session.
        for _ in 0..(self.store.held() + self.sessions.len() as u64 + 4) {
            if self.store.over_budget(needed) == 0 {
                return Ok(());
            }
            let victims = self.radix.victims();
            if let Some(id) = victims.first()
                && self.radix.remove(id).is_some()
            {
                self.store.remove(id);
                self.store.count_eviction();
                continue;
            }
            // Nothing evictable: give up the least recently used session.
            let next = match self.sessions.least_recent() {
                Some(entry) => entry.id.clone(),
                None => break,
            };
            for block in self.sessions.remove(&next) {
                self.radix.unpin(&block);
            }
        }
        if self.store.over_budget(needed) == 0 {
            Ok(())
        } else {
            Err(BudgetRefusal {
                needed,
                budget: self.store.host_budget(),
                blocks: 1,
            })
        }
    }

    /// Pins a session's chain at the end of a turn: its blocks stay resident
    /// between the conversation's turns, and its deepest ladder rung is pinned
    /// so a later hit restores from it rather than from the head.
    pub fn pin_session(&mut self, session: &str, chain: &[Span]) {
        let blocks: Vec<BlockId> = chain.iter().map(|span| span.id).collect();
        let tokens = chain
            .iter()
            .map(|span| span.start + span.len)
            .max()
            .unwrap_or(0);
        let released = self.sessions.set_chain(session, blocks.clone(), tokens);
        for block in released {
            self.radix.unpin(&block);
        }
        for block in &blocks {
            // A block the cache does not hold has nothing to pin: the chain is
            // only ever the prefix the cache actually kept.
            self.radix.pin(block);
        }
        if let Some(index) = self.deepest_ladder_at_or_below(tokens) {
            self.ladder[index as usize].pins += 1;
        }
    }

    /// Releases a session: its pins go with it.
    pub fn unpin_session(&mut self, session: &str) {
        for block in self.sessions.remove(session) {
            self.radix.unpin(&block);
        }
        for slot in &mut self.ladder {
            slot.pins = slot.pins.saturating_sub(1);
        }
    }

    /// The ladder slot a new capture at `position` should take, or `None` when
    /// the deployment reserved no sets.
    ///
    /// Prefers a slot nothing has captured; otherwise evicts the least recently
    /// used unpinned rung. The engine sends the capture to the four ranks and
    /// then calls [`PrefixCache::ladder_commit`].
    pub fn ladder_slot_for_capture(&mut self, position: u32) -> Option<u32> {
        if self.ladder.is_empty() {
            return None;
        }
        // The same position already captured: reuse its rung, no new set.
        if let Some(index) = self
            .ladder
            .iter()
            .position(|slot| slot.captured && slot.position == position)
        {
            self.tick += 1;
            self.ladder[index].tick = self.tick;
            return Some(index as u32);
        }
        if let Some(index) = self.ladder.iter().position(|slot| !slot.captured) {
            self.tick += 1;
            self.ladder[index].tick = self.tick;
            return Some(index as u32);
        }
        let victim = self
            .ladder
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.pins == 0)
            .min_by_key(|(_, slot)| slot.tick)
            .map(|(index, _)| index)?;
        self.tick += 1;
        self.ladder[victim].tick = self.tick;
        Some(victim as u32)
    }

    /// Records that `slot` now holds the checkpoint captured at `position`.
    pub fn ladder_commit(&mut self, slot: u32, position: u32) {
        if let Some(rung) = self.ladder.get_mut(slot as usize) {
            rung.position = position;
            rung.captured = true;
            self.tick += 1;
            rung.tick = self.tick;
        }
    }

    /// The deepest rung at or below `boundary`; touching it for the LRU.
    pub fn restore_point(&mut self, boundary: u32) -> Option<RestorePoint> {
        let index = self
            .ladder
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.captured && slot.position <= boundary && slot.position > 0)
            .max_by_key(|(_, slot)| slot.position)
            .map(|(index, _)| index)?;
        self.tick += 1;
        self.ladder[index].tick = self.tick;
        Some(RestorePoint {
            slot: index as u32,
            position: self.ladder[index].position,
        })
    }

    /// The rung index at or below `position` without touching it.
    fn deepest_ladder_at_or_below(&self, position: u32) -> Option<u32> {
        self.ladder
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.captured && slot.position > 0 && slot.position <= position)
            .max_by_key(|(_, slot)| slot.position)
            .map(|(index, _)| index as u32)
    }

    /// Every rung's position, for the engine's capture walk: `(slot, position)`.
    pub fn ladder(&self) -> Vec<(u32, u32)> {
        self.ladder
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.captured)
            .map(|(index, slot)| (index as u32, slot.position))
            .collect()
    }

    /// The cache's counters.
    pub fn snapshot(&self) -> CacheSnapshot {
        CacheSnapshot {
            hits: self.hits,
            misses: self.misses,
            cached_tokens: self.cached_tokens,
            restore_ns: self.restore_ns,
            imported_blocks: self.imported_blocks,
            banked_blocks: self.banked_blocks,
            parked_bytes: self.store.parked_bytes(),
            parked_blocks: self.store.held(),
            evictions: self.store.evictions(),
            sessions: self.sessions.len() as u64,
            ladder_captured: self.ladder.iter().filter(|slot| slot.captured).count() as u64,
        }
    }

    /// Per-rank bytes one block costs, the core's answer.
    pub fn rows(&self) -> &RowBytes {
        self.store.rows()
    }

    /// One block's parked bytes, for the import that restores it.
    pub fn payload(&self, id: &BlockId) -> Option<&BlockPayload> {
        self.store.get(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity() -> ModelIdentity {
        ModelIdentity {
            path: "/models/qwen".to_owned(),
            files: 11,
            bytes_total: 132_640_000_000,
            chunk_tokens: 16_384,
            block_tokens: 2_048,
            bytes_per_token: vec![7_104; 4],
        }
    }

    fn shape(checkpoints: u32) -> CacheShape {
        CacheShape {
            rows: RowBytes {
                per_token: vec![7_104; 4],
                per_block: vec![14_548_992; 4],
                rows_ratio: 4,
            },
            chunk_tokens: 16_384,
            context_tokens: 32_768,
            checkpoints,
        }
    }

    fn config(host_bytes: u64) -> CacheConfig {
        CacheConfig {
            host_bytes,
            ..CacheConfig::default()
        }
    }

    fn payload() -> BlockPayload {
        BlockPayload {
            ranks: (0..4).map(|_| std::sync::Arc::new(vec![0u8; 64])).collect(),
        }
    }

    /// A cache holding every block of `ids` at every ladder stop below `ids`.
    fn warm(cache: &mut PrefixCache, ids: &[u32], salt: &str) {
        let bankable = cache.bankable_tokens(ids.len() as u32) as usize;
        let hasher = cache.hasher(salt);
        let chain = hasher.chain(&ids[..bankable]);
        let mut parent = hasher.root();
        for span in &chain {
            cache
                .put_block(parent, span, payload())
                .expect("the test budget holds the chain");
            parent = span.id;
        }
        // The ladder stops the prefill would have captured at.
        let step = cache.config.prefix_checkpoint_tokens;
        let mut position = step;
        while position <= bankable as u32 {
            if let Some(slot) = cache.ladder_slot_for_capture(position) {
                cache.ladder_commit(slot, position);
            }
            position += step;
        }
    }

    /// **The clamp.** A hit never reaches into the pinned tail, and the hit
    /// boundary is a whole block: `min(boundary, N − prefill_tail_tokens)`.
    #[test]
    fn a_hit_is_clamped_outside_the_pinned_tail() {
        let mut cache = PrefixCache::new(config(1 << 30), identity(), shape(8));
        let ids: Vec<u32> = (0..20_000).collect();
        warm(&mut cache, &ids, "");

        assert_eq!(16_384, cache.hit_limit(20_000));
        assert_eq!(16_384, cache.bankable_tokens(20_000));
        let plan = cache.plan(20_000, &ids, "");
        assert_eq!(
            16_384, plan.boundary,
            "the tail clamp keeps the hit at 8 whole blocks"
        );
        assert_eq!(
            Some(RestorePoint {
                slot: 1,
                position: 16_384
            }),
            plan.restore,
            "the deepest ladder rung at or below the boundary is 16,384"
        );
        assert_eq!(16_384, plan.cached_tokens);
        assert_eq!(8, plan.import.len(), "8 blocks import, nothing above");
        assert!(plan.import.iter().all(|s| s.start + s.len <= 16_384));

        // A prompt of exactly 4,096 + the tail has one block of room.
        assert_eq!(2_048, cache.hit_limit(4_096));
        // A prompt that is all tail has no room at all.
        assert_eq!(0, cache.hit_limit(2_048));
        assert_eq!(0, cache.hit_limit(1_000));
    }

    /// A prompt that is a strict prefix of a held chain hits exactly its own
    /// length; a prompt with one token moved falls back to the longest common
    /// prefix, which is the cache's miss rule.
    #[test]
    fn a_mismatching_block_falls_back_to_the_longest_common_prefix() {
        let mut cache = PrefixCache::new(config(1 << 30), identity(), shape(8));
        let ids: Vec<u32> = (0..12_000).collect();
        warm(&mut cache, &ids, "");

        // The same first 8,192 tokens and a different tail: the hit is the four
        // common blocks, and the ladder rung at 8,192 is the restore point.
        let mut different = ids[..8_192].to_vec();
        different.extend((0..3_000).map(|index| 900_000 + index));
        let plan = cache.plan(different.len() as u32, &different, "");
        assert_eq!(8_192, plan.boundary);
        assert_eq!(8_192, plan.restore.expect("a rung at 8,192").position);
        assert_eq!(4, plan.import.len());

        // The first block alone moved: no hit at all, and no restore point.
        let mut moved = ids[..8_192].to_vec();
        moved[3] = 7;
        moved.extend((0..3_000).map(|index| 900_000 + index));
        let plan = cache.plan(moved.len() as u32, &moved, "");
        assert_eq!(0, plan.boundary);
        assert!(plan.is_miss());
        assert_eq!(0, plan.cached_tokens);
    }

    /// A hit below the first ladder rung is a miss: the blocks are warm and the
    /// prompt still takes the cold path, because there is no recurrence to
    /// restore from.
    #[test]
    fn a_hit_below_the_first_rung_is_a_miss() {
        let mut cache = PrefixCache::new(config(1 << 30), identity(), shape(8));
        let ids: Vec<u32> = (0..5_000).collect();
        warm(&mut cache, &ids, "");
        // With 8,192 spacing there is no rung at or below 2,048.
        let plan = cache.plan(5_000, &ids, "");
        assert_eq!(2_048, plan.boundary, "the block is matched");
        assert!(plan.is_miss(), "but no checkpoint restores it");
        assert_eq!(1, cache.snapshot().misses);
    }

    /// **Eviction.** Least recently used leaves go first, a pinned session's
    /// blocks survive, and a session that holds more than the budget is the
    /// refusal the admission check reports.
    #[test]
    fn eviction_spares_a_pinned_session_and_counts_the_bytes() {
        // Room for exactly one 2,048-token block (58,195,968 B across ranks).
        let block_bytes = 64 * 4;
        let mut cache = PrefixCache::new(config(block_bytes * 2), identity(), shape(8));
        assert_eq!(block_bytes * 2, cache.store.host_budget());

        let ids: Vec<u32> = (0..6_144).collect();
        let hasher = cache.hasher("");
        let chain = hasher.chain(&ids[..4_096]);
        assert_eq!(2, chain.len());

        // Two blocks fit exactly.
        let mut parent = hasher.root();
        for span in &chain {
            cache
                .put_block(parent, span, payload())
                .expect("two blocks fit");
            parent = span.id;
        }
        assert_eq!(2, cache.store.held());
        assert_eq!(block_bytes * 2, cache.snapshot().parked_bytes);

        // A third, unrelated block evicts the least recently used *leaf*. The
        // head of the two-block chain has a child, so the leaf is block 1.
        let other: Vec<u32> = (100..102_148).collect();
        let other_chain = hasher.chain(&other[..2_048]);
        cache
            .put_block(hasher.root(), &other_chain[0], payload())
            .expect("evicting makes room");
        assert_eq!(2, cache.store.held());
        assert_eq!(1, cache.snapshot().evictions);
        assert!(
            cache.radix.get(&chain[1].id).is_none(),
            "the leaf went, not the shared head"
        );
        assert!(cache.radix.get(&chain[0].id).is_some());
        assert_eq!(block_bytes * 2, cache.snapshot().parked_bytes);

        // Pinning the other block makes it survive the next insert: the only
        // other evictable block is the head of the first chain.
        cache.pin_session("s", &other_chain);
        let third: Vec<u32> = (7_000..9_048).collect();
        let third_chain = hasher.chain(&third);
        cache
            .put_block(hasher.root(), &third_chain[0], payload())
            .expect("the unpinned head is evictable");
        assert!(
            cache.radix.get(&other_chain[0].id).is_some(),
            "a pinned session's block is not evicted"
        );
        assert_eq!(block_bytes * 2, cache.snapshot().parked_bytes);
    }

    /// **One spelling of the admission rule.** The engine publishes a
    /// `CacheBudget` and the transport asks it; the cache answers the same
    /// question with `admit_session`. Two answers that could drift would be two
    /// rules, so the test holds them equal over a range of prompts.
    #[test]
    fn the_published_budget_answers_what_the_cache_does() {
        let cache = PrefixCache::new(config(58_195_968 * 2), identity(), shape(8));
        let budget = cache.budget();
        for tokens in [0u32, 1_000, 2_048, 4_096, 6_144, 8_192, 20_000, 32_768] {
            assert_eq!(
                cache.admit_session(tokens).err(),
                budget.refusal(tokens).err(),
                "the published budget and the cache disagree at {tokens} tokens"
            );
        }
        // And the rule is not vacuous: 2 blocks fit, 3 do not.
        assert!(budget.refusal(6_144).is_ok());
        assert!(budget.refusal(8_192).is_err());
    }

    /// A session whose chain exceeds the whole budget is refused with the
    /// budget in the detail, before any device work.
    #[test]
    fn a_session_that_cannot_fit_is_refused_with_the_budget() {
        // 58,195,968 B a block; a 2 MiB budget holds none of them.
        let cache = PrefixCache::new(config(2 << 20), identity(), shape(8));
        let refusal = cache
            .admit_session(20_000)
            .expect_err("8 blocks cannot fit 2 MiB");
        assert_eq!(2 << 20, refusal.budget);
        assert_eq!(8, refusal.blocks);
        assert_eq!(8 * 58_195_968, refusal.needed);
        let text = refusal.to_string();
        assert!(text.contains("cache_host_bytes"), "{text}");
        assert!(text.contains("2097152"), "{text}");

        // A prompt whose bankable chain is empty always fits.
        assert!(cache.admit_session(1_000).is_ok());
        // A budget of one whole block admits exactly one block's chain.
        let cache = PrefixCache::new(config(58_195_968), identity(), shape(8));
        assert!(cache.admit_session(4_096).is_ok());
        assert!(cache.admit_session(6_144).is_err());
    }

    /// **The ladder.** Rungs are LRU with the ones a session relies on pinned,
    /// and a capture at a position already held reuses its rung instead of
    /// taking a second set.
    #[test]
    fn the_ladder_is_lru_and_reuses_a_rung() {
        let mut cache = PrefixCache::new(config(1 << 30), identity(), shape(2));
        let first = cache.ladder_slot_for_capture(8_192).expect("a slot");
        cache.ladder_commit(first, 8_192);
        let second = cache.ladder_slot_for_capture(16_384).expect("a slot");
        cache.ladder_commit(second, 16_384);
        assert_ne!(first, second);

        // The same position again: no new rung.
        assert_eq!(Some(second), cache.ladder_slot_for_capture(16_384));

        // A third position evicts the least recently used rung (8,192).
        let third = cache.ladder_slot_for_capture(24_576).expect("a slot");
        assert_eq!(first, third);
        cache.ladder_commit(third, 24_576);
        assert_eq!(
            16_384,
            cache
                .restore_point(16_384)
                .expect("the rung at 16,384")
                .position
        );

        // A cache with no reserved sets has no ladder: no capture, no hit.
        let mut none = PrefixCache::new(config(1 << 30), identity(), shape(0));
        assert_eq!(None, none.ladder_slot_for_capture(8_192));
        assert_eq!(None, none.restore_point(8_192));
    }

    /// A session pins the rung it will restore from, so a later turn still has
    /// it when the ladder is under pressure.
    #[test]
    fn a_session_pins_the_rung_it_will_restore_from() {
        let mut cache = PrefixCache::new(config(1 << 30), identity(), shape(2));
        let a = cache.ladder_slot_for_capture(8_192).expect("a slot");
        cache.ladder_commit(a, 8_192);
        let b = cache.ladder_slot_for_capture(16_384).expect("a slot");
        cache.ladder_commit(b, 16_384);

        let ids: Vec<u32> = (0..20_000).collect();
        let bankable = cache.bankable_tokens(20_000) as usize;
        let chain = cache.hasher("").chain(&ids[..bankable]);
        let mut parent = cache.hasher("").root();
        for span in &chain {
            cache.put_block(parent, span, payload()).expect("room");
            parent = span.id;
        }
        cache.pin_session("conv", &chain);

        // Both rungs are pinned? No: only the deepest at or below the chain's
        // end, which is 16,384. A third capture cannot take it.
        let third = cache.ladder_slot_for_capture(24_576).expect("a slot");
        assert_eq!(a, third, "the unpinned rung is the victim");
        cache.ladder_commit(third, 24_576);
        assert_eq!(
            16_384,
            cache.restore_point(16_384).expect("still there").position
        );

        // Unpinning the session frees the chain and the rung.
        cache.unpin_session("conv");
        assert_eq!(0, cache.snapshot().sessions);
    }

    /// **The accounting.** Parked bytes are the blocks times the core's block
    /// answer across the ranks, to the byte, and the counters a metrics
    /// document reads are consistent with what was banked and hit.
    #[test]
    fn the_accounting_is_the_cores_answer_to_the_byte() {
        let mut cache = PrefixCache::new(config(1 << 30), identity(), shape(8));
        let ids: Vec<u32> = (0..20_000).collect();
        let bankable = cache.bankable_tokens(20_000) as usize;
        let hasher = cache.hasher("");
        let chain = hasher.chain(&ids[..bankable]);
        assert_eq!(8, chain.len());
        let mut parked: u64 = 0;
        let mut parent = hasher.root();
        for span in &chain {
            let bytes = cache.rows().total_for_block();
            let payload = BlockPayload {
                ranks: (0..4)
                    .map(|_| std::sync::Arc::new(vec![0u8; (bytes / 4) as usize]))
                    .collect(),
            };
            parked += payload.total_bytes();
            cache.put_block(parent, span, payload).expect("room");
            parent = span.id;
        }
        let snapshot = cache.snapshot();
        assert_eq!(parked, snapshot.parked_bytes);
        assert_eq!(
            8 * cache.rows().total_for_block(),
            snapshot.parked_bytes,
            "8 blocks at the core's 58,195,968 B a block across four ranks"
        );
        assert_eq!(8, snapshot.banked_blocks);
        assert_eq!(8, snapshot.parked_blocks);
    }
}
