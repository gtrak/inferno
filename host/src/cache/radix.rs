//! The block-hash radix: the cached prefix as a trie of blocks.
//!
//! A block's id already contains every token before it ([`crate::cache::block`]),
//! so the "search" is a walk down the prompt's own chain: block 0, block 1, …
//! until an id the cache does not hold — or a block that would reach past the
//! hit limit. That walk *is* the longest cached prefix, and it is why a
//! mismatching block is a miss and a fall back to the longest common prefix,
//! never a wrong hit.
//!
//! The trie structure is kept for the two things an id map cannot answer:
//! **who may be evicted** (a leaf, and only a leaf: a node with children has an
//! owner that still needs its chain) and **who pinned it** (a session's blocks
//! stay resident between its turns).

use std::collections::HashMap;

use crate::cache::block::{BlockId, Span};

/// One cached block.
#[derive(Clone, Debug)]
pub struct Node {
    /// The block's chained id.
    pub id: BlockId,
    /// The id this block chains from: its parent's, or the hasher's root.
    pub parent: BlockId,
    /// The block index in its chain (`0` is the first block).
    pub depth: u32,
    /// Tokens the block covers: `block_tokens`, or a shorter trailing block.
    pub tokens: u32,
    /// Sessions pinning this block. A pinned block is never evicted.
    pub pins: u32,
    /// The tick of the last touch that counted as a use (a hit or an insert).
    pub tick: u64,
    /// Blocks that chain from this one. A node with children is not a leaf and
    /// is not an eviction candidate.
    pub children: u32,
}

impl Node {
    /// True when this node may be evicted: nothing is pinned on it and no
    /// deeper block needs its chain.
    pub fn is_evictable(&self) -> bool {
        self.pins == 0 && self.children == 0
    }
}

/// The cached prefix, as a set of blocks with their parent links.
#[derive(Debug, Default)]
pub struct Radix {
    nodes: HashMap<BlockId, Node>,
    tick: u64,
}

impl Radix {
    /// An empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Blocks held.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// True when no block is held.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// The node for `id`, if the cache holds it.
    pub fn get(&self, id: &BlockId) -> Option<&Node> {
        self.nodes.get(id)
    }

    /// **The hit path.** How many tokens of this chain the cache holds, taken
    /// as a prefix and never past `limit`.
    ///
    /// A block that would reach past `limit` ends the walk: the hit boundary is
    /// the last whole block that fits. The blocks the walk touches are marked
    /// used, which is what keeps a shared head resident under pressure.
    pub fn match_prefix(&mut self, spans: &[Span], limit: u32) -> u32 {
        let mut matched: u32 = 0;
        for span in spans {
            let end = span.start + span.len;
            if end > limit {
                break;
            }
            let Some(node) = self.nodes.get(&span.id) else {
                break;
            };
            debug_assert_eq!(node.tokens, span.len, "an id names one length only");
            matched = end;
            let tick = self.tick + 1;
            self.tick = tick;
            if let Some(node) = self.nodes.get_mut(&span.id) {
                node.tick = tick;
            }
        }
        matched
    }

    /// Inserts `spans` — a chain of blocks, all with a payload in the store —
    /// under `root`, the id a depth-0 block chains from.
    ///
    /// An id already present is the same block by construction (the id *is* the
    /// content), so it is touched rather than replaced. The caller inserts from
    /// the first block the cache does not hold, and that block's parent is the
    /// block before it in the chain or `root` when it is the chain's head, so
    /// the trie stays a tree.
    pub fn insert(&mut self, root: BlockId, spans: &[Span]) {
        for (depth, span) in spans.iter().enumerate() {
            let tick = self.tick + 1;
            self.tick = tick;
            if let Some(node) = self.nodes.get_mut(&span.id) {
                node.tick = tick;
                continue;
            }
            let parent = match depth {
                0 => root,
                _ => spans[depth - 1].id,
            };
            self.nodes.insert(
                span.id,
                Node {
                    id: span.id,
                    parent,
                    depth: depth as u32,
                    tokens: span.len,
                    pins: 0,
                    tick,
                    children: 0,
                },
            );
            // The parent may be the block before it in this slice or one the
            // cache already holds (the engine inserts a block at a time): a
            // child is a child either way, and it is what keeps the parent off
            // the eviction list.
            if let Some(node) = self.nodes.get_mut(&parent) {
                node.children += 1;
            }
        }
    }

    /// Removes one block and answers its node: the store frees its bytes with
    /// the node gone.
    ///
    /// The caller must have checked [`Node::is_evictable`]: a pinned block or
    /// one with children is not a victim.
    pub fn remove(&mut self, id: &BlockId) -> Option<Node> {
        let node = self.nodes.remove(id)?;
        if let Some(parent) = self.nodes.get_mut(&node.parent) {
            parent.children = parent.children.saturating_sub(1);
        }
        Some(node)
    }

    /// Pins one block against eviction: a session's blocks stay resident.
    pub fn pin(&mut self, id: &BlockId) -> bool {
        match self.nodes.get_mut(id) {
            Some(node) => {
                node.pins += 1;
                true
            }
            None => false,
        }
    }

    /// Releases one pin.
    pub fn unpin(&mut self, id: &BlockId) {
        if let Some(node) = self.nodes.get_mut(id) {
            node.pins = node.pins.saturating_sub(1);
        }
    }

    /// Every eviction candidate, least recently used first.
    ///
    /// A candidate is a leaf nothing pinned: evicting a block with a child
    /// would orphan the child's chain, and OR-ing a pinned block would drop a
    /// session's conversation under it.
    pub fn victims(&self) -> Vec<BlockId> {
        let mut victims: Vec<(u64, BlockId)> = self
            .nodes
            .values()
            .filter(|node| node.is_evictable())
            .map(|node| (node.tick, node.id))
            .collect();
        victims.sort_unstable();
        victims.into_iter().map(|(_, id)| id).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::block::{BlockHasher, ModelIdentity};

    fn hasher() -> BlockHasher {
        BlockHasher::new(
            &ModelIdentity {
                path: "/m".to_owned(),
                files: 1,
                bytes_total: 1,
                chunk_tokens: 16_384,
                block_tokens: 4,
                bytes_per_token: vec![8],
            },
            "",
        )
    }

    fn ids(len: u32) -> Vec<u32> {
        (0..len).collect()
    }

    /// The walk is the longest cached prefix, taken block by block, and it
    /// stops at the first block the cache does not hold.
    #[test]
    fn the_match_is_the_longest_cached_prefix() {
        let hasher = hasher();
        let mut radix = Radix::new();
        let chain = hasher.chain(&ids(12));
        assert_eq!(3, chain.len());

        // Two blocks cached of three: the hit is 8 tokens.
        radix.insert(hasher.root(), &chain[..2]);
        assert_eq!(8, radix.match_prefix(&chain, u32::MAX));

        // The last block arrives: the hit is 12.
        radix.insert(hasher.root(), &chain);
        assert_eq!(12, radix.match_prefix(&chain, u32::MAX));

        // A limit inside a block stops the walk *before* that block: the hit
        // boundary is a block boundary, never a partial block.
        assert_eq!(8, radix.match_prefix(&chain, 11));
        assert_eq!(4, radix.match_prefix(&chain, 4));
        assert_eq!(0, radix.match_prefix(&chain, 3));

        // **A mismatching block is a miss, not a near-miss.** One token moved
        // in block 1 leaves block 0 alone and orphans the rest of the chain.
        let mut moved = ids(12);
        moved[5] = 999;
        let other = hasher.chain(&moved);
        assert_eq!(4, radix.match_prefix(&other, u32::MAX));
    }

    /// A pinned block is not a victim, and neither is a block a deeper one
    /// still chains from.
    #[test]
    fn only_unpinned_leaves_are_victims() {
        let hasher = hasher();
        let mut radix = Radix::new();
        let chain = hasher.chain(&ids(12));
        radix.insert(hasher.root(), &chain);
        // The only leaf is the last block; the two before it have children.
        assert_eq!(vec![chain[2].id], radix.victims());
        radix.pin(&chain[2].id);
        assert!(radix.victims().is_empty(), "a pinned leaf is not a victim");
        radix.unpin(&chain[2].id);
        assert_eq!(vec![chain[2].id], radix.victims());

        // Removing the leaf makes its parent the new leaf, so eviction walks
        // backwards along the chain rather than orphaning it.
        radix.remove(&chain[2].id);
        assert_eq!(vec![chain[1].id], radix.victims());
        assert_eq!(2, radix.len());
    }

    /// Two chains that share a head share the head's node: the node's tick is
    /// the newest of its uses, and one chain's eviction cannot take the other's
    /// blocks with it.
    #[test]
    fn a_shared_head_is_one_node() {
        let hasher = hasher();
        let mut radix = Radix::new();
        let base = hasher.chain(&ids(4));
        let mut extended_ids = ids(4);
        extended_ids.extend([7, 8, 9, 10]);
        let extended = hasher.chain(&extended_ids);
        assert_eq!(base[0].id, extended[0].id);

        radix.insert(hasher.root(), &base);
        radix.insert(hasher.root(), &extended);
        assert_eq!(2, radix.len(), "block 0 is one node, not two");
        assert_eq!(8, radix.match_prefix(&extended, u32::MAX));
        // Block 0 has the extended chain's block 1 as a child, so it is not a
        // leaf and neither chain's eviction can take it.
        assert!(radix.victims().iter().all(|id| *id != base[0].id));
    }
}
