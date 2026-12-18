//! Session pinning: a conversation's blocks stay resident between its turns.
//!
//! A `session_id` is a client's claim that this request continues the same
//! conversation as the last one. What the cache does with the claim is only
//! this: the blocks of the session's last prompt are **pinned** (`Radix::pin`)
//! so LRU eviction cannot take them, and the conversation's name is kept so the
//! next turn's lookup finds them.
//!
//! Two rules the design rests on:
//!
//! * **Pinning is a refcount, not a reservation.** A pinned block still costs
//!   its bytes; what the pin buys is that eviction skips it. When the budget
//!   cannot be met with unpinned blocks alone, the least recently used
//!   *session* is unpinned first — losing one conversation's head beats
//!   refusing every other request.
//! * **A session pins only prefill-computed blocks.** Rows a decode step
//!   produced are not bit-exact with the rows a prefill of the same tokens
//!   computes (`kernels/gdn.zig`: `gdn_prefill` and `gdn_decode` agree to a
//!   4e-3 tolerance, not bit for bit), so a chain that included generated
//!   tokens could not satisfy the identity contract. A session's cached prefix
//!   is therefore its *prompt*, and the next turn re-prefills what the model
//!   itself wrote.

use std::collections::HashMap;

use crate::cache::block::BlockId;

/// One conversation as the cache knows it.
#[derive(Clone, Debug)]
pub struct SessionEntry {
    /// The client's id, verbatim.
    pub id: String,
    /// The blocks of its last prompt's chain, all pinned.
    pub blocks: Vec<BlockId>,
    /// Tokens those blocks cover.
    pub tokens: u32,
    /// The tick of its last use.
    pub tick: u64,
}

/// The pinned conversations.
#[derive(Debug, Default)]
pub struct Sessions {
    entries: HashMap<String, SessionEntry>,
    tick: u64,
}

impl Sessions {
    /// No session yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// How many conversations are pinned.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when nothing is pinned.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// One session's entry.
    pub fn get(&self, id: &str) -> Option<&SessionEntry> {
        self.entries.get(id)
    }

    /// Marks `id` used and answers the new tick.
    pub fn touch(&mut self, id: &str) -> u64 {
        self.tick += 1;
        let tick = self.tick;
        if let Some(entry) = self.entries.get_mut(id) {
            entry.tick = tick;
        }
        tick
    }

    /// Records a session's chain, answering the blocks it no longer pins.
    ///
    /// The caller pins the new chain and unpins what came back; a session whose
    /// chain shrank (a new turn with a shorter prompt) releases the difference.
    pub fn set_chain(&mut self, id: &str, blocks: Vec<BlockId>, tokens: u32) -> Vec<BlockId> {
        self.tick += 1;
        let tick = self.tick;
        let released = match self.entries.get(id) {
            Some(previous) => previous
                .blocks
                .iter()
                .filter(|block| !blocks.contains(block))
                .copied()
                .collect(),
            None => Vec::new(),
        };
        self.entries.insert(
            id.to_owned(),
            SessionEntry {
                id: id.to_owned(),
                blocks,
                tokens,
                tick,
            },
        );
        released
    }

    /// The least recently used session, for unpinning when the budget is tight.
    pub fn least_recent(&self) -> Option<&SessionEntry> {
        self.entries.values().min_by_key(|entry| entry.tick)
    }

    /// Drops a session outright, answering the blocks it pinned.
    pub fn remove(&mut self, id: &str) -> Vec<BlockId> {
        match self.entries.remove(id) {
            Some(entry) => entry.blocks,
            None => Vec::new(),
        }
    }

    /// Drops every session, answering what each pinned.
    pub fn clear(&mut self) -> Vec<BlockId> {
        let mut released: Vec<BlockId> = Vec::new();
        for entry in self.entries.drain().map(|(_, entry)| entry) {
            released.extend(entry.blocks);
        }
        released
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(index: u64) -> BlockId {
        BlockId {
            hi: index,
            lo: index,
        }
    }

    /// A session's chain is replaced by its next turn, and what the new chain
    /// no longer contains comes back to be unpinned.
    #[test]
    fn a_new_chain_releases_what_it_no_longer_pins() {
        let mut sessions = Sessions::new();
        assert!(
            sessions
                .set_chain("a", vec![block(0), block(1)], 4_096)
                .is_empty()
        );
        // A longer turn pins one more block and releases nothing.
        assert!(
            sessions
                .set_chain("a", vec![block(0), block(1), block(2)], 6_144)
                .is_empty()
        );
        assert_eq!(3, sessions.get("a").expect("a is pinned").blocks.len());
        // A turn with a shorter chain releases the difference.
        let released = sessions.set_chain("a", vec![block(0)], 2_048);
        assert_eq!(vec![block(1), block(2)], released);
        assert_eq!(2_048, sessions.get("a").expect("a is pinned").tokens);
    }

    /// The least recently used session is the one the budget gives up first.
    #[test]
    fn the_least_recent_session_is_the_one_given_up() {
        let mut sessions = Sessions::new();
        sessions.set_chain("old", vec![block(0)], 2_048);
        sessions.set_chain("new", vec![block(1)], 2_048);
        sessions.touch("old");
        assert_eq!("new", sessions.least_recent().expect("one is pinned").id);
        let released = sessions.remove("new");
        assert_eq!(vec![block(1)], released);
        assert_eq!(1, sessions.len());
        sessions.remove("old");
        assert!(sessions.is_empty());
    }
}
