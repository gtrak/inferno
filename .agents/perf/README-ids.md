# The canonical 4,096-token prefill arm — and how its hash is computed

Every prefill wall number since stage 91 quotes **`fnv1a64 925e9008f57ca325`**. That hash was *not* reproducible from the tree — lane DD brute-forced
five families of candidate lists and failed, then had to substitute a heavier arm. **This file closes that hole.**

## The list
`.agents/perf/ids-4096-canonical.txt` — 4,096 ids, space-separated: **the 8 recorded greedy ids cycled 512 times**:

```
279 2614 10895 11 321 3019 25522 1518   (repeated ×512)
```

## The hash recipe — and why nobody could guess it
The harness hashes the **parsed ids as little-endian `u32` bytes**, not the text file:

```
FNV-1a-64 (offset 0xcbf29ce484222325, prime 0x100000001b3)
over  concat(pack('<I', id) for id in ids)      →  925e9008f57ca325
```

Cross-checks that all *fail* and therefore bracket the recipe: same ids comma-separated as text → `be8518069a4bdbeb`; newline text → `fb493a56f01e9bcd`; text without
separators → `9abe27be402f2f25`; big-endian u32 → `2323515f30220325`; i64 LE → `74cf2416c28ba325`. **Only u32 LE matches.**

## The rule this comes from
**A wall number whose arm cannot be reconstructed is not a measurement** — it is a number with a label. Lane DD lost a lane's worth of confidence to this, and my own
first attempt to reproduce it failed the same way (I hashed text, not parsed u32s). Any future arm must be stored next to its hash.
