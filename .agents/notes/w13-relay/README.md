# W13-RELAY — the relay and the hop, measured; the arena line is free; the graph probe reads 460 ns/node

Lane W13-RELAY (slot-19), 2026-12-19 02:48–02:51Z, branch `lane/w13-relay-4x` off the campaign
trunk `lane/w4a8-4x` @ `0bf43f7` (the W13-DS design note merged). Commit `0c8b367` (code) +
this note. One lock window, 2 min 10 s (`02:48:52`–`02:51:02`), whole box, nothing else on the
cards; load 4.52 at start and 3.87 at exit (self-load: the burst is four rank threads).
Raw log `/tmp/w13-relay-window.log` (37,671 lines); the extract beside this note is
`window-extract.txt` (110 lines: every readout the note quotes).

## 0. Headline

| question | answer | number |
|---|---|---|
| **is the token-boundary relay 1.26 ms?** (W13-DS §2.4, from a 12-17 tree) | **no — it is 0.136 ms/token** | median of 6 steady samples, both bursts: **0.136** (arena line off) / **0.143** (on); range 0.129–0.182; 0.7 % of the step |
| **what does the hop cost?** | **0.017 ms/token of copy**; the rest of `hop_wait_ns` is the serial chain, not overhead | rank 0 0.002 · rank 1 5.87 (move 0.018) · rank 2 10.76 (move 0.019) · rank 3 14.91 (move 0.017) |
| **what does the `arena rank=` print cost?** | **≈ 7 µs/token** — free; the gate is hygiene, not a win | relay 0.136 (off) vs 0.143 (on); wall **20.240** (on) vs **20.385** (off) — the print-on burst was the *faster* one, so the wall cannot resolve it |
| **S0a: does a graph absorb the per-command turnaround?** | **the probe could not answer it** — its eager drain is host-bound; what it did read is **460 ns/node of device time for a warm graph** against **1.14 µs per stream command** in the step | eager drain 2 µs (queue already empty at 1.55 µs/launch host issue) vs replay drain **765 µs / 1,661 nodes = 460 ns/node** |
| **S0c: can a capture hold the attention module's second stream?** | **yes, through an event fork** | FORK OK: 2 nodes, both kernels' bytes landed; the control (events recorded outside the capture) was refused with **`capture_isolation`** |
| **the 2.82 ms ledger** | **re-closed — and 1.18 ms of it was never a gap** | 1.18 (three parallel head bands the audit dropped) + 1.17 (per-command) + 0.34 (route wakes) + 0.136 (relay) + 0.017 (hop) = **2.84** |
| what to do next | **fix the audit's bookkeeping first** | `kernel_audit.zig`'s `open_record`/`count` are process-global across the four rank threads; three of the four parallel band heads read 0 and their 1.18 ms of device time landed in the "non-kernel" residual |

**The relay lane is closed: 0.136 ms/token (0.7 %) is not worth a build.** The largest term left
in the gap is the 1.17 ms of per-command device turnaround, whose ceiling as a graph prize is now
**0.70 ms** (1,027 × (1.14 − 0.46) µs) rather than 1.17. The second is W13-DS's **0.34 ms** of
route-sync wakes.

## 1. What was built (code commit `0c8b367`)

### 1.1 S0b — the relay and hop readout (`perfbench.rs`, `loaded.zig`, `engine/loaded.rs`)

* `SequenceStepReport` (`core/src/model/loaded.zig` `SequenceStepReport`) gains
  **`handoff_ns` + `hop_wait_ns`** — the two fields `ForwardReport` has carried since the depth
  table and the *step* record did not, which is why a decode burst's relay could not be read.
  Filled in `stepSequence` as deltas of `exec_model.timings` around `runForwardIds`, asserted
  monotone. Size 104 → 120 bytes; the ABI artifacts were regenerated with
  `zig build abi -Dabi-write=true` (`core/src/abi/generated.zig`, `host/src/load/abi_generated.rs`)
  and the comptime offset pins moved with it.
* `StepReport` (`host/src/engine/loaded.rs`) mirrors them; `Counters::from_step`
  (`perfbench.rs`) stops zeroing them.
* `print_decode_rank_reports` now prints, per rank per burst:
  `hop {total} ms/token (move {handoff}, wait {hop_wait})`.
* New **`print_decode_relay`**: `perfbench: decode relay: burst wall {X} ms/token, slowest rank
  {r} own forward {Y} ms/token, relay {Z} ms/token ({p} % of the step)` — `wall − max rank own
  forward`. A layer split is serial by data dependency, so the slowest rank's own `forward` sum
  is the compute chain and the difference is the **token boundary**: the tail's argmax hand-back,
  the id relay to the three peers, the next step's host uploads, the FFI crossings and every
  per-forward line the core prints. Called from `sample_four_ranks_decode` and from
  `sample_four_ranks_decode_after_prefill`.

### 1.2 S0a — the graph-absorb probe (`hw/graph.zig` `graphCaptureCost`, `pricePopulation`)

`CaptureCost` gains `eager_drain_ns` (the `cuStreamSynchronize` after the eager loop, which the
function already issued and did not time) and `replay_drain_ns` (the drain after the *warm*
replay), plus `perNodeSavedNs()` = `(eager_drain − replay_drain)/nodes`, signed, and the median
of the three repeats printed. The intent was W13-DS §6.4's number. **§3.4 says why it did not
come out, and what the probe did measure instead.**

### 1.3 S0c — the two-stream capture probe (`hw/graph.zig`, new test)

`TwoStream` captures a 3-node region: kernel on `primary` → `feed.record(primary)` →
`secondary.wait_event(feed)` → kernel on `secondary` → `returned.record(secondary)` →
`primary.wait_event(returned)` → `endCapture(primary)`. That is the executor's own shape
(`exec.zig:13283`/`13298`, `attentionFeedFromCompute`/`attentionReturnToCompute`) on the indexed
module's second stream. Two things are asserted:

1. **the fork works and runs**: 2 nodes captured; after a replay the bytes of *both* kernels
   land (`words[0..31] = 1.0`, `words[32..63] = 2.0`) and a slot neither writes is still 0
   (the device target is zeroed first, so the assertion cannot read stale VRAM);
2. **the control**: the same region with its events recorded *outside* the capture must be
   refused, so a pass cannot be what a driver that ignored `cuStreamWaitEvent`-in-capture would
   also print. It was refused, and the refusal is named.

For (2) the driver's capture result codes were corrected to `cuda.h` (CUDA 13.2):
`902 STREAM_CAPTURE_MERGE`, `903 UNMATCHED`, `904 UNJOINED`, `905 ISOLATION`,
`906 IMPLICIT` (the file had `902 = WRONG_THREAD`, `903 = IMPLICIT`, which are the *runtime*
API's numbering). `GraphError` gained `capture_merge`, `capture_unmatched`, `capture_unjoined`,
`capture_isolation` and `mapResult` maps each by name — a probe that cannot say which refusal it
got is decoration. `GraphError` is referenced only inside `hw/graph.zig`, so no switch elsewhere
had to change.

New build step **`zig build test-graph`** (`hw.graph.` alone, `core/build.zig`): the three tests
take ~1 s on one card; the `gpu-support` shard that carries them is minutes of other lanes'
tests.

### 1.4 The arena line (`loaded.zig` `runForwardIds`)

The unconditional `arena rank={d}: …` stderr write — four threads, one fd, **~20 syscalls a line**
because `std.debug.print` writes each literal and each field separately (`state_module`'s
`printLineOnce` note says so) — is now **gated on `INFERNO_ARENA_AUDIT`** and written through
`printLineOnce` while on, so asking for it cannot distort the measurement it is asked for
during. The `tier rank={d}: hit=… pcie=…` line stays unconditional and one write: its hit rate is
the residency evidence every wall is read against.

## 2. The run

```
tools/gpu-lock.sh bash /tmp/w13_relay_window.sh          # 02:48:52 → 02:51:02, 2 min 10 s
  1. CUDA_VISIBLE_DEVICES=3 /tmp/w13-graph-test          # the hw.graph. probes, pre-built
  2. INFERNO_DECODE_IDS=1 perfbench --scenario decode --dense-mode layer-split \
       --context 4096 --steps 64 --samples 6 --warmup 1  # burst A: arena line OFF (default)
  3. INFERNO_ARENA_AUDIT=1 perfbench … (same)            # burst B: arena line ON
```

`INFERNO_SHARD_LOAD=1`, `INFERNO_GUARD_BANDS=0`, `CUDA_VISIBLE_DEVICES=0,1,2,3`,
`INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4`. **No builds inside the window**:
`target/release/perfbench` was rebuilt before queueing and is fresh against `core/src`
(`find core/src -newer target/release/perfbench` empty), so `INFERNO_ALLOW_STALE` is not set and
a stale binary would have refused to run. Ledger: both runs `outcome=reported`, fingerprint
`18756d965d787127` before and after both. `buff/cache` Cached 35,455,988 kB, Buffers 40 kB.

## 3. Results

### 3.1 The relay is 0.136 ms/token, not 1.26

`perfbench: decode relay` over the 6 steady samples of each burst (the 7th is the `--warmup 1`
cold burst, 181.5 ms/token, with 11.8 cold fetches/token — its relay is 0.239 ms):

| burst | relay, 6 samples (ms/token) | median | burst median (ms/token) | p10 / p90 |
|---|---|---:|---:|---|
| **A** — arena line off (default) | 0.182, 0.139, 0.176, 0.133, 0.129, 0.133 | **0.136** | **20.385** | 20.206 / 20.720 |
| **B** — `INFERNO_ARENA_AUDIT=1` | 0.149, 0.153, 0.146, 0.140, 0.129, 0.137 | **0.143** | **20.240** | 20.188 / 20.389 |

The relay is **0.7 % of the step**. W13-DS §2.4's 1.26 ms/token came from W2-D's 12-17 tree
(22.792 ms/token burst, rank 3's own forward 21.534) — the token boundary has since shrunk by
~9×, most of it presumably the staged argmax (W2-D's own `ew_argmax` 0.303 → 0.004 ms and the
−293 µs/token drain) plus the head-band readback work that landed after it. **On today's tree
the relay is not a lever.** Say it plainly: this is a null result for the relay lane.

What the 0.136 ms is, per token: four FFI crossings, `setCurrent` ×4, the Rust channel send to
three peers and their `recv_timeout` wakes, `beginFetchAttribution` + `resetRouted` (a 3 KiB
clear per rank), `settleFetchTimings`, and the three per-forward lines the core prints
(`tier rank=`, and — during burst B — `arena rank=`). It is ~34 µs per rank per token, which is
the size one would expect of a host round trip and not of a stall.

### 3.2 The hop: 0.017 ms of copy; the `wait` is the serial chain

`perfbench: decode rank {r} … hop {total} ms/token (move {handoff}, wait {hop_wait})`, per token,
steady samples:

| rank | hop total (steady) | move (`handoff_ns`) | wait (`hop_wait_ns`) |
|---|---:|---:|---:|
| 0 | **0.002 – 0.003** | 0.002 – 0.003 | 0.000 |
| 1 | 5.82 – 6.03 | **0.016 – 0.026** | 5.80 – 6.01 |
| 2 | 10.65 – 10.86 | **0.016 – 0.027** | 10.63 – 10.84 |
| 3 | 14.74 – 14.98 | **0.014 – 0.020** | 14.72 – 14.96 |

(ranges over the 12 steady samples of the two bursts; the two `--warmup 1` cold bursts read
46.6 / 98.9 / 31.6 ms/token of wait on ranks 1–3, which is the cold tier's fetch inside the
chain, not the hop)

Read this the right way: **`hop_wait_ns` at T=1 is not overhead, it is the data dependency.**
Rank 3 waits 14.9 ms because ranks 0–2's stages take 14.9 ms; the prefetch cannot hide it because
at one token per step the next slice is the next token, which does not exist until the head
produces it. What the hop actually costs is the **copy**: 40,960 B a boundary
(`Stage.bytes`, 4 streams × 2,560 × 4) → **0.017 ms/token ≈ 5.7 µs a boundary**, three of them.
W13-DS §2.3 priced a "hop rendezvous 0.25–0.45 ms" — that estimate is **withdrawn**; the device
bandwidth at 40,960 B in ~5.7 µs is ~7.2 GB/s, i.e. the link is doing its job and the rendezvous
is not a term.

Corollary for rank 0's hop of 0.002: rank 0 produces and never consumes, so it has no wait; its
own forward still reads 20.0 ms because the **head phase ties every rank together** — rank 0
finishes its layers, sends the residual, and then waits at `head.barrier.wait()` for the tail.
That fact is what §4 turns on.

### 3.3 The arena print costs ≈ 7 µs/token (and the wall cannot see it)

Paired, same process shape, adjacent bursts: relay 0.136 (off) → 0.143 (on) = **+0.007 ms/token**.
The burst walls went the other way: 20.385 (off) → 20.240 (on), i.e. the print-on burst was
**0.145 ms/token faster**. So the print is **free to within noise**: 4 ranks × ~1.8 µs for one
`printLineOnce`. The gate is worth keeping (a per-forward syscall list has no business in a hot
path, and `INFERNO_ARENA_AUDIT=1` restores the line byte for byte) but **it is not a wall win**
and W13-DS §7's "gate the arena print" cannot be sold as one.

Note also what a wall read of this window shows: **20.24–20.39 ms/token against the recorded
19.94 (+1.5 %)**, best samples 20.19. There was no control binary in the window (the parent
budgeted one 4-min slot), so **no wall number here is a gated result** — the deliverables are the
paired relay/hop/arena-print readouts and the two probes. The +1.5 % is consistent with session
drift under the night's churn (disk 96 % full, the census finishing as the window opened); the
arena A/B above is the one paired comparison and it is null.

### 3.4 S0a: the probe is host-bound, so the absorb question is still open — but the numbers around it moved

`hw.graph.`'s 1,661-node kernel population, three repeats:

| | repeat 0 | repeat 1 | repeat 2 |
|---|---:|---:|---:|
| eager host issue | 2,576 µs (1,550 ns/node) | 2,529 (1,523) | 2,565 (1,544) |
| **eager drain** (after the eager loop) | **2 µs** | **2 µs** | **2 µs** |
| capture | 1,801 µs (first, pays init) | 454 | 445 |
| instantiate | 5,369 µs (first) | 1,130 | 1,150 |
| first launch / its drain | 217 µs / 791 µs | 154 / 755 | 152 / 852 |
| warm replay (host) / **its drain** | 3 µs / **765 µs** | 3 / **765** | 3 / **852** |

The derived `perNodeSavedNs()` printed **−459 ns/node** and that number is **meaningless**: the
eager drain is 2 µs because the *host* paced the loop — 1,661 launches at 1.55 µs of issue each
is 2.58 ms of host time, during which a device that can run the nodes at ≤460 ns each has long
since finished. `eager_drain − replay_drain` therefore compares "nothing left to drain" against
"the graph's whole execution", which is why it is negative. **A drain difference only means
something when the device is the pacer** — the probe population must have nodes slower than the
~1.5 µs host issue (e.g. `probe_fill` at a 512×256 grid, ~3–5 µs a node). That is a one-line
change to `KernelEmit` and it is the next cheap gate.

What the probe **did** read, and it is worth having:

* **a warm 1,661-node kernel graph executes in 765 µs of device time = 460 ns/node** (median of
  three: 765, 755, 852), including each kernel's own execution; a host replay is **3 µs**
  (3,627 ns) — G1's number reproduced;
* **1.14 µs is what one stream command costs inside the step** (W10-BASE: an event pair per
  launch, 2 commands, inflated the step 2.346 ms over 1,027 launches) and the fold marginal is
  1.1–1.22 µs (W6-TAIL3: 108 launches → −0.132 ms/token);
* copy nodes keep their G1 price: a host replay of 1,661 copy nodes costs 2.6 ms
  (1.57 µs/node) against 3 µs for kernel nodes, and their device drain is 407–794 µs.

So: a graph node's device cost (≤460 ns) is **at most 2.5× cheaper** than a stream command
(1.14 µs). **If** that ratio transfers to the step's 1,027 launches, the graph's ceiling is
`1,027 × (1.14 − 0.46) = 0.70 ms/token` — not the 1.17 ms that W13-DS §6.4 carried as the
optimistic case. It is an inference across two populations, and the corrected probe decides it.

### 3.5 S0c: the second stream can be captured (the fork works and the control fails as it must)

```
6/9 hw.graph.test.a capture can span two streams through an event fork, and refuses one through an
    outside event...graph two-stream capture: FORK OK, 2 nodes captured and both kernels' bytes
    landed (primary 1, secondary 2 at offset 32) - a persistent decode graph can hold the attention
    module's stream
graph two-stream capture: control refused with capture_isolation (the probe can fail)
```

W13-DS §5.4 named "a capture that contains `attention.stream` work must open a **fork** … a
1-hour experiment … S0c, before any build". It is now measured: **a persistent decode graph can
hold the indexed-attention module's second stream**, through `feed.record(primary)` +
`secondary.wait_event(feed)` inside the capture, and a wait on an event recorded *outside* is
refused by name (`capture_isolation`, 905). The structural blocker on mechanism (b) is gone.

## 4. The 2.82 ms ledger, re-closed — and 1.18 ms of it was never a gap

W13-DS §2 reconciled the 2.82 ms to `1.17 per-command + 0–1.26 relay + 0.25–0.45 hop + 0.34
exposed`. Two of those four terms are now measured and both are smaller than the note guessed
(relay 0.136, hop 0.017), which left ~1.2 ms unaccounted. It is in the instrument.

`core/src/hw/kernel_audit.zig`'s bookkeeping is **process-global and unsynchronised** — the audit
is one shared `entries` array with a shared `count` and a shared `open_record` flag (`begin` sets
`open_record = false` at entry, allocates `index = count`, then sets it true; `end` returns
immediately when `!open_record`). Four rank threads launch concurrently. When a second rank's
`begin` lands between the first rank's `begin` and `end`, the first rank's `end` returns early,
its entry keeps `end == null`, and its `ns` stays **0**. W10-BASE's own family table shows it:
`gemv_q8_rows_f32 (4 lm_head bands, parallel) | 4 | 0.3940 ms` with the note *"the audit's four
entries sum to one band's time (the other three read 0)"*.

The four band heads are the one family in the step that runs **in parallel** (0.394 ms wall each,
4 × 454 GB/s = 98 % of each card's ceiling): 4 × 0.394 = **1.576 ms of device time**, of which
the audit recorded 0.394. The missing **1.18 ms is real device time that landed in the residual
called "non-kernel gaps"**.

| term | ms/token | evidence |
|---|---:|---|
| three parallel head bands the audit dropped (a bookkeeping race, not a gap) | **1.18** | 4 × 0.394 − 0.394; `kernel_audit.zig` `open_record`/`count` shared; W10-BASE's own row note |
| per-command device turnaround, 1,027 × 1.14 µs | **1.17** | W10-BASE bracket 2.346 ms / 1,027 / 2 commands; W6-TAIL3 fold marginal 1.1–1.22 µs |
| host-exposed per-layer sync wakes, 48 × 7 µs | **0.34** | W2-E `INFERNO_HOST_GAP` (`first_us` 7 µs/layer) |
| token-boundary relay | **0.136** | **this run**, median of 6 steady samples × 2 bursts |
| hop copy | **0.017** | **this run**, `handoff_ns` per rank |
| **total** | **2.84** | against the reported **2.82** |

**The device-idle gap is therefore 2.82 − 1.18 = 1.64 ms**, and the four terms above close on it
to 2 %: `1.17 + 0.34 + 0.136 + 0.017 = 1.66`. (The 0.34 is W2-E's number from a 24.9 ms tree and
is the one term not re-measured here; this run's copy-site table shows the 20–23 host copy
barriers a token per rank — `route_ids` 10–14, `selection_lists` 3, `argmax` 2,
`finite_mask` 2, `positions` 1, `embedding_rows` 1 on rank 0 — with a 2–4 µs copy and a wait
that is device work.)

Consequences, in the order they should change the plan:

1. **The relay lane is closed.** 0.136 ms, 0.7 %. W13-DS §7's recommendation to dispatch it as
   the largest lever was right on its own arithmetic and wrong on the number: the 1.26 ms was a
   12-17 artefact.
2. **The audit's dropped entries are now the instrument's biggest error**, larger than any term
   it is used to attribute. Every further attribution (the 3.40 ms "ramp/drain" included) is
   computed from a device-time sum that is short by at least 1.18 ms. Fix it before quoting
   another audit table: thread-local `open_record` and per-thread entry spans (or one mutex), plus
   a test that a two-thread launch pair records two non-zero intervals.
3. **The largest real term is the 1.17 ms of per-command turnaround**, and a persistent graph's
   ceiling is **0.70 ms** (§3.4) — to be confirmed by the corrected S0a probe before the
   (b) build is funded.
4. **The second term is W13-DS's A2**: the 0.34 ms of 48 per-layer route-sync wakes.

## 5. Gates

| gate | result |
|---|---|
| 64-step decode id chain (`INFERNO_DECODE_IDS=1`, both bursts) | 4 dumps parsed cleanly (the other 10 were spliced with concurrent stderr from the other ranks — a pre-existing print artefact), **all identical**, and all carry the recorded chain's 19-id prefix `279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,248046,198,248045…` (W6-TAIL3). **The arithmetic is untouched by this commit.** |
| ledger | both runs `outcome=reported`, no void; fingerprint `18756d965d787127` before and after both |
| `zig build` (core, ReleaseSafe) | green |
| `zig fmt --check` on `core/build.zig`, `core/src/hw/graph.zig`, `core/src/model/loaded.zig` | green |
| `cargo build --release --bin perfbench` | green, binary fresh against `core/src` (stamp check would refuse otherwise) |
| `cargo fmt --check`, `cargo clippy --release --bin perfbench -- -D warnings` | green |
| `zig build abi` pins (`core/src/abi/generated.zig`, `host/src/load/abi_generated.rs`) | regenerated with `-Dabi-write=true`; `SequenceStepReport` 104 → 120 bytes, `handoff_ns` @104, `hop_wait_ns` @112 |
| `tools/lane-gate.sh` | **not run in this window** (it opens all four cards and runs the quad-rank group, > 4 min). Owed before merge. |
| prefill determinism digest `0fbd2d6b82aea526` ×2 (`real_determinism`, 16,384) | **not run** — no room in the 4-min window. `core/src` arithmetic is unchanged (an additive report field, a gated print, test-only graph code), so it cannot move; the digest is still owed with the merge gate. |
| `tools/gpu-lock.sh` | whole box, held 2 min 10 s, released clean; `INFERNO_ALLOW_STALE` unset |

## 6. What's next (one lane, in order)

1. **Fix the audit's four-thread bookkeeping** (`hw/kernel_audit.zig`): per-thread `open_record`
   and entry spans, or a mutex around `begin`/`end`; a test that two concurrent launch pairs both
   record a non-zero interval. Then re-run the W10-BASE audit table once — the 3.40 ms
   "ramp/drain" fit and every per-family row were computed against a short device sum.
2. **Corrected S0a**: `KernelEmit` at a grid whose kernel is ≥3 µs (512×256 `probe_fill`), so the
   device is the pacer and `eager_drain − replay_drain` is the per-node turnaround a graph
   removes. Go/no-go for (b): **≥ 0.5 µs/node absorbed** ⇒ expected ≥ 0.5 ms/token ⇒ build it;
   **≤ 0.2 µs/node** ⇒ (b) is dead on this tree and the byte arms are all that is left.
3. **W13-DS's A1/A2** (device-side route, 0.34 ms) — the only other measured term in the gap.
4. `tools/lane-gate.sh` + the digest, with whoever merges.

## 7. Provenance

| item | source |
|---|---|
| relay 0.136 / 0.143 ms, hop move 0.017 ms, hop wait 5.87/10.76/14.91 ms, burst medians 20.385 / 20.240 | `.agents/notes/w13-relay/window-extract.txt`; raw `/tmp/w13-relay-window.log` |
| graph probe numbers (eager drain 2 µs, replay drain 765 µs / 1,661 nodes, replay 3 µs, copy nodes 2.6 ms) | same, `graph kernel nodes …` and `graph copy nodes …` lines |
| S0c fork + control | same, `6/9 hw.graph.test…` and `graph two-stream capture:` lines |
| the audit's device sum, the bracket (2.346 ms), the family table with the four parallel band heads reading one band's time | `.agents/tasks/w10-base-gap-2026-12-18.md` §1, §2, §2b |
| the audit's shared `entries`/`count`/`open_record` | `core/src/hw/kernel_audit.zig` `begin`/`end`/`endStep` |
| 1.14 µs per stream command; 1.1–1.22 µs fold marginal | W10-BASE §2b; `.agents/tasks/w6-tail3-launch-folds-2026-12-17.md` §0 |
| 7 µs/layer host-exposed | NIGHT-LEDGER 2026-12-17 15:40 (W2-E, `INFERNO_HOST_GAP`) |
| the 1.26 ms relay this note withdraws | NIGHT-LEDGER 2026-12-17 15:50 (W2-D, 22.792 ms tree) |
| the fork requirement, its `exec.zig` seams, and the 0.70 ms / 1.17 ms question | `.agents/tasks/w13-device-launch-design-2026-12-19.md` §2, §5.4, §6.4, §7 |
| the recorded 64-step id chain | `.agents/tasks/w6-tail3-launch-folds-2026-12-17.md` §3 |
| steady tier line (0 cold fetches, 0 slabs moved, 480 hot + 4,581–4,824 pool, hit 6.4–10 %) | `window-extract.txt` tail |
