# R1 — the decode step's 3.79 ms/token gap, decomposed and cut

Tree: `8eb0b97` + this lane (slot-20). Arm: `perfbench --scenario decode --dense-mode layer-split
--context 4096 --steps 64 --samples 6 --warmup 1` (16-id prompt), `INFERNO_SHARD_LOAD=1`.

## The gap is not the relay — it is 86 ms of reset fill and the tail rank's head + prints

`DECODE-CAMPAIGN-2026-12-17.md` recorded the burst wall at **32.503 ms/token** (2,080.218 ms / 64)
against the tail rank's own report of **28.716 ms/token**, a 3.79 ms/token gap it priced as "host
relay between steps". Instrumented (Rust, per rank, per step, temporary — removed before the
commit) the gap decomposes to the microsecond:

| term, tail rank (rank 3) | ms/token | what it is |
|---|---:|---|
| `argmax_index` D2H, then `argmax_value` | **1.888** + 0.005 | copy is 2 us; 1.886 ms is the **stream drain** - the mixer, the cast, `lm_head` (fp8, 636.7 MB read at 337 GB/s of the card's 427) and the argmax kernel |
| per-forward diagnostics (tier line, route-readback line, 8-row copy-site table) | **0.50** | 10 `std.debug.print` lines = ~70 unbuffered `write` calls under the stderr lock, 51 us a line measured |
| fetch settle, prologue, report | 0.04 | event queries (none live on a warm step) + `cuCtxSetCurrent` |
| token relay (3 `mpsc::send` per step) | **0.005** | measured, not modelled: the tag is 5 us. Not a term at all |
| per-sequence teardown inside the harness window | **1.34** | 86 ms per 64-step sample: `inferno_model_sequence_close_loaded` -> `resetState()` -> `state.reset()` -> `epochs.fillVoid` **zeroes the 510 MB forward region and the 25 MB KV through the host staging window**, i.e. over the link at 7 GB/s |
| **sum** | **3.79** | |

The relay the campaign named is the smallest term. The two real ones were a PCIe-speed zero fill
that every sequence close paid, and the tail rank's per-step instrumentation.

## What changed

1. **The epoch void fill runs on the device.** `Stream.fill_byte` (`cuMemsetD8Async`) replaces
   `StagingWindow.fill` in `epochs.fillZeros`, and `fillVoid` no longer takes the window it no
   longer uses. The bytes written are the same zeroes and the epoch still goes to `never` on the
   same call; the bandwidth is the card's (~300 GB/s) instead of the link's (7 GB/s).
   86 ms per sequence -> **1.7 ms**.
2. **One stderr write per diagnostic line or table.** `state.printLineOnce` and
   `emitBufferedLine`/`flushBuffered` format into a stack window and emit it once; the text is
   byte-identical to what the per-field writes produced (the format strings are named constants so
   the two paths cannot drift). Tail rank 0.50 -> **0.03 ms/token**.
3. **`perfbench`'s tail no longer broadcasts the id its final step produces**, which no rank reads
   (`steps` ids per rank: the last one is the broadcast after step `steps - 2`). With the teardown
   fast the old extra send lost its race with the peers' shutdown and the burst failed
   `rank 3: a peer rank hung up`; the extra send was only ever masked by the 85 ms zero fill it was
   racing.

## Numbers (clean tree, 6 samples + 1 warmup)

| | control `8eb0b97` | after (`8eb0b97` + this lane) |
|---|---:|---:|
| burst median | 2,080.218 ms (11:10, recorded) / 2,086.353 ms (this lane's reproduction) | **1,971.557 ms** (p10 1,967.393 / p90 2,031.095) |
| **ms/token** | 32.503 / 32.599 | **30.805** |
| **t/s** | 30.77 | **32.46** |
| per-rank stage, ms/token | 8.55 / 15.56 / 21.57 / 28.72 | 8.536 / 16.621 / 23.181 / 30.629 |
| rank 3 off-timer | 2.434 | **1.924** (measured with the temporary instrumentation; the quoted row above is the clean tree) |

Cut: **1.70 ms/token** against the recorded baseline (1.79 against this lane's own control
reproduction) - 1.31 the per-sequence fill and 0.39-0.50 the prints. The relay is 5 us, and the
remaining **1.92 ms is the tail rank's own device tail**: the fp8 `lm_head` GEMV on one card. The
after run's own counter lines show 0.2-0.4 cold fetches/token and its p90 sample (2,031 ms) is a
sample with a cold fetch, so the tail of the distribution is slightly worse than the control's -
the median is the number.

**Below the lane's 30.5 ms/token target by 0.3 ms**, and the term that holds it there is the head
(see the priced next step). Do not read the gap as unresolved overhead: 1.96 ms of the old
3.79 ms is all that is left outside the four ranks' reports, and 1.92 of it is `lm_head` reading
636.7 MB on rank 3.

Gates:
* `tools/lane-gate.sh` fast: **passed** (device-free shard 48.8 s, quad-rank group 113.1 s, clippy,
  release build).
* `zig build test-gpu-support` (device 3): **passed** - this is the shard that calls
  `epochs.fillVoid` directly (`model.tiny_check.`) and prints *reset equivalence: reset model and
  fresh model agree*.
* `real_determinism` at chunk 16,384, walk 2,048, 2 runs: **ROW-DIGEST `0fbd2d6b82aea526` both
  runs, 0 of 248,320 logits values differ**, device top-1 279 both. That is the prefill digest
  unchanged, and it is also the proof that the new device fill voids the state as the old one did:
  the two forwards are separated by a `model.reset()`.
* The 64-step decode **argmax sequence** was not re-captured: `perfbench` prints no ids. Nothing in
  this lane touches arithmetic - one zero fill moved to the device, one printf batching, one
  harness send removed.

## Priced next step (needs a placement decision)

**Shard `lm_head` over the four ranks in layer-split.** 1.888 -> ~0.5 + reduce = **~1.3 ms/token**
(step ~29.5, 34 t/s). `shard.zig` places `lm_head` whole on the last stage on purpose ("a 66-row
window of compute, so splitting the vocabulary four ways would buy 950 MB of VRAM for an extra
exchange on every chunk") — true for prefill, wrong for decode, where the head is 1.9 ms of a
30.8 ms step on one card while three idle. What it needs: a banded head bind in layer-split (the
tp4 `head_cluster`/`forwardHeadBand` machinery exists), a cross-rank argmax (I-030's on-device
top-k is registered and not built), and an answer for prefill (a layer-split chunk would gather the
window band: 3 x 66 x 248 KB = 49 MB/chunk = ~12 ms of a 3,800 ms prefill, or keep a whole copy on
rank 3 beside the bands). The prefill digest is a replica-mode row, so the gate is untouched.
