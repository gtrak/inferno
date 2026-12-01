# I-060 — the fetch pipeline: several streams, overlapped with compute (Phase S step 2)

## Why this is the largest single-GPU lever left, with the arithmetic
Measured, all on this box:

| quantity | value | source |
|---|---:|---|
| slab size | 2,768,384 B (2.64 MiB) | placement |
| single-stream slab fetch | **766 µs/slab = 2.74 GB/s** | stage 28/30 logs |
| cold 4-stream throughput | **6.56 GB/s** | I-02 PCIe probe (4.56–6.11 GiB/s) |
| decode expert traffic (hot480/pool1951) | **216 slabs/token = 598 MB** | lane Q, stage 34 |
| fetch time, 1 stream | **218 ms/token** | 598 MB / 2.74 GB/s |
| fetch time, 4 streams | **91 ms/token** | 598 MB / 6.56 GB/s |
| measured decode | 411 ms/token (2.4 tok/s) | lane Q |

So **3.9× sits in the fetch transport alone**, and the fetch is currently *serialised* against compute (a `prepare`
sync at the top of every token per layer). The single-GPU ceiling is ~11 tok/s decode / ~43 tok/s prefill for a
448-token chunk; this lane is how we approach it. It is also the measurement that proves PCIe is the remaining
bottleneck — the premise for scaling out.

## REFUTATION BEFORE IMPLEMENTATION (lane S, verified by the orchestrator)
Item 2 as originally written — "fetch layer `n+1`'s routed set while layer `n` computes, because the router runs before
that layer's MoE" — is **unbuildable**. `inject(n, .mlp)` writes `state.hyper` at the end of layer n (`exec.zig:2233-2290`)
and `hyperMix(index, .mlp)` turns it into the router input (`:2075-2160`), so **layer n+1's route cannot exist until layer
n's MoE has completed and been injected**. There is no hoistable router.

What replaces it, approved:
1. **N lanes, one pinned bounce and one stream each** (unchanged: the 3.9x transport lever).
2. **Per-slab landed events** instead of a host-blocking `waitReady` per batch: queue the fetch, return, and have each
   expert's products `cuStreamWaitEvent` on that slab. This is the genuine fetch/product overlap item 2 was reaching for.
3. **`compute_fence`**: replace the host-blocking `ple.stream.synchronize()` at the top of `prepare` with an event recorded
   on the compute stream that every lane waits on — stage 30's ordering preserved, ~48 host syncs per token removed.
4. Reorder the top-k/ids download ahead of the shared expert so the fetch overlaps it.
5. **Prefill has real lookahead** (`moeBlockRouted` downloads all `tokens x top_k` ids in one call); decode has none, and
   that asymmetry is reported rather than glossed.

## THE CONSTRAINT MAY NOT BE THE LINK (must be measured, not assumed)
The tier is **mapping-backed** (`host_slot_count == 0`), so a "fetch" is a host gather of 12 extents + a ~2.7 MB memset
into the bounce, then H2D. With a 132 GB checkpoint against ~50 GB of page cache, decode may be **NVMe-bound rather than
PCIe-bound**. Report `assemble_ns`, the H2D span and the page-cache state (cold vs warm) **separately**; the PCIe proof
must name which bottleneck it found. A 2.7 MB memset is order 270 us at memory speed, i.e. comparable to the 766 us fetch —
if `assemble_ns` is dominated by zeroing bytes that the 12 extents immediately overwrite, that is a win to take here and
report separately from the lane change.

## Scope
1. **Several streams, one bounce each.** Today one rotating pinned bounce (5,537,792 B) is filled and drained on the
   load session's stream. Give the ring N bounces (N ≥ 4, from the 4-stream measurement) each with its own stream, so
   fills of different slabs overlap.
2. **Overlap with compute**: while layer `n` runs, fetch layer `n+1`'s routed set. The routing is known one layer ahead
   because the router runs before the MoE of each layer.
3. **Preserve the two hard-won orderings, do not redesign them**:
   - I-044: *a host slot is read into a bounce only after every copy the tier queued into it has completed.*
   - stage 30: the compute-stream wait at the top of `prepare`, which stopped every token boundary rewriting the slot
     the previous token's products were still reading.
   More concurrency means *more* aliasing surface, not less: every new overlap needs an explicit event, and the ledger of
   which stream owns which buffer must be in the code, not in a comment.
4. **Expose the overlap**: `cold_fetch_ns` is wall-clock wait; add (or reuse) a counter for *fetch time actually
   overlapped with compute*, so "the fetch is hidden" is a number rather than a claim.

## Acceptance
1. **Median of ≥6 through I-047's harness** (`perfbench`), clocks pinned, fingerprint unchanged before/after — the first
   numbers in this campaign that are allowed to be called numbers.
2. **Decode and prefill both move**: report ms/token against the 411 ms and the 91 ms fetch-bound target, plus the
   overlap fraction.
3. **Ids unchanged**: prompt A 279, prompt B 660; the tiny-path 16 exact ids inside the core gate.
4. **The PCIe proof, as this lane's exit criterion**: (a) a pure device↔host copy baseline at 1 and 4 streams on the same
   box; (b) bytes/token ÷ measured rate against the observed residual. If the residual matches the arithmetic, single-GPU
   is at its ceiling and the next step is scale-out — say so explicitly.
5. Both gates, foreground.

## Do not
Do not increase the pool, shrink the chunk, or cut the model to make the number. Do not trade correctness for overlap: a
data race that changes an id is a bug, not a speedup. If a race is suspected, stop and report with the counter that
disagrees.
