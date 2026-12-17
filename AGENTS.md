# Operating policy for agents working in this repo

These are rules earned from failures, not preferences. Each one cost time at least once.
Read this before dispatching or executing work.

## Delegation

1. **When a subagent dies to a provider error (5xx, 522, timeout), RESUME it — do not relaunch.**
   `subagent({ action: "resume", id: "<the dead run id>", message: "<what happened, what is safe, what to do next>" })`
   A resume keeps its context: the files it wrote, the hypotheses it formed, the dead ends it
   already ruled out. A fresh dispatch re-reads all of that at full price, and tonight that meant
   re-reading a 595-line module a dead lane had just written.
   Relaunch fresh **only** when the lane is genuinely lost or looping — not because it failed.
2. **A resume message must state what is safe.** Say the work is committed (name the commit), say
   what was verified (e.g. "builds clean"), and name the single next action. A resumed lane has no
   way to know whether its uncommitted work survived.
3. **Interrupt duplicates before resuming.** Two lanes on one GPU or one worktree produce
   measurements that void each other and edits that revert each other.
4. **Write the brief before dispatching.** A lane given a mechanism and no measurable deliverable
   will explore. Name the number, the shape, and the gate.
   **Worker model (operator, 2026-12-17):** every worker dispatch runs on
   `synthetic/hf:deepseek-ai/DeepSeek-V4.1-Flash-1214` with thinking xhigh — pass
   `model: "synthetic/hf:deepseek-ai/DeepSeek-V4.1-Flash-1214:xhigh"` (the
   `opencode-go/deepseek-v4.1-flash` model of 2026-12-16 is retired).

## Committing

5. **Commit every green step, immediately.** Never accumulate uncommitted work across a lane's
   life. Twice tonight a lane reached 500k+ tokens of real implementation sitting uncommitted, and
   it had to be rescued by the orchestrator after a provider failure. If a piece is not green, say
   which and why — do not leave it dirty and silent.
6. **The orchestrator may bank WIP.** If a lane is not committing, `git add` the source files and
   commit with a message that says it is WIP, says what it contains, and says what is missing.
   Preserved work with an honest label beats lost work with a clean tree.
7. **Commit code and the document that carries its numbers separately.**

## Running things

8. **Wrap every run and every helper in `timeout`.** A utility script that spawned an endless
   `nvidia-smi -lms 100` sampler blocked a lane for 38 minutes after its actual work had finished.
   A hang must cost minutes.
9. **One engine on the GPU at a time**, through `tools/gpu-lock.sh`, and **block** on it. Never
   co-run. A co-tenancy load change voids the measurement (it voided an arm tonight: load
   3.64 → 4.56).
10. **Never build during a measurement.**
11. **6 samples + at least 1 warm-up** for anything quotable. Quote `buff/cache` and the load
    average with any wall. `tools/dev-wall.sh` is unquotable by construction.

## Measurement discipline

12. **Re-run voids; never quote them.** A voided arm is not a result.
13. **Counters are not clocks.** Exposed time is a measurement; fetch counts, launch counts and
    kernel-count shares are not. Tonight a "0.1 ms exposed" figure was a per-token number compared
    against a per-chunk wall, and it briefly closed the wrong question. Ask for the exposed
    milliseconds of the thing being judged.
14. **State the success criterion before running the arm.** If the result cannot be wrong, it is
    not a test. Write the prediction down, then measure against it.
15. **A warm cache hit is not a prefill rate.** Report the cached token count beside every
    throughput number (`pp=…/0c` means cold).
16. **The control arm must reproduce the recorded baseline within 1 %** before any other arm in the
    matrix means anything. If the control is off, the configuration is wrong — fix that first.
17. **Hold the configuration fixed except the one variable under test.** An arm that changed two
    things at once (dense fp8 *and* a 9.66 GiB state) produced a 50 % "regression" that could not be
    attributed to anything.
18. **Compare like with like.** Our best chunk against their best chunk is not an engine
    comparison. Tail against tail, average against average, same shape, same KV precision.

## Correctness gates

19. **Digests are an instrument, not a release gate (operator, 2026-12-13).** *Prefill throughput is the
    objective; nothing about the model or the configuration has changed, so a digest that moves is not by itself a
    reason to hold a speed change.* Keep running them — they are how tonight caught a write-write race (22,904
    hazards, nondeterministic output) and a silently retired `head_dim 32` — but read them as *diagnosis of a bug*,
    never as a veto on a faster kernel. Use the KLD gate (rule 20) as the quality check on anything that changes
    arithmetic, record the number, and do not ask before spending it inside the margin.

    Historical form, superseded: **byte-identity was the gate for any change that does not alter arithmetic** — prefetch, walk,
    fusion, residency, huge pages, thread counts, device order. The digests are
    `3817c4a7752d9132` at 16,384 and `fcb9ded94cf95932` at 4,096. A digest that moves is a
    stop-and-report correctness finding, never a tolerance.
20. **KLD ≤ 0.05568 is the gate for anything that does change arithmetic.** There is no tolerance
    instead of identity for the first class, and no arm without a KLD number for the second.

## Working with the operator

21. **Accept operator-validated choices without re-deriving them.** Card order `0,2,3,1` was chosen
    from per-card boost behaviour and measured better; implement it, keep an override, do not sweep
    it. The same applies to any config the operator says they tuned by hand.
22. **A conditional claim is not a claim about today.** "This may become right after we fix X" is
    not refuted by a measurement of the current regime.
23. **Report numbers or "not reached".** No narration, no hypothesis presented as a finding. When a
    figure is withdrawn, say which figure and why.
24. **When the operator asks what something has to do with the goal, answer with the term's share of
    the wall.** A mechanism worth 0 % of the gap should be named as such and dropped, however
    interesting it is.

## When something you built loses

25. **A mechanism that loses is a bug report about its implementation before it is a verdict about the idea.**
    Ask what it *duplicated* or *interfered with* before concluding the mechanism cannot pay. Tonight an
    arena cut exposed fetch 5x (measured: 2,870 -> 575 ms) and still lost the wall, and the correct
    reading was not "residency is dead" but "the arena holds assembled copies of extents the page
    cache already holds, so it duplicates RAM and the kernel evicts useful pages at random". The fix
    was one `posix_fadvise(..., POSIX_FADV_DONTNEED)` per slab, not an abandonment.
    A negative measurement names a number; the mechanism's fate is a separate judgement.
26. **Check the accounting before the verdict.** Memory, threads, barriers, caches: if the change
    allocates, holds, pins or serialises something, work out who else was using it. A regression
    that appears when you add a resource is usually the resource stealing rather than the idea failing.

## What can actually win

27. **The win will not come from tuning a similar or worse mechanism than the one the competitor already ships.**
    Parity-by-tuning is not a thesis. If their mechanism is the same as ours, or better, then matching
    them by degrees leaves us behind by construction; a 3 % win against a 6.7x gap is noise with a
    story attached. This was measured all night: residency, arena size, walk, huge pages, eviction
    policy, prefetch depth and tile tweaks each returned 0-3 %, while the one asymmetric fact on the
    board is worth 2.3x — **their attention runs scalar FP32 at 86 % of that unit's peak and cannot
    exceed it; our tensor-core ceiling is 55.73 TF and we reach 4.7 % of it.**
28. **The thesis must be a mechanism they cannot adopt**, and it must be stated as a falsifiable number
    before the work starts. "Their design is capped by the unit it chose; ours is not" is a thesis.
    "We tune our copy of their design harder" is not, and it should be rejected on sight however
    plausible the narrative sounds.
29. **A hypothesis is not a result.** Say which one is being reported. When the number arrives, either
    the thesis cleared its bar or it died on the evidence — never on a story about why the number was
    unfair.

30. **Specificity and topology, not silicon.** The competitor targets the same consumer Blackwell parts, so
    "we use the tensor cores harder" is a claim they can adopt tomorrow and is therefore not a thesis.
    The win has to come from something only THIS model on THIS topology knows: which layers carry the
    compute (indexed 25 % of layers / 56 % of compute), how wide each layer routes (62-176 experts early,
    317-469 late, a 2.4x gradient), where a fixed cost lands (PLE = 511 ms on one rank), which level each
    byte should live in (host RAM 6.68 GB/s per card and 26.7 GB/s aggregate, P2P **0.61x** that so peers
    are NOT a tier, one 7 GB/s SSD shared). Measured placement and per-layer residency compiled from those
    numbers once is a mechanism a general engine cannot adopt; a hardware-unit argument is not.
31. **Check the topology number before building on it.** The P2P aggregate (16.46 GB/s) reads like 2.5x the
    host link and is actually 4.05 GB/s per rank, 0.61x of it. Aggregate figures on a 4-card star hide the
    per-rank rate that a rank actually gets.

32. **A kernel win is upstreamable, so it is not a reason for this project to exist.** If the win is "use the
    tensor cores for attention", the competitor can patch that in and be where it was. Kernel work is still
    worth doing and worth shipping upstream - but it must never be counted as the differentiator.
33. **The difference has to survive them adopting our patch.** The only candidate the measurements support is a
    change of *granularity*: their config surface is global (one `--layer-split`, one residency budget, one
    precision pack with one KLD, one chunk), ours can be per layer - placement, residency, precision and kernel
    variant each decided from 48 measured rows. A per-layer compiler that takes (model, topology, quality
    budget) and emits the plan, re-derived when any of the three changes, is not absorbable as a patch because
    it changes the unit of every knob they expose.
34. **That thesis is falsifiable too:** the gain from per-layer placement/residency/precision must be separable
    from, and larger than, the gain of any single kernel change. Report both numbers separately or the whole
    claim collapses into "we wrote a faster kernel".

35. **The option space is wider than one idea: the class is "decisions whose unit is smaller than the engine's".**
    A general engine fixes one split, one residency budget, one precision pack, one chunk, one kernel per
    family, one request at a time. Anything that moves a decision to a finer unit - a layer, a layer class,
    a request, a family - is a mechanism it cannot express, and that class is where the reason to exist lives.
    The axes with measured motivation on this box:
      - **placement**: route width varies 2.4x with depth (62-176 -> 317-469 experts), 12 indexed layers are
        56 % of compute, PLE is 511 ms on one rank. Single-session safe.
      - **scheduling**: 47 % of the single-chunk wall is idle device time (9,271 ms of fill) against the
        competitor's ~490 ms. Filling that with independent work is the largest idle resource on the box - but
        it is concurrency, which the operator withdrew as an objective because the expert working set degrades
        under it. Do not treat it as available without asking.
      - **partitioning**: every rank reads its full KV slice for the 12 indexed layers (56 % of compute).
        Sequence-parallel for those layers only, layer-parallel for the rest, divides traffic on the dominant
        family. Single-session safe.
      - **precision per layer within a quality budget**: two-term fp4 is measured at 400 TF and 0.85 % error,
        and our KLD margin is 0.00053, so a per-layer allocation buys compute where it costs least quality.
    Do not pick one of these and call it "the thesis"; report which is being tested.

36. **Never commit while another lane is measuring.** The harness fingerprints the tree; a commit from a second
    lane voids the arm (`outcome=Void code=fingerprint-changed`). Tonight the split re-derivation's control arm
    was voided by a concurrent kernel commit. Serialise: either the measuring lane has the tree to itself, or
    the committing lane waits. This is the same class as "never build during a measurement" (rule 10) - the
    measurement is a property of the whole tree, not of the process.

37. **On this box the tensor pipe needs 2 resident blocks per SM; one block cannot sustain it, whatever its ILP.**
    Two independent kernels proved it the same night by the same experiment: attention `M=32` (+17 %, chains 2 -> 4
    and still slower) and hyper `hm_tokens` 16 -> 32 (+22.7 %, weight slab -21 % and MMA x2.8). In both cases the
    larger tile raised per-block work, pushed shared memory past the 2-block threshold, and the tensor-pipe bucket
    *grew* - so the second block was what kept the pipe fed. Before trading occupancy for a larger tile, price it:
    `smem x 2 <= 102,400 B` and `regs x threads x 2 <= 65,536` are the constraints, and a tile that breaks either
    loses more than the traffic it saves. This is why every "shape bigger" arm tonight failed and every
    "stride/alignment/occupancy preserved" arm won.
    **Scope: kernels that drive the tensor pipe** (attention, hyper, moe, GDN's matmuls). It does **not** apply to
    FFMA/reduction-bound kernels: the indexer has no tensor pipe, and occupancy measured flat within 2 % from 6 to
    12 CTAs/SM. State which class a kernel is in before applying this rule - and check the intensity roofline too:
    for the indexer it predicted memory-bound and the hot-address arm refuted it at -0.7 %, the kernel being
    reduction-bound at 45.9 % of what remained.

38. **Reduce terms; do not sweep knobs.** Write the governing equation and its term budget before choosing an arm,
    then name which term the arm reduces or deletes. A knob moves a coefficient; a term is work you can remove,
    spread or make cheap. The test is one question: **does this change lower `Σ(work)`, `max(work)`, or a constant —
    or does it tune a parameter toward an asymptote?** If it tunes, it is a sweep, and it goes **last**, behind
    whichever term sets that asymptote.
    On this box the equation is the linear pipeline's transport:
    `makespan = Σ(stage work)/N + (N−1)/N × max(stage work)`, `N = chunk / walk`, validated on four measured splits
    to within 2.1 %. Its terms for the shipped `17/11/9/11` forward are `Σ = 25,237 ms` (moe 48 %, attn+rest 52 %),
    `max = 8,321 ms` (rank 0 alone), and `fill = 6,241 ms`. So **the walk sweep is a knob sweep**: it raises `N`
    toward an asymptote of `max = 8,321 ms`, and the term to attack is `max`, not `N`.
    The night's record is the evidence: six knob axes returned 0-3 %, five kernels returned 4.8 %, and one decision
    about which layers live on which card returned **31.5 %** — because it removed a term (14,000+ cold fetches per
    chunk) rather than re-tuning one. A sweep that returns 3 % is not a small win, it is proof that the term it
    tunes was never the one setting the wall.

39. **When our mechanism is worse than the competitor's, ditch it — do not hill-climb it (operator, 2026-12-13).**
    The question is not "how do we make our version faster" but **"how does basalt not suffer from this at all"**, and
    it applies *exactly in the case where their mechanism is better*. Then the answer is replacement, not tuning.
    Corollary, and the reason this rule exists: **a hill-climb that returns 2-4 % is evidence the mechanism is bad**,
    not evidence that it needs one more arm. Tonight's record, mechanically:
      - attention over an **8,803-key union** masked down to ~2,049 selected keys — 83 % of score/PV arithmetic on
        zeros, which they do not have because `kv_gather` compacts the selection and `qsa_attend` runs dense over it.
        Two arms of tile/warp/grouping tuning returned **2 % and 4 %**; the mechanism was the problem.
      - a **pinned DRAM tier** (refuted, monotone worse), an **arena** that duplicated what the page cache already held
        (refuted), and a **global residency knob** where residency is a per-rank budget (unusable at that granularity).
    The inverse also holds and must be respected: **where our mechanism is genuinely finer than theirs, that is the
    thesis and it gets hill-climbed with everything we have.** Per-layer placement returned **-31.5 %** in one decision
    because their config surface exposes one `--layer-split`; that is a better unit, not a worse mechanism.
    So the test before any optimisation arm: **is our mechanism better than theirs in kind, or only in tuning?** In kind →
    optimise. Only in tuning → replace. And an inventory of our mechanisms against theirs, with the ones we should ditch
    named, is worth more than any kernel arm.

40. **The priority order is fixed; a new observation does not reorder it (operator, 2026-12-14).** In order:
    1. **Beat basalt on prefill.** 2. **Then a decode optimisation campaign.** 3. **Then everything that makes a
    production engine** — prefix/conversation caching, the agentic turn (cold and warm experts, decode↔prefill
    switching), the rest.
    A finding, a measurement or a late steer can *inform* the current item; it does not promote item 3 above item 1.
    The failure this rule exists to stop: three times in one session the newest statement became the top priority,
    and each time the prefill work that was actually being won got displaced — once by the agentic regime, once by
    an incremental-prefill curve we already knew the shape of, once by cold-expert/switch harness work that belongs
    to phase 3. **Write the discovery down, park it against the phase it belongs to, and keep working the current
    item.** If the operator wants the order changed they will say so in those terms; a new fact is not that.

41. **A token budget is an escalation trigger, not a kill switch (operator, 2026-12-14).** The number exists to make
    me look at a lane, and what I do when it is crossed is **judge whether the lane is still doing plausible work** —
    a written prediction, a gate, a green step, an arm in flight, a file it just wrote. If it is, **resume the same
    context** (it keeps the hypotheses, the dead ends and the files) and lift the budget; do not relaunch fresh and do
    not cut it off mid-arm. A lane is cut only for the failures the budget was standing in for: drifting, no arm, no
    number, changing the hypothesis every turn. Both component lanes were cut off once on the number alone while
    mid-build — that was the wrong reason to stop them.

42. **Disk is a shared resource and build artifacts are disposable (operator, 2026-12-16).** The repo sat
    at **122 GB** with the disk 97 % full (31 GB free) from accumulated caches: the main tree's
    `core/.zig-cache` 40 GB, `slot-1`'s 30 GB zig cache + 11 GB target, and fifteen older slots. Rule:
    * `target/`, `core/.zig-cache/`, `core/zig-out/` are caches, never evidence — deleting them loses
      nothing but rebuild time. Clear them when a slot's lane is done, and before handing the slot on:
      `rm -rf <slot>/target <slot>/core/.zig-cache <slot>/core/zig-out`.
    * **Only the 4 active slots** (`.agents/worktrees/slot-15..18`) are kept warm. Every other slot
      (older `slot-*`, `slot-curve`, …) keeps its source and patches but no build artifacts.
    * Stale pi-subagents worktrees under `/home/gary/dev/worktrees/inferno/` are removed with
      `git worktree remove --force <path>` (never the running lane's).
    * Never run the box below ~40 GB free: check `df -h /` before creating a worktree or a big `/tmp`
      tree. The cleanup that reclaimed 104 GB on 2026-12-16:
      `for s in .agents/worktrees/slot-*; do rm -rf "$s/target" "$s/core/.zig-cache" "$s/core/zig-out"; done`
      (skipping the active slots), `git worktree remove --force <stale managed trees>`, and
      `rm -rf core/.zig-cache` (one cold rebuild, ~3 min).
    * Never delete a live slot while a lane is in it, or `target/release` binaries while an arm runs.

43. **Lanes work in the persistent slot worktrees, not pi-subagents managed worktrees (2026-12-16).**
    A managed `worktree: true` tree is deleted on timeout cleanup; twice tonight a lane timed out and its
    tree was gone with only the auto-saved `worktree-diffs/` patch left. Dispatch with
    `cwd: /home/gary/dev/inferno/.agents/worktrees/slot-N` and no managed worktree; reset the slot to
    HEAD (`git -C <slot> reset --hard <HEAD> && git -C <slot> clean -fd`) and clear its caches (rule 42)
    before a new lane takes it. Commit green steps in the slot immediately — the slot survives the
    lane, but only committed work is cheap to carry.

44. **No incremental hill-climbing until a component is within ~10 % of its target — spend the GPU on swings (operator, 2026-12-16).**
    The failure this rule exists to stop: after the shape was set, four "kernel component" lanes each
    returned a byte-identical 1.03–1.06× bench win (a shared stride, a copy form, a batched load, a
    small-kernel rewrite) — hours of four-card GPU queue time — and the wall moved 3,968.8 → 3,938.7 ms
    (−0.8 %). Meanwhile the terms that *are* the gap (GDN's Q8_1 fold and serial solve, hyper's two
    activation reads, MoE's weight re-read) sat untouched, because each needs a KLD arm.
    * **Price before an arm.** Write the predicted wall change: `term_Σ × (1 − 1/ratio)` times the
      wall leverage (a cut on the max rank's band pays ≈ 1:1, any other rank ≈ 1/8 until it becomes
      the max). If it cannot plausibly move the wall by ≥ ~10 % of the remaining gap to the target
      (or < ~50 ms at this scale), it is a hill-climb and is not dispatched — however clean the
      1.05× bench looks.
    * **Hill-climbing is the endgame.** 1.03–1.06× per kernel, stride/pad tweaks, launch counts and
      tile knobs are right only once the component is within ~10 % of the target rate; then they
      close the last few percent. A component at 1.76× (GDN) needs a swing; one at 1.12× (PLE) may be
      hill-climbed.
    * **Swings are** a different algorithmic formulation (a blocked / tensor-core solve), a scale or
      weight-format change that deletes the dominant instruction (coarser block scales, fold-free),
      a precision budget spent per layer instead of globally, a different unit of decision, a
      mechanism the competitor's config cannot express. Each is priced *before* the build — term
      share × achievable ratio → predicted wall delta, plus its KLD cost against the measured margin
      — and is a KLD arm by default (rule 20).
    * **If no swing exists at a component, say so** in the ledger with the term accounting and stop;
      do not fill the gap with 1 % arms.
