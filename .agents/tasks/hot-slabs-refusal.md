# `INFERNO_HOT_SLABS` above the route ceiling is now a refusal

Lane, 2026-12-10, on `main` at `3598a3e`. Task: the knob was recorded as *"any hot-set
override above 480 starves the pool and aborts at teardown in `exec.Model.release`"*
(`.agents/tasks/residency-distribution.md` §2 and §6.1, reproduced there at 600 and 1,235).
Make it refuse at validation or fix the release path.

## 1. The abort does not reproduce on this tree

Two arms, one engine process each, all under `tools/gpu-lock.sh`, `INFERNO_SHARD_LOAD=1`,
real checkpoint:

| arm | shape | outcome |
|---|---|---|
| `INFERNO_HOT_SLABS=600` | chunk 1,024, **replica**, one card | fails **before the plan**: `prepare-failed: cannot open a device session: an index was past the end` |
| `INFERNO_HOT_SLABS=600` | chunk 16,384, walk 2,048, **four-card layer split** | **completes**: rank 0/1/2/3 forwards 5,537.4 / 6,232.7 / 7,021.0 / 7,701.4 ms, `forward: median 7,738.307 ms`, exit 0, **no teardown abort** |
| `INFERNO_HOT_SLABS=1,235` | same | **completes**: rank 2 forward 16,322.4 ms, `forward: median` reached, exit 2 because the run was **voided by the load-average fingerprint** (2.430 -> 1.680, this lane's own builds settling) - not an abort |

So the crash the note records is not there at `3598a3e`: whatever produced it was either fixed
by a later commit on this path (`exec`/`loaded`'s release is unchanged here, so more likely the
tier or the plan) or the arm's exact tree differed. **Diagnosing `exec.Model.release` from a
non-reproducing symptom would be invention, so this lane took the other branch of the brief:
the knob refuses.**

The *starvation* the same note attributes to the knob reproduces exactly, which is what makes
the refusal a measurement and not a preference: at 1,235, rank 2 pays **25,940 cold fetches a
forward** with its MoE lap at **12,457.9 ms** of a **16,322.4 ms** forward, against
**2,753 fetches at 600** and **2,748 at the ceiling** - a 9.4x thrash for a hot set 2.6x wider
than the route that reads it.

## 2. The refusal

`weights/shard.zig`:

* `ShardError.HotSlabOverrideAboveRoute`, and `ShardError.HotSlabOverrideInvalid` moved into the
  same error set beside it (it was an inferred error until now, which made one knob's two
  refusals live in two different places).
* `hotRequestAboveRoute(request)` - the rule, pure and testable: an `.exact` count above
  `placement.hot_slab_preferred` (one token's route, **480 slabs**, `top_k 10 x 48 layers`,
  independent of the deployment) is above the ceiling; `.preferred` and `.auto` never are.
  That is the same ceiling `policyHotSlabs` already clamps the *policy* to, so a refusal here
  costs no arm the plan would have run differently.
* `plan()` refuses with the number, the ceiling and the way out printed:

```
shard plan: INFERNO_HOT_SLABS=600 is above the hot set's ceiling, one token's route of 480
slabs (top_k 10 x 48 layers); every slab above it comes out of the fetch pool. Sweep
downward, or use INFERNO_HOT_POLICY=demand to pin the set the router actually reads
forward: outcome=Failed code=prepare-failed: the checkpoint load failed: the core refused the plan
```

and the ceiling itself still runs: `INFERNO_HOT_SLABS=480`, chunk 1,024 layer split, **1,137.484
ms** (p10/p90 1,137.194/1,138.397) against 1,137.669 ms for the 600 arm that used to be
accepted - i.e. the twenty slabs the refusal takes away were worth nothing.

Test: `weights/shard.zig`, *"a hot set above one token's route is refused, not clamped"* -
unset / `0` / 1 / 480 pass, 481 / 600 / 1,235 refuse, and the ceiling is pinned at 480 so a
change to `top_k` or `layer_count` cannot silently move the rule. It lives in the
`gpu-support` shard (`zig build test-gpu-support`, exit 0).

## 3. Open

1. **The replica shape fails earlier than the plan at any override I tried**, with
   `cannot open a device session: an index was past the end` (600, chunk 1,024, one card). That
   is a *different* defect, it is not the teardown abort, and it is untouched here - but it is
   the same message the `INFERNO_EXPERT_MMA=q8` rung died with (`experiment-0-mma-family-rate.md`
   §"`q8` is broken on this tree"), so it may be one bug with two triggers, and it is worth
   naming before the next lane touches the tier.
2. A plan refusal's ledger `void_reason` is the generic `the core refused the plan`; the reason
   is on stderr only. Every plan refusal shares that wrapper (`INFERNO_HOT_POLICY`,
   `INFERNO_CHUNK_TOKENS`), so this is consistent rather than new, but a refusal an operator
   cannot find in the ledger is worth a follow-up.
3. `tools/kld-t-sweep.sh` was already modified in the working tree when this lane started
   (`INFERNO_SHARD_LOAD=1`) and is left untouched and uncommitted.
