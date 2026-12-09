# AUDIT — boundary quality, and the (subordinate) Zig/Rust question

Read-only audit, 2026-12-10. No GPU, no lock, no perfbench, no build, no code edit; one
file added. Every number is a count I took on this tree; claims I could not measure are
marked **NOT VERIFIED** with the command that would settle them. "Scaling" here means
*software architecture*, so boundary quality is part 1, measured by change coupling.

## 1.1 The instrument
`git log --name-only` over the last 500 commits: **156 touch code** (`core/src`, `host/src`,
`server/src`, `tools`), 344 touch only `.agents/`, `plan.md`, `THEORY.md`; last 200 → 74
code-touching, same ranking. **Top co-changing pairs** (count, and as a fraction of the *less*
frequently changed file — the fraction is the leak):

| n | ratio | pair |
|---:|---:|---|
| 35 | 64.8 % | `model/exec.zig` ↔ `model/loaded.zig` |
| 22 | **88.0 %** | `model/exec.zig` ↔ `model/state.zig` |
| 20 | 74.1 % | `mem/placement.zig` ↔ `model/loaded.zig` |
| 19 | 76.0 % | `model/loaded.zig` ↔ `model/state.zig` |
| 17 | 63.0 % | `mem/placement.zig` ↔ `model/exec.zig` |
| 15 | 60.0 % | `mem/placement.zig` ↔ `model/state.zig` |
| 14 | 77.8 % | `model/loaded.zig` ↔ `weights/shard.zig` |
| 10 | 50.0 % | `model/exec.zig` ↔ `host/src/config.rs` |

Two pairs sit at 100 % *correctly* and are the metric's control: `gemv.cu ↔ gemv.zig` (kernel
+ wrapper) and `abi/generated.zig ↔ abi_generated.rs` (generated + consumer). The finding is
that `exec + loaded + placement + state + shard` form a **closed clique**: all ten pairs among
those five appear, at 45–88 %. Walk, assembly, policy and carve do not change independently.
Most-changed: `exec.zig` 68, `loaded.zig` 54, `placement.zig` 27, `state.zig` 25, `config.rs` 20.

## 1.2 Cost of five named conceptual changes (union of files touched per change)

| change | commits | source files | core | host | tests | tools |
|---|---:|---:|---:|---:|---:|---:|
| (a) adding `DenseMode.layer_split` | 19 | **17** | 12 | 5 | 4 | 6 |
| (b) the hot/pool split rule | 13 | 12 | 9 | 3 | 4 | 0 |
| (c) the micro-batch arena | 14 | 13 | 10 | 3 | 3 | 2 |
| (d) the hop ring | 10 | 13 | 9 | 4 | 1 | 2 |
| (e) the embedding-staging fix | 1 (`9ebe28f`) | **2** | 2 | 0 | 1 | 1 |

(a)–(d) touch 12–17 files across 4–6 modules; (e), a correctness fix to one invariant,
touched 2. **Adding policy costs 13 files; fixing a byte-ownership bug costs 2.**
The exception proves it: the rule commit for (b), `9d76cce`, is **2 files** — `placement.zig`
(policy) and `shard.zig` (its caller).

## 1.3 Fan-in / fan-out and public surface
`@import` edges over `core/src/**/*.zig`, aliases resolved file-to-file:

| file | lines | pub fns+consts | cited from outside | fan-in | fan-out |
|---|---:|---:|---:|---:|---:|
| `model/exec.zig` | 10,799 | 39 | 24 | 6 | **23** |
| `model/loaded.zig` | 12,271 | 35 | 17 | 4 | **24** |
| `model/multi.zig` | 6,576 | 59 | 11 | **1** | 9 |
| `mem/placement.zig` | 3,633 | **104** | 58 | **12** | 5 |

The two largest files have the widest fan-outs (23 and 24 of 81 files) and between them
import every module, `ref/` (the fp32 oracle) included. `multi.zig` is the mirror: fan-in
1, 48 of 59 public symbols never cited outside, 694 lines of a **second forward**
(`multi.Forward`, 4021–4714) whose only caller is its own test (6420). Tarjan finds one
file-level cycle, `forward_arena.zig ↔ placement.zig`; module level is no DAG either
(`mem → kernels` 7, `kernels → model` 1, `weights → mem` 4, `mem → weights` 2,
`kernels → ref` **25**, `model → ref` 18). Those `ref` edges are source-layering, not
runtime cost (Zig's lazy analysis), but "kernel wrapper" and "test oracle" are not
separated: 419 test blocks / 17,169 lines (14.7 % of `core/src`) sit inline in production
files. The clean boundary is the C ABI: 46 `pub export fn` (`loaded.zig` 26, `load_api`
11, `load_session` 8, `fp8_verify` 1), two generated offset tables that assert each other,
and `host/tests/abi_conformance.rs` — narrow, total, tested. The model to copy, once the 16
probes below move out.

## 1.4 One owner per axis of change?
| axis | owner | **second owner** (file:line) | verdict |
|---|---|---|---|
| arena sizing | `forward_arena.plan/perToken` | none: `placement:806` delegates, `state:659` asserts the carve equals it | **singular** |
| hop ring | `placement.hopRingBytes` (1435) | none; readers `state:858`, `shard:1963` | **singular** |
| hot slab policy | `placement.policyHotSlabs` (1638) | `loaded:4001-4073` sets the *pool* count from a second `free_bytes()`, bounded by `shard.workspace_bytes` (4062) | **split**: plan-time vs init-time; open I-043 |
| per-layer state bytes | `placement.layerStateBytesFor` (1374) / `kvBytesPerLayerToken` (449) | `state.cacheBytes` (293) — 2nd formula, joined only by a runtime assert (`state:659`) | two formulas, guarded |
| slab addressing + count | `loaded.tierAddress` (4265), `placement.expertSlabsPerRankFor` (1496) | **`multi.slabId` (183, 3897)** — `layer*per_rank+local` vs `local_layer*owners+expert`; and `loaded:3949` `range.count * owners` | **two numberings** = defect 2 |
| kernel-variant selection | `exec.zig`: 13 `getenv`, 26 `*Enabled` predicates | **`host/src/config.rs` `FOREIGN_VARIABLES`, 45 entries**, 10 naming `core/model/exec.zig` | **split across languages** |
| collective / hop | `collective.zig` (956) | `exec.zig` `Stage`/`attachStage`/`awaitHandoffRoom`/`sendResidual` (1540–1671, ~2900–3150) | **split** |

31 distinct `INFERNO_*` variables exist, and Rust keeps a hand-maintained table of which
**Zig file owns each** (45 entries) because the server refuses unknown keys. That is the
whole `exec.zig ↔ config.rs` 50 % co-change: a new kernel variant is an edit in Zig *and*
in a Rust file that exists only to know the variable is not Rust's.

## 1.5 Cohesion inside the two god-modules
`model/exec.zig`: `pub const Model` = **1673–10516, 8,844 lines, 156 methods**, six
responsibilities with obvious seams — weight assembly and device views (`initLoaded`,
`project`, `widen*`; types 245–1180) 1673–2000/2300–3700 → `WeightBinder` (half-exists as
`loaded.Binder`, 9068–9476); the walk (`forward`, `forwardSlice`, `runLoadedLayer`)
3300–4400 → `Walk`; the collective and stage hop (`Stage`, `awaitHandoffRoom`,
`sendResidual`) 1454–1671/2900–3150 → already a file, `collective.zig`; MoE dispatch and
the variant ladder (`moeRoutedStaged`, `routedExpertSlabInt8`, 13 `*Enabled`) 4400–6540 →
`Variant` resolved once at load; block kernels (`attentionBlock`, `attend*`, `gdnBlock*`,
`runPle*`, `hyperMix*`) 6989–8760 → one file per block; diagnostics (`RouteStats`,
`printRoute*`, `diagnoseReproducibility`) 49–220/10517–10600 → `Audit`.

`model/loaded.zig`: `pub const Model` = **1946–9044, 7,099 lines, 100 methods**, plus
`Binder` (408) and 26 `pub export fn` at 10839–11720. Four parts: assembly and widening
(`open`, `bind`, `widen*`, `dequant*`, `assembleSlab*`; 2063–4600, 6354–6486, ~30 fn); the
tier (`openTier`, `arenaSlabPair`, `fillTierSlab`; 3879–4589, 6247–6340, ~10 fn); forward
driving and the sequence lifecycle (`runForwardLoaded`, `runPhases`, `runHead`,
`runMoeRouted`, `openSequence`, `stepSequence`; 3440–3879, 5604–6247, ~15 fn); and the
**measurement/oracle harness (`measure*`, `*Oracle*`, `probeLayer`, `dotRows`; 6599–9044
— 30 fn, ~2,445 lines).** That last part is the largest missing boundary in the tree: **a
third of the loader is a test harness for the fp32 reference inside the production type.**
It explains the 93 non-test `ref/*` references and **16 of the 26 `loaded.zig` exports
being per-block probes** (`layer_probe`, `measure_attention`, `run_phases`, `cold_slab`,
`tier_slab`, …): the engine's public surface and the experimenter's are one surface.

## 1.6 Contract quality at the four boundaries
| boundary | verdict | evidence |
|---|---|---|
| arena ↔ placement | **narrow and total** | `placement:806` re-exports `forward_arena.plan().total` rather than re-summing; `state:659` asserts the carve spends exactly `stateBytesPerRankFor(...)` |
| tier ↔ walk | **leaks** | `loaded:3968-3977` recovers the hot region by *subtracting* `hot_slab_count * stride` from a load-report offset, then translates numbering at admission (`arenaSlabPair`, 4234) — two numbers agreeing by coincidence, commented as such at 3942 and `placement:1494` (`12×512 == 48×128`) |
| kernels ↔ model | **leaks upward** | `gemm.zig:1974,1980` hold `2_764_800`/`2_768_896` as literals beside a comment saying the tier owns them; `forward_arena.zig` imports `kernels/{moe,gemv,ple,attention}.zig` to size buffers |
| host ↔ core | **narrow and tested** | `pipeline.rs:11-13` keeps "no size is re-derived here"; `abi_conformance` + `load_conformance` pin it |

## 1.7 Where the two defects lived, and the boundary that was missing
**Defect 1 — 80 MiB embedding upload over a 1 MiB pinned window** (`9ebe28f`; two runs
differing in 247,194 of 248,320 logits). The missing boundary is a **type**:
`hw/cuda_context.zig:178`'s `PinnedHostBuffer` exposes `slice() []u8` and `copy_h_to_d`
(66 sites) is `cuMemcpyHtoDAsync`, so any borrower may rewrite the window while the DMA
reads it — the borrow ends at the call. The wait was per-loop memory in
`state.uploadRawAt`/`uploadF32`; `downloadRawAt` always had it. **Nine files** reach into a
window (17 sites in `state.zig`, 7 `shard.zig`, 5 `load_session.zig`, 4 `ple.zig`, one each in
`loaded`, `gdn`, `elementwise`, `epochs`, `buffer`). Contract: **`StagingWindow.upload(src,
dst)`** owning loop + wait + copy accounting, `slice()` private — plan.md §7d rule 1,
expressible in Zig today.

**Defect 2 — hot set admitted with the shard's numbering** (`43953a5`, 1 file, +48 lines;
ranks multiplying another expert's weights, max |d| 9.5). Also a missing **type**:
`multi.slabId` and `loaded.tierAddress` both return `u32` for two bijections of the same
6,144 slabs, and nothing in any language tells them apart. Contract: `SlabAddress` vs
`ShardSlabId` as distinct single-field types with one conversion. Neither defect was a
memory-safety bug; both were **two owners of one meaning** — which is why the borrow
checker cannot see either.

## 1.8 Mode composition matrix (a boundary question, kept)
Four `DenseMode` variants and **97 production references** to a variant name across 6
files (`layer_split` 37, `tensor_parallel` 29, `expert_parallel` 18, `replica` 13) against
**3** uses of the abstraction meant to collapse them (`denseReplicated`, `placement:239`,
called twice in `shard.zig`). A mode ladder that works by special cases, quantified.

| cell | evidence | in `tools/gate.sh`? |
|---|---|---|
| replica, m=1, depth 1, policy hot | `real_layers`, `real_head_bands`, `load_conformance` | **yes** (`RUN`) |
| replica, m=4 micro-batch | `real_micro_batch` | no (`NAMED_SKIP`) |
| tensor_parallel | `real_tp4_dense`, `real_decode` | no |
| expert_parallel | `real_ep` | no |
| layer_split, depth 1 | `real_layer_split` | no |
| layer_split, depth **2–4** | none end-to-end; `placement:2463` checks bytes only | **no test exists** |
| `INFERNO_HOT_SLABS` override | `real_pool_split` | **invisible to the gate** |
| arena alias packer | `real_alias` | **invisible to the gate** |

3 of 18 host test files run in the gate. `real_pool_split` and `real_alias` gate themselves
on `INFERNO_SHARD_LOAD=1` but carry no `shard_load_enabled` marker, and
`real_checkpoint_gate.py`'s `discover()` requires both strings — so they are in neither `RUN`
nor `NAMED_SKIP`. Discovery is string-sniffing; 2/18 files fall through it.

## 1.9 Sizing duplication: every copy, by formula
- **No copy** (three formulas that got it right): arena bytes =
  `forward_arena.plan().total` (752), with `placement:806` and `state:659`
  delegating/asserting; hop ring = `hopRingBytes` (1435); hot slab count =
  `policyHotSlabs` (1638).
- **copies**: expert slab bytes `placement.expertSlabBytes` (124) vs
  `kernels/gemm.zig:1974,1980` literals and `placement:2209` (test); per-layer state/KV
  `layerStateBytesFor` (1374) vs `state.cacheBytes` (293); slab count per rank
  `expertSlabsPerRankFor` (1496) vs `loaded:3949`; **slab address** `tierAddress` (4265)
  vs `multi.slabId` (183, 3897) — a different bijection; expert counts
  `experts_total`/`experts_per_rank` vs `loaded:328` `layer_expert_count = 512` and
  `331` `hot_experts_per_layer = 128`.
- **not in the plan at all**: pool slot count (`loaded:4001-4073`); and **literal, not
  derived**: `even_ranges`/`balanced_ranges` (1273–1287), for 4 ranks.

**Hard-coded dimensionality, demoted to supporting evidence.** `rank_count = 4` is a
comptime const used **410 times**, including every `[rank_count]` array type
(`placement:1273,1281,1307,1944,1960,2063`): a 2- or 8-card box is a recompile plus a
hand-written range table. `layer_count = 48` appears at `placement:57` and again at
`kernels/moe.zig:4351`, with five `assert(… == 48)` in `loaded.zig` (4431, 6359, 8480,
9613, 11824). A 24-dim geometry literal (`checkpointGeometry`, `forward_arena:896-920`)
duplicates `Geometry.fromConfig` (391) and is reconciled **only by a test**
(`loaded:12057`) — a run cannot catch the drift. `multi.pinned_slabs_max = 24_000` (444)
caps pinned DRAM at 66 GB inside a model module. Production non-comment literal counts:
`48`×31 (15 are ABI offsets), `512`×29, `128`×65, `640`×12, `2560`×19, `6144`×5,
`262144`×2, `480`×**0** — the hot-slab literal was retired into `policyHotSlabs`, the one
such constant this tree deleted.

## 1.10 The boundary verdict, one paragraph
**The language is not the problem; the module boundaries are.** Six axes have two owners
(pool sizing, slab addressing, per-layer state bytes, kernel-variant selection, the hop,
the mode ladder) and the five files carrying them change together in 45–88 % of their
commits. Last night's defects were not memory-unsafety — a DMA reading a window whose
borrow had ended, and two `u32` bijections over one arena — both unstatable as a type
today because one scalar carries two meanings across a boundary. The boundaries that *are*
narrow, total and tested (the 46-export C ABI, delegating arena sizing, the single hot-slab
policy) prove the codebase can do it. **Single largest structural risk: `exec.zig`'s
8,844-line `Model` owns six responsibilities and imports every module, so a change to any one
re-opens the other five — 68 commits on one file, 35 joint with the loader.** Second:
`loaded.zig`'s 2,445-line oracle harness inside the production type, which is why 16 of its 26
exports are probes.

## 2. The Rust question, subordinate
**(a) Ownership types over the byte-moving sites.** 138 async-copy call sites (h→d 66,
d→h 37, d→d 23, peer 12), 597 raw-cast occurrences in `kernels/`. Rust would **not** have
caught defect 1: `copy_h_to_d(&dst, &self.staging)` takes a shared borrow that ends at the
call, and what the DMA does next is outside every ownership model — identical in Zig. The
fix is a `StagingWindow` type owning loop + wait, equally writable in Zig. Rust's real win
is `Send`/`Sync` across the rank threads and the host↔core dataflow — already Rust.
`unsafe` would swallow the rest: driver handles, `mmap`'d page tables, intrusive LRU and
coalesced staging are plan.md §8.0's stated reason, and 128 casts in `hw/` confirm it: that
mass relocates into `Pin`, index-slabs and `unsafe impl Send`.

**(b) Zig value that would be lost.** `kernels/*.zig` is 36,939 lines of launch bindings
and shape validation over 12,966 of CUDA, generated from the cubin descriptor via comptime;
the typed-buffer/epoch discipline (`hw/epochs.zig`, 977 lines) is comptime reflection over
buffer structs; the ABI offset table is comptime-derived and cross-checked against Rust. A
rewrite re-earns all three in macros or bindgen: **~47,000 Zig lines and 419 test blocks
(17,169 lines) to port, removing no named defect.**

**(c) Per-module verdict — rewrite only where a defect is named.**
| module | lines | verdict | defect removed | cost |
|---|---:|---|---|---:|
| `kernels/*` + `.cu`, `hw/*` | 45,501 + 12,966 | **keep** — `hw/*` *is* the unsafe-containment boundary | none named | ~50k lines |
| `mem/placement.zig` | 3,633 | **keep the language, extract the policy** | 48/4/512 constants make a second model a source edit | ~400 lines |
| `model/state.zig` | 1,803 | **keep + add `StagingWindow`** | defect 1 | ~150 lines |
| `model/loaded.zig` | 12,271 | **extract, don't rewrite**: oracle harness out (2,445 lines) | product/measurement surface conflation | ~2 nights |
| `model/exec.zig` | 10,799 | **extract, don't rewrite**: variant ladder out | kernel selection has no owner | ~2 nights |
| `model/multi.zig` | 6,576 | **delete the second forward** (694 lines, fan-in 1) | test double in a production module | ~1 night |

**Rewrite-now: none.** The honest answer is "the language is not the problem, the module
boundaries are" — evidence in 1.1–1.7, not opinion.

## 3. Ranked by cost to keep vs cost to fix
| # | finding | cost to keep | cost to fix |
|---:|---|---|---|
| 1 | two slab numberings: `multi.slabId` vs `loaded.tierAddress` | the `43953a5` class recurs silently with wrong weights (max \|d\| 9.5) | two newtypes + one conversion, ~120 lines, 2 files |
| 2 | the staging window has no owner | nondeterminism that invalidated every 16,384-token wall and KLD measured | `StagingWindow`, ~150 lines, 3–6 call sites |
| 3 | kernel-variant selection: 13 env predicates in the walk, mirrored by a 45-entry Rust table | 26 `*Enabled` hot-path branches, 50 % co-change with `config.rs` | one `Variant` resolved at load, ~300 lines |
| 4 | pool sizing from a second `free_bytes()` at init (I-043, open) | a probabilistic guard on the load path | the plan carries the pool term, ~80 lines |
| 5 | 2,445 lines of oracle harness in `loaded.Model`; 16 of its 26 exports are probes | the product surface cannot be described without the measurement surface | move to `model/measure.zig`, ~2 nights |
| 6 | the five-file clique | 12–17 files per policy change | incremental, one seam per night, starting with the variant ladder and the hop |
| 7 | mode ladder, 97 references / 3 abstraction uses | ~12 files per new mode | as modes are added, not before |

**NOT VERIFIED:** `zig build test` and `tools/gate.sh` were not run (a sibling lane holds the
GPUs). Co-change counts are git-history facts; the "in gate" column is read from
`real_checkpoint_gate.py`'s own tables, not from a run. To confirm the two undiscovered files:
`python3 -c "import tools.real_checkpoint_gate as g; print(g.discover())"` — pure string
scanning, no device touched.
