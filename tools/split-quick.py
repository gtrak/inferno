#!/usr/bin/env python3
"""Determine the four-way layer split from ONE forward's per-layer table.

The split is an upfront, static decision with an override
(`INFERNO_SPLIT_RANGES=a,b,c` -> rank 0 `[0,a)`, rank 1 `[a,b)`, rank 2 `[b,c)`,
rank 3 `[c,48)`). It was being *found* by sweeping 6-sample wall arms at ~10
minutes each, and the sweep repeated itself: the per-layer table one forward
already prints is a re-summation of everything a split changes.

This tool reads one `longwall` log (or a one-sample recording, see USAGE) and
prices all C(47,3) = 16,215 contiguous splits of the 48 layers onto the four
cards. It does not run anything.

WHAT ONE FORWARD PRINTS, AND WHICH COLUMN IS WHICH
--------------------------------------------------
    layer cost rank=0 layer=3 kind=indexed_attention tokens=16384 slices=8 \
        total_ms=277.36 moe_ms=48.09 ... experts=69/512

  * `total_ms` -- the layer's device time over the whole forward (all slices).
    Placement-invariant: a layer costs what it costs wherever it runs, so a
    candidate split is a re-summation of the same 48 numbers.
  * `experts=NNN/512` -- the layer's **distinct routed experts over the whole
    forward**, the router popcount `TierProvider.routed_count` accumulates once
    per (layer, expert) (`core/src/model/loaded.zig`). It is *not* the per-slice
    set; see the ratio section.
  * `tier rank=R: ... (H of S selections) ... resident 480 hot + P pool` --
    S is the rank's selections over the forward, i.e. distinct (layer, expert)
    pairs summed over the N slices, and P is the fetch pool this rank got.
  * `loaded: fetch pool sees X B plannable beside the arena` and `loaded: split:
    ... the pool asks for P slabs` -- the bytes the pool was sized from, and the
    slabs the driver handed back.
  * `layer cost rank=R total: ... embed_or_receive_ms=..., of which hop_ms=...,
    head_ms=..., wall_ms=...` -- the rank's per-layer sum, its embed (rank 0),
    its head (rank 3) and the forward's own elapsed time.

THE MODEL
---------
1. Wall, the pipeline's makespan (`AGENTS.md` rule 38):

       wall(split) = sum(W)/N + (N-1)/N * max(W) + residual

   `W_r` is rank r's layers' `total_ms` summed, plus rank 0's embed marginal
   (`embed_or_receive_ms - hop_ms`: the hop is idle) and rank 3's head. `N` is
   the slices = chunk / walk. `residual` is **measured on this log** -- the log's
   own wall minus the same expression on the log's own split -- so the constant
   terms the per-layer table does not carry (init, the last hop, the sampler
   tail) are accounted rather than fitted. On the walk-2,048 control it is
   +236.9 ms.

   **What the model does not have is a cold-fetch term.** A split that does not
   fit its pool is *flagged* below, not priced: the 12/12/12/12 arm paid
   +242.2 % of wall for 93.6 GB of fetch and 6.4 s of exposed time, and nothing
   in a warm forward's per-layer table predicts that. A cold split's wall here
   is its *warm* price, i.e. a lower bound that will not be paid.

   **And its resolution is about 4 %, measured rather than assumed**: a layer's
   `total_ms` is not fully placement-invariant (RESOLUTION below), so this model
   resolves a *class* of splits and not a tie inside one. The cliff term in 2. is
   the part that is not approximate.

2. Residency, the cliff. A rank is warm while one slice's distinct selections
   fit `pool + hot`; it is cold when they do not, and the cost is not
   proportional -- measured bracket on this box: **0.85 warm** (135 fetches,
   0.2 ms exposed) and **0.999 cold** (33,845 fetches, 6.41 s exposed), with
   0.92 warm / 0.98 cold at walk 4,096, so the threshold is ~0.95.

   The numerator is the per-*slice* set, and the per-layer column above is the
   per-*forward* union, so it has to be converted. The conversion is measured on
   this log, per rank: k = (S/N) / sum of the rank's `experts=`. It is not a
   constant -- narrow head bands keep ~0.90 of their union in one slice, wide
   tail bands ~0.77 -- and nothing in one forward resolves it per layer. So the
   ratio is reported as an **interval** `[k_min, k_max] * sum(distinct) /
   (pool + hot)` with k taken from this log's four ranks, and the cliff verdict
   is read off the high end. A ratio predicted between 0.85 and 0.95 is
   `marginal`: one arm decides it, and nothing else does.

3. Pool, how the pool moves when layers move. A rank's pool is what the card
   has left beside the weights and the state carve, so it is a function of the
   layer multiset through two counts only (`n_linear`, `n_indexed`):

       plannable(r) = base_r - n_linear * PLANNABLE_LINEAR - n_indexed * PLANNABLE_INDEXED
       pool(r)      = (plannable(r) - POOL_MAPPING_RESERVE) / SLAB_BYTES

   `base_r` is measured from this log's own `fetch pool sees` line, so a
   candidate split is priced as a *delta* from the shape that was actually run.
   PLANNABLE_LINEAR and PLANNABLE_INDEXED are per-layer byte constants -- one
   linear layer's weights plus its GDN recurrent state; one indexed layer's
   weights plus its indexer state plus its KV cache at the plan's context. They
   are *checked* against this log on every run: the two interior ranks carry no
   card extras, so with the right constants their implied bases agree exactly,
   and the tool prints that spread (0 B on the walk-2,048 control). A spread
   wider than a slab means the weights moved (a re-quantisation, a new tensor)
   and the constants below are stale -- the run says so instead of quietly
   pricing a pool that does not exist.

USAGE
-----
    # price every split from a log that already exists
    tools/split-quick.py /tmp/longwall-split2048-ctl.log

    # record one forward at the current shape (one sample is enough; ~1-2 min)
    WALL_SAMPLES=1 WALL_WARMUP=1 timeout 1200 tools/gpu-lock.sh \
        tools/longwall.sh splitscan INFERNO_LAYER_COST=1 \
        INFERNO_MICRO_BATCH=2048 INFERNO_SPLIT_RANGES=balanced
    tools/split-quick.py /tmp/longwall-splitscan.log

    # check the model against arms that were actually measured, and get the
    # model's empirical resolution
    tools/split-quick.py /tmp/longwall-split2048-ctl.log \
        --validate /tmp/longwall-split2048-14-26-36.log \
                   /tmp/longwall-split2048-12-24-36.log \
                   /tmp/longwall-split2048-13-26-36d.log

The split is a decision for decision authority: this prints the candidates, it
does not flip a default. `default_split_ranges` stays `.balanced`
(`core/src/mem/placement.zig`) until someone says otherwise.

RESOLUTION (measured 2026-12-15, walk 2,048, core stamp `6afb4abbaba8b78a`)
---------------------------------------------------------------------------
The wall term was checked against the three arms that have a reported wall,
priced from the control log alone: 14/12/10/12 at 4,194.5 against a measured
4,197.752 (-0.08 %), 13/13/10/12 at 4,032.2 against a measured 4,203.037
(**+4.24 %**), and 12/12/12/12 flagged cold, which is what it paid +242 % for.
The per-layer re-summation cannot see two effects a *different* split creates,
both measured on the 13/13/10/12 arm:

  * **a downstream rank's layers cost more when its band changes shape**: on
    that arm the layers that stayed on ranks 1-3 cost +13 to +17 ms/layer more
    than the identical layers cost in the control, while rank 0 - no queue
    ahead of it - moved by -0.3 ms/layer. Net +234.9 ms of sum, +29.4 of wall.
  * **the widest band moved off rank 0**: the model put the maximum on rank 0 at
    2,817 ms; the arm's was **rank 1** at 2,885.8. +68.7 ms of max, +60.1 of wall.
  * and the residual grew +81.5 ms, because the first stage got shallower while
    the last stage's forward went 4,174.9 -> 4,183.4 ms.

14/12/10/12, whose widest band stays on rank 0, is the contrast: +142.9 ms of sum
(+17.9 of wall), a max 26.4 ms low (-23.1) and a residual 8.4 ms high, which is
why it lands 0.08 % out. So the error tracks whether the widest band sits on the
first stage, and **two candidates within ~4 % of each other are not separated by
this model**; one arm decides a tie. Two forwards - a control and one arm - would
let the downstream tax be measured per rank and would take the resolution to
about 1 %; one forward cannot, because it holds every layer on exactly one rank.
"""
import argparse
import itertools
import re
import statistics
import sys

# One linear layer's plannable bytes: its dense weights (fp8) plus its
# GatedDeltaNet recurrent state, `placement.gdnLayerStateBytes()`. One indexed
# layer's: its weights, its indexer keys at 262,144 context
# (`attentionLayerIndexerBytes`) and one 512 MiB KV cache
# (`attentionLayerKvBytes`). Weight bytes are the fp8 dense path's; the state
# and KV halves are read straight off the code. Derived from the walk-2,048 arms
# of 2026-12-15 (a card's same-indexed-count comparison fixes the linear term,
# and the two interior ranks' difference fixes the sum) and re-checked on every
# run against the log's own four `fetch pool sees` lines.
PLANNABLE_LINEAR = 102_760_448
PLANNABLE_INDEXED = 715_128_832

# `placement.pool_mapping_reserve_bytes`: what the tier's page mapping needs
# after the pool is sized, refused out of the pool's bytes.
POOL_MAPPING_RESERVE = 2 << 20

# One fetch-pool slab (`placement.hopRingBytes` names the same number).
SLAB_BYTES = 2_768_896

# Where the cliff is, and why: measured warm at 0.85 (135 fetches, 0.2 ms
# exposed) and cold at 0.999 (33,845 fetches, 6.41 s exposed) on this box at
# walk 2,048; 0.92 warm / 0.98 cold at walk 4,096. Nothing between has been
# seen, and the failure is the set not fitting, not a proportional cost.
COLD_RATIO = 0.95
MARGINAL_RATIO = 0.90

LAYER_COUNT = 48
RANKS = 4
KINDS = ("linear_attention", "indexed_attention")

OWN_LINE = re.compile(r"loaded: rank (\d) owns layers \[(\d+), (\d+)\)")
RANGES_LINE = re.compile(r"shard plan: layer ranges (\w+): (\d+)/(\d+)/(\d+)/(\d+) layers by rank")
TIER_LINE = re.compile(
    r"loaded: tier addresses (\d+) = (\d+) layers x 512 experts \(layers \[(\d+), (\d+)\)\), "
    r"hot (\d+) in the arena, cold (\d+) from the mapping, pool (\d+) slots"
)
POOL_ASK_LINE = re.compile(r"loaded: split: (\d+) B plannable beside the arena, .*the pool asks for (\d+) slabs")
SELECTIONS_LINE = re.compile(
    r"tier rank=(\d): hit=([\d.]+) % \((\d+) of (\d+) selections\).*?resident (\d+) hot \+ (\d+) pool"
)
ROW_LINE = re.compile(
    r"layer cost rank=(\d) layer=(\d+) kind=(\w+) tokens=(\d+) slices=(\d+) total_ms=([\d.]+) "
    r".*experts=(\d+)/512"
)
FOOTER_LINE = re.compile(
    r"layer cost rank=(\d) total: layers=(\d+) slices=(\d+) layer_ms=([\d.]+) .*"
    r"embed_or_receive_ms=([\d.]+), of which hop_ms=([\d.]+), head_ms=([\d.]+), "
    r"unattributed_ms=([\d.]+), wall_ms=([\d.]+)"
)
MEDIAN_LINE = re.compile(r"forward: median ([\d.]+) ms, p10 ([\d.]+) ms, p90 ([\d.]+) ms over (\d+) samples")
HEADER_CHUNK = re.compile(r"=== chunk (\d+), context (\d+)")
ARENA_LINE = re.compile(r"loaded: forward arena: \d+ B at a (\d+)-token walk of a (\d+)-token chunk")


class Recording:
    """One log's forward: the shape, the 48 layer rows, and the four ranks."""

    def __init__(self):
        self.path = ""
        self.chunk = 0
        self.context = 0
        self.walk = 0
        self.slices = 0
        self.tokens = 0
        self.split_name = "?"
        self.counts = []
        self.wall = None
        self.samples = 0
        self.rows = {}  # layer -> (kind, total_ms, distinct experts)
        self.own = {}  # rank -> (first, end)
        self.selections = {}  # rank -> (selections over the forward, hot, pool)
        self.plannable = {}  # rank -> bytes the pool was sized from
        self.pool_slabs = {}  # rank -> slabs the driver handed back
        self.footers = {}  # rank -> (layer_ms, embed, hop, head)
        self.pool_by_band = {}  # band first layer -> the pool that band's rank got
        self.rows_all = {}  # (tokens, slices) -> {layer: [(rank, kind, total_ms, experts)]}
        self.footers_all = {}  # slices -> {rank: [(layer_ms, embed, hop, head)]}

    def timed_shape(self):
        """The forward the tool prices: the widest chunk the log sampled, and
        the deepest slice of it. The warm-ups of `longwall.sh` run at the
        smaller prefix chunk, so `tokens` picks the timed one."""
        shapes = [s for s in self.rows_all if len(self.rows_all[s]) == LAYER_COUNT]
        if not shapes:
            raise SystemExit(f"{self.path}: no forward printed all {LAYER_COUNT} layer rows")
        return max(shapes, key=lambda s: (s[0], s[1]))


def parse(path, require_wall=True):
    """One log's forward: the shape, the 48 layer rows and the four ranks.

    An arm voided on load average has no median, but its layer rows, pools and
    selections are still there - so a voided arm's *ratios* can be checked even
    though its wall was never reported. `require_wall` draws that line.
    """
    rec = Recording()
    rec.path = path
    last_rank = 0
    median = None
    with open(path, errors="replace") as handle:
        for line in handle:
            match = HEADER_CHUNK.search(line)
            if match:
                rec.chunk = int(match.group(1))
                rec.context = int(match.group(2))
                continue
            match = ARENA_LINE.search(line)
            if match and not rec.walk:
                rec.walk = int(match.group(1))
                continue
            match = RANGES_LINE.search(line)
            if match:
                rec.split_name = match.group(1)
                rec.counts = [int(match.group(i)) for i in range(2, 6)]
                continue
            match = OWN_LINE.search(line)
            if match:
                last_rank = int(match.group(1))
                rec.own[last_rank] = (int(match.group(2)), int(match.group(3)))
                continue
            match = ROW_LINE.search(line)
            if match:
                rank = int(match.group(1))
                shape = (int(match.group(4)), int(match.group(5)))
                layer = int(match.group(2))
                value = (rank, match.group(3), float(match.group(6)), int(match.group(7)))
                rec.rows_all.setdefault(shape, {}).setdefault(layer, []).append(value)
                continue
            match = FOOTER_LINE.search(line)
            if match:
                # Keyed by slice count only: the footer prints no token count,
                # and the slices are what the pipeline stage is divided into.
                rec.footers_all.setdefault(int(match.group(3)), {}).setdefault(
                    int(match.group(1)), []
                ).append(
                    (
                        float(match.group(4)),
                        float(match.group(5)),
                        float(match.group(6)),
                        float(match.group(7)),
                    )
                )
                continue
            match = SELECTIONS_LINE.search(line)
            if match:
                rec.selections[int(match.group(1))] = (
                    int(match.group(4)),
                    int(match.group(5)),
                    int(match.group(6)),
                )
                continue
            match = TIER_LINE.search(line)
            if match:
                rec.pool_by_band[int(match.group(3))] = int(match.group(7))
                continue
            match = POOL_ASK_LINE.search(line)
            if match:
                # Keyed by the slab count: two ranks that ask for the same count
                # were sized from the same bytes to within a slab, so the median
                # is that number either way.
                rec.pool_slabs.setdefault(int(match.group(2)), []).append(int(match.group(1)))
                continue
            match = MEDIAN_LINE.search(line)
            if match:
                median = (float(match.group(1)), float(match.group(2)), float(match.group(3)), int(match.group(4)))
                continue
    if not rec.own or not rec.rows_all or (median is None and require_wall):
        raise SystemExit(f"{path}: not a `longwall` log (no layer rows, no median, or no split)")
    if median is None:
        rec.wall = rec.wall_p10 = rec.wall_p90 = None
        rec.samples = 0
    else:
        rec.wall, rec.wall_p10, rec.wall_p90, rec.samples = median
    rec.tokens, rec.slices = rec.timed_shape()
    rows = rec.rows_all[(rec.tokens, rec.slices)]
    rec.rows = {}
    for layer, values in rows.items():
        if len({v[0] for v in values}) != 1:
            raise SystemExit(f"{path}: layer {layer} printed by more than one rank")
        rec.rows[layer] = (
            values[0][1],
            statistics.median([v[2] for v in values]),
            int(statistics.median([v[3] for v in values])),
        )
    if len(rec.rows) != LAYER_COUNT:
        raise SystemExit(f"{path}: the timed forward printed {len(rec.rows)} of {LAYER_COUNT} layers")
    footers = {}
    for rank, samples in rec.footers_all.get(rec.slices, {}).items():
        footers[rank] = tuple(
            statistics.median([sample[i] for sample in samples]) for i in range(len(samples[0]))
        )
    rec.footers = footers
    # A rank's pool comes from its own `tier addresses` line; the bytes it was
    # sized from come from the `the pool asks for N slabs` line that names the
    # same count. Two ranks can share a count (an even split does), and then
    # they share the bytes too, so the pairing is well defined either way.
    for rank in range(RANKS):
        first, _ = rec.own[rank]
        pool = rec.pool_by_band[first]
        if pool not in rec.pool_slabs:
            raise SystemExit(f"{path}: rank {rank}'s pool {pool} has no `pool asks for` line")
        rec.plannable[rank] = int(statistics.median(rec.pool_slabs[pool]))
    return rec


class Split:
    """One candidate: four contiguous bands and everything the decision needs."""

    def __init__(self, bounds):
        self.bounds = bounds
        self.edges = (0,) + tuple(bounds) + (LAYER_COUNT,)
        self.bands = []  # (first, end, linear, indexed, work_ms, distinct, pool, k_lo, k_hi)
        self.wall = 0.0
        self.total_work = 0.0
        self.max_work = 0.0
        self.max_rank = 0
        self.peak = 0.0
        self.verdict = "warm"

    def spelling(self):
        return ",".join(str(b) for b in self.bounds)

    def counts(self):
        return "/".join(str(band[1] - band[0]) for band in self.bands)


class Model:
    """The three terms of the decision, calibrated once on one recording."""

    def __init__(self, rec):
        self.rec = rec
        n = rec.slices
        self.n = n
        # Prefix sums over the 48 rows, so a band's terms are O(1).
        self.prefix_work = [0.0]
        self.prefix_distinct = [0]
        self.prefix_indexed = [0]
        for layer in range(LAYER_COUNT):
            kind, work, distinct = rec.rows[layer]
            self.prefix_work.append(self.prefix_work[-1] + work)
            self.prefix_distinct.append(self.prefix_distinct[-1] + distinct)
            self.prefix_indexed.append(self.prefix_indexed[-1] + (1 if kind == KIND_INDEXED else 0))
        # Rank 0 carries the embed, rank 3 the head; both are outside the layer
        # rows. The hop is idle time, so only `embed_or_receive - hop` is work.
        self.extra = {}
        for rank in range(RANKS):
            foot = rec.footers.get(rank)
            if foot is None:
                self.extra[rank] = 0.0
                continue
            _, embed, hop, head = foot
            self.extra[rank] = (embed - hop if rank == 0 else 0.0) + head
        # The pool's per-card base, from this log's own measurement.
        self.base = {}
        for rank in range(RANKS):
            linear, indexed = self.kinds_of(rank)
            self.base[rank] = (
                rec.plannable[rank]
                + linear * PLANNABLE_LINEAR
                + indexed * PLANNABLE_INDEXED
            )
        # The conversion from a rank's forward union to one slice's selections,
        # measured on this log's four ranks.
        self.k = {}
        for rank in range(RANKS):
            distinct = self.distinct_of(rank)
            selections = rec.selections[rank][0]
            self.k[rank] = (selections / n) / distinct if distinct else 0.0
        self.k_lo = min(self.k.values())
        self.k_hi = max(self.k.values())
        self.hot = statistics.median([rec.selections[r][1] for r in range(RANKS)])
        # The residual: this log's wall minus the model on this log's own split,
        # so the constant terms the per-layer table does not carry are accounted
        # rather than fitted. Computed once, then carried by every candidate.
        self.residual = 0.0
        in_force = tuple(rec.own[r][0] for r in (1, 2, 3))
        measured = self.split(in_force)
        self.residual = rec.wall - (measured.total_work / n + (n - 1) / n * measured.max_work)
        self.control = self.split(in_force)

    def kinds_of(self, rank):
        first, end = self.rec.own[rank]
        indexed = self.prefix_indexed[end] - self.prefix_indexed[first]
        return (end - first) - indexed, indexed

    def distinct_of(self, rank):
        first, end = self.rec.own[rank]
        return self.prefix_distinct[end] - self.prefix_distinct[first]

    def work_of(self, rank, first, end):
        return self.prefix_work[end] - self.prefix_work[first] + self.extra[rank]

    def pool_of(self, rank, first, end):
        linear = (end - first) - (self.prefix_indexed[end] - self.prefix_indexed[first])
        indexed = self.prefix_indexed[end] - self.prefix_indexed[first]
        plannable = self.base[rank] - linear * PLANNABLE_LINEAR - indexed * PLANNABLE_INDEXED
        return (plannable - POOL_MAPPING_RESERVE) / SLAB_BYTES

    def split(self, bounds):
        out = Split(bounds)
        works = []
        for rank in range(RANKS):
            first, end = out.edges[rank], out.edges[rank + 1]
            if end <= first:
                raise ValueError("a rank with no layers")
            work = self.work_of(rank, first, end)
            works.append(work)
            indexed = self.prefix_indexed[end] - self.prefix_indexed[first]
            distinct = self.prefix_distinct[end] - self.prefix_distinct[first]
            pool = self.pool_of(rank, first, end)
            capacity = pool + self.hot
            out.bands.append(
                (
                    first,
                    end,
                    (end - first) - indexed,
                    indexed,
                    work,
                    distinct,
                    pool,
                    self.k_lo * distinct / capacity,
                    self.k_hi * distinct / capacity,
                )
            )
        out.total_work = sum(works)
        out.max_work = max(works)
        out.max_rank = works.index(out.max_work)
        out.wall = (
            out.total_work / self.n + (self.n - 1) / self.n * out.max_work + self.residual
        )
        out.peak = max(band[8] for band in out.bands)
        if out.peak > COLD_RATIO:
            out.verdict = "cold"
        elif out.peak > MARGINAL_RATIO or max(band[7] for band in out.bands) > 0.85:
            out.verdict = "marginal"
        return out


KIND_INDEXED = KINDS[1]


def observed_ratios(rec):
    """Each rank's measured ratio: selections of one slice over pool + hot."""
    n = rec.slices
    out = {}
    for rank in range(RANKS):
        selections, hot, pool = rec.selections[rank]
        out[rank] = (selections / n) / (pool + hot)
    return out


def print_recording(rec, model):
    print(f"recorded  {rec.path}")
    print(
        f"shape     chunk {rec.chunk:,} tokens, walk {rec.walk:,}, N={rec.slices} slices, "
        f"context {rec.context:,}  (rows of the {rec.tokens:,}-token forward)"
    )
    split = "/".join(str(c) for c in rec.counts)
    spelling = ",".join(str(rec.own[r][0]) for r in (1, 2, 3))
    print(f"split     {split} ({rec.split_name}); spelled INFERNO_SPLIT_RANGES={spelling}")
    print(
        f"wall      {rec.wall:.3f} ms median of {rec.samples} samples "
        f"(p10 {rec.wall_p10:.3f} / p90 {rec.wall_p90:.3f}) = "
        f"{rec.chunk * 1000 / rec.wall:.0f} t/s"
    )
    if rec.samples < 6:
        print(
            "          (a dev-cadence recording: the wall is not quotable, and it is only used to"
            " calibrate the residual - the split is priced from the per-layer rows)"
        )
    print()
    print("calibration (each line is measured; the model only re-sums it)")
    seen = observed_ratios(rec)
    print(
        f"  {'rank':>4} {'layers':>10} {'lin':>4} {'idx':>4} {'work ms':>9} {'distinct':>9} "
        f"{'pool':>6} {'+hot':>6} {'sel/slice':>10} {'ratio':>6} {'k':>6}"
    )
    for rank in range(RANKS):
        first, end = rec.own[rank]
        band = model.control.bands[rank]
        selections, hot, pool = rec.selections[rank]
        print(
            f"  {rank:>4} {'[' + str(first) + ',' + str(end) + ')':>10} {band[2]:>4} {band[3]:>4} "
            f"{band[4]:>9.1f} {band[5]:>9} {pool:>6} {hot:>6} {selections / rec.slices:>10.0f} "
            f"{seen[rank]:>6.3f} {model.k[rank]:>6.3f}"
        )
    interior = sorted({round(model.base[1]), round(model.base[2])})
    spread = interior[-1] - interior[0]
    print(
        f"  pool model: interior base {model.base[1]:,} B, spread {spread:,} B "
        f"(must be under a {SLAB_BYTES:,} B slab); "
        f"rank 0 {model.base[0] - model.base[1]:+,} B, rank 3 {model.base[3] - model.base[1]:+,} B"
    )
    print(
        f"  conversion k (forward union -> one slice): {model.k_lo:.3f}..{model.k_hi:.3f} "
        f"over the four ranks; the ratio below is reported across that band"
    )
    print(
        f"  residual  {model.residual:+.1f} ms = the wall minus "
        f"sum/N + (N-1)/N x max on this log's own split"
    )
    if abs(spread) > SLAB_BYTES:
        print(
            "  WARNING: the interior ranks imply different card bases, so PLANNABLE_LINEAR / "
            "PLANNABLE_INDEXED are stale for this tree (weights moved). Pools below are wrong."
        )
    print()
    print(
        f"cliff     cold above {COLD_RATIO:.2f} on the high end (measured: 0.85 warm / 0.999 cold); "
        f"marginal above {MARGINAL_RATIO:.2f} or above 0.85 on the low end"
    )


def print_split_list(title, splits, model, limit):
    print()
    print(title)
    if not splits:
        print("  (none)")
        return
    print(
        f"  {'#':>2} {'ranges':>9} {'layers':>13} {'wall ms':>9} {'t/s':>5} {'max rank':>9} "
        f"{'sum ms':>8} {'ratios r0..r3':>28} {'headroom':>8}  verdict"
    )
    for index, split in enumerate(splits[:limit], start=1):
        ratios = " ".join(f"{band[7]:.2f}-{band[8]:.2f}" for band in split.bands)
        headroom = 1.0 - split.peak
        print(
            f"  {index:>2} {split.spelling():>9} {split.counts():>13} {split.wall:>9.1f} "
            f"{model.rec.chunk * 1000 / split.wall:>5.0f} "
            f"{'r' + str(split.max_rank) + ' ' + format(split.max_work, '.0f'):>9} "
            f"{split.total_work:>8.0f} {ratios:>28} {headroom:>+8.2f}  {split.verdict}"
        )


def evaluate(rec, model, args):
    everything = []
    bounds = range(1, LAYER_COUNT)
    for cut in itertools.combinations(bounds, RANKS - 1):
        everything.append(model.split(cut))
    everything.sort(key=lambda s: s.wall)
    warm = [s for s in everything if s.verdict == "warm"]
    cold = [s for s in everything if s.verdict != "warm"]
    print()
    print(
        f"enumerated {len(everything):,} contiguous splits "
        f"(C({LAYER_COUNT - 1},{RANKS - 1})); {len(warm):,} warm, {len(cold):,} cold or marginal"
    )
    if warm:
        best = warm[0]
        print(
            f"predicted best (warm): {best.spelling()} = {best.counts()} -> "
            f"{best.wall:.1f} ms = {rec.chunk * 1000 / best.wall:.0f} t/s, "
            f"{100 * (best.wall / model.control.wall - 1):+.1f} % against the split in force "
            f"({model.control.wall:.1f} ms)"
        )
    else:
        print("predicted best: none warm — every split below puts a rank past the cliff")
    print(
        "resolution: the wall term re-sums one forward's per-layer rows, and a layer costs\n"
        "            13-17 ms more on a downstream rank when that rank's band changes shape -\n"
        "            which one forward cannot see. Measured error -0.08 % and +4.24 % on two\n"
        "            arms, so two candidates within ~4 % are NOT separated here. The ratio\n"
        "            column and the cliff verdict are; --validate prints the arms behind this."
    )
    print_split_list(f"top {args.top} warm splits by predicted wall", warm, model, args.top)
    if cold:
        cheapest = cold[0]
        print()
        print(
            f"the cheapest split the cliff excludes: {cheapest.spelling()} = {cheapest.counts()} "
            f"at {cheapest.wall:.1f} ms of warm compute ({100 * (cheapest.wall / model.control.wall - 1):+.1f} %) "
            f"but ratio {cheapest.bands[cheapest.bands.index(max(cheapest.bands, key=lambda b: b[8]))][8]:.2f} "
            f"at rank {max(range(RANKS), key=lambda r: cheapest.bands[r][8])} -> {cheapest.verdict}"
        )
        print(
            "  (its wall is a warm price: the fetch term is not in this model, and the measured "
            "cold arm paid +242 %)"
        )
        print_split_list("cheapest cold/marginal splits (for reference only)", cold, model, 3)
    if args.all_cold:
        print_split_list("every split, by wall", everything, model, args.top)


# Slack on a predicted ratio interval when a measured arm is compared against it.
# The numerator's conversion k is measured per rank on the control and varies by
# band (0.77 tail .. 0.90 head), so a candidate band can legitimately sit a few
# points outside the control's own k range.
RATIO_SLACK = 0.06

# How far a warm arm's *wall* may sit from its prediction before the model is
# called wrong rather than coarse. This is the instrument's declared resolution
# and it is measured, not chosen: see RESOLUTION in the module docstring (the
# worst warm arm was 4.24 %). A candidate within this much of another is not
# separated by the model, which is why the tool prints it beside the ranking.
WALL_SLACK = 5.0


def validate(rec, model, arm_paths):
    """Does one log's model reproduce the arms that were actually run?

    Each arm log is the measurement: its own split (from `shard plan: layer
    ranges`), its own wall median, and its own per-rank ratio (its `tier rank=`
    selections over its own pool + hot). Nothing is copied into this file, so an
    arm log is the whole record of the check.
    """
    print()
    print("validation: the model above, priced against arm logs it was not built from")
    failures = 0
    warm_errors = []
    for path in arm_paths:
        arm = parse(path, require_wall=False)
        if (arm.walk, arm.chunk, arm.slices) != (rec.walk, rec.chunk, rec.slices):
            # The model is anchored on this log's pools, and the pools are the
            # walk's: an arm at another walk is not a test of it (limit 3).
            print(f"  {path}")
            print(
                f"    skipped: shape walk {arm.walk} / chunk {arm.chunk} / N={arm.slices} against "
                f"this log's {rec.walk} / {rec.chunk} / N={rec.slices}"
            )
            continue
        bounds = tuple(arm.own[rank][0] for rank in (1, 2, 3))
        split = model.split(bounds)
        measured_ratios = observed_ratios(arm)
        measured_peak = max(measured_ratios.values())
        cold_measured = measured_peak > COLD_RATIO
        cold_predicted = split.verdict == "cold"
        verdict_ok = cold_measured == cold_predicted
        inside = all(
            band[7] - RATIO_SLACK <= measured_ratios[rank] <= band[8] + RATIO_SLACK
            for rank, band in enumerate(split.bands)
        )
        # A cold arm's wall is not a test of the wall model: the fetch term is
        # the term that is missing, and it is what the arm measured.
        if arm.wall is None:
            error = None
            wall_ok = True
        else:
            error = 100 * (split.wall / arm.wall - 1)
            wall_ok = cold_measured or abs(error) <= WALL_SLACK
            if not cold_measured:
                warm_errors.append(abs(error))
        ok = verdict_ok and inside and wall_ok
        failures += 0 if ok else 1
        print(f"  {path}")
        measured = (
            f"measured {arm.wall:>9.3f} ms ({error:+.1f} %)"
            if error is not None
            else "no wall reported (voided on load): ratios only"
        )
        print(
            f"    {split.spelling():>9} {split.counts():>13} predicted {split.wall:>8.1f} ms vs "
            f"{measured}{'' if wall_ok else '  FAIL'} "
            f"{'[cold arm: the wall is not the test]' if cold_measured else ''}"
        )
        print(
            "    ratio      predicted "
            + " ".join(f"{b[7]:.2f}-{b[8]:.2f}" for b in split.bands)
            + "   measured "
            + " ".join(f"{measured_ratios[r]:.3f}" for r in range(RANKS))
            + f"   ({'ok' if inside else 'FAIL'} within {RATIO_SLACK:.2f})"
        )
        print(
            f"    cliff      predicted {split.verdict:>8} (peak {split.peak:.3f}), measured "
            f"peak {measured_peak:.3f} -> {'cold' if cold_measured else 'warm'} "
            f"{'ok' if verdict_ok else 'FAIL'}"
        )
    control = model.control
    print(
        f"  in force {control.counts()}: predicted {control.wall:.3f} ms against this log's own "
        f"median {rec.wall:.3f} ms ({100 * (control.wall / rec.wall - 1):+.3f} %); the residual is "
        "measured here, so this checks the arithmetic and nothing else"
    )
    ahead = [
        p
        for p in arm_paths
        if model.split(tuple(parse(p, require_wall=False).own[r][0] for r in (1, 2, 3))).wall
        < control.wall
    ]
    print(
        f"  ordering  {len(ahead)} of {len(arm_paths)} arms are placed ahead of the split in force"
    )
    print(
        f"  resolution: the worst warm arm is off by {max(warm_errors, default=0.0):.2f} % against a "
        f"{WALL_SLACK:.1f} % bar, so two candidates within ~{max(warm_errors, default=0.0):.0f} % of each "
        "other are not separated by this model - the ratio column and the cliff verdict are"
    )
    print(f"  {'PASS' if failures == 0 else 'FAIL'} ({failures} failure(s))")
    return failures


def main(argv):
    parser = argparse.ArgumentParser(
        description=(
            "Price every contiguous four-way split of the 48 layers from one forward's "
            "per-layer table. Prints candidates; flips nothing."
        )
    )
    parser.add_argument("log", help="a `tools/longwall.sh` log (or a one-sample recording)")
    parser.add_argument("--top", type=int, default=10, help="splits to print (default 10)")
    parser.add_argument(
        "--validate",
        nargs="+",
        metavar="ARM_LOG",
        help=(
            "arm logs to check the model against: each one's own split, wall median and per-rank "
            "ratio, priced from <log> alone"
        ),
    )
    parser.add_argument(
        "--all-cold",
        action="store_true",
        help="also print the cold/marginal splits interleaved by wall",
    )
    args = parser.parse_args(argv)
    rec = parse(args.log)
    model = Model(rec)
    print_recording(rec, model)
    if args.validate:
        return 1 if validate(rec, model, args.validate) else 0
    evaluate(rec, model, args)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
