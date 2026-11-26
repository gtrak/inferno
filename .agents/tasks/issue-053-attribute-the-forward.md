# I-053 — attribute the 4,758 ms/token forward: 93 % of it is unaccounted for

## Why this is now the most valuable lane in the campaign
Measured: a 66-token forward takes **314 s** (4,758 ms/token); a 16-id forward takes **88 s** (5,500 ms/token).
The design budget at 4k context is **~6.7 ms/token**. So the loaded path is **~700x** off its own budget.

And the two costs I believed explained it do not:

| candidate | arithmetic | share of the 314 s |
|---|---|---:|
| cold expert fetches (22,031 slabs x 766 us, measured) | 16.9 s | **5.4 %** |
| GDN state stream (20.3 us/layer x 36) | 0.73 ms/token | ~0.02 % |
| indexer (2.6 ms/token at 262k; context is 66 tokens here) | negligible | ~0 % |

**~93 % of the forward is unattributed.** Every optimisation lane queued behind this one is guessing until it is
attributed, and two of my guesses were already wrong tonight.

## The leading hypothesis, stated as a hypothesis
The PLE table is **47.7 GiB `host_resident`, demand-paged**. 47.7 GiB at ~200 MB/s of disk is **~240 s**, which is
76 % of the 314 s. The page cache is 56 GB and must also hold a 132 GB checkpoint mapping and 4 x 52 GB of staging,
so the table plausibly gets evicted between runs and paged back in **every forward**. If that is right, the fix is not
a kernel or a pool — it is the table's access policy, and the number would fall by more than an order of magnitude.

## Scope — measurement only. No optimisation in this lane.
1. **Wall-clock attribution of one 66-token forward**, summing to within 10 % of the total:
   a. cold expert traffic (already counted: `cold_fetches`, 766 us/slab);
   b. **PLE page-in**: major/minor faults, bytes read from the backing device, and time in the fault path. Use
      `/proc/<pid>/stat` (majflt/minflt), `/proc/<pid>/io` (read_bytes) sampled around the forward, and
      `/proc/diskstats` if the file is on a separate device;
   c. host->device staging and any per-forward copies;
   d. kernels (sum of stream time, or wall minus the above);
   e. anything else the numbers reveal.
2. **Second-run comparison** (same process, warm page cache): if run 2 is much faster, that quantifies the paging term
   directly and is the cleanest single evidence for or against the hypothesis. Report both numbers.
3. Say which of the five terms is addressable and by how much. **A profile is the deliverable**; a fix is not.

## Acceptance
- The attribution table sums to the measured wall time within 10 %, with the method named for each row.
- The warm-vs-cold second run reported (or an explanation of why it could not be run).
- One-line verdict: which term dominates, and what the next lane should attack.
- No code change beyond temporary instrumentation, and say explicitly that it was reverted (the previous lane's
  standard: core byte-identical to HEAD afterwards).

## Do not
Do not "fix" anything you find. Do not re-run `real_quality`. Do not widen a tolerance or a test to make a number
look better. If the dominant term turns out to be something no one predicted, that is the best possible result.
