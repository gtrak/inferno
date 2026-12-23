# W21-VERIFYATTN — cheap speculative verify rows

Lane W21-VERIFYATTN, slot-16, branch `lane/w21-verifyattn` off trunk `3a7540b`.

## 0. Prediction, written before the first build or GPU run (rule 14)

The rows>1 verify forward pays for attention over the union of the rows'
selections, with `selection_mask` suppressing keys that are not selected by a
particular row. At conv's mean past (~565) and struct's mean past (~3,700), the
predicted attention share of the per-row verify excess over a whole unassisted
step is **at least 60 %**. Replacing that union-masked work with per-row compact
attention should take a k=4 verify forward from **~31 ms/row to <= ~10 ms/row**,
while leaving the rows==1 split-K path untouched.

The audit is the falsification point: if attention is below 60 % of the verify
excess, the family table, not this prediction, determines the next fix. Other
rows>1 kernels may be linear in rows; the audit will name them before any kernel
edit.

Success criteria, in order:

1. Audit one rows==1 step and k=4/k=8 verify forwards at past ~565 and ~3,700;
   record per-family milliseconds and launches, with load average and buff/cache.
2. Remove the dominant verified waste without changing rows==1 arithmetic.
3. If rows>1 arithmetic changes, use a paired rows>1 KLD gate and require mean
   KLD <= **0.05568**; if the new path is proved bit-identical, prove that with
   the attention oracle/fixture ids instead. The matching gate and its scope will
   be recorded before the quality run.
4. Measure conv/prose auto with six timed samples and struct auto with two full
   generations. Targets: conv/prose **>= 70–104 t/s**, struct **>= 100–160 t/s**;
   report accept, T, round ms, verify ms, stream ids, and whether each target was
   reached.

The quality gate cannot be chosen from the rows==1 split-K precedent: that path
is explicitly out of scope here. A T=1 pair would not exercise rows>1 verify
arithmetic, while T=66 does. Unless a bit-identity proof is available, the
paired control/arm gate will therefore use **T=66, 100 chunks**, with the same
base and fresh processes; its wall and the 0.05568 bar will be reported.

## 1. Audit refutation and revised target (2026-12-23)

The rows==1 versus rows==5 audit at past 565 refutes the attention sub-hypothesis:
`attn_decode_row` is 12 launches / 0.1912 ms at rows=1 and 60 launches /
0.9563 ms at rows=5, linear and cheap. The audited device total rises from
20.5115 ms to 45.4629 ms. The NVFP4 grouped families rise from 2.2314 ms +
1.1638 ms (48 launches each) to 8.2096 ms + 4.9431 ms (196 launches each);
`moe_route_resolve` is 0.1754 ms at rows=1 and 3.1367 ms at rows=5. The rows=9
audit at the same position gives `attn_decode_row` 108 launches / 1.7077 ms,
NVFP4 grouped gate/up rows 226 launches / 10.7416 ms and down rows 226 launches /
7.4766 ms, with `gemv_q8_rows_shared_f16` 108 launches / 10.8904 ms and
`moe_route_resolve` 48 launches / 5.9804 ms.

The dispatch review names the multiplier: the 196 rows=5 launches are not a
per-row loop inside the grouped kernel. The resolver runs on all 48 layers, but
the cold route status misses send layers through the eager `moeRoutedSlab`
fallback; `routedExpertSlabGroupedRows` then runs once per provider-capacity
expert batch. The first target forward is cold (only 7.4% of its wall is in the
launch brackets), so this is a fallback-batching finding, not yet a measurement
of the warm device-route path. The revised target is to remove that fallback
batch multiplier where the residency path permits it, with the NVFP4 grouped
rows family targeted from 13.15 ms toward ~3.5 ms; no kernel edit is made from
the cold number alone. A warm/hit rows=5 and rows=9 audit is required before the
edit, and the rows==1 path remains untouched.

## 2. Cold versus warm audit; mechanism and ranked next fix (2026-12-23)

The warm probe used a real `Sequence.verify` at past 565, with a checkpoint
restore between identical warm rounds. The reported forward therefore is the
requested rows==1/5/9 verify, not the 512/565-token prefill. The warm rows==1
and rows==5 runs had `pcie=0` and 92.1%/95.0% launch-bracket coverage. The
warm rows==9 run needed a diagnostic context/chunk/hot-set configuration to
make its larger union resident (`pcie=0`, 96.7% coverage); it is evidence about
the kernel shape, not a production-configuration throughput result. No past
~3,700 audit was completed in this window.

Times below are audit-recorded device milliseconds; launches are in parentheses.
The cold rows==1/5/9 rows are the original past-565 audits. The warm rows are
the checkpoint-restored verify probes.

| arm | audited total | NVFP4 gate/up | NVFP4 down | Q8 rows | route_resolve | attention |
|---|---:|---:|---:|---:|---:|---:|
| cold rows=1 | 20.5115 | 2.2314 (48) | 1.1638 (48) | 5.3909 (108) | 0.1754 (48) | 0.1912 (12) |
| cold rows=5 | 45.4629 | 8.2096 (196) | 4.9431 (196) | 6.9558 (108) | 3.1367 (48) | 0.9563 (60) |
| cold rows=9 | 73.0630 | 10.7416 (226) | 7.4766 (226) | 10.8904 (108) | 5.9804 (48) | 1.7077 (108) |
| warm rows=1 | 20.8318 | 2.1968 (48) | 1.1390 (48) | 5.4564 (108) | 0.1877 (48) | 0.1942 (12) |
| warm rows=5 | 36.6764 | 6.9581 (48, counted) | 3.8006 (48, counted) | 7.0175 (108) | 0.2578 (48) | 0.9534 (60) |
| warm rows=9, diagnostic residency | 60.4748 | 9.6288 (48, counted) | 5.7590 (48, counted) | 11.1464 (108) | 0.2654 (48) | 1.7310 (108) |

**Mechanism.** The warm rows==1 -> rows==5 excess is **15.8446 ms of audited
device time** (15.9974 ms of forward wall). It is predominantly per-row expert
arithmetic/weight traffic, not dispatch fallback: NVFP4 grouped gate/up plus
down rises **7.4229 ms** while both launch counts stay at 48, and Q8 shared rows
rises **1.5611 ms** with 108 launches unchanged. `moe_route_resolve` rises only
**0.0701 ms** with 48 launches unchanged. Hyper rows add 0.6225 ms, GDN rows
1.4318 ms, and attention 0.7592 ms; attention is therefore linear and cheap,
not the dominant cost. The remaining approximately 3.98 ms is in other
families, so this is not a claim that every byte has been accounted for.
Explicitly, **11.7975 ms (74.5%)** of the warm excess is in those
unchanged-launch row families, **0.0701 ms (0.4%)** is `route_resolve`, and
**3.9770 ms (25.1%)** remains in other families.

The cold rows==1 -> rows==5 excess is **24.9514 ms**. Its identified
dispatch/status component is **2.9613 ms (11.9%)** in `route_resolve`, and each
NVFP4 grouped family goes from 48 to 196 launches. Cold route-status misses
send layers through the eager `moeRoutedSlab` fallback and its per-provider-
capacity batches. The cold audit cannot cleanly divide the remaining 9.7575 ms
NVFP4 increase into bytes versus fallback; the warm table is the cleaner
per-row measurement. Thus the cold +25 ms is fallback-amplified, while the warm
+16 ms is primarily the per-row union cost.

**No kernel edit is made.** The warm dominant term needs a row-tiling or
weight-reuse redesign, not a small dispatch correction; the warm route term is
only 0.0701 ms. A forced fallback-batch edit would not address the measured warm
path and would risk rows==1 arithmetic without a quality gate.

Ranked next fixes, with the audit's potential win (not a promised wall gain):

1. **NVFP4 grouped rows, row-tiled weight reuse:** up to **7.42 ms** at rows=5
   (about **12.05 ms** at the diagnostic rows=9 shape) if the per-row weight
   stream can be reused without changing the products. Requires a kernel change
   and the bit-identity or paired KLD <= 0.05568 gate.
2. **Q8 shared rows:** up to **1.56 ms** at rows=5 (about **5.69 ms** at rows=9)
   from the same row-batching investigation.
3. **GDN rows, then hyper rows:** **1.43 ms** and **0.62 ms** at rows=5.
   Attention's **0.76 ms** is recorded but is not a priority after the
   refutation above.
4. **Cold-only fallback/residency:** **2.96 ms** in `moe_route_resolve` plus the
   148 extra launches per grouped family. This is a residency/dispatch fix for
   the cold path, not a reason to change the warm kernel blindly.
