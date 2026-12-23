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
