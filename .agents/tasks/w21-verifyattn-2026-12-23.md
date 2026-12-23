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
