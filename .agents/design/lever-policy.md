# Lever policy — numeric neutrality first, dtype trades measured separately

**User reasoning (2026-12-04), recorded because it is a decision rule, not a preference:**

> "basalt is highly optimized for a few configurations, but not mine. Most people are not running 4 gpus with 4-lanes each. So, pipeline split was the best I could do there.
> The performance wins I want would need to be structural, but perhaps there is headroom in the kernels, too. What I don't want to do is compromise on quality that also makes
> comparisons less straightforward."

## 1. Why the comparability objection binds
A dtype trade changes **two** things at once: bytes moved, and the numerics. So an A/B result afterwards cannot be attributed — the speed delta could be engineering, or it could be
that we stopped doing work. That is the same failure mode as a measurement whose id hash is unstated: the number stops being evidence.

**But the objection is about *divergence*, not about dtype per se** (user correction, 2026-12-04: *"basalt uses hc8, so it wouldn't muddy that particular comparison"*).
A trade that moves us **away** from the arm we compare against muddies it; a trade that **matches the competitor's own dtype** makes the comparison *more* like-for-like, because
the difference that remains is engineering rather than numerics. So the rule is:

- **matching the comparison arm's dtype = alignment** (HC8, since basalt runs it);
- **diverging from it = noise** (e.g. FP8 activations, which nobody we compare to has approved, or dense→NVFP4 which the vendor excluded);
- either way it is still measured as its own experiment, so the *result* stays attributable.

**Therefore:**
1. **Numerics-neutral levers come first** and are measured alone. They are bit-exact by construction and can be asserted (ids, logits, slab bytes).
2. **A dtype trade is a separate, labelled experiment** with the same shape of evidence: its own KL gate at 2,048 positions, its own ids, its own chunk size, and **never bundled**
   with a structural or tiling change in the same measurement.
3. A dtype trade that cannot be isolated that way is not adopted, however cheap it is.

## 2. The two families of lever, and where our headroom actually is
| class | examples | numerics | evidence needed |
|---|---|---|---|
| **structural** | layer/EP placement, hotness-ranked residency, side-stream refresh, device-side dispatch, graph capture, chunk size (scratch), KV sharding | **neutral** | wall + id hash; the *mechanism* measured (exposed vs hidden, launches, bytes) |
| **kernel headroom** | tiling/occupancy to roofline, weight-stationary token tiling, launch grouping, vector width | **bit-exact, assertable** | family ms + % of roofline, then bit-identity vs the reference oracle |
| **dtype trade** | HC8 (int8 hyper), q8_1 activations, BF16 prefill dequant, dense→NVFP4 | **changes numerics** | the metric above **plus** a KL gate and ids, reported together, never mixed |

**Where our headroom is, by measurement (not by hope):** router + shared expert at **14.7 %** of roofline, routed-expert GEMV at **42 %**, hyper-connections at **47 %**, GDN at
**21 %**, expert prefill at **6.6 % of HBM**. Those are **kernel-headroom** wins and they are **bit-exact** — 70 % of the kernel gap, per I-110. The structural gap is the
**28.8 ms of a 71.08 ms step that is not kernels at all**.

## 3. The competitive opening the user named
basalt is tuned for configurations that are not ours. **Four lanes of ×4** (not one ×16), **60 GB of host RAM**, **262,144 context** and **one stream** are our actual constraints.
A structural win that exploits *this* topology is available to us and is not something their tuning is aiming at — and it is numerics-neutral, so it is also easy to prove.

## 4. How a lever enters the record
Name its class (structural / kernel / dtype) · its measured mechanism · its wall or family number with the id hash · for a dtype trade, the KL and ids **in the same run** · and
state whether any other change rode along. **One change per experiment** (skill ground rule 1), and a bundled change is reported as bundled, never as a clean win.

## Correction (user, 2026-12-05): **KL is the standard. Bit-identity is a diagnostic, not a gate.**
> "bit identical wasn't the standard. kld is the standard"

I had been gating tiling work on bit-identity, which is our strictest check and only meaningful where the **arithmetic order is unchanged**. A tiling change *necessarily* changes
the summation order — that is what tiling is — so demanding bit-identity of it is asking the rewrite to prove something a rewrite cannot. It also stalled a 2.3× kernel on a test that
was never the bar.

**The gate for a numerics-affecting change:**
1. **KL at 2,048 positions** against `9.0522e-3`, with the **chunk size stated**;
2. **ids exact** (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`);
3. a **dtype-derived or reordering-derived tolerance against `core/src/ref/`**, with the reason written down.

**Bit-identity stays as a diagnostic, and a useful one**: if a tiled kernel reports a max relative difference of ~1e-7 the change is reordering; if it reports ~1e-2 the change is a
logic error. **Report the magnitude**, and use it to classify the failure rather than to block the work. Bit-identity remains the *gate* only where the order is provably unchanged
(scale application, bias, a pure copy).

This is decision audit item 4 applied to myself: I wrote "bit-identity is claimed only where it is genuinely available" and then demanded it where it is not.
