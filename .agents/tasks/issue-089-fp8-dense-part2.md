# I-089 — FP8 dense part 2: the kernels, so the 3.5 GB becomes 1.8 GB

## Why this is now first (user direction: "make it fast, then make it big")
Decode is **93.8 ms/token** steady; the two largest *improvable* terms are the **exposed expert fetch (22.3 ms)** and the **dense bf16 read
(10.23 ms at 80.5 % of roofline, 3.515 GB/token)**. Part 1 already builds the quantised weights and is merged: 301 whitelisted tensors,
**7,090,995,200 B → 3,545,497,600 B (0.5007×)**, converted one tensor at a time, **0 bytes written to disk**, provenance hashed, switch
`INFERNO_DENSE_FP8` **off by default and consumed by nothing** (so it cannot have moved a number).

So the bytes exist and nothing reads them. This lane makes the forward read them:
- dense read 3.515 → 1.758 GB, and `lm_head` 1.271 → 0.636 GB, at the same 343.6 GB/s → **about −6.5 ms/token of 93.8 (−7 %)**;
- **~5.4 GB of VRAM freed**, which is pool slots — and the pool is what the 22.3 ms exposed-fetch term spends.

## Scope
1. **w8a16 kernels**: `gemv_fp8_rows` (decode, one row per token, in the row-batched shape stage 49 established) and the prefill row form. Activations stay
   bf16/f32; per-row fp32 scales applied at accumulation, the way the NVFP4 path handles `weight_scale_2`. **Do not use a W4A4 path** — FP8 activations are a
   quality trade this campaign has not approved.
2. **Wire it** behind `INFERNO_DENSE_FP8`, leaving BF16 the default until the numbers and ids are in.
3. **Freed VRAM goes to the pool**, not to slack: report the pool slot count before/after and the resulting cold slabs/token.

## Acceptance
1. **Kernel vs `core/src/ref/` with e4m3-rounded inputs** — tolerance **derived from e4m3's 3 mantissa bits** (≤ 2⁻⁴ relative per element, ~1.8 % RMS) and
   stated with its reason. Never 1e-6, and do not compare against the BF16 path as if that were the truth.
2. **Decode** both ways: wall, `J/token`, `bytes/token` — baseline **93.8 ms/token** (prompt A, steady) — plus **pool slots and cold slabs/token** before/after.
3. **Prefill** 448-chunk both ways: baseline **17.22 ms/token** (I-081's tree).
4. **Ids exact** (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`), prefill cold **3,617**, and **`real_quality`**: top-1 5/5, scale in [0.5, 2.0],
   KL ≤ 1.0, natural **8/10 at the stated chunk size**, BF16 numbers beside it. `lm_head` quantisation puts the error straight into the logits, so this
   is where quality would show — if it fails, **stop and report which tensors are responsible**; do not narrow the whitelist until it passes.
5. Both gates, foreground, quiet box (`nvidia-smi --query-compute-apps` empty before each run; `loadavg` recorded).

## Measurement discipline (all four are now enforced, not advice)
- **Scope both sides of any rate** you quote. Three units errors this campaign: a hit rate whose numerator was a 4-rank aggregate over a per-rank
  denominator; an infinity norm compared with an RMS; a 5 % NVFP4 round-trip bar a correct block cannot meet.
- **`perfbench` refuses a stale binary** (`stale-binary`, exit 2). Never set `INFERNO_ALLOW_STALE` for a number you will report.
- **Id list count + FNV hash** beside every wall number.
- The ledger now records `core_stamp`, `study` and a **budget verdict**; quote the verdict with the number.

## Do not
Do not change the default (BF16) path's numerics until quality and ids are green. Do not touch decode's expert path. Do not attempt 262k or TP=4 — "big"
comes after "fast". Do not merge two changes.
