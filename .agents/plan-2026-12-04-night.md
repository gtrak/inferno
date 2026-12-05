# Night plan — serious prefill gains, in order of measured value

## Where we are, measured (nothing here is an estimate)
| | value | note |
|---|---:|---|
| decode | **70.726 ms/token = 14.1 tok/s** | step = 42.27 kernels + ~19 fetch exposed; host overlapped |
| prefill @ chunk 4,096 | **7.824 ms/token = 127.8 tok/s** | with the dequant-in-shared kernel (opt-in) |
| prefill fit | `ms/token = 3,593/chunk + 6.95` | **asymptote 6.95 ms/token ≈ 144 tok/s** — chunk alone cannot pass it |
| **per-token host barrier** | **4.89 ms/token** (4.89 / 4.79 / 4.89 across 1,024 / 2,048 / 4,096) | **47 % of the chunk at 1,024, 63 % at 4,096**; scales 1:1 with tokens → it is per-token, not per-chunk |
| expert family (new kernel) | 40.8 % of peak at 4,096, useful | was 84.4 % of kernel time at 0.35 % of peak |
| their prefill | 1,755 t/s @16,384 | = 16,384 tokens ÷ 9.33 s sick of the stream — they are at the wire limit |

## The night's four lanes, in value order

### 1. Kill the per-token barrier in prefill — **~3.8×**
`exec.zig` runs `forwardHeadRow` **per token** and then `downloadRaw` **per token**, i.e. **1,024 head GEMMs and 1,024 full stream barriers per chunk**. That is the 4.89 ms/token and it is why nothing overlaps (the "MoE lap" 6.6 ms/token is dead time behind the barriers).
- Batch the head: one GEMM over the chunk's rows, **one** D2H, **one** sync.
- Verify the route readback is per-*layer* (it should be one top-k per layer for the whole chunk) and count every remaining per-token sync.
- **Expected: 7.824 → ~2.1 ms/token ≈ 485 t/s at 4,096.**

### 2. Lift the chunk cap (PLE + unaliased arena) — **~1.5–1.7×**
With #1 done the per-chunk constant (3,593 ms) is 0.88 ms/token at 4,096 and 0.22 at 16,384. `chunk_tokens_max = ple.tokens_max = 4,096`.
- Turn `alias_lifetimes` on by fixing the five wrong live intervals (`moe_slots`, `stream_in`, `moe_shared_out`, `gdn_stage_bf16`, attention scratch).
- Collapse the PLE block's **seven** 10,240-wide f32 hyper streams (286,720 B/token) to one buffer — they are phase-local to one layer of 48.
- **Expected: chunk → 8k–16k, ~485 → ~700–900 t/s.**

### 3. Make the dequant-prefill kernel the default — unlocks #1 and #2's numbers
It is opt-in (`INFERNO_DEQUANT_PREFILL=1`) because **`real_layers` fails at rel_rms 1.436e-3 against a 1.0e-3 ceiling.** Dequantising 4-bit → BF16 is *more* precise than the source, so a 1.4e-3 error looks like an **accumulation or scale-application defect** (4 chips are exactly bf16's 2⁻⁸), not a trade. Find and fix it; if it is the accumulation dtype, say so and make it f32.

### 4. Decode: widen the hiding window (I-120) — est. **−2 to −4 ms of 19**
Launch the batch's resident-expert products before the missed ones, adding ~135 µs of cover per miss-carrying layer. Everything else on decode is priced: graphs 0.83 ms, fetch structural at 244 µs/miss, kernels 42.27 ms.

## Rules for the night
- **One lane at a time**, and the next lane waits for the previous lane's *final report*, not its last green gate.
- Two measurement runs then report; `--warmup 12`; **state the chunk and the burst length on every number**.
- A null is a result; a wrong prediction with a measured cause is better than a good number I cannot explain.
- Verify in RELEASE; guard bands on; ids `279, 2614, 10895, 11, 321, 3019, 25522, 1518` and KL `9.0522e-3` at 2,048 with the chunk stated.
