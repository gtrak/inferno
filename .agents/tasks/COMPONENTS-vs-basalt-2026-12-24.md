# Beat basalt component by component (2026-12-24, operator: "beat basalt component by component")

Sources: `w21-kernbench-2026-12-24.md` (head-to-head standalone compare, cold L2, % of the
435 GB/s measured 4-card ceiling), `w21-ctxaudit-2026-12-24.md` (short→fixture decomposition),
`w21-peering-2026-12-24.md`, `w21-rawprof-2026-12-23.md`, `w21-verifycost`, `w21-mtpwindow`,
`w21-drafter3`, `w21-kern3`. Current trunk `1e9dd8c`.

## Decode budget — ours ~19.9 ms (fixture conv) vs basalt 16.6 ms (raw), row by row

| component | ours (ms/tok, net) | basalt | verdict / remaining gap |
|---|---:|---:|---|
| dense q8 GEMV: GDN qkv+z pair, out, QSA q/k/v, shared | 112.1 / 89.0 / 43.2 / 87.6 / 17.9 µs per launch | 110.6 / 83.7 / 45.9 / 85.0 / 14.9 µs | **parity / ours ahead** (0.99 / 1.06 / 0.97 / 1.06; shared pair 0.83 → −0.10 ms). Both at 88–92 % of roof. |
| nvfp4 experts gate_up + down | 2.25 + 1.16 = 3.41 (91 % / 88 % of roof) | not standalone-measured (decode-MoE tier machinery) | presumed parity (same bytes, at roof) |
| router | 0.69 (15.4 µs × 48) | 25.5 µs (logits+select) | **ours 1.66× faster** |
| GDN decode block (prologue+reg_state+gates) | 30.7 µs/layer → 1.02 | 30.3 µs (one cluster launch) | level (0.99) |
| hyper trio (+router) | 57.8 µs/layer → 2.77 | 44.1 µs/layer → 2.12 (one persistent hc8 launch) | **basalt −1.06 ms** (0.76×): 55 % fewer bytes (hc8 both) + one launch. Our body is 1.48× faster per byte; our hc8-up body now 20.1 µs (was 24.0). |
| attention + indexer + gather (+QSA growth with past) | ~0.5 base + 0.25 context growth | qsa_dec_attn/qsa_select not reached | open (0.25 growth = closed in ctxaudit) |
| lm_head band | ~0.37 (95.5 % of roof) | q80_vhead | parity |
| PLE | 0.15 | n/a | parity |
| route path: armed (short) → eager (fixture, 99.9 % of steps) | +0.431 | their device route (no readback?) | **basalt wins 0.43** — A2 re-arm 40× negative; closed |
| tier: rank-0 cold fetch + assembly | +0.89 (0.578 exposed copy + 0.31 assembly; rank 0 only) | 0 (46.2 GB VRAM + 12.8 GB DRAM + 4.3 GB SSD, CPU-computed) | **basalt wins 0.89** — OPEN |
| bytes/token | 6.76 GB | 6.17 GB | −0.59 GB = hc8 hyper (open: hc8-down acceptance; KLD B-RN+hc8 down = 0.05522 inside bar per W19) |
| **assisted: tokens/window T, acceptance, drafter, ladder, drawn path** | conv 53.1 (T 1.81, acc .712) / prose 53.9 / struct 86.0 (T 3.65, acc .826) | 104.5 (T 2.33) / 102.7 / 161.1 (T 7.78, acc ~.98) | **basalt ~2×** — W21-DRAFTERROOT running (hc8 collapse, ladder depth 1.14 vs optimum, sampled compare vs drawn) |
| verify marginal | 4.78 ms/row | ~2.8–4 ms/row | open (bytes + rows) |

## Component queue (one worker slot each; synthetic; lock-serialised)
1. **W21-DRAFTERROOT (running, slot-16)** — acceptance collapse under hc8, ladder depth vs measured
   optimum, compare-vs-drawn for sampled; target conv/prose accept .85+, T 2.5–3.5 → auto 65–80;
   struct T 5–7 → 110–130.
2. **W21-RANK0 (next, slot-20)** — the tier component: rank-0's 0.89 ms (0.578 exposed copy + 0.31
   host assembly) from 14 layers/7,168 slabs vs ~4,600 pool slots. Candidates: pin a host arena for
   the overflow (kills assembly, keeps copy), equalise/relax pool sizing per rank, free-VRAM sweep,
   split-residency analysis without the prefill cliff. Target ≥0.3 ms.
3. **W21-HYPER2** — after drafterroot: flip `INFERNO_HYPER_HC8=down` (or up+down where KLD allows;
   B-RN+hc8 down = 0.05522 inside bar) with the improved hc8 up body; also the shared gate/up pair
   17 % (int8 tile, −0.10 ms) and the hyper norm/up/down fusion (basalt's one persistent launch).
   Target −0.4…−0.6 ms (down alone −0.42 measured) + −0.10 pair.
4. **Route-eager 0.43 ms** — revisit a cheaper miss path or a device-route-without-retry design
   only with a new mechanism (A2 re-arm closed).
5. Everything else is at parity or ours ahead; keep the scoreboard above as the record.
