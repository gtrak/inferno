# I-067 — the harness must carry efficiency, not just wall time

## Why (user, 2026-12-02)
"The time windows are kind of a lossy measure without more context — can you also track used mem bandwidth, gpu core stats,
and power? Having no visible effect on the time might still be a win if it's more efficient elsewhere."

Both halves are right, and this campaign has the receipts:
- **Four** lanes have produced a collapsed span with a flat wall (fence waits, finiteness, bounces, per-slot events) — wall time
  alone cannot tell "we removed an overlapped term" from "nothing happened".
- A change that **reduces bytes/token or Joules/token at flat wall time** is a real win: it buys headroom for the next lever and
  lowers heat/power. Today we cannot see it.

## What the box exposes (verified on this machine, 2026-12-02)
| signal | source | range observed |
|---|---|---|
| GPU **total energy** (cumulative mJ — exact, no sampling) | `nvmlDeviceGetTotalEnergyConsumption`, `libnvidia-ml.so.1` (already linked: `core/src/hw/{pcie_link,cuda_context}.zig`) | — |
| GPU power | same NVML (`nvmlDeviceGetPowerUsage`), spot `nvidia-smi power.draw` | **3.32 W idle → 73.75 W loaded**, limit 180 W |
| GPU **core / memory utilisation** | `nvmlDeviceGetUtilizationRates` (cheap) — prefer NVML over `nvidia-smi` subprocesses | 0 % / 99 % observed |
| clocks, pstate, throttle reasons | `nvmlDeviceGetClockInfo`, `nvmlDeviceGetCurrentClocksThrottleReasons` | sm 495 idle → **3007 MHz** loaded, mem 15301 MHz, P8→P1 |
| **CPU package energy** | `/sys/class/powercap/intel-rapl:0/energy_uj` (readable, no root) | — |
| our own traffic | existing counters: slabs, bytes, cold/hot | 57.7 MB/token prefill, 929 MB/token decode |

## Scope — extend `host/src/perf/` (I-047) and `perfbench`
1. **Per-sample metrics panel**, integrated over exactly the sample's timed window:
   - **GPU energy** (mJ) from the NVML counter, and **CPU energy** (µJ) from RAPL → **J/token** (GPU, CPU, total);
   - **average and peak power** (W) — average from energy/time, peak from a 10 Hz sampler;
   - **SM utilisation and memory utilisation**: mean and max over the window (10 Hz sampler);
   - **clocks**: mean SM/memory clock, pstate histogram, and the throttle-reason set observed during the window;
   - **device memory**: used at start/end and peak (the watchdog already tracks peak VRAM).
2. **Report medians of the per-sample values with p10/p90**, alongside the existing ms median — never a single snapshot.
3. **Derived efficiency columns**: `J/token`, `bytes/token`, achieved `GB/s` and **% of the 427 GB/s roofline**, `% of the measured
   PCIe link`, SM-utilisation · time (a crude "GPU-busy integral"). These are what make "no wall change, less energy" visible.
4. A sampler thread at ~10 Hz using **NVML directly** (not `nvidia-smi` subprocesses, which cost ~50-100 ms each and would
   perturb the thing being measured). Assert the sampler's own overhead is negligible and report it.

## Acceptance
1. `perfbench` prints the panel for a decode and a prefill scenario, medians of ≥6 with p10/p90, and the ledger line carries it.
2. **A test that the numbers are real**: idle vs loaded must differ by the measured ranges above (power 3.3 → ~70 W, SM util 0 → ~99 %,
   clocks 495 → ~3000 MHz). A panel that reports the same numbers either way is decoration.
3. **Energy arithmetic checks**: J/token × tokens ≈ the energy delta measured before/after the run, within a stated tolerance
   (the NVML counter is cumulative, so this is a consistency check, not an estimate).
4. No change to any timing path: the sampler must not touch streams or synchronise.
5. Ids/gates as usual, and the existing ms medians must be unchanged by the instrumentation (prove it: same scenario, before/after,
   within the known spread).

## Note on the no-GPU rule
The measurement lane on the GPU (lane AD) owns it for this window. **NVML reads are fine** — they do not touch the device's work
queues — so validate the sampler by watching lane AD's run: power and SM util must rise while it works and fall back after. Running
inference of your own is **not** fine.
