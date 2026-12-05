# I-129 — the per-token barriers are real (1.161/token at chunk 4,096) and they are **not** the head path

## What I-125 established (measured, gate green)
- **The head batching works where the head is used**: head-only ABI **2,050 → 34** barriers; teacher-forced logits **3,680 → 1,696** (1.797 → 0.828 per token).
- **The timed prefill path's barrier count is unchanged: 4,758 barriers at chunk 4,096 (1.161/token), 150 at 1,024 (0.146/token).** So the ~4.89 ms/token the panel attributes to "host route readback" is **somewhere else**, and
  my diagnosis pointed at the wrong call site.
- **The arithmetic of the barrier cost:** 4,758 barriers in 20.05 s = **4.21 ms per barrier**, i.e. each one waits for the device. They do not add a fixed cost; they **serialise**, which is why the MoE lap shows 6.6 ms/token of
  dead time.
- The **150 at chunk 1,024 is 48 layers × ~3** — the per-layer `uploadRaw` calls (route pairs at `exec.zig:5002`, the attention index and mask at `:7737/:7746`). Those are *per layer* and their cost is amortised by the chunk.
- The **4,608 that appear only at 4,096 scale with tokens** (≈1.125/token) — so there is a per-token `uploadRaw`/`downloadRaw` in the forward that no one has attributed.

## Scope
1. **Attribute every barrier by call site** — extend the existing `State.host_copy_barriers` counter with a per-call-site table (file:line or a small enum) and print it for one 4,096-token chunk. **Name the term that produces ~1.125 barriers
   per token.** Prime suspects, in order: the **PLE n-gram gather** (the design says "16 rows/token gathered on the host, H2D 2.5 KiB each" — if that is per token it is exactly this), the **embedding row gather** per token, and any
   per-token `forwardHeadRow` still reachable on this path.
2. **Batch it**: gather the whole chunk's rows on the host, one upload, one barrier — the same treatment the head just got.
3. **Report the barrier count and the wall** at 4,096 and at 1,024, against **7.961 ms/token = 125.6 t/s at 4,096** (this tree) and **11.111 / 90.0 at 1,024**.

## Acceptance
- The **per-call-site barrier table** at one 4,096-token chunk, with the per-token term named.
- Barrier count **before/after** and the wall at both chunks, **chunk stated**.
- Ids exact (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`); KL at 2,048 with chunk stated; both gates. Runs pin `INFERNO_DEQUANT_PREFILL=1` and `INFERNO_CHUNK_TOKENS=4096` so the arm matches.

## Rules
Two measurement runs then report; `--warmup 12`. **The batched gather must produce identical inputs** — bit-identical ids and logits, or say what differs and why. Do not touch the kernels, placement, the fetch or the chunk policy.
**If the per-token term turns out to be irreducible** (e.g. genuinely needs a per-token device decision), say so with the reason and the cost — a named irreducible term is worth more than a batch that silently changes semantics.
