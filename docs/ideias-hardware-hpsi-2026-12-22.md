# .hpsi hardware idea — direct compute block over compressed weights

Idea recorded on 2026-12-22, by Lucas's order. **Record without
promotion and without proof**: nothing here declares PASS, FINAL_GO or a
measured hardware advantage. Each phase only unlocks the next with concrete proof.

## Thesis in one sentence

Turn the `.hpsi` format (OWQ 0.5% + RVQ) from "software running on a
common GPU" into a custom hardware block that computes directly on
top of the compressed weights, cutting the memory round-trip that makes
GPUs spend so much energy and money.

## Honest state on the recording date

- OWQ 0.5% + RVQ hier4 won on the CPU proxy: **4.2124 bpw / 3.798×**,
  within the 4.25 bpw ceiling and above the ≥3.50× compression gate.
- The real 14B gate has still **not** been measured: PPL ≤ +5% on GPU
  is missing, with `metrics.dense_bytes_materialized == 0` and a clean
  manifest (`evidence_manifest/v1`, `dirty == false`).
- A direct OWQ+RVQ kernel exists in software with `dense=0` and local
  tests; real GPU tok/s has not yet been measured (a CPU proxy is not
  proof of speed).
- Direct Compute in software already has recorded pieces (rANS
  optimizations #152/#155 and the CUDA kernel target). Context savings
  (recent KV-cache + H2O) are a separate hypothesis, still without
  their own proof in this record.

## How the block would work (4 steps)

1. **Short read**: instead of pulling 16 bits per weight from memory,
   read only ~4.21 bpw (~3.8× less data crossing the wire).
2. **Main computation without decompressing**: the input goes through
   the RHT (almost only additions and subtractions) and multiplies
   directly by the values of a tiny RVQ table kept inside the block
   itself. Nothing returns to external memory in the middle.
3. **Separate lane for the hard ones (OWQ 0.5%)**: only the 0.5% most
   sensitive weights go through a small higher-precision computation
   and are added into the final result, protecting quality without
   weighing down the rest.
4. **Continuous flow (dataflow)**: the result goes straight to the
   next stage of the network (RMSNorm / SwiGLU / next layer), without
   saving and re-reading scratch in main memory.

## Phases — each one only unlocks the next with proof

### Phase 0 — Software (where we are)

Prove OWQ 0.5% + RVQ on Qwen2.5-14B (PPL ≤ +5%, ≥3.50×,
≤4.25 bpw) and measure a real CUDA kernel with
`dense_bytes_materialized == 0` and tok/s measured on a named GPU.
**Without this, do not advance to hardware.**

### Phase 1 — Simulator (zero cost)

A Python/C++ simulator measuring bytes read, local accesses, cycles and
estimated energy (pJ/op), comparing FP16, INT4 and the `.hpsi` block
on the same layers and inputs. Gate pre-declared before running:
minimum required advantage in bytes/cycles/estimated energy; if it does
not win by a margin, it stops here.

### Phase 2 — FPGA prototype

A single block (only the `.hpsi` linear computations) on a programmable
board, measuring real speed and watts at the wall against a declared
reference. Without extrapolating to a whole model from one block.

### Phase 3 — Modular scale

Several blocks side by side (chiplets/own boards) for larger models
(30B–500B), control on the CPU and a simple software layer around the
`.hpsi` format. Scale only after phases 0–2 are proven; layer-by-layer
compression does not remove the need to measure PPL and tok/s of the
final assembled model.

## Difference from a generic "replace GPUs" plan

It starts small, solves a real bottleneck measured in our own software
and each phase only unlocks the next with concrete proof. If Phase 0 or
Phase 1 fails, the hardware idea dies fast and cheap — the `.hpsi`
format in software remains the product.
