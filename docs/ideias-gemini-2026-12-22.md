# Gemini ideas — 2026-12-22 (record, without promotion)

Source: Gemini proposals brought by Lucas on 2026-12-22. 14B gate unchanged: ≥3,50×, PPL ≤+5%, FINAL_GO not approved. CPU proxy does not prove PPL.

## P1 — Computed-lattice QTIP + OWQ (priority 1)
- QTIP (Trellis-Coded Quantization, computed codes): same RHT+BlockLDLQ, replaces the 8D E8 vector codebook (QuIP#) with a bitshift lattice of effective dimension >100, computed codes ≤4 instructions/weight, no giant LUT/L1. Without fine-tuning it beats QuIP#/AQLM 4-bit (literature); fits Direct Compute.
- OWQ/mixed-precision: ~0,5–1% salient/outlier columns at high precision, rest 4-bit, ~4,1–4,5 bpw (Qwen2.5-14B strong outliers; scaling +14,96%).
- NestQuant alternative: nested 8D Gosset lattice, β scales dynamic programming, QA-LDLQ.
- Kill/prove test: 2 real 14B layers vs QuIP# 4,509 bpw Hessian+hidden, ≥3,50×, dense_bytes_materialized==0. CPU to choose method (1.5B, 1–2 14B layers); GPU for the 48-layer WikiText-2 PPL gate and kernel speed.

## P2 — Asymmetric bit allocation by sensitivity
Fisher/Hessian per layer: ~3,5 bpw tolerant, ~5,5–6 bpw sensitive, ≥3,50× global with less PPL loss. Single-layer sensitivity test first.

## P4 — sketch32 + H2O (with AURIX)
Session memory: sketch32 recall 0,995 8,2× + recent/H2O ΔNLL +0,019, exact hot/indexed cold. Long-task replay.

## Order
CPU triage P1 → P2 → winner moves up to GPU (ModelScope A10 quota 34h57m / Kaggle reset / Nebius / AMD) only for the final gate. Do not wait for GPU to implement/compare.

## Update 2026-12-22 — superseded/dead and falsification
- **Superseded/dead:** scalar Plan A; uniform 4,1258 bpw (V6 +25,68% PPL; RHT+BlockLDLQ +14,96% PPL); E8 LUT-bound as the sole path.
- **Contract:** `evidence_manifest/v1` with `metrics.dense_bytes_materialized == 0`.
- **Falsification 2026-12-22:** OWQ 0,5% + RVQ won on the proxy at 4,211 bpw (~3,80×, within the ≥3,50× gate and leaner than QuIP# 4,509 bpw); approximate QTIP lost on the proxy and was discarded.
- **Next gate:** real 14B PPL on GPU (≤+5%). Sole candidate: OWQ 0,5% + RVQ.
