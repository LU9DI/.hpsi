# Roadmap P0–P10 and gates G0–G4

14B diagnosis first; no phase skips the previous one without a criterion.

| Phase | Deliverable | Criterion to advance |
|---|---|---|
| P0 | Qwen 14B diagnosis | cause of the +33.55% identified (parity, ΔNLL/token, patching, sensitivity) |
| P1 | Adaptive quantization | PPL ≤+5% and total compression ≥3.50× in the same protocol |
| P2 | Residual correction | proven gain over int4 at the same byte cost |
| P3 | Hierarchical format | per-block integrity + selective reading measured |
| P4 | Large Model Engine | execution with limited memory measured |
| P5 | KV cache and kernels | measurable inference improvement |
| P6 | Sharding/distribution | model larger than one device's memory executing |
| P7 | MoE Engine | correct experts, transfer cost measured |
| P8 | Model Compression Intelligence | reproducible optimization, validated per family |
| P9 | Generalization | another family approved at its gate |
| P10 | Multimodal | validated execution |

| Gate | Model | Objective |
|---|---|---|
| G0 | Qwen 14B | PPL ≤+5%, compression ≥3.50×, speed measured separately |
| G1 | Qwen 32B | scalability demonstrated |
| G2 | Qwen 70B | hierarchical memory validated |
| G3 | MoE | selective execution validated |
| G4 | Another family | generalization demonstrated |

120B/1.2T: later target, only after G0–G2 (and G3 for MoE). Speed/quality
gates defined per environment, same reference and hardware.
Fast triage kills early, never approves; a full run only when close.
