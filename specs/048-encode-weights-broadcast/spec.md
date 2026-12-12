# Feature 048 — broadcast weights in weighted encode

Encode prático (D-15 §4(4)): `encode_codebook_weighted` materialized
the per-group moment weights with `np.tile` for every row block.
Broadcast + reshape produces identical values (same labels, same
codes) with less allocation work; synthetic same-run tile vs
broadcast-reshape at 512x2048x2: 0.089 s vs 0.048 s per 200 reps.
No protocol/format change, no G0 claim. Real-artifact remeasure due.
