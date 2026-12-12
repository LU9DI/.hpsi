# Feature 046 — broadcast labelling in train/encode (dim=2)

Encode prático (D-15 §4(4)): Lloyd assignment in `train_codebook`
and final labelling in `encode_codebook` used skinny matmuls at
dim=2. Feature 032 already showed broadcasting beats skinny BLAS
here for weighted labels. Same expansion, same argmin up to fp32
rounding ties; no protocol/format change. Measured same-run
synthetic (32768x2, K=256, 20 reps): matmul 0.69 s vs broadcast
0.42 s, label agreement 1.0. Real-artifact encode remeasure due
when the 410m/1.4b fixture is present; no G0 claim.
