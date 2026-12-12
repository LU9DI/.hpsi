# Feature 047 — hoist Lloyd invariants in encode training

Encode prático (D-15 §4(4)): `train_codebook_weighted` recomputed
`sample_a * sample` every Lloyd iteration although both are loop
invariants, and both trainers recomputed the full empty-cluster
reseed distance vector once per empty cluster although it depends
only on the current centers/labels. Hoist both. Identical arithmetic
and identical reseeded points (same argmax), so trained codebooks are
bit-identical; no protocol/format change and no G0 claim.
Real-artifact encode remeasure remains due when the fixture is present.
