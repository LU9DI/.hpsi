# Feature 076 — G0 true KV bytes/elem incl. scale overhead

Features 072-075 quoted payload bytes/elem without per-slice FP16
scale storage. Account it: per-token int8 1.0020 B/elem, per-token
int4 0.5020, grouped int4 g128 0.5156, g32 0.5625 (scale overhead
alone 12.5% of payload), outlier-split keep2% 0.5320. KV ctx2048
totals follow. Analytic only; does not approve G0.
