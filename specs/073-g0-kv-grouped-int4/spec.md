# Feature 073 — G0 grouped-int4 KV error (synthetic)

Feature071 forces int4 KV (or smaller encoding) at 512 MB/ctx4096,
but Feature072 showed per-token int4 rel L2 15.3% synthetic. Measure
per-token grouped int4 (group 32/64/128 along dim, FP16 scale per
group) error and true bytes/elem including scales on the same
synthetic 2048x1024 KV with 1% outlier channels. Synthetic only;
does not approve G0. Real-model KV error/perplexity remain owed.
