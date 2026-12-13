# Feature 071 — G0 required KV-precision solver

Given resident budget (512/768/1024 MB), current 359 MB tied weights
and context (1024/2048/4096), the largest KV bytes-per-element that
fits and the standard precision (FP16/int8/int4) it forces. At
512 MB ctx2048 int8 KV fits and FP16 does not; ctx4096 needs int4 KV
or a smaller encoding. Analytic/synthetic only; no KV quantization
implemented or claimed; does NOT approve G0. Real artifact,
perplexity and G0-09 remain owed.
