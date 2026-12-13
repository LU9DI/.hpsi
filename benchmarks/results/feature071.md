# Feature 071 results (G0 required KV-precision solver, analytic)

Largest KV bytes/elem fitting budget minus current weights. Analytic only; does NOT approve G0.

- budget 512 MB ctx1024: KV ceiling 3.03 B/elem, required precision: fp16
- budget 512 MB ctx2048: KV ceiling 1.52 B/elem, required precision: int8
- budget 512 MB ctx4096: KV ceiling 0.76 B/elem, required precision: int4
- budget 768 MB ctx1024: KV ceiling 8.12 B/elem, required precision: fp16
- budget 768 MB ctx2048: KV ceiling 4.06 B/elem, required precision: fp16
- budget 768 MB ctx4096: KV ceiling 2.03 B/elem, required precision: fp16
- budget 1024 MB ctx1024: KV ceiling 13.21 B/elem, required precision: fp16
- budget 1024 MB ctx2048: KV ceiling 6.60 B/elem, required precision: fp16
- budget 1024 MB ctx4096: KV ceiling 3.30 B/elem, required precision: fp16
