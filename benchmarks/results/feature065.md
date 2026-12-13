# Feature 065 results (G0 KV-cache/context, analytic 410m)

24 layers x 1024 hidden; KV = K+V resident per token. Analytic only, no KV quantization implemented; does NOT approve G0.

- KV FP16: 96 KiB/token; encoded weights tied 359.3 MB
- ctx 512: KV FP16 50.3 MB (0.14x weights), resident 409.7 MB; int8 KV resident 384.5 MB
- ctx 1024: KV FP16 100.7 MB (0.28x weights), resident 460.0 MB; int8 KV resident 409.7 MB
- ctx 2048: KV FP16 201.3 MB (0.56x weights), resident 560.6 MB; int8 KV resident 460.0 MB
- ctx 4096: KV FP16 402.7 MB (1.12x weights), resident 762.0 MB; int8 KV resident 560.6 MB
- ctx 8192: KV FP16 805.3 MB (2.24x weights), resident 1164.6 MB; int8 KV resident 762.0 MB
