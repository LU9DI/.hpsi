# Feature 069 results (G0 memory-budget solver, analytic)

Largest context fitting weights + KV in budget. Analytic only; does NOT approve G0.

- budget 512 MB: max ctx FP16 KV 1553, int8 KV 3106
- budget 768 MB: max ctx FP16 KV 4157, int8 KV 8314
- budget 1024 MB: max ctx FP16 KV 6761, int8 KV 13522
- budget 2048 MB: max ctx FP16 KV 17178, int8 KV 34356
