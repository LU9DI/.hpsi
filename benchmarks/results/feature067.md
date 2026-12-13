# Feature 067 results (G0 batch amortization, analytic 410m)

Decode bytes/token = weights/batch + KV(context): batching amortizes weights only, KV is read per sequence. Analytic only; does NOT approve G0.

- ctx 512: crossover batch 7.14; B1: 409.7 MB/tok, B2: 230.0 MB/tok, B4: 140.2 MB/tok, B8: 95.2 MB/tok, B16: 72.8 MB/tok, B32: 61.6 MB/tok
- ctx 1024: crossover batch 3.57; B1: 460.0 MB/tok, B2: 280.3 MB/tok, B4: 190.5 MB/tok, B8: 145.6 MB/tok, B16: 123.1 MB/tok, B32: 111.9 MB/tok
- ctx 2048: crossover batch 1.78; B1: 560.6 MB/tok, B2: 381.0 MB/tok, B4: 291.2 MB/tok, B8: 246.2 MB/tok, B16: 223.8 MB/tok, B32: 212.6 MB/tok
- ctx 4096: crossover batch 0.89; B1: 762.0 MB/tok, B2: 582.3 MB/tok, B4: 492.5 MB/tok, B8: 447.6 MB/tok, B16: 425.1 MB/tok, B32: 413.9 MB/tok
- ctx 8192: crossover batch 0.45; B1: 1164.6 MB/tok, B2: 985.0 MB/tok, B4: 895.1 MB/tok, B8: 850.2 MB/tok, B16: 827.8 MB/tok, B32: 816.5 MB/tok
