# Feature 066 results (G0 decode traffic, analytic 410m)

Batch-1 decode reads weights + whole KV per token; latency floor = bytes/token / bandwidth. Analytic only; does NOT approve G0. Measured decode (064) is ~1.40 s/tok, far above every floor here: decode is compute-bound, not bandwidth-bound.

- ctx 512: 409.7 MB/token; 10 GB/s: 0.041 s/tok, 25 GB/s: 0.016 s/tok, 50 GB/s: 0.008 s/tok, 100 GB/s: 0.004 s/tok
- ctx 1024: 460.0 MB/token; 10 GB/s: 0.046 s/tok, 25 GB/s: 0.018 s/tok, 50 GB/s: 0.009 s/tok, 100 GB/s: 0.005 s/tok
- ctx 2048: 560.6 MB/token; 10 GB/s: 0.056 s/tok, 25 GB/s: 0.022 s/tok, 50 GB/s: 0.011 s/tok, 100 GB/s: 0.006 s/tok
- ctx 4096: 762.0 MB/token; 10 GB/s: 0.076 s/tok, 25 GB/s: 0.030 s/tok, 50 GB/s: 0.015 s/tok, 100 GB/s: 0.008 s/tok
- ctx 8192: 1164.6 MB/token; 10 GB/s: 0.116 s/tok, 25 GB/s: 0.047 s/tok, 50 GB/s: 0.023 s/tok, 100 GB/s: 0.012 s/tok
