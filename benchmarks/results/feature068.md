# Feature 068 results (G0 TTFT, analytic 410m)

TTFT(prompt) = prompt/16 x prefill16 (062, linears only) + decode1 (064, with head). Attention quadratic ignored: optimistic floor. Analytic only; does NOT approve G0.

- prompt 16: TTFT 3.69 s
- prompt 128: TTFT 19.66 s
- prompt 512: TTFT 74.42 s
- prompt 1024: TTFT 147.43 s
- prompt 2048: TTFT 293.46 s
- prompt 4096: TTFT 585.51 s
- prompt 8192: TTFT 1169.62 s
