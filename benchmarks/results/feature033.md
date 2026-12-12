# Feature 033 results (einsum moments + eval 2048)

- models EleutherAI/pythia-410m-deduped + pythia-1.4b-deduped (Apache-2.0), artifacts 030/031/032 reused for eval, numpy CPU, shared VM (same-run ratios are the signal)
- eval text: authored for 033, 1890 words, sha256 06c54ad02d856ee0..., first 2048 tokens, chunked KV forward, prefix-512 from same forward

- moments cal128 410m: 032 fast 35.3 s vs einsum streaming 14.4 s same-run, max rel diff 1.04e-04
- moments cal512 einsum: 410m 67.3 s vs 032 historical 182.1 s; 1.4b 388.0 s vs 031 historical 788.6 s
- micro 128x1024x4096 GFLOPS: fp32_matmul 3.52, fp32_einsum 10.97, fp16_matmul 0.26, int8_matmul 0.34
- re-encode dim2 410m (einsum moments): 107.3 s, PPL512 old eval 3.833 vs 032 3.847, bpw 4.128, MSE 1.016e-05, kernel dense bytes 0

| model | variant | PPL2048 | PPL512 prefix | eval s | peak RSS MB |
|---|---|---:|---:|---:|---:|
| 410m | dense | 35.018 | 37.938 | 1076 | 1795 |
| 410m | dim2 | 55.914 | 55.440 | 2256 | 1326 |
| 410m | int4 | 66.369 | 64.789 | 2811 | 1337 |
- 1.4b eval2048 not run this round (declared: CPU cost on shared VM; moments14 measured, eval resumable from partial)
