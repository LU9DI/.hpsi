# Feature 030 — converge

Whole Pythia-410m inference through the compressed kernel, without
dense decode: encode once to an artifact outside Git
(`~/workspace/hpsi/models/pythia-410m-artifacts-030/`, dim2
155,81 MB / INT4 155,71 MB), each variant in a subprocess with an
mmap loader that does not copy compressed linears; greedy decode
batch-1 with KV cache (prompt 16, 32 tokens) + prefill 128.
Embeddings/norms/bias/head FP32 in the 3 variants (dense =
FP32-from-FP16, not pure FP16). Dim2 kernel stats:
`dense_weight_bytes_materialized == 0`. Smoke: kernel-forward
vs decode-forward max diff. 1,9e-7, KV greedy = full forward.

Shared VM with loadavg ~2–3 in the final rounds: absolute
times vary across rounds; ratios within the same round are the
signal. Baseline (029 kernel, cleanest round):

| Variant | decode tok/s | prefill tok/s | resident | peak RSS |
|---|---:|---:|---:|---:|
| dense FP32 | 2,62 | 2,6 | 1621 MB | 2347 MB |
| INT4 | 0,79 | 2,5 | 569 MB | 799 MB |
| dim2 moments^0,5 | 0,97 | 3,8 | 569 MB | 800 MB |

Final (take_along_axis batch-1 m≤1024 + restricted slab dispatch;
round with contention, lower absolutes for everyone): dense
1,82/1,7, INT4 0,58/2,0, dim2 0,75/3,2 tok/s decode/prefill;
dim2 RSS 800 MB, dense 2119 MB. Dim2/INT4 ratios: decode
1,22×→1,28×, prefill 1,50×→1,59×; dim2 prefill beats even the
dense (1,5–1,8×), decode remains ~2,4–2,7× behind dense FP32
on this slow BLAS. Full gather vectorization was measured and
reverted (decode 0,97→0,76 tok/s; microbench on the 4 shapes in
`hpsi/codec.py`). Slab lost to lookup on the 410m's 4 shapes at
batch 2–128; dispatch restricted to m≤512<n.

PPL-128 (first pass over the text; 029's PPL-512 includes
repetitions and is not comparable): dense 19,39, INT4 27,61,
dim2 28,02 — small sample, dim2 behind here; quality remains by
029's 512 protocol (3,84 vs 4,29). Coherent generated text
in the 3 variants (recorded in the JSONs). Encode in this round
332 s dim2 / 97 s INT4 with contention (029: 248/82 s) — encode
did not improve, remains the bottleneck along with ≥1B and larger eval.

## Verdict

- AC-001: met. The whole path through the kernel exists and was
  measured: same resident memory as INT4, decode/prefill faster
  than INT4, RSS ~2,7× smaller than dense, without
  materializing a dense linear.
- D-15 G0: still NOT approved. Missing a ≥1B model, larger
  evaluation and fast encode; batch-1 decode still loses to dense
  FP32 on CPU/numpy and 410M does not prove a heavy local model.
- No push/PR/merge/release; local commit. Nothing deleted, no
  cost, model/artifact outside Git.
