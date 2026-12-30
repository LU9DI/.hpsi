# Feature 031 — converge

Evidence ≥1B: EleutherAI/pythia-1.4b-deduped (Apache-2.0 via
HF API, 1.414.647.808 params) outside Git
(`~/workspace/hpsi/models/pythia-1.4b-deduped/`; F32 shards
4.987.196.512 B sha256 2028d298…8871 and 671.429.088 B sha256
19f03c7b…8272; artifact `pythia-1.4b-artifacts-031/`). Dense
FP32 (5,66 GB) does not fit in the shared 7,8 GiB VM: everything
streams via mmap tensor by tensor (moments via lazy dense
forward 512, encode writing the .npz tensor by tensor,
inference in a subprocess). Same 029/030 protocol (disjoint cal/eval
512, linears of all layers, dim2/1 stage
moments^0,5 sample 32768 iter 10 group 128 vs INT4 group 128;
1.207.959.552 quantized params). Declared deviation: resident FP16
embeddings/head in the compressed variants (030: FP32),
head in slabs; dense only streaming PPL-512 (dense decode not
measured). Dim2 stats: `dense_weight_bytes_materialized == 0`.
Smoke tests: sharded F32 store roundtrip, kernel vs decode-forward,
greedy KV = full forward, chunked PPL = naive.

Shared VM loadavg ~1,1–1,5; ratios within the same round are the
signal. Encode: moments 789 s (shared), INT4 332 s,
dim2 874 s — dim2 encode remains 2,6× INT4, an open bottleneck.

| Variant | PPL-512 | decode tok/s | prefill tok/s | resident | peak RSS |
|---|---:|---:|---:|---:|---:|
| dense F32 streaming | 2,895 | — | — | — | 1988 MB |
| INT4 (622,9 MB, 4,125 bpw) | 3,440 | 0,195 | 0,66 | 1038 MB | 1447 MB |
| dim2 moments^0,5 (623,0 MB, 4,126 bpw) | 3,180 | 0,292 | 1,74 | 1038 MB | 1370 MB |

dim2 beats INT4 on everything at the same memory: PPL-512 3,18 vs 3,44
(gap to dense 2,89 much smaller than INT4's; at 410m it was 3,84 vs
4,29), decode 1,50×, prefill 2,63×, PPL-128 14,46 vs 17,55,
lower RSS. Weight MSE 4,48e-6 vs 5,34e-6. Coherent greedy text
in both variants (JSON). The advantage grows with scale
(410m: decode 1,22×, prefill 1,50×).

## Verdict

- AC-001: met. The whole kernel path scales to
  ≥1B on this VM without materializing a dense linear, with quality and
  speed above INT4 at the same size.
- D-15 G0: remains NOT approved. A larger evaluation is missing (still
  512 tokens of one text), fast encode (874 s + 789 s of
  moments), and evidence beyond 1-effective-core CPU/numpy
  (0,29 tok/s absolute is not practical use; dense decode was not even
  measured here). Next bottleneck: fast encode without losing PPL,
  or a larger eval.
- Suite: 300 tests, 299 green; 1 pre-existing failure at
  ea25d56, out of scope (no tracked file changed):
  `test_adaptive_pair.Feature018BenchmarkSmokeTests` expects the
  old set of feature018 variants. New 031 tests (3) green.
- No push/PR/merge/release; local commit. Nothing deleted, no
  cost, model/artifact outside Git.
