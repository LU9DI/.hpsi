# Feature 036 results (native C kernel, real 410m artifact 033)

gcc -O3 -march=native -fopenmp via ctypes; median ms, shared VM (same-run ratios are the signal); G0 NOT approved.

| shape | batch | rel err | numpy ms | native ms | speedup |
|---|---:|---:|---:|---:|---:|
| 3072x1024 | 1 | 1.10e-07 | 28.233 | 5.070 | 5.57x |
| 3072x1024 | 8 | 1.17e-07 | 188.990 | 184.251 | 1.03x |
| 3072x1024 | 64 | 1.19e-07 | 486.078 | 1105.087 | 0.44x |
| 1024x1024 | 1 | 1.11e-07 | 5.417 | 5.913 | 0.92x |
| 1024x1024 | 8 | 1.18e-07 | 19.763 | 102.688 | 0.19x |
| 1024x1024 | 64 | 1.18e-07 | 272.091 | 485.842 | 0.56x |
| 4096x1024 | 1 | 1.19e-07 | 17.857 | 7.778 | 2.30x |
| 4096x1024 | 8 | 1.18e-07 | 108.991 | 105.259 | 1.04x |
| 4096x1024 | 64 | 1.20e-07 | 290.357 | 1000.500 | 0.29x |
| 1024x4096 | 1 | 1.45e-07 | 30.187 | 14.863 | 2.03x |
| 1024x4096 | 8 | 1.51e-07 | 304.925 | 271.498 | 1.12x |
| 1024x4096 | 64 | 1.50e-07 | 895.453 | 2117.039 | 0.42x |

Batch1 re-measure after dim2 table specialization + OpenMP
threshold m>=2048 (interleaved, median of 3 rounds x 11,
OMP_NUM_THREADS=2): 3072x1024 13.88->5.60 ms (2.48x),
1024x1024 3.81->0.73 ms (5.20x), 4096x1024 9.25->7.47 ms
(1.24x), 1024x4096 77.65->7.15 ms (10.86x). Linear-only
projection 410m (24 layers, excl. attention/head/embed):
numpy ~2.51 s/token vs native ~0.50 s/token. Batch>=8 native
loses (0.19-1.12x, table rebuilt per row; prefill stays numpy).
Adopt for decode batch1 only, pending whole-model decode run
(deferred: Feature 034 encode competing for CPU). G0 NOT approved.
