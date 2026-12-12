# Feature 040 results (batch-tiled native kernel, real 410m artifact 033)

gcc -O3 -march=native -fopenmp, OMP_NUM_THREADS=2, interleaved median of 5, shared/contended VM (ratios are the signal); G0 NOT approved.

| shape | batch | rel err | numpy ms | native ms | tiled ms | vs numpy | vs native |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3072x1024 | 8 | 1.22e-07 | 294.41 | 271.07 | 116.20 | 2.53x | 2.33x |
| 3072x1024 | 64 | 1.22e-07 | 342.60 | 1185.42 | 726.36 | 0.47x | 1.63x |
| 1024x1024 | 8 | 1.20e-07 | 111.81 | 85.30 | 97.93 | 1.14x | 0.87x |
| 1024x1024 | 64 | 1.21e-07 | 377.61 | 413.12 | 501.96 | 0.75x | 0.82x |
| 4096x1024 | 8 | 1.23e-07 | 281.48 | 199.96 | 115.63 | 2.43x | 1.73x |
| 4096x1024 | 64 | 1.21e-07 | 784.23 | 1789.80 | 1726.08 | 0.45x | 1.04x |
| 1024x4096 | 8 | 1.54e-07 | 334.61 | 253.60 | 305.34 | 1.10x | 0.83x |
| 1024x4096 | 64 | 1.56e-07 | 1689.67 | 2113.04 | 1787.24 | 0.95x | 1.18x |
