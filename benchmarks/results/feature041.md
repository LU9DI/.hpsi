# Feature 041 results (chunked-dense prefill, real 410m artifact 033)

gcc -O3 -march=native -ffast-math -fopenmp, OMP_NUM_THREADS=2, interleaved median of 5, shared/contended VM (ratios are the signal); chunk=256 rows, transient W 1-4 MB; G0 NOT approved.

| shape | batch | rel err | numpy ms | tiled ms | dense ms | vs numpy | vs tiled |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3072x1024 | 8 | 2.26e-07 | 283.79 | 202.74 | 327.65 | 0.87x | 0.62x |
| 3072x1024 | 64 | 2.28e-07 | 479.28 | 688.73 | 381.78 | 1.26x | 1.80x |
| 1024x1024 | 8 | 2.33e-07 | 89.65 | 17.96 | 7.34 | 12.22x | 2.45x |
| 1024x1024 | 64 | 2.27e-07 | 295.62 | 193.19 | 19.79 | 14.94x | 9.76x |
| 4096x1024 | 8 | 2.28e-07 | 201.58 | 115.10 | 114.37 | 1.76x | 1.01x |
| 4096x1024 | 64 | 2.27e-07 | 872.84 | 1600.99 | 733.85 | 1.19x | 2.18x |
| 1024x4096 | 8 | 3.51e-07 | 504.14 | 393.69 | 101.42 | 4.97x | 3.88x |
| 1024x4096 | 64 | 3.50e-07 | 1402.30 | 1794.30 | 167.70 | 8.36x | 10.70x |
