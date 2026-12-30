# Plan 032

1. Per-stage profile on 410m shapes (normalize/kmeans++/Lloyd/
   labels/fit/decode) + micro-benchmarks of skinny matmul vs
   broadcasting, chunk, float32 vs float64.
2. Optimize `hpsi/codec.py` encoder-side (weighted dim=2 labels
   via broadcasting with a reused buffer, float32 k-means++ init,
   no matrix-sized weight tile, normalize/
   fit without full-matrix float64 copies), keeping API and
   representation; equivalence tests vs the reference.
3. `benchmarks/feature032.py`: synthetic smoke; optimized 410m
   encode (moments measured separately) saving the artifact outside
   Git; PPL-512 through the kernel; 029/030 comparison.
4. Full suite, honest converge, local commit, no push.
