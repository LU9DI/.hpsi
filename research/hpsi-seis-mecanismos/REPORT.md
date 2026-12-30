# HPSI six mechanisms — adopted by priority, synthetic CPU PASS
The mecanismos.py package implements all six with counted bytes and the strong ones intact
(gate/up int4 floor, 3,5501x design on synthetic data).
1 Global budget: estimated synthetic damage 239,9 -> 116,5 under an exact ceiling.
2 Context: static short/long profiles, no per-token switching, both >=3.55x.
3 Rank16 residual in down: 38,2MB vs int8 73,0MB, but synthetic error fell
  only 7,40->7,18 (3%): promise NOT proven, depends on real structure.
4 Hierarchical format: 64B/block header, 21.504B across the 336 blocks, counted.
5 Cache: hit_rate 0,0 on the dense synthetic cyclic pattern — an honest negative,
  cache probably is not worthwhile in a dense model; only with contrary measurement.
6 Autotuning: detected AVX512/AVX2, 4 cores, GPU not required.
Next real step: diagnostics (stage 0) in the optimized Kaggle screening; mechanisms
enter one at a time in PREREG order, each with a kill criterion.
