# Feature 035 — Converge

Native C batch=1 kernel (research in `benchmarks/`, production
untouched), same representation/rate, no dense: median of 15,
shared VM, synthetic codes/centers.

| Shape | Stages | NumPy | Native C | Speedup |
|---|---:|---:|---:|---:|
| 512x2048 | 2 | 3,822 ms | 0,515 ms | 7,43x |
| 512x2048 | 4 | 7,492 ms | 1,076 ms | 6,96x |
| 2048x512 | 4 | 2,783 ms | 0,522 ms | 5,33x |
| 4096x4096 | 4 | 32,955 ms | 6,943 ms | 4,75x |

Max error vs NumPy <= 3,93e-06. Extra memory: a K-float table
+ 1 stage of fp32 centers (~9 KB), independent of m*n.
OpenMP (row blocks) measured slower on this VM and was
discarded. The FP16/INT baselines in the report are the production
kernels as they are (FP16 converts dense to fp32 per call).

Not proven: model quality, full inference,
encode, batch>1, portability/packaged build, G0-09 (no
cargo on this VM). **D-15 G0 remains NOT approved.** Natural next
step: validate the native kernel on the real tensor/model and
specify promotion to production.

Tests: 5 new OK. Full suite: 279 tests, 1 pre-existing
failure on main 9725ce8 unrelated to this feature
(`test_adaptive_pair` smoke: feature018.py variants
diverge from what the test expects; no tracked file was
touched by this feature).

Renumbered from 029 to 035 on publication (029 taken by the Pythia-410m evidence; 034 in progress locally). Numbers measured in the original round on main 9725ce8; tests revalidated on main 92e7849 (5/5 OK).
