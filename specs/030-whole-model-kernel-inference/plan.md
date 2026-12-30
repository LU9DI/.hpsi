# Plan 030

1. `benchmarks/feature030.py`: encode to an artifact outside Git;
   inference (KV-cache batch-1 decode + prefill) in a subprocess
   per variant; synthetic smoke.
2. Measure the baseline with the current kernel; if Python lookup is the bottleneck,
   vectorize with a bounded chunk in `hpsi/codec.py` + tests.
3. Real 410m round before/after; record results and an honest G0
   verdict; full suite green; local commit.
