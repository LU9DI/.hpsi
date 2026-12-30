# Feature 014 — Tasks

- [x] T001 Measured prototype: 4 full restarts at 512x512
      (2/4 stages) — best final −0,47% at 2 stages, baseline
      wins at 4; best greedy ≠ best final at 4 stages, which
      motivates finalist + baseline guard — numbers in the converge
- [x] T002 Spec/plan from the open item in the 013 converge
- [x] T003 `train_additive_multirestart` in the codec (two phases,
      FR-003 guard, moments 009)
- [x] T004 Guard/rate/determinism/validation tests
- [x] T005 Synthetic benchmark in `benchmarks/feature014.py` +
      report at test scale, with caveats
- [x] T006 Converge with real numbers and honest reading
- [ ] T007 Rate-distortion at 4096 scale and/or real tensor — blocked:
      encode cost and D-15 G0 fixture unavailable; owner's decision
