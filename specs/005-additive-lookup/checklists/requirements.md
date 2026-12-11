# Feature 005 — Requirements checklist

- [x] Every FR maps to code and at least one test or benchmark field
- [x] Before/after measured in the same run, interleaved, same protocol
      as Feature 003/004 (matrix, seeds, held-out split, warmup + 7 trials)
- [x] Both additive variants (2 and 4 stages) measured; stage-count
      scaling of the gather cost is part of the verdict
- [x] Codes transpose cost inside the measured kernel (FR-002)
- [x] No-dense-reconstruction instrumented, not asserted (FR-001/004)
- [x] Artifact bytes from the actual container file (FR-005)
- [x] Held-out split excluded from fitting; tables built from runtime
      inputs only, no calibration memorization
- [x] Negative result is an accepted, reportable outcome (AC-002)
- [x] No theoretical number presented as measured (constitution #3)
