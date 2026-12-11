# Feature 004 — Requirements checklist

- [x] Every FR maps to code and at least one test or benchmark field
- [x] Before/after measured in the same run, interleaved, same protocol
      as Feature 003 (matrix, seeds, held-out split, warmup + 7 trials)
- [x] Codes transpose cost inside the measured kernel (FR-002)
- [x] No-dense-reconstruction instrumented, not asserted (FR-001/004)
- [x] Artifact bytes from the actual container file (FR-005)
- [x] Held-out split excluded from fitting; table built from runtime
      inputs only, no calibration memorization
- [x] Negative result is an accepted, reportable outcome (AC-002)
- [x] No theoretical number presented as measured (constitution #3)
