# Feature 006 — Requirements checklist

- [x] Every FR maps to code and at least one test or benchmark field
- [x] Before/after measured in the same run, interleaved, same protocol
      as Feature 003/004/005 (matrix, seeds, held-out split, warmup +
      7 trials)
- [x] Both scaled variants (post-hoc, normalized) and INT2 measured;
      scale rate counted in artifact bytes and bits/weight
- [x] Codes transpose cost inside the measured kernel (FR-004)
- [x] No-dense-reconstruction instrumented, not asserted (FR-004/005)
- [x] Artifact bytes from the actual container file (FR-005)
- [x] Held-out split excluded from fitting; scales fit on weights
      (encoder-side data), tables built from runtime inputs only
- [x] Negative / not-worth-the-rate result is an accepted, reportable
      outcome (AC-001)
- [x] No theoretical number presented as measured (constitution #3);
      prototype numbers in plan/analyze are labelled as prototypes
