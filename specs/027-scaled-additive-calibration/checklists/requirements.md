# Feature 027 — Requirements checklist

- [x] Each FR maps to code and a test or benchmark field
- [x] Calibration and evaluation on distinct texts; fixture with
      size+SHA-256 checked before use; model outside Git
- [x] bpw counts codes+codebooks+scales (and packed+scales for INT)
- [x] Dense-free kernel instrumented (KernelStats/tracemalloc)
- [x] A result behind INT is reportable; G0 not approved without
      evidence of a heavy local model at very low cost
- [x] No theoretical number presented as measured
