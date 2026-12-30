# Feature 020 — Requirements checklist

- [x] Does not depend on D1–D5 (Feature 007) or on the lineage decision
- [x] Does not use or approximate the canonical D-15 G0 fixture
- [x] Representation, rate, and artifact bytes unchanged
- [x] Encoder cost disclosed in the spec (FR-005)
- [x] Guard only where there is a guard (same init, FR-002);
      default = exact current behavior
- [x] No real-tensor claim; measurement labeled synthetic
- [x] Benchmark in a separate folder (`benchmarks/`), without touching
      old results
