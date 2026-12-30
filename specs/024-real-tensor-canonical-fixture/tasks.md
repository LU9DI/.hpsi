# Feature 024 — Tasks

- [x] T001 Canonical fixture origin located in the records
      (D-15BE + branch g0-cloud), with revision/size/SHA-256
- [x] T002 Download from the pinned origin and verification of exact
      size + SHA-256 before any use
- [x] T003 G0 validation of D-15BE reproduced as far as the VM
      allows (manifest, 94 digests, Python suites); limits
      recorded (Rust/G0-09 not executed, G0 not approved)
- [x] T004 Real benchmark `benchmarks/feature024.py` + report
      in `benchmarks/results/feature024.{json,md}`
- [x] T005 Offline parser/validation/block-MSE tests
- [x] T006 Converge with real numbers and honest reading;
      ideas inventory update
- [ ] T007 Full suite green, PR opened and merged if green
