# Feature 007 — Tasks

Status: proposed. No implementation task starts before Lucas decides
D1–D5 in `spec.md`.

- [x] T001 Draft spec from audit M-02/M-04 with decisions D1–D5 and
      recorded blockers (D-15 G0 fixture, CI/Workflows permission)
- [ ] T002 Lucas decides D1–D5 (threat model, hash/signature,
      descriptor encoding, version bump, Rust-lineage relation)
- [ ] T003 Clarify + plan + checklist + analyze (Spec Kit sequence)
- [ ] T004 Format change in `docs/hpsi_format.md` with versioning and
      migration rules
- [ ] T005 Writer/reader integrity records and descriptor validation
- [ ] T006 Loader reconstructing representations from file contents
      only; benchmarks reload through it
- [ ] T007 Tests: tamper matrix, descriptor mismatch, round-trip,
      fuzz; full suite green with clean tree
- [ ] T008 Converge report against this spec
