# Tasks — Feature 001

- [x] T001 Constitution (`.specify/memory/constitution.md`)
- [x] T002 Specification + clarifications (`spec.md`)
- [x] T003 Plan with explicit Python-reference deviation (`plan.md`)
- [x] T004 Requirements checklist (`checklists/requirements.md`)
- [x] T005 Cross-artifact analysis (`analyze.md`)
- [x] T006 Format constants, errors, limits, descriptors (`hpsi/format.py`)
- [x] T007 Deterministic atomic writer (`hpsi/writer.py`)
- [x] T008 Strict reader, random-access blocks, verify (`hpsi/reader.py`)
- [x] T009 Inspection CLI (`hpsi/cli.py`)
- [x] T010 Tests: round-trip, determinism, random access (`tests/test_container.py`)
- [x] T011 Tests: malformed matrix + limits (`tests/test_malformed.py`)
- [x] T012 Tests: CLI + seeded fuzz (`tests/test_cli_fuzz.py`)
- [x] T013 Format documentation (`docs/hpsi_format.md`)
- [ ] T014 CI workflow (`.github/workflows/ci.yml`) — BLOCKED 2026-12-11: no `.github/` exists in the repo (audit M-01); awaiting Lucas's Workflows-permission decision. Previously marked done in error; "tests green" is a local run until then.
- [x] T015 Convergence check (`converge.md`)
- [x] T016 Audit hardening 2026-12-11: unreferenced-byte accounting in known minors, writer typed input errors (tests in `tests/test_security_audit.py`)
