# Convergence — Feature 001

Verified 2026-12-08 with Python 3.12.3, standard library only.

| Criterion | Evidence |
|---|---|
| AC-001 round-trip | `tests/test_container.py::test_round_trip_metadata_and_blocks` |
| AC-002 determinism | `test_determinism` (input order shuffled, bytes identical) |
| AC-003 random access | `test_random_access_ignores_corrupt_neighbour` |
| AC-004 inspect w/o payloads | `tests/test_cli_fuzz.py::test_inspect_corrupt_payload_still_works_verify_fails` |
| AC-005 malformed matrix | `tests/test_malformed.py` (header, directories, limits) |
| AC-006 seeded fuzz | `test_seeded_mutations_never_crash_unhandled` (600 mutations, seed 20261208) |

Command: `python3 -m unittest discover -s tests -v` → 33 tests, OK.

Deviations: Python reference instead of Rust (no cargo/rustc/uv in the
environment), documented in plan.md. No quantization, inference, benchmark
or compression claims in this feature. Next: Feature 002 spec (encoded
matrix operator) only after review of this container contract.
