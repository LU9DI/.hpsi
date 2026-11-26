# HPSI fuzzing

The fuzz package is isolated from the stable workspace and uses cargo-fuzz/libFuzzer with nightly Rust. The ordinary Rust test matrix does not run fuzzers; a green unit-test matrix is not evidence of sustained fuzzing.

## Targets

- `fuzz_header`: exercises the fixed-header parser with arbitrary byte slices.
- `fuzz_model_reader`: exercises complete container opening and, for accepted inputs, bounded CRC32C verification.
- `fuzz_ops_audit`: exercises `hpsi-ops` on accepted containers — provenance audit, tensor-name resolution through `resolve_vq_layout`, and the audit's set/index paths. A bounded sample of names is resolved so the target does not become a quadratic workload.
- `fuzz_ops_vq`: resolves VQ layouts from provenance, validates companion tensors, constructs `ProjectionExecutor` and runs a bounded row-range matvec, which also covers block offsets and lengths.
- `fuzz_entry_layout`: feeds arbitrary JSON to `ArchitectureFacts::from_json` and to `validate_entry_layout` for both the manifest and source-entry contexts.
- `fuzz_manifest_v2`: feeds arbitrary bytes to the version 2 manifest parser and checks two properties it promises: the policy is the one the declared version selects, and parsing the same bytes twice produces the same facts. Accepted documents are also walked through `effective_orientation` and the layout table.
- `fuzz_manifest_v3`: feeds arbitrary bytes to the version 3 verifier with a fixed valid source. It asserts that the verifier never panics, that the exit code is one of the three the contract defines, that every line names a code from the closed catalogue of 71, that the report is sorted and that the same bytes always produce the same report. A schema failure must be the only line.
- `fuzz_manifest_audit`: resolves roles end to end. The input is a manifest; the containers are built in memory from constants, one per container-side claim state (explicit role, `unknown`, no role) plus a container no manifest names. It asserts that a manifest-supplied role implies a verified identity and never produces agreement, that `unknown` is never read as agreement, that a conflict resolves nothing, and that a rejected manifest changes no audit outcome.
- `fuzz_manifest_v3_container`: the binding plane on arbitrary bytes. The input is a length-prefixed pair — four little-endian bytes naming the document length, that many bytes XOR-ed onto the pinned document, and the rest a whole HPSI artifact — so the target reaches the planes that only exist when both sides agree about which model this is. It asserts no panic, an exit code inside the contract's three, codes from the closed catalogue, sorted planes, identical reports for identical bytes, a schema failure as the only line, and that a `binding` violation stops the run. Six tracked seeds in `fuzz/regressions/fuzz_manifest_v3_container/`.

Each `hpsi-ops` target caps its input (1 MiB for containers, 256 KiB for JSON), caps resolution attempts and matvec dimensions, and returns early above those limits. The manifest targets sample at most 16 entries per document, so a manifest that declares a million entries cannot turn one run into unbounded work.

## The nine targets, and where each one runs

`fuzz_manifest_v3_container` was added with the binding plane (P0-4Q) and, like the rest, is built and smoke-tested by CI. Before B3.2 the smoke list named five of the nine, so this target and `fuzz_manifest_v3` were never executed (audit B3.1 §5.7).

| Target | Input exercised | Tracked seeds | `-max_len` |
| --- | --- | --- | --- |
| `fuzz_header` | fixed-header parser | 1 | 4 096 |
| `fuzz_model_reader` | container opening + CRC32C | 1 | 1 048 576 |
| `fuzz_ops_audit` | provenance audit, name resolution | 8 | 1 048 576 |
| `fuzz_ops_vq` | VQ layout, executor, bounded matvec | 4 | 1 048 576 |
| `fuzz_entry_layout` | `ArchitectureFacts` / layout matrix | 5 | 262 144 |
| `fuzz_manifest_v2` | v2 manifest parser and policy | 15 (shared) | 1 048 576 |
| `fuzz_manifest_v3` | v3 verifier, four planes | 1 (the pinned document) | 1 048 576 |
| `fuzz_manifest_v3_container` | v3 verifier + container binding plane | 6 | 1 048 576 |
| `fuzz_manifest_audit` | role resolution end to end | 15 (shared) | 1 048 576 |

`fuzz_manifest_v3` has no directory of its own because its input *is* a document: CI seeds it with `tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json`, the same pinned document the target reads at run time, instead of tracking a second copy that could drift.

The six tracked `fuzz_manifest_v3_container` seeds are `bound.bin`, `conflicting-classes.bin`, `duplicate-provenance.bin`, `legacy.bin`, `malformed-declaration.bin` and `quantized-without-digest.bin`. They were authored as `[u32 LE length][document][container]` triples, and their document segment is byte-identical to `tests/fixtures/manifest_v3/container/documents/manifest-clean.json`. The target reads that segment as XOR deltas over the pinned `real-pythia70m/manifest-v3.json` document, so as committed all six decode to a document that fails the `schema` plane and the run stops there. Every smoke loads them (`seed corpus: files: 6`) but they do not reach `binding` on their own; a prefix of zero deltas does reach that plane (with binding violations), and the in-process structural campaign in `crates/hpsi-ops/tests/manifest_v3_container_fuzz.rs` pairs these same containers with their own document fixture. See audit B3.2 §5.4.

## What CI runs, and what it does not

`ci.yml` runs a **smoke test**, not a campaign: every target is built and executed for `-runs=300` with `-seed=1 -reload=0`, `-rss_limit_mb=2048` and `-timeout=25` per input, on the pinned `nightly-2026-11-05` toolchain, inside a 30-minute job. It proves that every target compiles, starts, loads its seeds and reports coverage; it is **not** evidence of sustained fuzzing and no coverage percentage is asserted.

Longer runs are the manual **Fuzz** workflow (`fuzz.yml`), which takes duration, run count, RSS limit and per-input timeout as inputs and runs all nine targets as a matrix. Neither workflow runs on a schedule: the 35 CPU-hours/week and 168 CPU-hours/release budgets remain unauthorized (see `docs/audits/2026-11-09-hpsi-fuzz-license-policy.md`).

## Run locally

```sh
rustup toolchain install nightly
cargo install cargo-fuzz --locked
cargo +nightly fuzz run fuzz_header -- -max_total_time=600
cargo +nightly fuzz run fuzz_model_reader -- -max_total_time=600
cargo +nightly fuzz run fuzz_ops_audit -- -max_total_time=600
cargo +nightly fuzz run fuzz_ops_vq -- -max_total_time=600
cargo +nightly fuzz run fuzz_entry_layout -- -max_total_time=600
cargo +nightly fuzz run fuzz_manifest_v2 -- -max_total_time=600
cargo +nightly fuzz run fuzz_manifest_v3 -- -max_total_time=600
cargo +nightly fuzz run fuzz_manifest_audit -- -max_total_time=600
cargo +nightly fuzz run fuzz_manifest_v3_container -- -max_total_time=600
```

The repository also provides a manual GitHub Actions workflow named **Fuzz**. Choose **Actions → Fuzz → Run workflow** and set the duration per target. It runs all nine targets as a matrix and uploads crash artifacts if any are produced.

To seed a run, place valid and malformed `.hpsi` examples in `fuzz/corpus/<target-name>/`. Keep minimized crashers as regression fixtures in the normal test suite before fixing the underlying issue.

`fuzz/regressions/` holds small, intentional seeds for every target: a valid header and a complete container for the reader targets, plus valid containers, duplicate provenance, large in-limit provenance, truncated containers, malformed metadata JSON, inconsistent VQ pairs, manifests and layout documents for the `hpsi-ops` targets. The corpus directory itself is ignored by Git; copy the fixtures in before a run:

```sh
cp fuzz/regressions/fuzz_ops_audit/* fuzz/corpus/fuzz_ops_audit/
cp fuzz/regressions/manifests/* fuzz/corpus/fuzz_manifest_v2/
cp fuzz/regressions/manifests/* fuzz/corpus/fuzz_manifest_audit/
cp fuzz/regressions/fuzz_manifest_v3_container/* fuzz/corpus/fuzz_manifest_v3_container/
cp tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json    fuzz/corpus/fuzz_manifest_v3/pythia70m-document.json
```

The manifest corpus lives in `fuzz/regressions/manifests/` rather than under one target, because both manifest targets seed from the same documents and a copy per target would let the two drift apart. Its seeds are pinned by `crates/hpsi-ops/tests/manifest_fuzz_regressions.rs`, which states the expected verdict for each one, and by `tests/test_manifest_corpus_parity.py`, which checks that the Rust and Python auditors reach the same verdict on every seed.

Generated corpora, crash artifacts, and fuzz build output are local working data; do not commit them wholesale. Commit only small, intentional regression fixtures.
