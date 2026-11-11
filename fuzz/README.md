# HPSI fuzzing

The fuzz package is isolated from the stable workspace and uses cargo-fuzz/libFuzzer with nightly Rust. The ordinary Rust test matrix does not run fuzzers; a green unit-test matrix is not evidence of sustained fuzzing.

## Targets

- `fuzz_header`: exercises the fixed-header parser with arbitrary byte slices.
- `fuzz_model_reader`: exercises complete container opening and, for accepted inputs, bounded CRC32C verification.
- `fuzz_ops_audit`: exercises `hpsi-ops` on accepted containers — provenance audit, tensor-name resolution through `resolve_vq_layout`, and the audit's set/index paths. A bounded sample of names is resolved so the target does not become a quadratic workload.
- `fuzz_ops_vq`: resolves VQ layouts from provenance, validates companion tensors, constructs `HpsiVqExecutor` and runs a bounded row-range matvec, which also covers block offsets and lengths.
- `fuzz_entry_layout`: feeds arbitrary JSON to `ArchitectureFacts::from_json` and to `validate_entry_layout` for both the manifest and source-entry contexts.

Each `hpsi-ops` target caps its input (1 MiB for containers, 256 KiB for JSON), caps resolution attempts and matvec dimensions, and returns early above those limits.

## Run locally

```sh
rustup toolchain install nightly
cargo install cargo-fuzz --locked
cargo +nightly fuzz run fuzz_header -- -max_total_time=600
cargo +nightly fuzz run fuzz_model_reader -- -max_total_time=600
cargo +nightly fuzz run fuzz_ops_audit -- -max_total_time=600
cargo +nightly fuzz run fuzz_ops_vq -- -max_total_time=600
cargo +nightly fuzz run fuzz_entry_layout -- -max_total_time=600
```

The repository also provides a manual GitHub Actions workflow named **Fuzz**. Choose **Actions → Fuzz → Run workflow** and set the duration per target. It runs both targets and uploads crash artifacts if any are produced.

To seed a run, place valid and malformed `.hpsi` examples in `fuzz/corpus/<target-name>/`. Keep minimized crashers as regression fixtures in the normal test suite before fixing the underlying issue.

`fuzz/regressions/` holds small, intentional seeds for every target: a valid header and a complete container for the reader targets, plus valid containers, duplicate provenance, large in-limit provenance, truncated containers, malformed metadata JSON, inconsistent VQ pairs, manifests and layout documents for the `hpsi-ops` targets. The corpus directory itself is ignored by Git; copy the fixtures in before a run:

```sh
cp fuzz/regressions/fuzz_ops_audit/* fuzz/corpus/fuzz_ops_audit/
```

Generated corpora, crash artifacts, and fuzz build output are local working data; do not commit them wholesale. Commit only small, intentional regression fixtures.
