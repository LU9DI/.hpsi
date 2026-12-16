# HPSI threat model (alpha / research preview)

Scope: the `.hpsi` container reader/writer, CLI, codec kernels, and
the experimental pipeline in this repository. This is a launch
checklist document, not a security audit; no audit has been performed.

## Assets and trust boundaries

- **Model files are untrusted input** (constitution §6). A `.hpsi`
  container from any source must not cause out-of-bounds reads,
  unbounded allocation, silent data corruption, or code execution.
- **Integrity/provenance:** checksums (CRC-32 per block, header CRC)
  detect corruption; they are not authenticity. Provenance signatures
  (opt-in, hybrid Ed25519 + ML-DSA, `hpsi/provenance.py`) are verified
  only when a policy with pinned trusted keys is supplied; absence of
  a policy means the envelope is *not* verified and must not be
  presented as trusted.
- **Benchmark integrity:** results are only as trustworthy as their
  recorded artifacts. Selection on calibration text and verdicts on
  fresh slices, honest byte accounting including overhead, and
  publishing negative verdicts are part of the measurement protocol,
  not optional reporting choices.

## Threats and current mitigations

| Threat | Mitigation in tree | Residual risk |
|---|---|---|
| Malformed container (bad offsets/lengths, overlaps, trailing bytes) | Bounds-checked parsing, checked arithmetic, allocation caps, deterministic errors (`docs/hpsi_format.md` invariants), CLI fuzz tests, exhaustive single-byte mutation corpus (`tests/test_reader_mutation_fuzz.py`: every offset, truncation and trailing append either rejected at open or fails `verify()`, never silently corrupt) plus CRC-recomputed semantic mutations (`tests/test_reader_crc_recomputed_mutations.py`: header/tensor/block fields re-sealed with correct CRCs still rejected by semantic validation at open) and deterministic multi-byte mutations (`tests/test_reader_multibyte_mutation_fuzz.py`: seeded 2-16 byte mutations, range overwrites, paired header fields re-sealed -- never silently corrupt) and out-of-contract handle reads (`tests/test_reader_hostile_handle.py`: read(n) returning >n or non-bytes rejected deterministically at open/payload/verify instead of hanging or unbounded allocation) and out-of-contract seek/tell (`tests/test_reader_hostile_seek_tell.py`: non-int tell, mislanding/no-op seek, raising seek/tell/read rejected deterministically (use-after-close keeps pinned ValueError), lying tell cannot hide trailing bytes, seek returning None still accepted) and post-open mutation (`tests/test_reader_post_open_mutation.py`: append/truncate after open and same-size header/directory swaps rejected by verify()'s length+directory-digest re-pin at the end of each CRC pass and read_block()'s single end re-pin before bytes return (mutation landing before/mid-read, incl. same-size directory swap, rejected too; one re-pin, not start+end, to halve the FR-008 header+directory read cost); lying tell cannot hide a post-open append (re-pin probes past pinned EOF) and non-zero alignment padding flipped after open rejected at read_block/verify; restoring original bytes verifies again; mutation landing during open itself (torn parse: append/truncate/header-directory flip after the length probe or after those bytes were read) rejected at open by end-of-parse length+directory-digest re-pin, padding still verify-only; zero-length range/empty-tensor reads re-pin too instead of returning b"" after append/close; payload flipped after its block passed CRC during verify()'s first pass rejected by a second CRC pass, flip during the second pass itself remains an inherent TOCTOU window) | Parser bugs remain possible; in-tree corpus is not an external audit/fuzz campaign, none recorded |
| Unknown version/flags/codec silently misread | Rejected (`UnsupportedVersionError`), never guessed (constitution §7) | Future minor-version additions need the same discipline |
| Corrupted payload reaching kernels | Block checksum verification before payload use; `hpsi verify` | CRC-32 is corruption detection, not tamper resistance |
| Forged/tampered artifact presented as genuine | Opt-in provenance verification, fail-closed when policy set; overhead counted in compression | Default path does not verify; key management is the operator's problem |
| Resource exhaustion via crafted shapes | Shape/product checks, kernel limits (`KernelLimits`), input validation on token ids; extreme declared counts/sizes/offsets (field maxima, CRCs re-sealed) pinned as rejected before proportional allocation (`tests/test_reader_resource_bounds.py`, peak < 1 MiB); `inspect --json` enforces its byte cap while streaming, without materialising metadata/JSON first (`tests/test_cli_inspect_json_bounded.py`); experimental-pipeline manifest capped at 16 MiB by descriptor size before materialising/JSON-parsing it (same cap enforced on write) and v4 aux freq tables refused by exact descriptor size before reading (`tests/test_pipeline_manifest_bounded.py`) | Whole-model encode/inference memory on real artifacts not yet bounded by measurement (G0/T18) |
| Overclaimed results (compression/quality/speed) | Measured-never-claimed discipline, pre-registered thresholds, negative results recorded, G0 explicitly not approved | Social/process risk; mitigated by review, not code |
| Supply chain (dependencies) | Core is stdlib-only; NumPy only for codec/benchmarks (`numpy>=1.26,<3`); `cryptography` only for opt-in provenance; declared-dependency SBOM in tree (`sbom.cdx.json`, CycloneDX, regenerated/pinned by `tools/sbom.py` + `tests/test_sbom.py`) | SBOM records declared ranges only — no resolved lockfile, pinned versions or hashes yet; CI not yet green on GitHub |

## Out of scope (today)

Network transport, multi-user serving, MoE routing, GPU kernels, and
the Aurix integration are not implemented; their threat models do not
exist yet and must be written before those surfaces ship. Metadata
privacy / post-quantum transport are project goals, not current
properties of this code.

## Disclosure

See `SECURITY.md`.
