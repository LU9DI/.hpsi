# Plan — Feature 001

## Deviation from README technology direction (explicit)

The README favours Rust for format/parsing. This environment has no
`cargo`/`rustc`/`uv`, so Feature 001 is implemented as a **Python 3 standard
library reference implementation**. This is not presented as the Rust core.
The binary contract (docs/hpsi_format.md) is language-neutral and fully
specified so the future Rust reader/writer must pass the same test vectors.
No third-party dependencies; NumPy is not used.

## Architecture

- `hpsi/format.py` — constants, dtypes, limits, error hierarchy, dataclasses
  for header/tensor/block descriptors, checked-arithmetic helpers.
- `hpsi/writer.py` — input validation, deterministic layout, atomic write.
- `hpsi/reader.py` — strict parser (header + directories only on open),
  random-access block reads with CRC verification, streaming verify.
- `hpsi/cli.py` — `inspect` (metadata only, text/JSON) and `verify`.
- `hpsi/__main__.py`, `tools/inspect_model/inspect.py` — entry points.
- `tests/` — unittest suite: round-trip, determinism, random access,
  malformed matrix, limits, CLI, seeded fuzz.

## Key decisions

- Fixed 64-byte header; variable tensor directory; fixed 56-byte block
  records. All integers little-endian, unsigned unless stated.
- CRC-32 for header and payloads (v0). Header CRC computed with the CRC
  field zeroed.
- Reader treats every offset/length/count as hostile: checked addition and
  multiplication, caps before allocation, overlap detection across header,
  directories and payloads.
- Writer sorts tensors by name, assigns sequential ids, aligns payloads to
  8 bytes, zero-pads, and renames a temp file into place after fsync.

## Risks

- CRC-32 detects corruption, not tampering; acceptable for v0 integrity.
- Python reference speed is irrelevant for correctness; no performance
  claims are made from it.
