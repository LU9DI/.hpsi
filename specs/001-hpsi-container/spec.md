# Feature 001 — HPSI container and block reader

Status: Implemented (Python reference; see plan.md for the Rust deviation note)

## User story

As an HPSI developer, I can write a synthetic tensor set into a versioned
`.hpsi` container and reopen it, inspect its metadata without loading tensor
payloads, and read individual blocks by random access with integrity checks —
so that later codec/runtime features build on a safe, deterministic format.

## Scope

In scope: minimal v0 header, tensor directory, block directory, checksum
contract, writer, strict reader, inspection CLI, malformed/truncated tests.
Out of scope: quantization, codebooks, inference kernels, MoE, model
conversion, compression claims.

## Functional requirements

- FR-001: The container starts with a fixed 64-byte little-endian header:
  magic `HPSI`, major/minor version, flags, header size, tensor-directory
  offset/length, block-directory offset/length, total file length, header
  CRC-32. Unknown major versions and unknown flag bits are rejected.
- FR-002: The tensor directory records, per tensor: unique id, unique name,
  rank, shape, logical dtype, codec id, logical byte length, first block and
  block count. Only codec 0 (raw stored bytes) exists in v0.
- FR-003: The block directory records, per block: unique id, owning tensor,
  index within the tensor, logical offset/length, payload offset/stored
  length, codec id and payload CRC-32.
- FR-004: Blocks of a tensor are contiguous in logical space, cover exactly
  the tensor's logical bytes, and are independently addressable.
- FR-005: The writer is deterministic: identical inputs produce identical
  bytes (stable ordering, no timestamps). It validates inputs before writing
  and writes atomically (temp file + rename).
- FR-006: The reader validates, before any payload access: magic, version,
  flags, header CRC, directory bounds, counts against configured limits,
  duplicate ids/names, shape product overflow, dtype/codec validity,
  block/tensor cross-references, logical coverage, payload bounds and
  non-overlap with header/directories/other payloads.
- FR-007: Opening a container reads only the header and directories, never
  payload bytes. Inspection therefore succeeds even if a payload is corrupt.
- FR-008: Reading a block seeks directly to its payload, reads exactly the
  stored length, and verifies CRC-32 before returning bytes. Post-open
  mutation hardening adds one end re-pin per block read (header +
  directories + alignment padding + past-EOF probe) before bytes are
  returned; no other payload is read. That re-pin cost is the accepted
  trade-off for fail-closed directory/length/padding mutation detection
  at read time, not only at verify() time.
- FR-009: Allocation is bounded by configurable limits (file size, tensor
  count, block count, directory bytes, block bytes, rank, name length,
  dimension, logical tensor bytes). Violations raise deterministic errors.
- FR-010: An inspection CLI prints metadata (text or JSON) without loading
  payloads; a separate verify command checks every block checksum.

## Acceptance criteria

- AC-001: Round-trip: write ≥2 tensors (multi-block included), reopen,
  metadata matches, every block reads back byte-identical.
- AC-002: Determinism: two writes of the same input are byte-identical.
- AC-003: Random access: reading block k does not require reading other
  blocks; a corrupt neighbouring payload does not affect it.
- AC-004: Inspection does not load payloads (corrupt payload still inspects;
  verify reports the corruption).
- AC-005: Malformed inputs are rejected with specific errors: bad magic,
  unsupported major version, unknown flags, bad header CRC, truncated file,
  out-of-bounds directory/payload offsets, duplicate tensor id/name, duplicate
  block id, unknown tensor reference, logical coverage gaps/overlaps,
  overlapping payloads, shape overflow, count/limit violations.
- AC-006: A seeded fuzz pass over mutated containers never crashes with an
  unhandled exception type and never allocates beyond limits.

## Clarifications (resolved)

- Endianness: little-endian everywhere, explicit in every struct format.
- Checksum: CRC-32 (IEEE, `zlib.crc32`) for header and each payload in v0;
  the algorithm is fixed by format version, not negotiated per file.
- Empty tensors: rank ≥1 with all dimensions ≥1 in v0; zero-element tensors
  are rejected by writer and reader (revisit with a minor version if needed).
- Names: 1–128 chars from `[A-Za-z0-9_.\-]`, unique, stable-sorted by writer.
- Block size: writer parameter, default 256 KiB, range 1 byte–64 MiB.
- Alignment: payloads start at 8-byte-aligned offsets; reader does not
  require alignment (forward compatibility).
- Unreferenced bytes (2026-12-11 audit B-01/B-02): in a minor the reader
  fully knows (<= 1) gaps of >= 8 bytes between header/directories/
  payloads (or trailing) are rejected at open and non-zero alignment
  padding is rejected by verify; a newer minor is accepted and its
  unreferenced regions treated as skippable optional additions, with
  mandatory features gated by flags/codecs/major as before.
