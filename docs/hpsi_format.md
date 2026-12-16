# HPSI container format — v0.2

Language-neutral binary contract implemented by the Python reference in
`hpsi/` (Feature 001). A future Rust implementation must produce and accept
identical bytes for identical inputs. All integers are little-endian.

## Header (64 bytes, offset 0)

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | Magic `HPSI` |
| 4 | 2 | Major version (0) |
| 6 | 2 | Minor version (2) |
| 8 | 4 | Flags (bit 0 = directory CRC-32 present; unknown bits rejected) |
| 12 | 4 | Header size (64) |
| 16 | 8 | Tensor directory offset |
| 24 | 8 | Tensor directory length |
| 32 | 8 | Block directory offset |
| 40 | 8 | Block directory length |
| 48 | 8 | Total file length |
| 56 | 4 | Header CRC-32 (computed with this field zeroed) |
| 60 | 4 | Directory CRC-32 when flag bit 0 set, else reserved = 0 |

Directory CRC-32 (minor 2, flag bit 0): CRC-32 over the exact stored
tensor-directory bytes followed by the exact stored block-directory
bytes, verified at open before either directory is parsed. Zero byte
growth versus 0.1 (same layout/offsets); pre-0.2 readers fail closed
on the unknown flag / non-zero reserved field. Legacy 0.1 containers
(flag 0, reserved 0) remain readable, without directory integrity.
A minor-2 header without flag bit 0 is rejected (downgrade); a newer
minor carrying flag bit 0 is verified identically. CRC-32 detects
accidental corruption, not tampering (see provenance signing).

## Tensor directory

`u32 count`, then per tensor: `u32 id`, `u16 name_len`, `u8 rank`,
`u8 dtype`, `u16 codec`, name bytes (ASCII `[A-Za-z0-9_.\-]{1,128}`, exactly; "." and ".." rejected),
`rank × u64 shape`, `u64 logical_bytes`, `u32 first_block`,
`u32 block_count`. No trailing bytes allowed.

Dtypes: 1=u8, 2=i8, 3=f16, 4=f32, 5=i32, 6=i64. Codecs: 0=raw stored
bytes (only codec in v0; stored length must equal logical length).

## Block directory

`u32 count`, then fixed 56-byte records: `u32 block_id`, `u32 tensor_id`,
`u32 block_index`, `u32 reserved=0`, `u64 logical_offset`,
`u64 payload_offset`, `u64 stored_length`, `u64 logical_length`,
`u32 payload_crc32`, `u16 codec`, `u16 flags=0`.

## Invariants enforced by the reader

- Declared file length equals actual length; directories lie inside the
  file and overlap neither the header nor each other.
- Tensor ids/names and block ids are unique; block tensor references exist;
  block codec equals tensor codec.
- Shape product (checked arithmetic) × dtype size equals logical bytes.
- Per tensor, block indices are 0..n-1, logical ranges are contiguous and
  cover exactly the logical bytes.
- Payload ranges lie inside the file and overlap neither header,
  directories, nor each other.
- In a minor version the reader fully knows (<= 2), every byte belongs
  to the header, a directory or a payload, apart from alignment
  padding of fewer than 8 bytes; larger unreferenced gaps are rejected
  at open and non-zero padding is rejected by `verify()`. In a newer
  minor, unreferenced regions may be optional additions and are
  skipped (see Versioning).
- Configurable limits cap file size, counts, directory bytes, block bytes,
  tensor bytes, rank, dimension and name length before allocation. The
  defaults are generous (16 GiB file, 100k tensors, 1M blocks);
  `STRICT_LIMITS` is an opt-in tighter profile (256 MiB file, 4096
  tensors, 65536 blocks, 4 MiB directories) for loaders that accept
  containers from untrusted sources. Block lookup by
  (tensor, block index) is O(1). The `inspect --json` CLI refuses output
  over a byte cap (16 MiB by default, `--max-json-bytes` to raise it)
  instead of emitting unbounded metadata, enforcing the cap while
  streaming descriptor-by-descriptor so refusal does not first
  materialise the metadata dicts or the JSON string
  (`tests/test_cli_inspect_json_bounded.py`).
- Opening reads header + directories only. Block reads seek to the payload
  and verify CRC-32 before returning bytes. `read_tensor` joins a
  tensor's blocks (materialising it, bounded by limits);
  `iter_tensor_blocks` streams them one at a time. `HpsiReader.open` requires a
  regular file: FIFOs, devices and directories are rejected without
  blocking (`O_NONBLOCK` + `fstat`). Symlinks are followed by default;
  `follow_symlinks=False` (CLI `--no-follow-symlinks`) refuses a symlinked
  path atomically for untrusted paths.

## Writer determinism

Tensors sorted by name, sequential ids, first payload 8-byte-aligned
(blocks then contiguous), zero padding, no timestamps: identical inputs produce identical bytes. Writes
are atomic (temp file, fsync, rename, parent-directory fsync on POSIX so
the rename itself is durable). Permission bits: explicit `mode=`, else
the existing destination's bits, else `0o666 & ~umask` -- never the
temp file's `0o600` by accident. A symlink destination is replaced
itself, never followed.

## Versioning

Major bump: old readers cannot safely interpret the layout. Minor bump:
optional additions old readers may skip. Unknown major versions, flag bits
and codecs are rejected with `UnsupportedVersionError`. An unknown minor
above the reader's is therefore accepted (its additions are optional by
definition; anything mandatory must use a flag/codec/major bump), while a
known minor is held to full byte accounting (see Invariants). Minor 2 is
the exception that proves the rule: its directory CRC is mandatory, so it
is signalled with flag bit 0 and pre-0.2 readers reject 0.2 containers
fail-closed instead of skipping the feature.
