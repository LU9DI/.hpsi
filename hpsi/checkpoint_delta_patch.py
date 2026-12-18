"""Exact lossless delta patch between two quantized-code checkpoints.

Opt-in, standalone, stdlib-only.  A fine-tuned / updated container usually
shares most quantized codes with its base; shipping the whole container
again wastes the download and disk that HPSI exists to save.  This slice
encodes ``base -> target`` per tile, choosing the smallest of:

- IDENTICAL  (tile unchanged: 5-byte record)
- SPARSE_XOR (varint position gaps + XOR byte per changed byte)
- DENSE_XOR  (raw XOR of the tile; wins when most bytes changed)
- RAW        (target tile with no base counterpart: length growth)

Reconstruction is byte-exact and hash-verified at both ends: the base
SHA-256 must match before any tile is emitted, and the reconstructed
target SHA-256 must match at the end or the caller must discard the
output.  This is NOT a LoRA/adapter delta (no low-rank math, no quality
change) and NOT entropy coding (rANS already exists in main): it is an
exact byte-level patch over already-quantized codes, composable with any
tile codec.  Tiles are processed one at a time; no dense weight matrix
is materialized (``dense_materialized=0``), only one tile buffer.
"""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

MAGIC = b"HPSI-CD1"
VERSION = 1
_HEADER = struct.Struct(">8sB I Q Q 32s 32s I".replace(" ", ""))
_RECORD = struct.Struct(">B I".replace(" ", ""))
MODE_IDENTICAL, MODE_SPARSE_XOR, MODE_DENSE_XOR, MODE_RAW = 0, 1, 2, 3
MAX_INPUT_BYTES = 64 * 1024 * 1024  # reference cap, labelled
MIN_TILE, MAX_TILE = 256, 1024 * 1024


class CheckpointDeltaError(ValueError):
    """Fail-closed error: no partial result is returned."""


@dataclass(frozen=True)
class DeltaStats:
    base_bytes: int
    target_bytes: int
    patch_bytes: int
    tile_size: int
    tiles: int
    identical_tiles: int
    sparse_tiles: int
    dense_tiles: int
    raw_tiles: int
    changed_bytes: int
    max_tile_buffer: int
    dense_materialized: int = 0
    downloaded_bytes: int = 0

    @property
    def ratio_vs_target(self) -> float:
        return self.patch_bytes / self.target_bytes if self.target_bytes else 0.0


@dataclass(frozen=True)
class DeltaPatch:
    data: bytes
    stats: DeltaStats


def _require_enabled(enabled: object) -> None:
    if enabled is not True:  # strict opt-in: 1 / "yes" do not count
        raise CheckpointDeltaError("checkpoint delta patch is opt-in: enabled=True required")


def _check_blob(name: str, blob: object) -> bytes:
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise CheckpointDeltaError(f"{name} must be bytes-like")
    out = bytes(blob)
    if len(out) > MAX_INPUT_BYTES:
        raise CheckpointDeltaError(f"{name} exceeds reference cap {MAX_INPUT_BYTES}")
    return out


def _check_tile_size(tile_size: object) -> int:
    if isinstance(tile_size, bool) or not isinstance(tile_size, int):
        raise CheckpointDeltaError("tile_size must be int")
    if not MIN_TILE <= tile_size <= MAX_TILE:
        raise CheckpointDeltaError(f"tile_size must be in [{MIN_TILE}, {MAX_TILE}]")
    return tile_size


def _varint_encode(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _varint_decode(buf: bytes, pos: int) -> tuple[int, int]:
    result = shift = 0
    start = pos
    while True:
        if pos >= len(buf):
            raise CheckpointDeltaError("truncated varint")
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            break
        shift += 7
        if shift > 63:
            raise CheckpointDeltaError("varint too long")
    if _varint_encode(result) != buf[start:pos]:  # canonical form only
        raise CheckpointDeltaError("non-canonical varint")
    return result, pos


def encode_delta(base: bytes, target: bytes, *, tile_size: int = 4096,
                 enabled: bool = False) -> DeltaPatch:
    _require_enabled(enabled)
    base = _check_blob("base", base)
    target = _check_blob("target", target)
    tile_size = _check_tile_size(tile_size)
    tiles = (len(target) + tile_size - 1) // tile_size
    out = bytearray(_HEADER.pack(
        MAGIC, VERSION, tile_size, len(base), len(target),
        hashlib.sha256(base).digest(), hashlib.sha256(target).digest(), tiles))
    counts = [0, 0, 0, 0]
    changed = 0
    for i in range(tiles):
        t_tile = target[i * tile_size:(i + 1) * tile_size]
        b_tile = base[i * tile_size:(i + 1) * tile_size]
        if len(b_tile) < len(t_tile):  # growth / partial overlap: raw is exact
            mode, payload = MODE_RAW, t_tile
            changed += len(t_tile)
        elif b_tile[:len(t_tile)] == t_tile:
            mode, payload = MODE_IDENTICAL, b""
        else:
            xor = bytes(b ^ t for b, t in zip(b_tile, t_tile))
            positions = [j for j, x in enumerate(xor) if x]
            changed += len(positions)
            sparse = bytearray(struct.pack(">I", len(positions)))
            prev = -1
            for j in positions:
                sparse += _varint_encode(j - prev - 1)
                sparse.append(xor[j])
                prev = j
            if len(sparse) < len(xor):
                mode, payload = MODE_SPARSE_XOR, bytes(sparse)
            else:
                mode, payload = MODE_DENSE_XOR, xor
        counts[mode] += 1
        out += _RECORD.pack(mode, len(payload))
        out += payload
    stats = DeltaStats(
        base_bytes=len(base), target_bytes=len(target), patch_bytes=len(out),
        tile_size=tile_size, tiles=tiles, identical_tiles=counts[0],
        sparse_tiles=counts[1], dense_tiles=counts[2], raw_tiles=counts[3],
        changed_bytes=changed, max_tile_buffer=tile_size)
    return DeltaPatch(data=bytes(out), stats=stats)


def apply_delta(base: bytes, patch: bytes, *, enabled: bool = False,
                emit=None) -> tuple[bytes | None, DeltaStats]:
    """Reconstruct target tile by tile.

    With ``emit`` (callable taking bytes) tiles stream out and the first
    return value is None; on any error the caller MUST discard emitted
    bytes.  Without ``emit`` the reconstructed codes are returned whole
    (codes, not a dense weight matrix).
    """
    _require_enabled(enabled)
    base = _check_blob("base", base)
    patch = _check_blob("patch", patch)
    if emit is not None and not callable(emit):
        raise CheckpointDeltaError("emit must be callable or None")
    if len(patch) < _HEADER.size:
        raise CheckpointDeltaError("patch shorter than header")
    magic, version, tile_size, base_len, target_len, base_sha, target_sha, tiles = \
        _HEADER.unpack_from(patch)
    if magic != MAGIC or version != VERSION:
        raise CheckpointDeltaError("bad magic/version")
    tile_size = _check_tile_size(tile_size)
    if base_len != len(base) or hashlib.sha256(base).digest() != base_sha:
        raise CheckpointDeltaError("base does not match patch (length/SHA-256)")
    if target_len > MAX_INPUT_BYTES:
        raise CheckpointDeltaError("target exceeds reference cap")
    if tiles != (target_len + tile_size - 1) // tile_size:
        raise CheckpointDeltaError("tile count inconsistent with target length")

    pos = _HEADER.size
    counts = [0, 0, 0, 0]
    changed = 0
    collected = bytearray() if emit is None else None
    hasher = hashlib.sha256()
    for i in range(tiles):
        if pos + _RECORD.size > len(patch):
            raise CheckpointDeltaError("truncated tile record")
        mode, payload_len = _RECORD.unpack_from(patch, pos)
        pos += _RECORD.size
        if mode > 3:
            raise CheckpointDeltaError(f"unknown tile mode {mode}")
        if pos + payload_len > len(patch):
            raise CheckpointDeltaError("truncated tile payload")
        payload = patch[pos:pos + payload_len]
        pos += payload_len
        t_len = min(tile_size, target_len - i * tile_size)
        b_tile = base[i * tile_size:i * tile_size + t_len]
        if mode == MODE_IDENTICAL:
            if payload_len or len(b_tile) != t_len:
                raise CheckpointDeltaError("identical tile without full base tile")
            tile = b_tile
        elif mode == MODE_RAW:
            if payload_len != t_len:
                raise CheckpointDeltaError("raw tile length mismatch")
            tile = payload
            changed += t_len
        elif mode == MODE_DENSE_XOR:
            if payload_len != t_len or len(b_tile) != t_len:
                raise CheckpointDeltaError("dense-xor tile length mismatch")
            tile = bytes(b ^ x for b, x in zip(b_tile, payload))
            changed += sum(1 for x in payload if x)
        else:  # SPARSE_XOR
            if len(b_tile) != t_len or payload_len < 4:
                raise CheckpointDeltaError("sparse tile without full base tile")
            (n,) = struct.unpack_from(">I", payload)
            if n == 0 or n > t_len:
                raise CheckpointDeltaError("sparse change count out of range")
            buf = bytearray(b_tile)
            p, prev = 4, -1
            for _ in range(n):
                gap, p = _varint_decode(payload, p)
                at = prev + 1 + gap
                if at >= t_len or p >= len(payload):
                    raise CheckpointDeltaError("sparse position out of range")
                if payload[p] == 0:
                    raise CheckpointDeltaError("sparse XOR byte must be non-zero")
                buf[at] ^= payload[p]
                p += 1
                prev = at
            if p != len(payload):
                raise CheckpointDeltaError("sparse payload has trailing bytes")
            tile = bytes(buf)
            changed += n
        counts[mode] += 1
        hasher.update(tile)
        if emit is None:
            collected += tile
        else:
            emit(tile)
    if pos != len(patch):
        raise CheckpointDeltaError("trailing bytes after last tile")
    if hasher.digest() != target_sha:
        raise CheckpointDeltaError("reconstructed target SHA-256 mismatch; discard output")
    stats = DeltaStats(
        base_bytes=len(base), target_bytes=target_len, patch_bytes=len(patch),
        tile_size=tile_size, tiles=tiles, identical_tiles=counts[0],
        sparse_tiles=counts[1], dense_tiles=counts[2], raw_tiles=counts[3],
        changed_bytes=changed, max_tile_buffer=tile_size)
    return (bytes(collected) if collected is not None else None), stats


def plan_delta(*, target_bytes: int, estimated_changed_fraction: float,
               max_ratio: float = 0.5, tile_size: int = 4096,
               enabled: bool = False) -> dict:
    """Pre-flight estimate; fail-closed recommendation, never a promise.

    Sparse cost model: ~3 bytes per changed byte (gap varint + XOR) plus
    per-tile record overhead, capped at the dense-XOR cost (~1.0 ratio).
    """
    _require_enabled(enabled)
    tile_size = _check_tile_size(tile_size)
    if isinstance(target_bytes, bool) or not isinstance(target_bytes, int) or target_bytes <= 0:
        raise CheckpointDeltaError("target_bytes must be a positive int")
    for name, v in (("estimated_changed_fraction", estimated_changed_fraction),
                    ("max_ratio", max_ratio)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= v <= 1.0:
            raise CheckpointDeltaError(f"{name} must be in [0, 1]")
    tiles = (target_bytes + tile_size - 1) // tile_size
    sparse_ratio = 3.0 * estimated_changed_fraction
    est_ratio = min(1.0, sparse_ratio) + (_HEADER.size + tiles * _RECORD.size) / target_bytes
    return {
        "estimated_patch_bytes": int(est_ratio * target_bytes),
        "estimated_ratio": round(est_ratio, 6),
        "recommended": est_ratio <= max_ratio,
        "note": "estimate only; encode and compare exact patch_bytes before shipping",
    }
