"""Opt-in Reed-Solomon erasure repair for HPSI tile/shard sets.

Reference implementation (stdlib only). A payload (e.g. one container
shard or a group of tiles) is split into ``k`` data shards plus ``m``
parity shards over GF(256). Any ``k`` of the ``k + m`` framed shards
reconstruct the payload *exactly*; corrupt shards are detected by CRC32
and treated as erasures, and the repaired payload is verified against
the SHA-256 carried in every shard header before anything is returned.

This is an availability/repair mechanism, not compression: it costs
``m/k`` extra stored bytes (plus a fixed header per shard) and buys
recovery from up to ``m`` lost/corrupt shards without re-downloading.
It makes no quality, latency, or model claim. Nothing imports this
module by default; every entry point requires ``enabled=True`` exactly
(``1`` does not count) and fails closed with
:class:`TileErasureRepairError` instead of returning partial data.
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass

__all__ = [
    "TileErasureRepairError",
    "EncodedShardSet",
    "ParityPlan",
    "plan_parity",
    "encode_shards",
    "repair_payload",
    "repair_shard_set",
    "HEADER_BYTES",
    "MAX_PAYLOAD_BYTES",
]

MAGIC = b"HPSIERS1"
_VERSION = 1
# magic, version, k, m, index, payload_len, shard_len, sha256(payload), crc32
_HEADER = struct.Struct(">8sBBBBII32sI")
HEADER_BYTES = _HEADER.size  # 56
MAX_PAYLOAD_BYTES = 64 * 1024 * 1024  # labelled reference cap
_MAX_SHARDS = 255  # GF(256) row count limit for this construction


class TileErasureRepairError(ValueError):
    """Raised on any invalid input or unrecoverable shard set."""


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise TileErasureRepairError("opt-in required: enabled=True exactly")


# --- GF(256), primitive polynomial x^8+x^4+x^3+x^2+1 (0x11d), gen 2 ---
_EXP = [0] * 512
_LOG = [0] * 256
_x = 1
for _i in range(255):
    _EXP[_i] = _x
    _LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _EXP[_i] = _EXP[_i - 255]

# Per-coefficient byte translation tables: bytes.translate() does the
# GF multiply of a whole shard in C; XOR via int.from_bytes likewise.
_MUL_TABLES = [
    bytes(
        0 if (c == 0 or b == 0) else _EXP[_LOG[c] + _LOG[b]] for b in range(256)
    )
    for c in range(256)
]


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _EXP[_LOG[a] + _LOG[b]]


def _gf_div(a: int, b: int) -> int:
    if b == 0:
        raise TileErasureRepairError("GF division by zero")
    if a == 0:
        return 0
    return _EXP[(_LOG[a] - _LOG[b]) % 255]


def _gf_pow(a: int, p: int) -> int:
    if p == 0:
        return 1
    if a == 0:
        return 0
    return _EXP[(_LOG[a] * p) % 255]


def _invert_matrix(mat: list[list[int]]) -> list[list[int]]:
    """Gauss-Jordan inverse over GF(256); fail closed if singular."""
    n = len(mat)
    aug = [row[:] + [1 if i == j else 0 for j in range(n)]
           for i, row in enumerate(mat)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if aug[r][col] != 0), None)
        if pivot is None:
            raise TileErasureRepairError("singular shard matrix")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        inv_pivot = _gf_div(1, aug[col][col])
        aug[col] = [_gf_mul(v, inv_pivot) for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [v ^ _gf_mul(factor, pv)
                          for v, pv in zip(aug[r], aug[col])]
    return [row[n:] for row in aug]


def _encoding_matrix(k: int, m: int) -> list[list[int]]:
    """Systematic MDS matrix: top k rows identity, bottom m parity.

    Built as V @ inv(V_top) for a Vandermonde V with distinct row
    points, so any k rows are invertible (any k shards suffice).
    """
    n = k + m
    vandermonde = [[_gf_pow(r + 1, c) for c in range(k)] for r in range(n)]
    top_inv = _invert_matrix(vandermonde[:k])
    matrix = []
    for r in range(n):
        row = []
        for c in range(k):
            acc = 0
            for t in range(k):
                acc ^= _gf_mul(vandermonde[r][t], top_inv[t][c])
            row.append(acc)
        matrix.append(row)
    return matrix


def _combine(coeffs: list[int], shards: list[bytes], shard_len: int) -> bytes:
    """GF-linear combination of equal-length shards."""
    acc = 0
    for coeff, shard in zip(coeffs, shards):
        if coeff == 0:
            continue
        piece = shard if coeff == 1 else shard.translate(_MUL_TABLES[coeff])
        acc ^= int.from_bytes(piece, "big")
    return acc.to_bytes(shard_len, "big")


def _validate_km(k: object, m: object) -> tuple[int, int]:
    if type(k) is not int or type(m) is not int:
        raise TileErasureRepairError("k and m must be ints")
    if k < 1 or m < 1 or k + m > _MAX_SHARDS:
        raise TileErasureRepairError(
            f"need k>=1, m>=1, k+m<={_MAX_SHARDS}; got k={k}, m={m}")
    return k, m


@dataclass(frozen=True)
class ParityPlan:
    k: int
    m: int
    overhead_ratio: float  # stored data+parity bytes / payload bytes (no headers)
    tolerable_losses: int


def plan_parity(k: int, *, max_losses: int, max_overhead_ratio: float,
                enabled: bool = False) -> ParityPlan:
    """Smallest m tolerating ``max_losses`` within the overhead budget.

    Fail-closed: raises instead of silently returning a plan that
    tolerates fewer losses or exceeds the budget.
    """
    _require_enabled(enabled)
    if type(k) is not int or k < 1:
        raise TileErasureRepairError("k must be a positive int")
    if type(max_losses) is not int or max_losses < 1:
        raise TileErasureRepairError("max_losses must be a positive int")
    if type(max_overhead_ratio) not in (int, float) or max_overhead_ratio != max_overhead_ratio:
        raise TileErasureRepairError("max_overhead_ratio must be a number")
    _validate_km(k, max_losses)
    overhead = (k + max_losses) / k
    if overhead > float(max_overhead_ratio):
        raise TileErasureRepairError(
            f"tolerating {max_losses} losses at k={k} costs overhead "
            f"{overhead:.4f} > budget {float(max_overhead_ratio):.4f}")
    return ParityPlan(k=k, m=max_losses, overhead_ratio=overhead,
                      tolerable_losses=max_losses)


@dataclass(frozen=True)
class EncodedShardSet:
    shards: tuple[bytes, ...]  # k data shards then m parity, each framed
    k: int
    m: int
    payload_len: int
    shard_len: int

    @property
    def stored_bytes(self) -> int:
        return sum(len(s) for s in self.shards)

    @property
    def overhead_ratio(self) -> float:
        if self.payload_len == 0:
            return float("inf")
        return self.stored_bytes / self.payload_len


def _frame(index: int, k: int, m: int, payload_len: int,
           digest: bytes, body: bytes) -> bytes:
    crc = zlib.crc32(body) & 0xFFFFFFFF
    header = _HEADER.pack(MAGIC, _VERSION, k, m, index, payload_len,
                          len(body), digest, crc)
    return header + body


def encode_shards(payload: bytes, k: int, m: int, *,
                  enabled: bool = False) -> EncodedShardSet:
    """Split ``payload`` into k framed data shards + m parity shards."""
    _require_enabled(enabled)
    k, m = _validate_km(k, m)
    if type(payload) is not bytes:
        raise TileErasureRepairError("payload must be bytes")
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise TileErasureRepairError(
            f"payload exceeds reference cap {MAX_PAYLOAD_BYTES} bytes")
    shard_len = max(1, -(-len(payload) // k))
    padded = payload.ljust(shard_len * k, b"\x00")
    data = [padded[i * shard_len:(i + 1) * shard_len] for i in range(k)]
    matrix = _encoding_matrix(k, m)
    bodies = data + [_combine(matrix[k + j], data, shard_len)
                     for j in range(m)]
    digest = hashlib.sha256(payload).digest()
    shards = tuple(_frame(i, k, m, len(payload), digest, bodies[i])
                   for i in range(k + m))
    return EncodedShardSet(shards=shards, k=k, m=m,
                           payload_len=len(payload), shard_len=shard_len)


@dataclass(frozen=True)
class _ParsedShard:
    index: int
    k: int
    m: int
    payload_len: int
    shard_len: int
    digest: bytes
    body: bytes


def _parse(shard: object) -> _ParsedShard | None:
    """Parse one framed shard; ``None`` = erasure (corrupt/truncated).

    Structural nonsense that cannot be a shard of any set (wrong type)
    raises; anything plausibly bit-rot (bad magic/CRC/lengths) is an
    erasure so repair can proceed from the survivors.
    """
    if type(shard) is not bytes:
        raise TileErasureRepairError("shards must be bytes or None")
    if len(shard) < HEADER_BYTES:
        return None
    magic, version, k, m, index, payload_len, shard_len, digest, crc = \
        _HEADER.unpack(shard[:HEADER_BYTES])
    body = shard[HEADER_BYTES:]
    if magic != MAGIC or version != _VERSION:
        return None
    if k < 1 or m < 1 or k + m > _MAX_SHARDS or index >= k + m:
        return None
    if payload_len > MAX_PAYLOAD_BYTES:
        return None
    if shard_len != max(1, -(-payload_len // k)) or len(body) != shard_len:
        return None
    if (zlib.crc32(body) & 0xFFFFFFFF) != crc:
        return None
    return _ParsedShard(index, k, m, payload_len, shard_len, digest, body)


def _collect(shards) -> tuple[list[_ParsedShard], _ParsedShard]:
    """Validate a shard collection; return (unique valid, reference)."""
    if shards is None:
        raise TileErasureRepairError("shards must be an iterable")
    try:
        items = list(shards)
    except TypeError as exc:
        raise TileErasureRepairError("shards must be an iterable") from exc
    valid: dict[int, _ParsedShard] = {}
    reference: _ParsedShard | None = None
    for item in items:
        if item is None:
            continue
        parsed = _parse(item)
        if parsed is None:
            continue  # corrupt shard = erasure
        if reference is None:
            reference = parsed
        elif (parsed.k, parsed.m, parsed.payload_len, parsed.shard_len,
              parsed.digest) != (reference.k, reference.m,
                                 reference.payload_len,
                                 reference.shard_len, reference.digest):
            raise TileErasureRepairError(
                "shards from different sets/payloads mixed")
        previous = valid.get(parsed.index)
        if previous is not None and previous.body != parsed.body:
            raise TileErasureRepairError(
                f"conflicting valid shards for index {parsed.index}")
        valid[parsed.index] = parsed
    if reference is None:
        raise TileErasureRepairError("no valid shards supplied")
    if len(valid) < reference.k:
        raise TileErasureRepairError(
            f"unrecoverable: {len(valid)} valid shards, need {reference.k} "
            f"(tolerates {reference.m} losses)")
    return [valid[i] for i in sorted(valid)], reference


def _recover_data(valid: list[_ParsedShard],
                  reference: _ParsedShard) -> list[bytes]:
    k, m, shard_len = reference.k, reference.m, reference.shard_len
    chosen = valid[:k]
    if [s.index for s in chosen] == list(range(k)):
        return [s.body for s in chosen]
    matrix = _encoding_matrix(k, m)
    inverse = _invert_matrix([matrix[s.index] for s in chosen])
    bodies = [s.body for s in chosen]
    return [_combine(inverse[r], bodies, shard_len) for r in range(k)]


def repair_payload(shards, *, enabled: bool = False) -> bytes:
    """Reconstruct the exact payload from any k valid framed shards.

    ``None`` entries and CRC-corrupt shards count as erasures. Raises
    (returning nothing) on mixed sets, conflicting duplicates, fewer
    than k valid shards, or a SHA-256 mismatch after reconstruction.
    """
    _require_enabled(enabled)
    valid, reference = _collect(shards)
    data = _recover_data(valid, reference)
    payload = b"".join(data)[:reference.payload_len]
    if hashlib.sha256(payload).digest() != reference.digest:
        raise TileErasureRepairError(
            "reconstructed payload fails SHA-256 verification")
    return payload


def repair_shard_set(shards, *, enabled: bool = False) -> EncodedShardSet:
    """Reconstruct the payload and re-emit the full k+m framed set."""
    _require_enabled(enabled)
    valid, reference = _collect(shards)
    payload = repair_payload([_frame(s.index, s.k, s.m, s.payload_len,
                                     s.digest, s.body) for s in valid],
                             enabled=True)
    return encode_shards(payload, reference.k, reference.m, enabled=True)
