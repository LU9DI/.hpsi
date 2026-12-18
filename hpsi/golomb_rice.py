"""Opt-in Golomb-Rice coding for nonnegative integers (shadow, stdlib only).

Idea: sparse structures in a compressed model -- gaps between nonzero
weights, magnitudes of quantized codes, run lengths -- are typically
geometric-like: small values dominate, large values are rare.  Rice coding
(parameter ``k``, divisor ``2**k``) writes each value ``v`` as a unary
quotient ``q = v >> k`` (``q`` one-bits then a zero-bit) followed by the
``k``-bit remainder.  No frequency table, no arithmetic state, O(1) decoder
state: the only shared metadata is ``k`` and the value count.  For a
geometric source with the right ``k`` the average length is within a
fraction of a bit of the source entropy.

Honest costs, by construction: this is *not* a replacement for the rANS
entropy coder already in the repo -- where a true distribution is known
and a table/state is acceptable, rANS is at least as good.  Rice wins only
on simplicity/streaming for geometric-like streams.  It also expands data
that is not geometric: uniform large values cost more than fixed-width,
and a single huge outlier with a small ``k`` costs a unary run proportional
to ``v / 2**k`` bits.  Nothing here measures model quality; no weights are
downloaded or touched.

Strictly opt-in (``enabled=True`` exactly; ``1`` is rejected) and
fail-closed: any invalid input raises :class:`GolombRiceError` and no
partial output is produced.  Decoding refuses truncated payloads, nonzero
padding, count/bit-length mismatches and unary runs that would exceed the
declared value cap.  Nothing imports this module by default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "GolombRiceError",
    "RiceEntry",
    "zigzag_encode",
    "zigzag_decode",
    "suggest_k",
    "encode",
    "decode",
    "verify_entry",
    "encoded_bit_length",
]

_MAX_N = 8192
_MAX_VALUE = (1 << 24) - 1
_MAX_K = 16
_KIND = "golomb_rice_shadow"


class GolombRiceError(ValueError):
    """Raised for any invalid input; encoding/decoding fails closed."""


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise GolombRiceError("opt-in required: enabled must be exactly True")


def _validate_k(k: object) -> int:
    if isinstance(k, bool) or not isinstance(k, int):
        raise GolombRiceError("k must be an int")
    if not (0 <= k <= _MAX_K):
        raise GolombRiceError(f"k must be in [0, {_MAX_K}]")
    return k


def _validate_values(values: object) -> list[int]:
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise GolombRiceError("values must be an iterable of ints")
    out = list(values)
    if not (1 <= len(out) <= _MAX_N):
        raise GolombRiceError(f"count must be in [1, {_MAX_N}]")
    for v in out:
        if isinstance(v, bool) or not isinstance(v, int):
            raise GolombRiceError("values must be ints (bool rejected)")
        if not (0 <= v <= _MAX_VALUE):
            raise GolombRiceError(f"values must be in [0, {_MAX_VALUE}]")
    return out


def zigzag_encode(v: int) -> int:
    """Map signed ints to nonnegative: 0,-1,1,-2,2 -> 0,1,2,3,4."""
    if isinstance(v, bool) or not isinstance(v, int):
        raise GolombRiceError("zigzag input must be an int")
    if not (-(_MAX_VALUE // 2) - 1 <= v <= _MAX_VALUE // 2):
        raise GolombRiceError("zigzag input out of range")
    return (v << 1) ^ (v >> 63) if v >= 0 else ((-v << 1) - 1)


def zigzag_decode(u: int) -> int:
    if isinstance(u, bool) or not isinstance(u, int) or not (0 <= u <= _MAX_VALUE):
        raise GolombRiceError("zigzag code out of range")
    return (u >> 1) if u % 2 == 0 else -((u + 1) >> 1)


def suggest_k(values, *, enabled: bool = False) -> int:
    """Deterministic k from the sample mean (geometric heuristic).

    For a geometric source with mean ``mu`` the near-optimal Rice divisor
    is about ``mu * ln(2)``; ``k`` is its rounded log2, clamped to range.
    This is a heuristic, not an oracle: the benchmark reports the gap to
    the best fixed k on the same sample.
    """
    _require_enabled(enabled)
    vals = _validate_values(values)
    mu = sum(vals) / len(vals)
    if mu <= 0:
        return 0
    k = int(round(math.log2(mu * math.log(2.0))))
    return max(0, min(_MAX_K, k))


def encoded_bit_length(values, k: int, *, enabled: bool = False) -> int:
    """Exact payload bit length for ``values`` at parameter ``k``."""
    _require_enabled(enabled)
    vals = _validate_values(values)
    k = _validate_k(k)
    return sum((v >> k) + 1 + k for v in vals)


@dataclass(frozen=True)
class RiceEntry:
    kind: str
    shadow: bool
    downloaded_bytes: int
    count: int
    k: int
    bit_length: int
    payload: bytes


def encode(values, k: int, *, enabled: bool = False) -> RiceEntry:
    _require_enabled(enabled)
    vals = _validate_values(values)
    k = _validate_k(k)
    bits: list[int] = []
    for v in vals:
        q, r = divmod(v, 1 << k)
        bits.extend([1] * q)
        bits.append(0)
        for i in range(k - 1, -1, -1):
            bits.append((r >> i) & 1)
    payload = bytearray((len(bits) + 7) // 8)
    for i, b in enumerate(bits):
        if b:
            payload[i // 8] |= 1 << (7 - (i % 8))
    return RiceEntry(
        kind=_KIND,
        shadow=True,
        downloaded_bytes=0,
        count=len(vals),
        k=k,
        bit_length=len(bits),
        payload=bytes(payload),
    )


def _validate_entry(entry: object) -> RiceEntry:
    if not isinstance(entry, RiceEntry):
        raise GolombRiceError("entry must be a RiceEntry")
    if entry.kind != _KIND or entry.shadow is not True:
        raise GolombRiceError("entry kind/shadow mismatch")
    if entry.downloaded_bytes != 0:
        raise GolombRiceError("downloaded_bytes must be 0")
    _validate_k(entry.k)
    if isinstance(entry.count, bool) or not isinstance(entry.count, int):
        raise GolombRiceError("count must be an int")
    if not (1 <= entry.count <= _MAX_N):
        raise GolombRiceError("count out of range")
    if isinstance(entry.bit_length, bool) or not isinstance(entry.bit_length, int):
        raise GolombRiceError("bit_length must be an int")
    if entry.bit_length < entry.count:  # each value costs >= 1 bit
        raise GolombRiceError("bit_length too small for count")
    if not isinstance(entry.payload, (bytes, bytearray)):
        raise GolombRiceError("payload must be bytes")
    if len(entry.payload) != (entry.bit_length + 7) // 8:
        raise GolombRiceError("payload length does not match bit_length")
    pad = len(entry.payload) * 8 - entry.bit_length
    if pad and entry.payload[-1] & ((1 << pad) - 1):
        raise GolombRiceError("nonzero padding bits")
    return entry


def decode(entry: RiceEntry, *, enabled: bool = False) -> list[int]:
    _require_enabled(enabled)
    entry = _validate_entry(entry)
    payload, total, k = entry.payload, entry.bit_length, entry.k
    pos = 0

    def read_bit() -> int:
        nonlocal pos
        if pos >= total:
            raise GolombRiceError("truncated payload")
        bit = (payload[pos // 8] >> (7 - (pos % 8))) & 1
        pos += 1
        return bit

    out: list[int] = []
    max_q = _MAX_VALUE >> k
    for _ in range(entry.count):
        q = 0
        while read_bit() == 1:
            q += 1
            if q > max_q:
                raise GolombRiceError("unary quotient exceeds value cap")
        r = 0
        for _ in range(k):
            r = (r << 1) | read_bit()
        v = (q << k) | r
        if v > _MAX_VALUE:
            raise GolombRiceError("decoded value exceeds cap")
        out.append(v)
    if pos != total:
        raise GolombRiceError("bit_length mismatch: trailing bits")
    return out


def verify_entry(entry: RiceEntry, values, *, enabled: bool = False) -> bool:
    """Recompute from ``values`` and require an exact entry match."""
    _require_enabled(enabled)
    entry = _validate_entry(entry)
    vals = _validate_values(values)
    if entry.count != len(vals):
        raise GolombRiceError("count mismatch")
    fresh = encode(vals, entry.k, enabled=True)
    if fresh != entry:
        raise GolombRiceError("entry does not match recomputation")
    return True
