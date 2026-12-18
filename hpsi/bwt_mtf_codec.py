"""Opt-in exact Burrows-Wheeler + move-to-front + zero-run codec (shadow).

Idea: a compressed-model container stores long streams of small integer
codes (quantized weights, sparse gaps, run lengths).  When those streams
have *local structure* -- repeated motifs, runs, slowly drifting code
distributions across a tile -- the Burrows-Wheeler transform (BWT)
reorders the bytes so equal contexts cluster, move-to-front (MTF) turns
the clustered column into small integers dominated by zeros, and a
zero-run code stores those runs compactly.  The transform is exactly
reversible: decode(encode(x)) == x for every accepted input, verified
against roundtrip in tests, including periodic and all-same-byte inputs
(a unique sentinel symbol, smaller than every data symbol, makes the
inverse well-defined).

Honest limits, measured in the benchmark: BWT only helps when structure
exists.  On i.i.d. or random code streams the payload is *larger* than
the raw bytes (header + sentinel + MTF widening), and this module does
not beat a real entropy coder (rANS/Huffman already in the repo): it is
a reversible preprocessing stage whose output a downstream entropy
coder could consume, not a replacement for one.  Encoding builds a
suffix array in O(n log n) with O(n) extra memory, so it is tile-sized
by design (hard cap), not a whole-checkpoint transform.

Strict opt-in (``enabled=True`` exactly; ``1`` rejected), fail-closed:
any invalid input, truncated/non-canonical payload, length or primary
index mismatch, or trailing bytes raise :class:`BwtMtfError` with no
partial result.  Nothing imports this module by default; default
behaviour is unchanged.  ``downloaded_bytes`` is always 0.
"""
from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "BwtMtfError",
    "EncodedTile",
    "encode_tile",
    "decode_tile",
    "MAGIC",
    "MAX_TILE_BYTES",
]

MAGIC = b"HPSI-BWT1"
MAX_TILE_BYTES = 262_144  # tile-sized by design; suffix array is O(n) memory
_ALPHABET = 257  # sentinel 0 plus data symbols 1..256 (byte + 1)
_HEADER = len(MAGIC) + 4 + 4  # magic + u32 original_len + u32 primary_index


class BwtMtfError(ValueError):
    """Raised for any invalid input or tampered payload (fail-closed)."""


@dataclass(frozen=True)
class EncodedTile:
    payload: bytes
    original_len: int
    primary_index: int
    mtf_zero_fraction: float
    downloaded_bytes: int = 0

    @property
    def payload_bytes(self) -> int:
        return len(self.payload)


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise BwtMtfError("opt-in required: enabled=True exactly")


def _suffix_array(symbols: list[int]) -> list[int]:
    """Doubling suffix array, O(n log n); symbols are small ints."""
    n = len(symbols)
    sa = list(range(n))
    rank = list(symbols)
    tmp = [0] * n
    k = 1
    while True:
        sa.sort(key=lambda i: (rank[i], rank[i + k] if i + k < n else -1))
        tmp[sa[0]] = 0
        for j in range(1, n):
            prev, cur = sa[j - 1], sa[j]
            tmp[cur] = tmp[prev] + (
                (rank[prev], rank[prev + k] if prev + k < n else -1)
                < (rank[cur], rank[cur + k] if cur + k < n else -1)
            )
        rank = list(tmp)
        if rank[sa[-1]] == n - 1:
            return sa
        k <<= 1


def _bwt(symbols: list[int]) -> tuple[list[int], int]:
    sa = _suffix_array(symbols)
    n = len(symbols)
    last = [symbols[(i - 1) % n] for i in sa]
    primary = sa.index(0)
    return last, primary


def _inverse_bwt(last: list[int], primary: int) -> list[int]:
    n = len(last)
    counts = [0] * _ALPHABET
    for s in last:
        counts[s] += 1
    starts = [0] * _ALPHABET
    total = 0
    for s in range(_ALPHABET):
        starts[s] = total
        total += counts[s]
    # LF-mapping: lf[i] = row of the rotation obtained by prepending last[i]
    lf = [0] * n
    seen = [0] * _ALPHABET
    for i, s in enumerate(last):
        lf[i] = starts[s] + seen[s]
        seen[s] += 1
    out = [0] * n
    row = primary
    for pos in range(n - 1, -1, -1):
        out[pos] = last[row]
        row = lf[row]
    return out


def _mtf_encode(symbols: list[int]) -> list[int]:
    table = list(range(_ALPHABET))
    out = []
    for s in symbols:
        idx = table.index(s)
        out.append(idx)
        if idx:
            table.pop(idx)
            table.insert(0, s)
    return out


def _mtf_decode(values: list[int]) -> list[int]:
    table = list(range(_ALPHABET))
    out = []
    for idx in values:
        if not 0 <= idx < _ALPHABET:
            raise BwtMtfError("MTF value out of range")
        s = table[idx]
        out.append(s)
        if idx:
            table.pop(idx)
            table.insert(0, s)
    return out


def _put_varint(out: bytearray, value: int) -> None:
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return


def _get_varint(payload: bytes, pos: int) -> tuple[int, int]:
    value = 0
    shift = 0
    start = pos
    while True:
        if pos >= len(payload):
            raise BwtMtfError("truncated varint")
        byte = payload[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            break
        shift += 7
        if shift > 28:
            raise BwtMtfError("varint too long")
    # Canonical form only: re-encoding must reproduce the same bytes.
    check = bytearray()
    _put_varint(check, value)
    if bytes(check) != payload[start:pos]:
        raise BwtMtfError("non-canonical varint")
    return value, pos


def encode_tile(data: object, *, enabled: object = False) -> EncodedTile:
    """Encode one tile of bytes exactly. Requires ``enabled=True``."""
    _require_enabled(enabled)
    if not isinstance(data, (bytes, bytearray)):
        raise BwtMtfError("data must be bytes or bytearray")
    raw = bytes(data)
    if len(raw) > MAX_TILE_BYTES:
        raise BwtMtfError(f"tile exceeds MAX_TILE_BYTES={MAX_TILE_BYTES}")
    symbols = [b + 1 for b in raw] + [0]  # unique sentinel, smallest
    last, primary = _bwt(symbols)
    mtf = _mtf_encode(last)
    body = bytearray()
    i = 0
    zeros = 0
    while i < len(mtf):
        if mtf[i] == 0:
            j = i
            while j < len(mtf) and mtf[j] == 0:
                j += 1
            _put_varint(body, 0)  # zero-run marker
            _put_varint(body, j - i)
            zeros += j - i
            i = j
        else:
            _put_varint(body, mtf[i])
            i += 1
    payload = (
        MAGIC
        + len(raw).to_bytes(4, "big")
        + primary.to_bytes(4, "big")
        + bytes(body)
    )
    return EncodedTile(
        payload=payload,
        original_len=len(raw),
        primary_index=primary,
        mtf_zero_fraction=(zeros / len(mtf)) if mtf else 0.0,
    )


def decode_tile(payload: object, *, enabled: object = False) -> bytes:
    """Decode a payload from :func:`encode_tile`. Requires ``enabled=True``."""
    _require_enabled(enabled)
    if not isinstance(payload, (bytes, bytearray)):
        raise BwtMtfError("payload must be bytes or bytearray")
    payload = bytes(payload)
    if len(payload) < _HEADER or not payload.startswith(MAGIC):
        raise BwtMtfError("bad magic or truncated header")
    original_len = int.from_bytes(payload[len(MAGIC):len(MAGIC) + 4], "big")
    primary = int.from_bytes(payload[len(MAGIC) + 4:_HEADER], "big")
    if original_len > MAX_TILE_BYTES:
        raise BwtMtfError("declared length exceeds MAX_TILE_BYTES")
    n = original_len + 1  # plus sentinel
    if primary >= n:
        raise BwtMtfError("primary index out of range")
    mtf: list[int] = []
    pos = _HEADER
    while len(mtf) < n:
        value, pos = _get_varint(payload, pos)
        if value == 0:
            run, pos = _get_varint(payload, pos)
            if run == 0 or len(mtf) + run > n:
                raise BwtMtfError("invalid zero run")
            mtf.extend([0] * run)
        elif value < _ALPHABET:
            mtf.append(value)
        else:
            raise BwtMtfError("MTF value out of range")
    if pos != len(payload):
        raise BwtMtfError("trailing bytes after payload body")
    symbols = _inverse_bwt(_mtf_decode(mtf), primary)
    if symbols[-1] != 0 or symbols.count(0) != 1:
        raise BwtMtfError("sentinel check failed")
    if any(not 1 <= s <= 256 for s in symbols[:-1]):
        raise BwtMtfError("symbol out of range")
    return bytes(s - 1 for s in symbols[:-1])
