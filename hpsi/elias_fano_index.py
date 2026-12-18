"""Opt-in Elias-Fano succinct encoding of sparse index sets (shadow).

A pruned/quantized tile stores *which* positions survived.  The queue
already decides survivors (Wanda, SpQR, ...) and night55 stores them
sequentially (dense/bitmap/delta-varint/RLE, chosen adaptively).  What
none of that gives is *random access*: reading the i-th surviving index
without decoding every index before it, under a worst-case size bound
that does not depend on the gap distribution.

Elias-Fano: for n strictly increasing indices in [0, universe), split
each x into high = x >> l and low = x mod 2**l with the canonical
l = floor(log2(universe / n)).  High parts are stored as a unary
bitvector (bit high_i + i set), low parts packed l bits each, plus a
select directory sampling the bit position of every 64th set bit.
Payload is ~n * (2 + log2(universe/n)) bits + 0.5 bit/index of
directory -- near the information-theoretic floor for monotone sets --
and access(i) touches one directory entry, a bounded scan of the high
bitvector (<= 64 set bits), and l low bits.  Nothing is materialized.

Exact and lossless: decode(encode(x)) == x for every accepted input.
Opt-in strict (enabled=True exactly), fail-closed, stdlib only,
downloaded_bytes=0, default unchanged (nothing imports this module).
"""
from __future__ import annotations

import hashlib
import struct

MAGIC = b"HPEF"
VERSION = 1
HEADER = struct.Struct(">4sBBIIIII")  # magic, ver, l, n, universe, high_len, low_len, samples
CHECKSUM_LEN = 32
SAMPLE_STRIDE = 64
MAX_INDICES = 262144          # one tile of survivors, hard cap
MAX_UNIVERSE = 2**31


class EliasFanoError(ValueError):
    pass


def _require_enabled(enabled):
    if enabled is not True:
        raise EliasFanoError("opt-in required: enabled=True exactly")


def _canonical_l(n, universe):
    if n == 0:
        return 0
    q = universe // n
    return max(0, q.bit_length() - 1)


def _validate_indices(indices, universe):
    if isinstance(universe, bool) or not isinstance(universe, int):
        raise EliasFanoError("universe must be int")
    if not 1 <= universe <= MAX_UNIVERSE:
        raise EliasFanoError("universe out of range")
    if isinstance(indices, (str, bytes)) or not hasattr(indices, "__iter__"):
        raise EliasFanoError("indices must be an iterable of ints")
    xs = list(indices)
    if len(xs) > MAX_INDICES:
        raise EliasFanoError("too many indices for one tile")
    if len(xs) > universe:
        raise EliasFanoError("more indices than universe")
    prev = -1
    for x in xs:
        if isinstance(x, bool) or not isinstance(x, int):
            raise EliasFanoError("index must be int (bool rejected)")
        if not 0 <= x < universe:
            raise EliasFanoError("index outside universe")
        if x <= prev:
            raise EliasFanoError("indices must be strictly increasing")
        prev = x
    return xs


def _pack(xs, universe, l=None):
    n = len(xs)
    if l is None:
        l = _canonical_l(n, universe)
    positions = [(x >> l) + i for i, x in enumerate(xs)]
    high_bits = positions[-1] + 1 if n else 0
    high = bytearray((high_bits + 7) // 8)
    for p in positions:
        high[p >> 3] |= 1 << (p & 7)
    low = bytearray((n * l + 7) // 8)
    for i, x in enumerate(xs):
        v = x & ((1 << l) - 1) if l else 0
        bit = i * l
        for b in range(l):
            if (v >> b) & 1:
                low[(bit + b) >> 3] |= 1 << ((bit + b) & 7)
    samples = positions[::SAMPLE_STRIDE]
    header = HEADER.pack(MAGIC, VERSION, l, n, universe,
                         len(high), len(low), len(samples))
    payload = bytes(high) + bytes(low) + b"".join(
        struct.pack(">I", s) for s in samples)
    return header + payload + hashlib.sha256(header + payload).digest()


def encode_indices(indices, universe, *, enabled=False):
    """Encode strictly increasing indices in [0, universe) -> bytes."""
    _require_enabled(enabled)
    return _pack(_validate_indices(indices, universe), universe)


def _parse(data, *, full):
    if not isinstance(data, (bytes, bytearray)):
        raise EliasFanoError("data must be bytes")
    data = bytes(data)
    if len(data) < HEADER.size + CHECKSUM_LEN:
        raise EliasFanoError("truncated")
    magic, ver, l, n, universe, high_len, low_len, nsamp = \
        HEADER.unpack_from(data)
    if magic != MAGIC or ver != VERSION:
        raise EliasFanoError("bad magic/version")
    if not 1 <= universe <= MAX_UNIVERSE or n > MAX_INDICES or n > universe:
        raise EliasFanoError("header field out of range")
    if l != _canonical_l(n, universe):
        raise EliasFanoError("non-canonical l")
    if low_len != (n * l + 7) // 8:
        raise EliasFanoError("low length mismatch")
    if nsamp != (n + SAMPLE_STRIDE - 1) // SAMPLE_STRIDE:
        raise EliasFanoError("sample count mismatch")
    total = HEADER.size + high_len + low_len + 4 * nsamp + CHECKSUM_LEN
    if len(data) != total:
        raise EliasFanoError("length mismatch (truncated or trailing)")
    body, checksum = data[:-CHECKSUM_LEN], data[-CHECKSUM_LEN:]
    if hashlib.sha256(body).digest() != checksum:
        raise EliasFanoError("checksum mismatch")
    off = HEADER.size
    high = data[off:off + high_len]; off += high_len
    low = data[off:off + low_len]; off += low_len
    samples = [struct.unpack_from(">I", data, off + 4 * i)[0]
               for i in range(nsamp)]
    if n == 0:
        if high_len or low_len or nsamp:
            raise EliasFanoError("empty set with payload")
    else:
        # padding bits above the last set bit must be zero and the
        # final byte must contain that last set bit (canonical trim)
        last = max((high_len - 1) * 8 + b for b in range(8)
                   if high[-1] >> b & 1) if high_len and high[-1] else -1
        if last < 0 or high_len != last // 8 + 1:
            raise EliasFanoError("non-canonical high bitvector trim")
    if l and n and (n * l) % 8:
        pad = low[-1] >> ((n * l) % 8)
        if pad:
            raise EliasFanoError("non-zero low padding")
    if samples != sorted(samples) or (samples and samples[0] >= high_len * 8):
        raise EliasFanoError("sample directory out of order/range")
    positions = None
    if full:
        positions = [p for p in range(high_len * 8)
                     if high[p >> 3] >> (p & 7) & 1]
        if len(positions) != n:
            raise EliasFanoError("high popcount != n")
        if samples != positions[::SAMPLE_STRIDE]:
            raise EliasFanoError("sample directory inconsistent")
    return l, n, universe, high, low, samples, positions


def _low_value(low, i, l):
    v, bit = 0, i * l
    for b in range(l):
        if low[(bit + b) >> 3] >> ((bit + b) & 7) & 1:
            v |= 1 << b
    return v


def decode_indices(data, *, enabled=False):
    """Fully validate (canonical form, directory, checksum) and decode."""
    _require_enabled(enabled)
    l, n, universe, high, low, samples, positions = _parse(data, full=True)
    xs = [((p - i) << l) | _low_value(low, i, l)
          for i, p in enumerate(positions)]
    if any(x >= universe for x in xs) or \
            any(b <= a for a, b in zip(xs, xs[1:])):
        raise EliasFanoError("decoded indices inconsistent")
    return tuple(xs)


def access_index(data, i, *, enabled=False):
    """Return the i-th index without decoding the others.

    Validates header/checksum/lengths/canonical l and the directory
    entry it uses; full canonical validation is decode_indices' job
    (a crafted blob with a valid checksum is integrity-protected, not
    authenticated -- same contract as the rest of the queue).
    """
    _require_enabled(enabled)
    if isinstance(i, bool) or not isinstance(i, int):
        raise EliasFanoError("i must be int")
    l, n, universe, high, low, samples, _ = _parse(data, full=False)
    if not 0 <= i < n:
        raise EliasFanoError("i out of range")
    s, want = i // SAMPLE_STRIDE, i % SAMPLE_STRIDE
    pos = samples[s]
    if pos >= len(high) * 8 or not (high[pos >> 3] >> (pos & 7) & 1):
        raise EliasFanoError("directory entry does not point at a set bit")
    seen = 0
    while seen < want:
        pos += 1
        if pos >= len(high) * 8:
            raise EliasFanoError("high bitvector exhausted")
        if high[pos >> 3] >> (pos & 7) & 1:
            seen += 1
    x = ((pos - i) << l) | _low_value(low, i, l)
    if x >= universe:
        raise EliasFanoError("decoded index outside universe")
    return x


def describe(data, *, enabled=False):
    _require_enabled(enabled)
    l, n, universe, high, low, samples, _ = _parse(data, full=False)
    return {
        "kind": "elias_fano_index", "version": VERSION, "shadow": True,
        "downloaded_bytes": 0, "n": n, "universe": universe, "l": l,
        "total_bytes": len(data), "high_bytes": len(high),
        "low_bytes": len(low), "directory_bytes": 4 * len(samples),
        "bits_per_index": (8 * len(data) / n) if n else 0.0,
        "bitmap_bytes": (universe + 7) // 8, "uint32_bytes": 4 * n,
    }
