"""Roaring-style adaptive bitmap for sparse masks (opt-in, standalone stdlib).

Idea: a sparse mask (pruned-weight indices, active KV positions, expert
routing set) stored as 64Ki-element chunks, each chunk choosing the
smallest of three containers -- ARRAY (sorted uint16s), BITMAP (8 KiB),
RUN (start,length uint16 pairs). Membership / cardinality / iteration /
intersection / union operate chunk-locally; the dense universe is never
materialized. Exact and lossless; no quality claim.

Distinct from night55 (flat dense/bitmap/delta-varint/RLE tile codec: one
format for the whole tile, no per-chunk adaptation, no set algebra) and
night93 (Elias-Fano monotone index: no container adaptation, no AND/OR).

Fail-closed: every public entry point requires enable=True; decoding
rejects non-canonical encodings (a container that is not the smallest
legal choice for its content, unsorted/overlapping runs, cardinality
mismatch, trailing bytes, ...).
"""
from __future__ import annotations

import struct
from bisect import bisect_left

MAGIC = b"HPRM"
VERSION = 1
CHUNK = 65536
ARRAY_MAX = 4096  # classic Roaring threshold: 4096*2 == 8192 bitmap bytes
T_ARRAY, T_BITMAP, T_RUN = 0, 1, 2
_HDR = struct.Struct("<4sBI")       # magic, version, n_chunks
_CHDR = struct.Struct("<HBI")       # chunk key, type, cardinality


class RoaringError(ValueError):
    pass


def _require(enable):
    if enable is not True:
        raise RoaringError("opt-in required: pass enable=True")


def _runs(lows):
    out = []
    for v in lows:
        if out and v == out[-1][0] + out[-1][1]:
            out[-1][1] += 1
        else:
            out.append([v, 1])
    return out


def _best_type(card, n_runs):
    """Smallest payload; ties prefer ARRAY, then RUN, then BITMAP."""
    sizes = [(2 * card, 0, T_ARRAY), (2 + 4 * n_runs, 1, T_RUN), (8192, 2, T_BITMAP)]
    if card > ARRAY_MAX:
        sizes = [s for s in sizes if s[2] != T_ARRAY]
    return min(sizes)[2]


def encode(values, *, enable=False):
    _require(enable)
    vals = list(values)
    for v in vals:
        if not isinstance(v, int) or isinstance(v, bool) or not 0 <= v < 2**32:
            raise RoaringError(f"value out of range: {v!r}")
    if vals != sorted(set(vals)):
        raise RoaringError("values must be strictly increasing")
    chunks = {}
    for v in vals:
        chunks.setdefault(v >> 16, []).append(v & 0xFFFF)
    out = bytearray(_HDR.pack(MAGIC, VERSION, len(chunks)))
    for key in sorted(chunks):
        lows = chunks[key]
        runs = _runs(lows)
        t = _best_type(len(lows), len(runs))
        out += _CHDR.pack(key, t, len(lows))
        if t == T_ARRAY:
            out += struct.pack(f"<{len(lows)}H", *lows)
        elif t == T_RUN:
            flat = [x for s, ln in runs for x in (s, ln - 1)]
            out += struct.pack("<H", len(runs))
            out += struct.pack(f"<{len(flat)}H", *flat)
        else:
            bm = bytearray(8192)
            for v in lows:
                bm[v >> 3] |= 1 << (v & 7)
            out += bm
    return bytes(out)


def _decode_chunks(data):
    """Validate fully; return list of (key, sorted lows list)."""
    if not isinstance(data, (bytes, bytearray)):
        raise RoaringError("data must be bytes")
    if len(data) < _HDR.size:
        raise RoaringError("truncated header")
    magic, ver, n_chunks = _HDR.unpack_from(data)
    if magic != MAGIC or ver != VERSION:
        raise RoaringError("bad magic/version")
    off, prev_key, chunks = _HDR.size, -1, []
    for _ in range(n_chunks):
        if off + _CHDR.size > len(data):
            raise RoaringError("truncated chunk header")
        key, t, card = _CHDR.unpack_from(data, off)
        off += _CHDR.size
        if key <= prev_key:
            raise RoaringError("chunk keys not increasing")
        prev_key = key
        if card == 0 or card > CHUNK:
            raise RoaringError("bad cardinality")
        if t == T_ARRAY:
            if card > ARRAY_MAX or off + 2 * card > len(data):
                raise RoaringError("bad/truncated array container")
            lows = list(struct.unpack_from(f"<{card}H", data, off))
            off += 2 * card
            if lows != sorted(set(lows)):
                raise RoaringError("array not strictly increasing")
        elif t == T_RUN:
            if off + 2 > len(data):
                raise RoaringError("truncated run container")
            (n_runs,) = struct.unpack_from("<H", data, off)
            off += 2
            if n_runs == 0 or off + 4 * n_runs > len(data):
                raise RoaringError("bad/truncated run container")
            flat = struct.unpack_from(f"<{2*n_runs}H", data, off)
            off += 4 * n_runs
            lows, prev_end = [], -2
            for i in range(n_runs):
                start, ln = flat[2*i], flat[2*i+1] + 1
                if start <= prev_end + 1 or start + ln > CHUNK:
                    raise RoaringError("runs overlapping/adjacent/out of range")
                prev_end = start + ln - 1
                lows.extend(range(start, start + ln))
            if len(lows) != card:
                raise RoaringError("run cardinality mismatch")
        elif t == T_BITMAP:
            if off + 8192 > len(data):
                raise RoaringError("truncated bitmap container")
            bm = data[off:off + 8192]
            off += 8192
            lows = [i for i in range(CHUNK) if bm[i >> 3] >> (i & 7) & 1]
            if len(lows) != card:
                raise RoaringError("bitmap cardinality mismatch")
        else:
            raise RoaringError(f"unknown container type {t}")
        if t != _best_type(len(lows), len(_runs(lows))):
            raise RoaringError("non-canonical container choice")
        chunks.append((key, t, lows))
    if off != len(data):
        raise RoaringError("trailing bytes")
    return chunks


def decode(data, *, enable=False):
    _require(enable)
    return [key * CHUNK + v for key, _t, lows in _decode_chunks(data) for v in lows]


def cardinality(data, *, enable=False):
    _require(enable)
    return sum(len(lows) for _k, _t, lows in _decode_chunks(data))


def contains(data, value, *, enable=False):
    _require(enable)
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < 2**32:
        raise RoaringError("value out of range")
    key, low = value >> 16, value & 0xFFFF
    for k, _t, lows in _decode_chunks(data):
        if k == key:
            i = bisect_left(lows, low)
            return i < len(lows) and lows[i] == low
        if k > key:
            return False
    return False


def _combine(a, b, op, enable):
    _require(enable)
    ca = {k: set(lows) for k, _t, lows in _decode_chunks(a)}
    cb = {k: set(lows) for k, _t, lows in _decode_chunks(b)}
    out = []
    for key in sorted(set(ca) | set(cb)):
        sa, sb = ca.get(key, set()), cb.get(key, set())
        res = sa & sb if op == "and" else sa | sb
        out.extend(key * CHUNK + v for v in sorted(res))
    return encode(out, enable=True)


def intersect(a, b, *, enable=False):
    return _combine(a, b, "and", enable)


def union(a, b, *, enable=False):
    return _combine(a, b, "or", enable)


def container_stats(data, *, enable=False):
    _require(enable)
    stats = {"array": 0, "bitmap": 0, "run": 0, "chunks": 0, "cardinality": 0,
             "stored_bytes": len(data)}
    names = {T_ARRAY: "array", T_BITMAP: "bitmap", T_RUN: "run"}
    for _k, t, lows in _decode_chunks(data):
        stats[names[t]] += 1
        stats["chunks"] += 1
        stats["cardinality"] += len(lows)
    return stats
