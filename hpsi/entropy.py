"""Lossless rANS entropy coding of additive code planes.

Each stage plane of a ScaledAdditiveRepresentation is coded with its
own 12-bit quantized frequency table (256 uint16, stored in the
container and counted in payload accounting). Coding is exact:
decode(encode(codes)) == codes bit for bit, so model quality is
unchanged by construction; only stored bytes shrink. Experimental,
not a G0 claim.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

FREQ_BITS = 12
FREQ_TOTAL = 1 << FREQ_BITS
_STATE_LOW = 1 << 23


def quantize_freq(counts: np.ndarray) -> np.ndarray:
    """Counts (256,) -> uint16 frequencies summing to FREQ_TOTAL,
    >=1 wherever count>0, 0 wherever count==0."""
    counts = np.asarray(counts, dtype=np.int64)
    if counts.shape != (256,) or (counts < 0).any() or counts.sum() == 0:
        raise ValueError("counts must be (256,) non-negative, non-empty")
    present = counts > 0
    freq = np.zeros(256, dtype=np.int64)
    raw = counts * FREQ_TOTAL / counts.sum()
    freq[present] = np.maximum(1, np.floor(raw[present]).astype(np.int64))
    # Fix the sum by moving units on the largest-remainder symbols.
    while freq.sum() > FREQ_TOTAL:
        cand = np.where(freq > 1)[0]
        i = cand[np.argmax(freq[cand] - raw[cand])]
        freq[i] -= 1
    while freq.sum() < FREQ_TOTAL:
        cand = np.where(present)[0]
        i = cand[np.argmax(raw[cand] - freq[cand])]
        freq[i] += 1
    assert freq.sum() == FREQ_TOTAL and (freq[present] >= 1).all()
    return freq.astype(np.uint16)


def _cum(freq: np.ndarray) -> np.ndarray:
    cum = np.zeros(257, dtype=np.int64)
    np.cumsum(freq.astype(np.int64), out=cum[1:])
    return cum


def encode_plane(codes: np.ndarray) -> tuple[bytes, np.ndarray]:
    """rANS-encode one uint8 plane; returns (stream, freq uint16[256])."""
    flat = np.asarray(codes, dtype=np.uint8).ravel()
    if flat.size == 0:
        raise ValueError("empty plane")
    freq = quantize_freq(np.bincount(flat, minlength=256))
    cum = _cum(freq)
    f = [int(v) for v in freq]
    c = [int(v) for v in cum]
    out = bytearray()
    x = _STATE_LOW
    for sym in flat[::-1]:
        s = int(sym)
        fs = f[s]
        x_max = ((_STATE_LOW >> FREQ_BITS) << 8) * fs
        while x >= x_max:
            out.append(x & 0xFF)
            x >>= 8
        x = ((x // fs) << FREQ_BITS) + (x % fs) + c[s]
    # Decoder consumes the final state first, then renorm bytes in
    # reverse emission order.
    return x.to_bytes(4, "little") + bytes(out[::-1]), freq


def decode_plane(stream: bytes, freq: np.ndarray, size: int) -> np.ndarray:
    """Inverse of encode_plane for a plane of ``size`` symbols."""
    if len(stream) < 4 or size <= 0:
        raise ValueError("stream too short / bad size")
    freq = np.asarray(freq)
    if freq.shape != (256,) or int(freq.sum()) != FREQ_TOTAL:
        raise ValueError("freq must be (256,) summing to FREQ_TOTAL")
    # Tables keyed by freq bytes: per-token decoding reuses the same
    # plane tables, so rebuilding the 4096-slot LUT per call dominated
    # small-plane latency. Output is bit-identical (lossless, quality
    # locked); a mutated freq array keys differently, never poisons.
    lut, f, c = _decode_tables(freq.astype("<u2").tobytes())
    x = int.from_bytes(stream[:4], "little")
    pos = 4
    out = bytearray(size)
    mask = FREQ_TOTAL - 1
    for i in range(size):
        slot = x & mask
        s = lut[slot]
        out[i] = s
        x = f[s] * (x >> FREQ_BITS) + slot - c[s]
        while x < _STATE_LOW:
            if pos >= len(stream):
                raise ValueError("truncated rANS stream")
            x = (x << 8) | stream[pos]
            pos += 1
    if pos != len(stream):
        raise ValueError("trailing bytes in rANS stream")
    return np.frombuffer(bytes(out), dtype=np.uint8).copy()


@lru_cache(maxsize=64)
def _decode_tables(freq_bytes: bytes):
    """(slot->symbol LUT, freq list, cum list) for one freq table."""
    freq = np.frombuffer(freq_bytes, dtype="<u2")
    cum = _cum(freq)
    f = [int(v) for v in freq]
    c = [int(v) for v in cum]
    lut = np.zeros(FREQ_TOTAL, dtype=np.uint8)
    for s in range(256):
        if f[s]:
            lut[c[s]:c[s + 1]] = s
    return [int(v) for v in lut], f, c


def encode_codes(codes: np.ndarray):
    """Encode (stages, m, n) codes -> (stream bytes, freq (stages,256)
    uint16, per-plane stream lengths)."""
    codes = np.asarray(codes, dtype=np.uint8)
    if codes.ndim != 3:
        raise ValueError("codes must be (stages, m, n)")
    streams, freqs, lengths = [], [], []
    for s in range(codes.shape[0]):
        stream, freq = encode_plane(codes[s])
        streams.append(stream)
        freqs.append(freq)
        lengths.append(len(stream))
    return b"".join(streams), np.stack(freqs), lengths


def decode_codes(stream: bytes, freq: np.ndarray, lengths,
                 shape) -> np.ndarray:
    """Inverse of encode_codes; shape is the original codes shape."""
    stages, m, n = (int(v) for v in shape)
    if len(lengths) != stages or np.asarray(freq).shape != (stages, 256):
        raise ValueError("lengths/freq do not match codes shape")
    if sum(lengths) != len(stream):
        raise ValueError("stream length != sum of plane lengths")
    planes, pos = [], 0
    for s in range(stages):
        planes.append(decode_plane(stream[pos:pos + lengths[s]],
                                   freq[s], m * n).reshape(m, n))
        pos += lengths[s]
    return np.stack(planes)


def codes_payload_bytes(codes: np.ndarray) -> int:
    """Stored bytes for entropy-coded codes: streams + freq tables +
    4-byte length per plane."""
    stream, freq, lengths = encode_codes(codes)
    return len(stream) + freq.nbytes + 4 * len(lengths)


def encode_plane_with_freq(codes: np.ndarray, freq: np.ndarray) -> bytes:
    """rANS-encode a plane with a caller-supplied (shared) freq table.
    Every symbol present must have freq >= 1."""
    flat = np.asarray(codes, dtype=np.uint8).ravel()
    freq = np.asarray(freq)
    if freq.shape != (256,) or int(freq.sum()) != FREQ_TOTAL:
        raise ValueError("freq must be (256,) summing to FREQ_TOTAL")
    if (freq[np.unique(flat)] == 0).any():
        raise ValueError("symbol with zero freq in shared table")
    cum = _cum(freq)
    f = [int(v) for v in freq]
    c = [int(v) for v in cum]
    out = bytearray()
    x = _STATE_LOW
    for sym in flat[::-1]:
        s = int(sym)
        fs = f[s]
        x_max = ((_STATE_LOW >> FREQ_BITS) << 8) * fs
        while x >= x_max:
            out.append(x & 0xFF)
            x >>= 8
        x = ((x // fs) << FREQ_BITS) + (x % fs) + c[s]
    return x.to_bytes(4, "little") + bytes(out[::-1])


def pooled_fp16_freq(arrays):
    """Shared (lo, hi) byte freq tables pooled over fp16 arrays."""
    lo = np.zeros(256, dtype=np.int64)
    hi = np.zeros(256, dtype=np.int64)
    for arr in arrays:
        b = np.frombuffer(np.ascontiguousarray(arr, dtype=np.float16)
                          .tobytes(), dtype=np.uint8)
        lo += np.bincount(b[0::2], minlength=256)
        hi += np.bincount(b[1::2], minlength=256)
    return quantize_freq(lo), quantize_freq(hi)


def encode_fp16_split(arr, freq_lo, freq_hi):
    """Lossless byte-split rANS of an fp16 array -> (stream, [lo,hi] lens)."""
    b = np.frombuffer(np.ascontiguousarray(arr, dtype=np.float16).tobytes(),
                      dtype=np.uint8)
    lo = encode_plane_with_freq(b[0::2], freq_lo)
    hi = encode_plane_with_freq(b[1::2], freq_hi)
    return lo + hi, [len(lo), len(hi)]


def decode_fp16_split(stream, lengths, freq_lo, freq_hi, shape):
    """Inverse of encode_fp16_split; returns float16 array of ``shape``."""
    if sum(lengths) != len(stream):
        raise ValueError("stream length != sum of split lengths")
    size = int(np.prod(shape))
    lo = decode_plane(stream[:lengths[0]], freq_lo, size)
    hi = decode_plane(stream[lengths[0]:], freq_hi, size)
    b = np.empty(2 * size, dtype=np.uint8)
    b[0::2], b[1::2] = lo, hi
    return np.frombuffer(b.tobytes(), dtype=np.float16).reshape(shape).copy()


# --- Conditional (cross-stage) rANS -------------------------------------
# Stage s coded conditioned on stage s-1's code at the same position
# (context = prev >> 3, 32 contexts). Lossless: quality identical by
# construction. Opt-in; not wired into the container writer. See
# docs/decisions/2026-12-17-conditional-rans-preregistration.md.
N_CONTEXTS = 32

@lru_cache(maxsize=8)
def _conditional_tables(freq_bytes: bytes):
    """Per-context (freq, cum, slot->symbol LUT) for a (32,256) table.

    Conditional/spatial decoders rebuilt 32x4096-slot LUTs on every
    call, dominating small-plane latency (~5us/symbol vs ~0.3 for the
    cached independent decoder). Keyed by freq bytes, so a mutated
    table keys differently and never poisons; output bit-identical.
    """
    freq = np.frombuffer(freq_bytes, dtype="<u2").reshape(N_CONTEXTS, 256)
    tables = []
    for k in range(N_CONTEXTS):
        f = [int(v) for v in freq[k]]
        c = [int(v) for v in _cum(freq[k])]
        lut = np.zeros(FREQ_TOTAL, dtype=np.uint8)
        for sym in range(256):
            if f[sym]:
                lut[c[sym]:c[sym + 1]] = sym
        tables.append((f, c, [int(v) for v in lut]))
    return tuple(tables)



def _ctx_of(prev_flat: np.ndarray) -> np.ndarray:
    return (prev_flat >> 3).astype(np.int64)


def encode_plane_conditional(codes, prev, freq=None):
    """rANS-encode ``codes`` conditioned on ``prev`` (same shape).
    Returns (stream, freq (32,256) uint16)."""
    flat = np.asarray(codes, dtype=np.uint8).ravel()
    prev_flat = np.asarray(prev, dtype=np.uint8).ravel()
    if flat.size == 0 or flat.shape != prev_flat.shape:
        raise ValueError("codes/prev must be non-empty, same shape")
    ctx = _ctx_of(prev_flat)
    if freq is None:
        freq = np.zeros((N_CONTEXTS, 256), dtype=np.uint16)
        for k in range(N_CONTEXTS):
            sel = flat[ctx == k]
            if sel.size:
                freq[k] = quantize_freq(np.bincount(sel, minlength=256))
            else:  # unused context: valid table, never referenced
                freq[k, 0] = FREQ_TOTAL
    else:
        freq = np.asarray(freq)
        if freq.shape != (N_CONTEXTS, 256) or \
                (freq.sum(axis=1) != FREQ_TOTAL).any():
            raise ValueError("freq must be (32,256), rows summing "
                             "to total")
        if (freq[ctx, flat] == 0).any():
            raise ValueError("symbol with zero freq in supplied table")
    tables = [([int(v) for v in freq[k]],
               [int(v) for v in _cum(freq[k])])
              for k in range(N_CONTEXTS)]
    out = bytearray()
    x = _STATE_LOW
    for i in range(flat.size - 1, -1, -1):
        f, c = tables[ctx[i]]
        s = int(flat[i])
        fs = f[s]
        x_max = ((_STATE_LOW >> FREQ_BITS) << 8) * fs
        while x >= x_max:
            out.append(x & 0xFF)
            x >>= 8
        x = ((x // fs) << FREQ_BITS) + (x % fs) + c[s]
    return x.to_bytes(4, "little") + bytes(out[::-1]), freq


def decode_plane_conditional(stream, freq, prev):
    """Inverse of encode_plane_conditional; size from ``prev``."""
    prev_flat = np.asarray(prev, dtype=np.uint8).ravel()
    freq = np.asarray(freq)
    if len(stream) < 4 or prev_flat.size == 0:
        raise ValueError("stream too short / empty prev")
    if freq.shape != (N_CONTEXTS, 256) or \
            (freq.sum(axis=1) != FREQ_TOTAL).any():
        raise ValueError("freq must be (32,256), rows summing to total")
    ctx = _ctx_of(prev_flat).tolist()
    tables = _conditional_tables(freq.astype("<u2").tobytes())
    x = int.from_bytes(stream[:4], "little")
    pos = 4
    out = np.empty(prev_flat.size, dtype=np.uint8)
    for i in range(prev_flat.size):
        f, c, lut = tables[ctx[i]]
        slot = x & (FREQ_TOTAL - 1)
        s = lut[slot]
        out[i] = s
        x = f[s] * (x >> FREQ_BITS) + slot - c[s]
        while x < _STATE_LOW:
            if pos >= len(stream):
                raise ValueError("truncated conditional rANS stream")
            x = (x << 8) | stream[pos]
            pos += 1
    if pos != len(stream):
        raise ValueError("trailing bytes in conditional rANS stream")
    return out


# --- Spatial (left-neighbor) conditional rANS ---------------------------
# Mode 2: symbol conditioned on the already-decoded left neighbor in
# the same row (context = left >> 3, row start uses context 0). Unlike
# cross-stage conditioning this also applies to stage 0, which was
# previously always independent. Lossless; selector-counted tables.

def encode_plane_spatial(codes, freq=None):
    """rANS-encode a 2-D plane conditioned on its left neighbor.
    Returns (stream, freq (32,256) uint16)."""
    plane = np.asarray(codes, dtype=np.uint8)
    if plane.ndim != 2 or plane.size == 0:
        raise ValueError("codes must be a non-empty 2-D plane")
    shifted = np.zeros_like(plane)
    shifted[:, 1:] = plane[:, :-1]
    return encode_plane_conditional(plane, shifted, freq=freq)


def decode_plane_spatial(stream, freq, shape):
    """Inverse of encode_plane_spatial; shape is (m, n)."""
    m, n = (int(v) for v in shape)
    freq = np.asarray(freq)
    if len(stream) < 4 or m <= 0 or n <= 0:
        raise ValueError("stream too short / bad shape")
    if freq.shape != (N_CONTEXTS, 256) or \
            (freq.sum(axis=1) != FREQ_TOTAL).any():
        raise ValueError("freq must be (32,256), rows summing to total")
    tables = _conditional_tables(freq.astype("<u2").tobytes())
    x = int.from_bytes(stream[:4], "little")
    pos = 4
    out = bytearray(m * n)
    for i in range(m * n):
        ctx = (int(out[i - 1]) >> 3) if i % n else 0
        f, c, lut = tables[ctx]
        slot = x & (FREQ_TOTAL - 1)
        s = lut[slot]
        out[i] = s
        x = f[s] * (x >> FREQ_BITS) + slot - c[s]
        while x < _STATE_LOW:
            if pos >= len(stream):
                raise ValueError("truncated spatial rANS stream")
            x = (x << 8) | stream[pos]
            pos += 1
    if pos != len(stream):
        raise ValueError("trailing bytes in spatial rANS stream")
    return np.frombuffer(bytes(out), dtype=np.uint8).reshape(m, n).copy()


# --- Spatial (above-neighbor) conditional rANS --------------------------
# Mode 3: symbol conditioned on the already-decoded above neighbor
# (context = above >> 3, first row context 0). Vertical counterpart
# of mode 2; joint prev-x-left failed its gate in #147 and was not
# merged. Lossless; selector-counted tables. See
# docs/decisions/2026-12-17-spatial-above-rans-preregistration.md.

def encode_plane_spatial_above(codes, freq=None):
    """rANS-encode a 2-D plane conditioned on its above neighbor.
    Returns (stream, freq (32,256) uint16)."""
    plane = np.asarray(codes, dtype=np.uint8)
    if plane.ndim != 2 or plane.size == 0:
        raise ValueError("codes must be a non-empty 2-D plane")
    shifted = np.zeros_like(plane)
    shifted[1:, :] = plane[:-1, :]
    return encode_plane_conditional(plane, shifted, freq=freq)


def decode_plane_spatial_above(stream, freq, shape):
    """Inverse of encode_plane_spatial_above; shape is (m, n)."""
    m, n = (int(v) for v in shape)
    freq = np.asarray(freq)
    if len(stream) < 4 or m <= 0 or n <= 0:
        raise ValueError("stream too short / bad shape")
    if freq.shape != (N_CONTEXTS, 256) or \
            (freq.sum(axis=1) != FREQ_TOTAL).any():
        raise ValueError("freq must be (32,256), rows summing to total")
    tables = _conditional_tables(freq.astype("<u2").tobytes())
    x = int.from_bytes(stream[:4], "little")
    pos = 4
    out = bytearray(m * n)
    for i in range(m * n):
        ctx = (int(out[i - n]) >> 3) if i >= n else 0
        f, c, lut = tables[ctx]
        slot = x & (FREQ_TOTAL - 1)
        s = lut[slot]
        out[i] = s
        x = f[s] * (x >> FREQ_BITS) + slot - c[s]
        while x < _STATE_LOW:
            if pos >= len(stream):
                raise ValueError("truncated spatial-above rANS stream")
            x = (x << 8) | stream[pos]
            pos += 1
    if pos != len(stream):
        raise ValueError("trailing bytes in spatial-above rANS stream")
    return np.frombuffer(bytes(out), dtype=np.uint8).reshape(m, n).copy()



# --- Compact (log-quantized) freq tables --------------------------------
# 1 byte per freq entry instead of uint16: 0 = absent, else
# 1 + round(254*log2(f)/12). Decoding renormalizes rows to FREQ_TOTAL
# preserving the zero pattern. Encoder re-encodes with the decoded
# table, so coding stays exact. See
# docs/decisions/2026-12-17-compact-freq-tables-preregistration.md.

def encode_freq_table(freq) -> bytes:
    """Freq (256,) or (K,256) -> 1 byte/entry log-quantized bytes."""
    freq = np.asarray(freq)
    if freq.ndim not in (1, 2) or freq.shape[-1] != 256:
        raise ValueError("freq must be (256,) or (K,256)")
    q = np.zeros(freq.shape, dtype=np.uint8)
    present = freq > 0
    q[present] = (1 + np.round(
        254 * np.log2(freq[present].astype(np.float64))
        / FREQ_BITS)).astype(np.uint8)
    return q.tobytes()


def decode_freq_table(data: bytes, shape) -> np.ndarray:
    """Inverse of encode_freq_table (approximate freq, exact coding
    table): rows renormalized to sum FREQ_TOTAL, zero pattern and
    >= 1 where present preserved."""
    shape = tuple(int(v) for v in np.atleast_1d(shape))
    if len(data) != int(np.prod(shape)):
        raise ValueError("freq table bytes do not match shape")
    q = np.frombuffer(data, dtype=np.uint8).reshape(shape)
    rows = q.reshape(-1, 256)
    out = np.zeros(rows.shape, dtype=np.int64)
    for i, row in enumerate(rows):
        present = row > 0
        if not present.any():
            raise ValueError("freq table row has no present symbols")
        approx = np.zeros(256, dtype=np.float64)
        approx[present] = 2.0 ** (FREQ_BITS
                                  * (row[present].astype(np.float64) - 1)
                                  / 254)
        scaled = approx * FREQ_TOTAL / approx.sum()
        freq = np.zeros(256, dtype=np.int64)
        freq[present] = np.maximum(
            1, np.floor(scaled[present]).astype(np.int64))
        while freq.sum() > FREQ_TOTAL:
            cand = np.where(freq > 1)[0]
            freq[cand[np.argmax(freq[cand] - scaled[cand])]] -= 1
        while freq.sum() < FREQ_TOTAL:
            cand = np.where(present)[0]
            freq[cand[np.argmax(scaled[cand] - freq[cand])]] += 1
        out[i] = freq
    return out.reshape(shape).astype(np.uint16)

def encode_codes_conditional(codes, compact_tables=True):
    """Encode (stages,m,n) codes; per plane picks the smallest of
    independent (0), conditional-on-previous-stage (1, stages > 0),
    spatial left-neighbor (2) and spatial above-neighbor (3)
    by total bytes incl. tables.
    With compact_tables (default) tables are stored log-quantized
    at 1 byte/entry and streams re-encoded with the decoded table;
    planes carry {mode, length, freq, freq_bytes} (freq_bytes None
    when compact_tables=False). Payload never exceeds independent
    coding + 1 mode byte/plane."""
    codes = np.asarray(codes, dtype=np.uint8)
    if codes.ndim != 3 or codes.size == 0:
        raise ValueError("codes must be non-empty (stages, m, n)")
    def candidate(mode, stream, freq, reencode):
        if not compact_tables:
            return (len(stream) + freq.nbytes, mode, stream, freq,
                    None)
        table = encode_freq_table(freq)
        decoded = decode_freq_table(table, freq.shape)
        stream = reencode(decoded)
        return (len(stream) + len(table), mode, stream, decoded,
                table)

    streams, planes = [], []
    for s in range(codes.shape[0]):
        stream, freq = encode_plane(codes[s])
        best = candidate(
            0, stream, freq,
            lambda f, s=s: encode_plane_with_freq(codes[s], f))
        if s > 0:
            cstream, cfreq = encode_plane_conditional(codes[s],
                                                      codes[s - 1])
            cand = candidate(
                1, cstream, cfreq,
                lambda f, s=s: encode_plane_conditional(
                    codes[s], codes[s - 1], freq=f)[0])
            if cand[0] < best[0]:
                best = cand
        sstream, sfreq = encode_plane_spatial(codes[s])
        cand = candidate(
            2, sstream, sfreq,
            lambda f, s=s: encode_plane_spatial(codes[s], freq=f)[0])
        if cand[0] < best[0]:
            best = cand
        astream, afreq = encode_plane_spatial_above(codes[s])
        cand = candidate(
            3, astream, afreq,
            lambda f, s=s: encode_plane_spatial_above(
                codes[s], freq=f)[0])
        if cand[0] < best[0]:
            best = cand
        streams.append(best[2])
        planes.append({"mode": best[1], "length": len(best[2]),
                       "freq": best[3], "freq_bytes": best[4]})
    return b"".join(streams), planes


def decode_codes_conditional(stream, planes, shape):
    """Inverse of encode_codes_conditional."""
    stages, m, n = (int(v) for v in shape)
    if len(planes) != stages or \
            sum(p["length"] for p in planes) != len(stream):
        raise ValueError("planes/stream do not match codes shape")
    out, pos = [], 0
    for s, p in enumerate(planes):
        chunk = stream[pos:pos + p["length"]]
        pos += p["length"]
        if p.get("freq_bytes") is not None:
            shape = (256,) if p["mode"] == 0 else (N_CONTEXTS, 256)
            freq = decode_freq_table(p["freq_bytes"], shape)
        else:
            freq = p["freq"]
        if p["mode"] == 0:
            plane = decode_plane(chunk, freq, m * n)
        elif p["mode"] == 1 and s > 0:
            plane = decode_plane_conditional(chunk, freq, out[-1])
        elif p["mode"] == 2:
            plane = decode_plane_spatial(chunk, freq, (m, n))
            out.append(plane)
            continue
        elif p["mode"] == 3:
            plane = decode_plane_spatial_above(chunk, freq, (m, n))
            out.append(plane)
            continue
        else:
            raise ValueError("bad plane mode")
        out.append(plane.reshape(m, n))
    return np.stack(out)


def conditional_payload_bytes(codes, compact_tables=True) -> int:
    """Stored bytes: streams + freq tables + 4-byte length + 1 mode
    byte/plane (same length accounting as codes_payload_bytes)."""
    stream, planes = encode_codes_conditional(
        codes, compact_tables=compact_tables)
    return len(stream) + sum(
        (len(p["freq_bytes"]) if p["freq_bytes"] is not None
         else p["freq"].nbytes) + 5 for p in planes)
