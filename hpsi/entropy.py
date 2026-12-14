"""Lossless rANS entropy coding of additive code planes.

Each stage plane of a ScaledAdditiveRepresentation is coded with its
own 12-bit quantized frequency table (256 uint16, stored in the
container and counted in payload accounting). Coding is exact:
decode(encode(codes)) == codes bit for bit, so model quality is
unchanged by construction; only stored bytes shrink. Experimental,
not a G0 claim.
"""
from __future__ import annotations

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
    cum = _cum(freq)
    f = [int(v) for v in freq]
    c = [int(v) for v in cum]
    # slot -> symbol lookup
    lut = np.zeros(FREQ_TOTAL, dtype=np.uint8)
    for s in range(256):
        if f[s]:
            lut[c[s]:c[s + 1]] = s
    lut = [int(v) for v in lut]
    x = int.from_bytes(stream[:4], "little")
    pos = 4
    out = np.empty(size, dtype=np.uint8)
    for i in range(size):
        slot = x & (FREQ_TOTAL - 1)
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
    return out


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
