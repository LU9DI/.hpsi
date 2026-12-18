"""Opt-in exact LZSS dictionary codec for quantized-code tiles (HPSI night95).

Motivation: quantized weight/code tiles often contain repeated substrings
(repeated rows, padding runs, recurring code patterns). Entropy coders
(rANS/Huffman, already in main) exploit symbol frequencies but not repeated
substrings; BWT-MTF (night92) and Golomb-Rice (night87) cover other axes.
This slice adds a classic LZSS sliding-window dictionary codec as a
*lossless* pre/post stage for code tiles: decode(encode(x)) == x exactly,
or it raises. It never approximates and makes no quality/PPL/latency claim.

Format (all integers big-endian / unsigned LEB128 varint):
    magic   4 bytes  b"HZL1"
    mode    1 byte   0 = stored (raw), 1 = LZSS token stream
    length  varint   original length in bytes
    crc32   4 bytes  binascii.crc32(original)
    payload ...      raw bytes (mode 0) or LZSS tokens (mode 1)

LZSS tokens are packed in groups of 8 behind one flag byte (MSB first):
    flag bit 1 -> literal: 1 byte copied verbatim
    flag bit 0 -> match:   2 bytes; 12-bit (offset-1), 4-bit (length-3)
                           offset in 1..4096, length in 3..18.
                           Overlapping matches are allowed (run expansion).

Encoder policy: if the LZSS payload is not strictly smaller than the raw
tile, the tile is stored raw, so expansion is bounded by the header only.

Strict opt-in, fail-closed: every public entry point requires
``opt_in=True`` (identity check); anything else raises. Malformed streams
(bad magic/mode, truncation, out-of-range offset, length or CRC mismatch,
trailing bytes, declared length above the cap) raise ``ValueError`` and
return nothing. Stdlib only. Nothing imports this module by default.
"""

from __future__ import annotations

import binascii
from dataclasses import dataclass

MAGIC = b"HZL1"
MODE_STORED = 0
MODE_LZSS = 1
WINDOW = 4096
MIN_MATCH = 3
MAX_MATCH = 18
MAX_CHAIN = 64
DEFAULT_MAX_DECODED = 16 * 1024 * 1024


@dataclass(frozen=True)
class CodecStats:
    original_bytes: int
    encoded_bytes: int
    header_bytes: int
    mode: int
    literals: int
    matches: int
    matched_bytes: int

    @property
    def ratio(self) -> float:
        if self.original_bytes == 0:
            return 1.0
        return self.encoded_bytes / self.original_bytes


def _require_opt_in(opt_in: object) -> None:
    if opt_in is not True:
        raise PermissionError("hpsi_lzss_tile_codec is strict opt-in: pass opt_in=True")


def _encode_varint(value: int) -> bytes:
    if value < 0:
        raise ValueError("varint value must be >= 0")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _decode_varint(data: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= len(data):
            raise ValueError("truncated varint")
        if shift > 63:
            raise ValueError("varint too long")
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7


def _lzss_tokens(data: bytes) -> tuple[list[tuple[int, int, int]], int, int]:
    """Greedy hash-chain match finder. Token = (kind, a, b):
    kind 1: literal byte a; kind 0: match offset a, length b."""
    tokens: list[tuple[int, int, int]] = []
    literals = matches = matched = 0
    chains: dict[bytes, list[int]] = {}
    n = len(data)
    i = 0

    def insert(pos: int) -> None:
        if pos + MIN_MATCH <= n:
            chains.setdefault(data[pos : pos + MIN_MATCH], []).append(pos)

    while i < n:
        best_len = 0
        best_off = 0
        if i + MIN_MATCH <= n:
            candidates = chains.get(data[i : i + MIN_MATCH], ())
            checked = 0
            for cand in reversed(candidates):
                offset = i - cand
                if offset > WINDOW:
                    break  # candidates are in increasing order
                if offset == 0:
                    continue
                checked += 1
                if checked > MAX_CHAIN:
                    break
                limit = min(MAX_MATCH, n - i)
                length = 0
                while length < limit and data[cand + length] == data[i + length]:
                    length += 1
                if length > best_len:
                    best_len = length
                    best_off = offset
                    if best_len >= MAX_MATCH:
                        break
        if best_len >= MIN_MATCH:
            tokens.append((0, best_off, best_len))
            matches += 1
            matched += best_len
            for pos in range(i, i + best_len):
                insert(pos)
            i += best_len
        else:
            tokens.append((1, data[i], 0))
            literals += 1
            insert(i)
            i += 1
    return tokens, literals, matched


def _pack_tokens(tokens: list[tuple[int, int, int]]) -> bytes:
    out = bytearray()
    for start in range(0, len(tokens), 8):
        group = tokens[start : start + 8]
        flag = 0
        body = bytearray()
        for j, (kind, a, b) in enumerate(group):
            if kind == 1:
                flag |= 1 << (7 - j)
                body.append(a)
            else:
                off = a - 1
                body.append(off >> 4)
                body.append(((off & 0x0F) << 4) | (b - MIN_MATCH))
        out.append(flag)
        out.extend(body)
    return bytes(out)


def encode_tile(data: bytes, *, opt_in: bool = False) -> tuple[bytes, CodecStats]:
    """Encode one tile exactly. Returns (encoded, stats)."""
    _require_opt_in(opt_in)
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("data must be bytes-like")
    raw = bytes(data)
    tokens, literals, matched = _lzss_tokens(raw)
    payload = _pack_tokens(tokens)
    if len(payload) < len(raw):
        mode = MODE_LZSS
    else:
        mode = MODE_STORED
        payload = raw
        literals, matched = len(raw), 0
    header = MAGIC + bytes([mode]) + _encode_varint(len(raw)) + binascii.crc32(raw).to_bytes(4, "big")
    encoded = header + payload
    stats = CodecStats(
        original_bytes=len(raw),
        encoded_bytes=len(encoded),
        header_bytes=len(header),
        mode=mode,
        literals=literals,
        matches=(len(tokens) - literals) if mode == MODE_LZSS else 0,
        matched_bytes=matched,
    )
    return encoded, stats


def decode_tile(encoded: bytes, *, opt_in: bool = False,
                max_decoded: int = DEFAULT_MAX_DECODED) -> bytes:
    """Decode a tile produced by :func:`encode_tile`, or raise ValueError."""
    _require_opt_in(opt_in)
    if not isinstance(encoded, (bytes, bytearray, memoryview)):
        raise TypeError("encoded must be bytes-like")
    if not isinstance(max_decoded, int) or isinstance(max_decoded, bool) or max_decoded < 0:
        raise ValueError("max_decoded must be a non-negative int")
    data = bytes(encoded)
    if len(data) < len(MAGIC) + 1:
        raise ValueError("truncated header")
    if data[: len(MAGIC)] != MAGIC:
        raise ValueError("bad magic")
    mode = data[len(MAGIC)]
    if mode not in (MODE_STORED, MODE_LZSS):
        raise ValueError(f"unknown mode {mode}")
    length, pos = _decode_varint(data, len(MAGIC) + 1)
    if length > max_decoded:
        raise ValueError("declared length above cap")
    if pos + 4 > len(data):
        raise ValueError("truncated crc32")
    expected_crc = int.from_bytes(data[pos : pos + 4], "big")
    payload = data[pos + 4 :]

    if mode == MODE_STORED:
        if len(payload) != length:
            raise ValueError("stored payload length mismatch (truncated or trailing bytes)")
        out = payload
    else:
        buf = bytearray()
        p = 0
        while len(buf) < length:
            if p >= len(payload):
                raise ValueError("truncated LZSS token stream")
            flag = payload[p]
            p += 1
            for j in range(8):
                if len(buf) >= length:
                    break
                if flag & (1 << (7 - j)):
                    if p >= len(payload):
                        raise ValueError("truncated literal")
                    buf.append(payload[p])
                    p += 1
                else:
                    if p + 2 > len(payload):
                        raise ValueError("truncated match")
                    off = ((payload[p] << 4) | (payload[p + 1] >> 4)) + 1
                    mlen = (payload[p + 1] & 0x0F) + MIN_MATCH
                    p += 2
                    if off > len(buf):
                        raise ValueError("match offset beyond produced output")
                    if len(buf) + mlen > length:
                        raise ValueError("match overruns declared length")
                    start = len(buf) - off
                    for k in range(mlen):
                        buf.append(buf[start + k])
        if p != len(payload):
            raise ValueError("trailing bytes after LZSS token stream")
        out = bytes(buf)

    if len(out) != length:
        raise ValueError("decoded length mismatch")
    if binascii.crc32(out) != expected_crc:
        raise ValueError("crc32 mismatch")
    return out
