"""Adaptive order-1 arithmetic codec for quantized code tiles (opt-in).

Lossless entropy coding that exploits the *conditional* distribution
P(symbol | previous symbol) instead of only the marginal distribution.
Neighbouring codes in a quantized weight tile are usually correlated
(smooth rows, repeated plateaus), so an order-1 model can beat an
order-0 static coder (the rANS/Huffman already in the main tree) on
such tiles, and it needs no transmitted histogram: encoder and decoder
adapt identical frequency tables in lockstep.

Format
------
Header: magic ``HAC1`` | mode byte (0=stored, 1=arithmetic) |
original length (varint) | CRC32 of the original (4 B, big endian) |
payload length (varint) | [alphabet bitmap, 32 B, arithmetic only].
The bitmap declares which byte values occur; symbols are coded as
indices into that alphabet, so a tile using 16 codes does not pay the
cold-start cost of a 256-symbol alphabet.  If the arithmetic payload
is not strictly smaller than the raw tile, the tile is stored raw
(expansion bounded by the header).

The arithmetic coder is the classic Witten-Neal-Cleary integer coder
(32-bit interval, pending-bit underflow handling).  Frequencies start
at 1 per symbol per context (context = previous byte value, plus one
initial context), increment after every symbol, and are halved
(minimum 1) when a context total reaches ``_MAX_TOTAL``.

Strictly opt-in and fail-closed: ``opt_in=True`` (by identity) is
required for both encode and decode; any malformed stream raises
``ValueError`` and returns nothing.  Stdlib only.  Nothing in the
default path imports this module.
"""

from __future__ import annotations

import binascii
from dataclasses import dataclass

_MAGIC = b"HAC1"
_MODE_STORED = 0
_MODE_ARITH = 1
_TOP = 0xFFFFFFFF
_HALF = 0x80000000
_QUARTER = 0x40000000
_THREE_QUARTER = 0xC0000000
_MAX_TOTAL = 4096
_INITIAL_CONTEXT = 256
DEFAULT_MAX_DECODED = 16 * 1024 * 1024


@dataclass(frozen=True)
class CodecStats:
    mode: str  # "stored" or "arithmetic"
    original_bytes: int
    encoded_bytes: int
    alphabet_size: int

    @property
    def ratio(self) -> float:
        if self.original_bytes == 0:
            return 1.0
        return self.encoded_bytes / self.original_bytes


def _require_opt_in(opt_in: object) -> None:
    if opt_in is not True:
        raise PermissionError("adaptive arithmetic codec is opt-in only")


def _encode_varint(value: int) -> bytes:
    if value < 0:
        raise ValueError("varint must be non-negative")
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
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7
        if shift > 63:
            raise ValueError("varint too long")


class _BitWriter:
    def __init__(self) -> None:
        self._bytes = bytearray()
        self._current = 0
        self._filled = 0

    def write_bit(self, bit: int) -> None:
        self._current = (self._current << 1) | bit
        self._filled += 1
        if self._filled == 8:
            self._bytes.append(self._current)
            self._current = 0
            self._filled = 0

    def finish(self) -> bytes:
        if self._filled:
            self._bytes.append(self._current << (8 - self._filled))
            self._current = 0
            self._filled = 0
        return bytes(self._bytes)


class _BitReader:
    """Reads bits MSB-first; past the end it yields zero bits.

    Zero padding past the end is the standard arithmetic-coding
    convention; integrity is enforced by the header CRC32 and the
    exact payload-length check, not by the bit reader.
    """

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0  # bit position

    def read_bit(self) -> int:
        byte_index = self._pos >> 3
        self._pos += 1
        if byte_index >= len(self._data):
            return 0
        return (self._data[byte_index] >> (7 - (self._pos - 1) & 7)) & 1


class _Model:
    """Order-1 adaptive frequencies, mirrored by encoder and decoder."""

    def __init__(self, alphabet_size: int) -> None:
        self.alphabet_size = alphabet_size
        # contexts 0..255 = previous byte value, 256 = start of tile
        self._freq = [[1] * alphabet_size for _ in range(257)]
        self._total = [alphabet_size] * 257

    def cumulative(self, context: int, symbol: int) -> tuple[int, int, int]:
        freq = self._freq[context]
        low = sum(freq[:symbol])
        return low, low + freq[symbol], self._total[context]

    def find(self, context: int, value: int) -> tuple[int, int, int]:
        freq = self._freq[context]
        low = 0
        for symbol, count in enumerate(freq):
            if value < low + count:
                return symbol, low, low + count
            low += count
        raise ValueError("arithmetic value out of range")

    def total(self, context: int) -> int:
        return self._total[context]

    def update(self, context: int, symbol: int) -> None:
        self._freq[context][symbol] += 1
        self._total[context] += 1
        if self._total[context] >= _MAX_TOTAL:
            freq = self._freq[context]
            for i, count in enumerate(freq):
                freq[i] = (count + 1) >> 1
            self._total[context] = sum(freq)


def _arith_encode(indices: list[int], alphabet_size: int, contexts: list[int]) -> bytes:
    model = _Model(alphabet_size)
    writer = _BitWriter()
    low = 0
    high = _TOP
    pending = 0

    def emit(bit: int) -> None:
        nonlocal pending
        writer.write_bit(bit)
        for _ in range(pending):
            writer.write_bit(bit ^ 1)
        pending = 0

    for symbol, context in zip(indices, contexts):
        cum_low, cum_high, total = model.cumulative(context, symbol)
        span = high - low + 1
        high = low + (span * cum_high) // total - 1
        low = low + (span * cum_low) // total
        while True:
            if high < _HALF:
                emit(0)
            elif low >= _HALF:
                emit(1)
                low -= _HALF
                high -= _HALF
            elif low >= _QUARTER and high < _THREE_QUARTER:
                pending += 1
                low -= _QUARTER
                high -= _QUARTER
            else:
                break
            low = (low << 1) & _TOP
            high = ((high << 1) | 1) & _TOP
        model.update(context, symbol)

    pending += 1
    if low < _QUARTER:
        emit(0)
    else:
        emit(1)
    return writer.finish()


def _arith_decode(
    payload: bytes, alphabet: list[int], length: int
) -> bytes:
    model = _Model(len(alphabet))
    reader = _BitReader(payload)
    low = 0
    high = _TOP
    code = 0
    for _ in range(32):
        code = ((code << 1) | reader.read_bit()) & _TOP

    out = bytearray()
    context = _INITIAL_CONTEXT
    for _ in range(length):
        span = high - low + 1
        total = model.total(context)
        value = ((code - low + 1) * total - 1) // span
        if value < 0 or value >= total:
            raise ValueError("arithmetic value out of range")
        symbol, cum_low, cum_high = model.find(context, value)
        high = low + (span * cum_high) // total - 1
        low = low + (span * cum_low) // total
        while True:
            if high < _HALF:
                pass
            elif low >= _HALF:
                low -= _HALF
                high -= _HALF
                code -= _HALF
            elif low >= _QUARTER and high < _THREE_QUARTER:
                low -= _QUARTER
                high -= _QUARTER
                code -= _QUARTER
            else:
                break
            low = (low << 1) & _TOP
            high = ((high << 1) | 1) & _TOP
            code = ((code << 1) | reader.read_bit()) & _TOP
        byte = alphabet[symbol]
        out.append(byte)
        model.update(context, symbol)
        context = byte
    return bytes(out)


def encode_tile(data: bytes, *, opt_in: object = False) -> tuple[bytes, CodecStats]:
    _require_opt_in(opt_in)
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("data must be bytes")
    data = bytes(data)
    crc = binascii.crc32(data) & 0xFFFFFFFF

    alphabet = sorted(set(data))
    index_of = {byte: i for i, byte in enumerate(alphabet)}
    indices = [index_of[byte] for byte in data]
    contexts = [_INITIAL_CONTEXT] + list(data[:-1]) if data else []

    payload = _arith_encode(indices, len(alphabet), contexts) if data else b""
    bitmap = bytearray(32)
    for byte in alphabet:
        bitmap[byte >> 3] |= 1 << (byte & 7)

    arith_header = (
        _MAGIC
        + bytes([_MODE_ARITH])
        + _encode_varint(len(data))
        + crc.to_bytes(4, "big")
        + _encode_varint(len(payload))
        + bytes(bitmap)
    )
    stored_header = (
        _MAGIC
        + bytes([_MODE_STORED])
        + _encode_varint(len(data))
        + crc.to_bytes(4, "big")
        + _encode_varint(len(data))
    )
    if data and len(arith_header) + len(payload) < len(stored_header) + len(data):
        encoded = arith_header + payload
        mode = "arithmetic"
    else:
        encoded = stored_header + data
        mode = "stored"
    stats = CodecStats(
        mode=mode,
        original_bytes=len(data),
        encoded_bytes=len(encoded),
        alphabet_size=len(alphabet),
    )
    return encoded, stats


def decode_tile(
    encoded: bytes,
    *,
    opt_in: object = False,
    max_decoded: int = DEFAULT_MAX_DECODED,
) -> bytes:
    _require_opt_in(opt_in)
    if not isinstance(encoded, (bytes, bytearray)):
        raise TypeError("encoded must be bytes")
    encoded = bytes(encoded)
    if len(encoded) < len(_MAGIC) + 1:
        raise ValueError("truncated header")
    if encoded[: len(_MAGIC)] != _MAGIC:
        raise ValueError("bad magic")
    mode = encoded[len(_MAGIC)]
    if mode not in (_MODE_STORED, _MODE_ARITH):
        raise ValueError("unknown mode")
    pos = len(_MAGIC) + 1
    length, pos = _decode_varint(encoded, pos)
    if length > max_decoded:
        raise ValueError("declared length above cap")
    if pos + 4 > len(encoded):
        raise ValueError("truncated crc")
    crc = int.from_bytes(encoded[pos : pos + 4], "big")
    pos += 4
    payload_len, pos = _decode_varint(encoded, pos)

    if mode == _MODE_STORED:
        payload = encoded[pos:]
        if len(payload) != payload_len or payload_len != length:
            raise ValueError("stored payload length mismatch")
        result = payload
    else:
        if length == 0:
            raise ValueError("arithmetic mode with zero length")
        if pos + 32 > len(encoded):
            raise ValueError("truncated alphabet bitmap")
        bitmap = encoded[pos : pos + 32]
        pos += 32
        alphabet = [
            byte for byte in range(256) if bitmap[byte >> 3] >> (byte & 7) & 1
        ]
        if not alphabet:
            raise ValueError("empty alphabet")
        payload = encoded[pos:]
        if len(payload) != payload_len:
            raise ValueError("payload length mismatch (truncated or trailing)")
        result = _arith_decode(payload, alphabet, length)

    if len(result) != length:
        raise ValueError("decoded length mismatch")
    if binascii.crc32(result) & 0xFFFFFFFF != crc:
        raise ValueError("crc32 mismatch")
    return result
