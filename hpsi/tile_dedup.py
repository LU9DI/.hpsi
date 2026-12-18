"""Opt-in exact tile deduplication with sparse residual correction.

Standalone reference slice (stdlib only, nothing imports this by default).

Idea: a quantized container is a sequence of fixed-size tiles (code blocks,
embedding rows, lm_head rows, padded/zero blocks, tied or repeated blocks).
Instead of storing every tile, store each *unique base tile once* and, for
every tile, a reference to a base plus the exact sparse residual
``(offset, byte)`` for the positions where the tile differs from that base.
Reconstruction is byte-exact -- no quality change of any kind -- and a tile
is materialised on its own (base + its residual), never by decompressing
the whole tensor.

A tile becomes a reference to an existing base only when that is strictly
cheaper, in encoded bytes, than storing it as a new base; otherwise it is
stored as a new base.  Exact duplicates therefore cost only a reference,
near-duplicates cost a reference plus a few residual entries, and unrelated
tiles are stored verbatim.  With ``only_if_saves=True`` (the default) the
encoder refuses to emit a container that is not smaller than the raw tiles,
so the worst case on duplicate-free data is a refusal, not bloat.

Distinct from neighbouring slices: Merkle tile integrity (night24, hashes
for verification, no storage saving), delta patches between checkpoints
(night60, across versions of a container, not within one), sparse-tile
coding (night55, sparsity *within* one tile, not similarity *between*
tiles), and the content-addressed prefix cache (night20, KV blocks at
runtime, not weight tiles at rest).

Honest limits: real quantized weight tiles may contain almost no exact or
near duplicates outside zero/padding/tied blocks -- that is unmeasured
(no model, by gate) and the benchmark's random scenario shows the refusal
path.  Encoding is greedy and order-dependent (first occurrence becomes
the base; bases are never replaced) and costs O(n_tiles * n_bases *
tile_len) comparisons offline.  Decoding one tile needs its base tile, so
random access touches two stored objects instead of one.

Fail-closed: strict opt-in (``enabled=True`` exactly), uniform tile length,
size caps, canonical varints, and a strict parser that rejects truncation,
trailing bytes, non-canonical residuals and inconsistent headers.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

MAGIC = b"HTDD"
VERSION = 1
MAX_TILES = 65_536
MAX_TILE_LEN = 1 << 20          # 1 MiB per tile (reference cap)
MAX_TOTAL_BYTES = 16 << 20      # 16 MiB of raw tiles per container
MAX_ENCODED_BYTES = 32 << 20
_HEADER = struct.Struct(">4sBBIII")  # magic, version, offset_width, tile_len, n_tiles, n_unique


class TileDedupError(ValueError):
    """Raised for any invalid input or malformed container (fail-closed)."""


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise TileDedupError("opt-in required: pass enabled=True exactly")


def _offset_width(tile_len: int) -> int:
    if tile_len <= 256:
        return 1
    if tile_len <= 65_536:
        return 2
    return 4


def _varint_len(value: int) -> int:
    n = 1
    while value >= 0x80:
        value >>= 7
        n += 1
    return n


def _encode_varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def take(self, count: int) -> bytes:
        if count < 0 or self.pos + count > len(self.data):
            raise TileDedupError("truncated container")
        chunk = self.data[self.pos:self.pos + count]
        self.pos += count
        return chunk

    def varint(self) -> int:
        value = 0
        shift = 0
        start = self.pos
        while True:
            if self.pos >= len(self.data):
                raise TileDedupError("truncated varint")
            byte = self.data[self.pos]
            self.pos += 1
            value |= (byte & 0x7F) << shift
            if not byte & 0x80:
                break
            shift += 7
            if shift > 28:
                raise TileDedupError("varint too long")
        if _encode_varint(value) != self.data[start:self.pos]:
            raise TileDedupError("non-canonical varint")
        return value


@dataclass(frozen=True)
class TileRef:
    base_index: int
    residual: tuple[tuple[int, int], ...]  # (offset, byte), offsets strictly increasing


@dataclass(frozen=True)
class DedupStats:
    n_tiles: int
    tile_len: int
    n_unique: int
    exact_refs: int        # tiles referencing a base with empty residual (incl. first occurrences)
    residual_refs: int     # tiles referencing an earlier base with a non-empty residual
    residual_entries: int
    original_bytes: int
    encoded_bytes: int

    @property
    def saved_bytes(self) -> int:
        return self.original_bytes - self.encoded_bytes

    @property
    def ratio(self) -> float:
        return self.encoded_bytes / self.original_bytes if self.original_bytes else 1.0


@dataclass(frozen=True)
class DedupContainer:
    tile_len: int
    unique_tiles: tuple[bytes, ...]
    refs: tuple[TileRef, ...]

    def stats(self) -> DedupStats:
        exact = sum(1 for r in self.refs if not r.residual)
        return DedupStats(
            n_tiles=len(self.refs),
            tile_len=self.tile_len,
            n_unique=len(self.unique_tiles),
            exact_refs=exact,
            residual_refs=len(self.refs) - exact,
            residual_entries=sum(len(r.residual) for r in self.refs),
            original_bytes=len(self.refs) * self.tile_len,
            encoded_bytes=len(self.serialize()),
        )

    def decode_tile(self, index: int) -> bytes:
        if type(index) is not int or not 0 <= index < len(self.refs):
            raise TileDedupError("tile index out of range")
        ref = self.refs[index]
        tile = bytearray(self.unique_tiles[ref.base_index])
        for offset, value in ref.residual:
            tile[offset] = value
        return bytes(tile)

    def decode_all(self) -> tuple[bytes, ...]:
        return tuple(self.decode_tile(i) for i in range(len(self.refs)))

    def serialize(self) -> bytes:
        width = _offset_width(self.tile_len)
        out = bytearray()
        out += _HEADER.pack(MAGIC, VERSION, width, self.tile_len,
                            len(self.refs), len(self.unique_tiles))
        for tile in self.unique_tiles:
            out += tile
        for ref in self.refs:
            out += _encode_varint(ref.base_index)
            out += _encode_varint(len(ref.residual))
            for offset, value in ref.residual:
                out += offset.to_bytes(width, "big")
                out.append(value)
        return bytes(out)


def _validate_tiles(tiles: object) -> list[bytes]:
    if isinstance(tiles, (bytes, bytearray, memoryview)) or not isinstance(tiles, (list, tuple)):
        raise TileDedupError("tiles must be a list/tuple of bytes-like tiles")
    if not tiles:
        raise TileDedupError("at least one tile is required")
    if len(tiles) > MAX_TILES:
        raise TileDedupError(f"too many tiles (cap {MAX_TILES})")
    out: list[bytes] = []
    tile_len = None
    for tile in tiles:
        if not isinstance(tile, (bytes, bytearray, memoryview)):
            raise TileDedupError("each tile must be bytes-like")
        raw = bytes(tile)
        if tile_len is None:
            tile_len = len(raw)
            if not 1 <= tile_len <= MAX_TILE_LEN:
                raise TileDedupError(f"tile length must be 1..{MAX_TILE_LEN}")
        elif len(raw) != tile_len:
            raise TileDedupError("all tiles must have the same length")
        out.append(raw)
    if len(out) * (tile_len or 0) > MAX_TOTAL_BYTES:
        raise TileDedupError(f"raw tiles exceed cap {MAX_TOTAL_BYTES} bytes")
    return out


def encode_tiles(tiles, *, enabled: object = False,
                 only_if_saves: object = True) -> DedupContainer:
    """Deduplicate ``tiles`` exactly.  See module docstring for the rules."""
    _require_enabled(enabled)
    if type(only_if_saves) is not bool:
        raise TileDedupError("only_if_saves must be a bool")
    raw_tiles = _validate_tiles(tiles)
    tile_len = len(raw_tiles[0])
    width = _offset_width(tile_len)
    entry_cost = width + 1

    unique: list[bytes] = []
    exact_index: dict[bytes, int] = {}
    refs: list[TileRef] = []

    for tile in raw_tiles:
        hit = exact_index.get(tile)
        if hit is not None:
            refs.append(TileRef(hit, ()))
            continue
        # Cost of storing this tile as a new base: its bytes plus a ref.
        new_base_cost = tile_len + _varint_len(len(unique)) + _varint_len(0)
        best_index = -1
        best_residual: tuple[tuple[int, int], ...] = ()
        best_cost = new_base_cost  # a reference must be strictly cheaper
        for base_index, base in enumerate(unique):
            # Upper bound on residual entries that could still win.
            ref_overhead = _varint_len(base_index) + _varint_len(0)
            max_entries = (best_cost - 1 - ref_overhead) // entry_cost
            if max_entries < 0:
                continue
            residual: list[tuple[int, int]] = []
            for offset in range(tile_len):
                if tile[offset] != base[offset]:
                    residual.append((offset, tile[offset]))
                    if len(residual) > max_entries:
                        break
            else:
                cost = (_varint_len(base_index)
                        + _varint_len(len(residual))
                        + len(residual) * entry_cost)
                if cost < best_cost:
                    best_cost = cost
                    best_index = base_index
                    best_residual = tuple(residual)
                    if not residual:  # cannot happen (exact hit above), kept for clarity
                        break
        if best_index >= 0:
            refs.append(TileRef(best_index, best_residual))
        else:
            exact_index[tile] = len(unique)
            unique.append(tile)
            refs.append(TileRef(len(unique) - 1, ()))

    container = DedupContainer(tile_len, tuple(unique), tuple(refs))
    if only_if_saves and container.stats().saved_bytes <= 0:
        raise TileDedupError(
            "deduplication does not save bytes on this input "
            f"(encoded={container.stats().encoded_bytes}, "
            f"original={container.stats().original_bytes}); "
            "pass only_if_saves=False to force")
    return container


def decode_container(data, *, enabled: object = False) -> DedupContainer:
    """Parse and strictly validate a serialized container."""
    _require_enabled(enabled)
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TileDedupError("container must be bytes-like")
    raw = bytes(data)
    if len(raw) > MAX_ENCODED_BYTES:
        raise TileDedupError("encoded container exceeds cap")
    if len(raw) < _HEADER.size:
        raise TileDedupError("truncated header")
    magic, version, width, tile_len, n_tiles, n_unique = _HEADER.unpack(
        raw[:_HEADER.size])
    if magic != MAGIC or version != VERSION:
        raise TileDedupError("bad magic/version")
    if not 1 <= tile_len <= MAX_TILE_LEN:
        raise TileDedupError("tile length out of range")
    if width != _offset_width(tile_len):
        raise TileDedupError("offset width inconsistent with tile length")
    if not 1 <= n_tiles <= MAX_TILES:
        raise TileDedupError("tile count out of range")
    if not 1 <= n_unique <= n_tiles:
        raise TileDedupError("unique count out of range")
    if n_tiles * tile_len > MAX_TOTAL_BYTES:
        raise TileDedupError("decoded tiles exceed cap")

    reader = _Reader(raw)
    reader.take(_HEADER.size)
    unique = tuple(reader.take(tile_len) for _ in range(n_unique))
    if len(set(unique)) != n_unique:
        raise TileDedupError("duplicate base tiles are non-canonical")
    refs: list[TileRef] = []
    for _ in range(n_tiles):
        base_index = reader.varint()
        if base_index >= n_unique:
            raise TileDedupError("base index out of range")
        n_residual = reader.varint()
        if n_residual > tile_len:
            raise TileDedupError("residual larger than tile")
        residual: list[tuple[int, int]] = []
        previous = -1
        for _ in range(n_residual):
            offset = int.from_bytes(reader.take(width), "big")
            value = reader.take(1)[0]
            if offset >= tile_len or offset <= previous:
                raise TileDedupError("residual offsets must increase within the tile")
            if value == unique[base_index][offset]:
                raise TileDedupError("residual entry equal to base is non-canonical")
            previous = offset
            residual.append((offset, value))
        refs.append(TileRef(base_index, tuple(residual)))
    if reader.pos != len(raw):
        raise TileDedupError("trailing bytes after container")
    return DedupContainer(tile_len, unique, tuple(refs))
