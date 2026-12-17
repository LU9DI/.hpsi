"""Lazy loader: exact-access reads served through the bounded cache.

Pre-registered gate (docs/decisions/2026-12-17-lazy-loader-wiring-
preregistration.md, written before measurement): bytes returned are
identical to the uncached ``HpsiReader`` paths (so downstream output
and perplexity are identical by construction), resident cache bytes
never exceed the budget, a repeated exact-range read whose working
set fits the budget reads zero additional payload bytes, and dense
reconstructed bytes stay 0. ``LazyBlockCache`` (PR #138) bounded
layer streaming; this wires the same bound into the reader's
exact-access paths (``read_range``/``read_item``/``read_tensor_block``),
which previously re-read payload blocks on every call.
"""

from __future__ import annotations

from pathlib import Path

from .format import DEFAULT_LIMITS, Limits
from .lazy import LazyBlockCache, LazyStats
from .reader import HpsiReader


class LazyLoader:
    """An ``HpsiReader`` whose payload reads go through a bounded cache."""

    def __init__(self, reader: HpsiReader, budget_bytes: int):
        if type(reader) is not HpsiReader:
            raise TypeError("reader must be an HpsiReader")
        self._reader = reader
        self._cache = LazyBlockCache(reader, budget_bytes)
        self._by_position = {
            (b.tensor_id, b.block_index): b for b in reader.blocks
        }

    @classmethod
    def open(
        cls,
        path: str | Path,
        budget_bytes: int,
        limits: Limits = DEFAULT_LIMITS,
        *,
        follow_symlinks: bool = True,
    ) -> "LazyLoader":
        reader = HpsiReader.open(
            path, limits=limits, follow_symlinks=follow_symlinks)
        try:
            return cls(reader, budget_bytes)
        except BaseException:
            reader.close()
            raise

    @property
    def reader(self) -> HpsiReader:
        return self._reader

    def close(self) -> None:
        self._reader.close()

    def __enter__(self) -> "LazyLoader":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def stats(self) -> LazyStats:
        return self._cache.stats()

    def read_tensor_block(self, tensor_name: str, block_index: int) -> bytes:
        tensor = self._reader.tensor(tensor_name)
        if type(block_index) is not int:  # mirror reader: forged identity
            raise KeyError(
                f"tensor {tensor_name!r} has no block {block_index!r}")
        block = self._by_position.get((tensor.tensor_id, block_index))
        if block is None:
            raise KeyError(
                f"tensor {tensor_name!r} has no block {block_index}")
        return self._cache.get_block(block.block_id)

    def read_range(self, tensor_name: str, start: int, length: int) -> bytes:
        """Exact logical byte range via the cache; overlapping blocks only."""
        tensor = self._reader.tensor(tensor_name)
        for value, what in ((start, "start"), (length, "length")):
            if type(value) is not int or value < 0:
                raise KeyError(f"{what} {value!r} is not a non-negative int")
        if start + length > tensor.logical_bytes:
            raise KeyError(
                f"range {start}+{length} exceeds {tensor.logical_bytes} "
                f"logical bytes of {tensor_name!r}")
        if length == 0:
            # Delegate so the reader's post-open mutation re-pin runs;
            # it reads no payload bytes.
            return self._reader.read_range(tensor_name, start, length)
        overlapping = []
        for index in range(tensor.block_count):
            block = self._by_position[(tensor.tensor_id, index)]
            b_start = block.logical_offset
            b_end = b_start + block.logical_length
            if b_end <= start or b_start >= start + length:
                continue
            if block.stored_length != block.logical_length:
                # Non-raw payload: stored bytes are not logical bytes,
                # so slicing cached bytes at logical offsets would be
                # wrong. Delegate uncached, exactly as the reader.
                return self._reader.read_range(tensor_name, start, length)
            overlapping.append(block)
        out = bytearray()
        for block in overlapping:
            data = self._cache.get_block(block.block_id)  # CRC-verified
            b_start = block.logical_offset
            out += data[max(start, b_start) - b_start:
                        min(start + length,
                            b_start + block.logical_length) - b_start]
        return bytes(out)

    def read_item(self, tensor_name: str, coords: tuple[int, ...]) -> bytes:
        """Exact bytes of one element, from its block(s) only, cached."""
        loc = self._reader.locate(tensor_name, coords)
        return self.read_range(
            tensor_name, loc["byte_offset"], loc["element_bytes"])

    def iter_tensor_blocks(self, tensor_name: str):
        """Yield (block_index, bytes) lazily through the cache."""
        tensor = self._reader.tensor(tensor_name)
        if tensor.block_count == 0:
            # No payload read would re-pin; delegate the empty check.
            self._reader.read_range(tensor_name, 0, 0)
        yield from self._cache.iter_tensor_blocks(tensor_name)

    def iter_layers(self, tensor_names):
        """Stream named tensors (layers) in order through the cache."""
        yield from self._cache.iter_layers(tensor_names)
