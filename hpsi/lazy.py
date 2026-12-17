"""Bounded lazy block cache over :class:`hpsi.reader.HpsiReader`.

Pre-registered gate (issue #122, before measurement): resident bytes
never exceed the budget; a cold pass reads exactly the payload bytes of
the blocks touched; a warm pass whose working set fits the budget reads
zero additional payload bytes; a block larger than the budget bypasses
the cache instead of breaking the bound; returned bytes are identical
to ``HpsiReader.read_block`` (CRC-verified there), so downstream output
-- and therefore perplexity -- is identical by construction, with zero
dense reconstruction on this path. This is the layer-streaming loader
primitive: inference walks tensors/layers block by block while only a
bounded window of compressed blocks stays resident, instead of loading
the whole compressed representation (plus raw weights) into RAM.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

from .reader import HpsiReader


@dataclass(frozen=True)
class LazyStats:
    hits: int
    misses: int
    evictions: int
    bypasses: int
    bytes_read: int  # stored payload bytes fetched from the reader
    resident_bytes: int
    peak_resident_bytes: int
    budget_bytes: int
    dense_reconstructed_bytes: int = 0


class LazyBlockCache:
    """LRU cache of CRC-verified compressed blocks, bounded by bytes."""

    def __init__(self, reader: HpsiReader, budget_bytes: int):
        if type(reader) is not HpsiReader:
            raise TypeError("reader must be an HpsiReader")
        if type(budget_bytes) is not int or budget_bytes <= 0:
            raise ValueError("budget_bytes must be a positive int")
        self._reader = reader
        self._budget = budget_bytes
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._resident = 0
        self._peak = 0
        self._hits = self._misses = self._evictions = 0
        self._bypasses = 0
        self._bytes_read = 0
        self._stored = {b.block_id: b.stored_length for b in reader.blocks}

    def get_block(self, block_id: int) -> bytes:
        if type(block_id) is not int or block_id not in self._stored:
            raise KeyError(f"unknown block id {block_id!r}")
        cached = self._cache.get(block_id)
        if cached is not None:
            self._hits += 1
            self._cache.move_to_end(block_id)
            return cached
        self._misses += 1
        data = self._reader.read_block(block_id)  # CRC-verified
        self._bytes_read += self._stored[block_id]
        if len(data) > self._budget:
            self._bypasses += 1
            return data
        while self._resident + len(data) > self._budget:
            _, evicted = self._cache.popitem(last=False)
            self._resident -= len(evicted)
            self._evictions += 1
        self._cache[block_id] = data
        self._resident += len(data)
        self._peak = max(self._peak, self._resident)
        return data

    def iter_tensor_blocks(self, tensor_name: str):
        """Yield (block_index, bytes) lazily, one block at a time."""
        tensor = self._reader.tensor(tensor_name)
        by_pos = {
            b.block_index: b.block_id
            for b in self._reader.blocks
            if b.tensor_id == tensor.tensor_id
        }
        for index in range(tensor.block_count):
            yield index, self.get_block(by_pos[index])

    def iter_layers(self, tensor_names):
        """Stream named tensors (layers) in order through the cache."""
        for name in tensor_names:
            for index, data in self.iter_tensor_blocks(name):
                yield name, index, data

    def stats(self) -> LazyStats:
        return LazyStats(
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            bypasses=self._bypasses,
            bytes_read=self._bytes_read,
            resident_bytes=self._resident,
            peak_resident_bytes=self._peak,
            budget_bytes=self._budget,
        )
