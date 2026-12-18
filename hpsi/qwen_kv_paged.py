"""Opt-in paged KV cache with copy-on-write fork (night12 slice).

Why: the queued KV slices store one contiguous cache per sequence
(GQA layout, optional int8).  That is exact but wasteful in two
real local-inference situations:

1. Sampling n>1 / beam candidates share the whole prompt prefix.
   Contiguous caches copy the prefix KV per sequence; paged blocks
   share it by reference and copy only the single partial tail
   block on first divergent append (copy-on-write).
2. Preallocating ``max_seq`` per sequence wastes the unused tail.
   Paged allocation wastes at most ``block_size - 1`` slots per
   sequence, and blocks return to a fixed pool on release, so peak
   KV memory is bounded by the pool the caller sized up front
   (e.g. from the resident-memory planner), never by hope.

Semantics are exact: no eviction, no sliding window, no precision
change.  ``gather`` reproduces the contiguous K/V a plain cache
would hold, bit for bit, for the same appends.  Nothing imports
this module yet; defaults elsewhere are unchanged.

Fail-closed contract:
- Pool exhaustion raises :class:`PagedKVExhausted` *before* any
  mutation (append pre-computes blocks needed, including a possible
  copy-on-write block), so a failed append leaves the sequence and
  every refcount untouched.
- Shape, dtype, finiteness, and integer arguments are validated;
  bools are not accepted as ints.
- Use after release, double release, and fork of a released
  sequence raise instead of corrupting refcounts.

Layout: one pool holds all layers, ``(num_blocks, layers,
kv_heads, block_size, head_dim)`` for K and the same for V, so a
block is the unit of sharing across the whole model, matching how
a token's KV is produced layer by layer in one forward pass.
"""

from __future__ import annotations

import numpy as np

__all__ = ["PagedKVExhausted", "PagedKVPool", "PagedKVSequence"]


class PagedKVExhausted(RuntimeError):
    """Raised when an append/fork needs blocks the pool cannot give."""


def _check_int(name: str, value: int, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


class PagedKVPool:
    """Fixed pool of KV blocks shared by any number of sequences."""

    def __init__(
        self,
        *,
        num_blocks: int,
        block_size: int,
        layers: int,
        kv_heads: int,
        head_dim: int,
        dtype: type = np.float32,
    ) -> None:
        self.num_blocks = _check_int("num_blocks", num_blocks, 1)
        self.block_size = _check_int("block_size", block_size, 1)
        self.layers = _check_int("layers", layers, 1)
        self.kv_heads = _check_int("kv_heads", kv_heads, 1)
        self.head_dim = _check_int("head_dim", head_dim, 1)
        if dtype not in (np.float32, np.float16):
            raise TypeError("dtype must be numpy.float32 or numpy.float16")
        self.dtype = dtype
        shape = (self.num_blocks, self.layers, self.kv_heads,
                 self.block_size, self.head_dim)
        self._k = np.zeros(shape, dtype=dtype)
        self._v = np.zeros(shape, dtype=dtype)
        self._refcount = np.zeros(self.num_blocks, dtype=np.int64)
        # Stack of free block ids; pop() allocates, append() frees.
        self._free: list[int] = list(range(self.num_blocks - 1, -1, -1))

    # -- accounting -------------------------------------------------
    @property
    def block_bytes(self) -> int:
        """Bytes of one block, K and V, all layers."""
        elems = self.layers * self.kv_heads * self.block_size * self.head_dim
        return 2 * elems * np.dtype(self.dtype).itemsize

    @property
    def pool_bytes(self) -> int:
        return self.num_blocks * self.block_bytes

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    @property
    def used_blocks(self) -> int:
        return self.num_blocks - len(self._free)

    @property
    def shared_blocks(self) -> int:
        """Blocks referenced by more than one sequence."""
        return int(np.count_nonzero(self._refcount > 1))

    def stats(self) -> dict:
        return {
            "num_blocks": self.num_blocks,
            "block_size": self.block_size,
            "used_blocks": self.used_blocks,
            "free_blocks": self.free_blocks,
            "shared_blocks": self.shared_blocks,
            "block_bytes": self.block_bytes,
            "pool_bytes": self.pool_bytes,
            "used_bytes": self.used_blocks * self.block_bytes,
        }

    # -- internals --------------------------------------------------
    def _alloc(self) -> int:
        block = self._free.pop()
        self._refcount[block] = 1
        return block

    def _incref(self, block: int) -> None:
        self._refcount[block] += 1

    def _decref(self, block: int) -> None:
        self._refcount[block] -= 1
        if self._refcount[block] == 0:
            self._free.append(block)
        elif self._refcount[block] < 0:  # pragma: no cover - guard
            raise RuntimeError("KV block refcount underflow")

    def new_sequence(self) -> "PagedKVSequence":
        return PagedKVSequence(self)


class PagedKVSequence:
    """One sequence's block table over a :class:`PagedKVPool`."""

    def __init__(self, pool: PagedKVPool) -> None:
        self._pool = pool
        self._blocks: list[int] = []
        self._length = 0
        self._released = False

    # -- state ------------------------------------------------------
    def _require_live(self) -> None:
        if self._released:
            raise RuntimeError("sequence already released")

    @property
    def length(self) -> int:
        return self._length

    @property
    def block_table(self) -> tuple[int, ...]:
        return tuple(self._blocks)

    @property
    def wasted_slots(self) -> int:
        """Allocated-but-unused token slots (< block_size)."""
        return len(self._blocks) * self._pool.block_size - self._length

    # -- mutation ---------------------------------------------------
    def _validate_token(self, k: np.ndarray, v: np.ndarray) -> None:
        pool = self._pool
        want = (pool.layers, pool.kv_heads, pool.head_dim)
        for name, arr in (("k", k), ("v", v)):
            if not isinstance(arr, np.ndarray):
                raise TypeError(f"{name} must be a numpy array")
            if arr.shape != want:
                raise ValueError(f"{name} shape {arr.shape} != {want}")
            if arr.dtype != pool.dtype:
                raise TypeError(f"{name} dtype {arr.dtype} != {pool.dtype}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains non-finite values")

    def append(self, k: np.ndarray, v: np.ndarray) -> None:
        """Append one token's K/V for all layers, atomically.

        Raises PagedKVExhausted without mutating anything if the
        pool cannot supply every block this append needs.
        """
        self._require_live()
        self._validate_token(k, v)
        pool = self._pool
        offset = self._length % pool.block_size
        tail_shared = (
            offset != 0
            and bool(self._blocks)
            and pool._refcount[self._blocks[-1]] > 1
        )
        need_new_block = offset == 0
        # Pre-check: copy-on-write copy and/or fresh block.
        needed = int(tail_shared) + int(need_new_block)
        if needed > pool.free_blocks:
            raise PagedKVExhausted(
                f"append needs {needed} block(s), pool has "
                f"{pool.free_blocks} free of {pool.num_blocks}"
            )
        if tail_shared:
            old = self._blocks[-1]
            new = pool._alloc()
            pool._k[new] = pool._k[old]
            pool._v[new] = pool._v[old]
            pool._decref(old)
            self._blocks[-1] = new
        if need_new_block:
            self._blocks.append(pool._alloc())
        block = self._blocks[-1]
        pool._k[block, :, :, offset, :] = k
        pool._v[block, :, :, offset, :] = v
        self._length += 1

    def append_many(self, ks: np.ndarray, vs: np.ndarray) -> None:
        """Append ``ks.shape[0]`` tokens; all-or-nothing.

        Pre-computes the total blocks required (fresh blocks plus a
        possible copy-on-write of the shared tail) and raises
        before writing any token if the pool is short.
        """
        self._require_live()
        pool = self._pool
        want_tail = (pool.layers, pool.kv_heads, pool.head_dim)
        for name, arr in (("ks", ks), ("vs", vs)):
            if not isinstance(arr, np.ndarray) or arr.ndim != 4:
                raise TypeError(f"{name} must be a 4-D numpy array")
            if arr.shape[1:] != want_tail:
                raise ValueError(f"{name} shape {arr.shape} tail != {want_tail}")
            if arr.dtype != pool.dtype:
                raise TypeError(f"{name} dtype {arr.dtype} != {pool.dtype}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains non-finite values")
        if ks.shape[0] != vs.shape[0]:
            raise ValueError("ks and vs token counts differ")
        n = int(ks.shape[0])
        if n == 0:
            return
        offset = self._length % pool.block_size
        tail_shared = (
            offset != 0
            and bool(self._blocks)
            and pool._refcount[self._blocks[-1]] > 1
        )
        final_blocks = -(-(self._length + n) // pool.block_size)
        needed = int(tail_shared) + (final_blocks - len(self._blocks))
        if needed > pool.free_blocks:
            raise PagedKVExhausted(
                f"append_many({n}) needs {needed} block(s), pool has "
                f"{pool.free_blocks} free of {pool.num_blocks}"
            )
        for i in range(n):
            self.append(ks[i], vs[i])

    def fork(self) -> "PagedKVSequence":
        """Share this sequence's blocks; divergence copies on write.

        Forking never allocates, so it cannot exhaust the pool.
        """
        self._require_live()
        child = PagedKVSequence(self._pool)
        child._blocks = list(self._blocks)
        child._length = self._length
        for block in child._blocks:
            self._pool._incref(block)
        return child

    def release(self) -> None:
        """Return every block reference to the pool.  Idempotent-no:
        a second release raises, catching double-free bugs early."""
        self._require_live()
        for block in self._blocks:
            self._pool._decref(block)
        self._blocks = []
        self._length = 0
        self._released = True

    # -- read -------------------------------------------------------
    def gather(self, layer: int) -> tuple[np.ndarray, np.ndarray]:
        """Contiguous (K, V) for one layer: ``(kv_heads, length,
        head_dim)``, exactly what a contiguous cache would hold."""
        self._require_live()
        pool = self._pool
        layer = _check_int("layer", layer, 0)
        if layer >= pool.layers:
            raise ValueError(f"layer {layer} >= layers {pool.layers}")
        if self._length == 0:
            empty = np.zeros((pool.kv_heads, 0, pool.head_dim),
                             dtype=pool.dtype)
            return empty, empty.copy()
        k = np.concatenate(
            [pool._k[b, layer] for b in self._blocks], axis=1
        )[:, : self._length, :]
        v = np.concatenate(
            [pool._v[b, layer] for b in self._blocks], axis=1
        )[:, : self._length, :]
        return np.ascontiguousarray(k), np.ascontiguousarray(v)
