"""Opt-in exact two-tier KV block store (hot -> cold offload).

Gap: every merged/queued slice keeps retained KV in one resident tier
(paged CoW night12, prefix cache night20, streaming/heavy-hitter
eviction nights16/36 *drop* or reuse blocks; checkpoint night39 swaps a
whole session out).  None moves individual KV blocks between a small
hot tier (e.g. VRAM) and a larger cold tier (RAM/disk) under a hard
byte budget while keeping them bit-exact and retrievable.  On a small
local GPU that is the difference between a long context fitting and
being evicted/recomputed.

This module is the exact reference for that contract:

* hard byte budgets for both tiers, never exceeded;
* LRU eviction of *unpinned* hot blocks to cold on ``put``/promotion;
  pinned blocks (e.g. attention-sink / in-flight decode blocks) are
  never evicted;
* a block larger than the hot tier goes straight to cold;
* promotion on cold ``get`` is transactional: if pinned pressure or
  cold capacity makes it infeasible, it raises and mutates nothing
  (``promote=False`` reads cold in place instead);
* every block carries a SHA-256 recorded at ``put`` and verified on
  every ``get`` -- a corrupted tier raises, never returns bad bytes;
* blocks are immutable: re-``put`` of a live key is rejected
  (copy-on-write/fork semantics live in night12, not here);
* optional ghost admission (``ghost_capacity_entries > 0``): a cold
  block is promoted only on its second access while its key is still
  in a bounded ghost LRU -- one-hit wonders and cyclic scans larger
  than the ghost never pollute the hot tier or pay promotion movement
  (they are read from cold in place).  Default 0 = always promote.

Stdlib only, strict opt-in (``enabled=True`` exactly; ``1`` does not
count), fail-closed, no partial mutation on any error.  Nothing
imports this module yet; defaults elsewhere are unchanged.  This is a
reference store over ``bytes`` -- no real VRAM/RAM/disk I/O, no speed
claim; movement counters are arithmetic, not latency measurements.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass

__all__ = ["KVTieringError", "TierStats", "TieredKVStore"]


class KVTieringError(ValueError):
    """Raised on any invalid input/infeasible op; state is unchanged."""


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise KVTieringError("KV tiering is opt-in: pass enabled=True exactly")


def _check_positive_int(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise KVTieringError(f"{what} must be a positive int")
    return value


def _check_key(key: object) -> str:
    if not isinstance(key, str) or not key:
        raise KVTieringError("key must be a non-empty str")
    return key


@dataclass
class _Block:
    payload: bytes
    sha256: str
    pinned: bool = False

    @property
    def size(self) -> int:
        return len(self.payload)


@dataclass(frozen=True)
class TierStats:
    hot_bytes: int
    cold_bytes: int
    hot_blocks: int
    cold_blocks: int
    pinned_hot_bytes: int
    puts: int
    hot_hits: int
    cold_hits: int  # gets served from cold (promoted or bypassed)
    promotions: int
    evictions: int
    bytes_promoted: int  # cold -> hot movement
    bytes_evicted: int  # hot -> cold movement
    admission_bypasses: int  # cold gets read in place by ghost admission
    ghost_entries: int


class TieredKVStore:
    """Exact hot/cold KV block store under hard byte budgets."""

    def __init__(
        self,
        hot_capacity_bytes: int,
        cold_capacity_bytes: int,
        *,
        ghost_capacity_entries: int = 0,
        enabled: object = False,
    ) -> None:
        _require_enabled(enabled)
        self._hot_cap = _check_positive_int(hot_capacity_bytes, "hot_capacity_bytes")
        self._cold_cap = _check_positive_int(cold_capacity_bytes, "cold_capacity_bytes")
        if (isinstance(ghost_capacity_entries, bool)
                or not isinstance(ghost_capacity_entries, int)
                or ghost_capacity_entries < 0):
            raise KVTieringError("ghost_capacity_entries must be a non-negative int")
        self._ghost_cap = ghost_capacity_entries
        self._ghost: OrderedDict[str, None] = OrderedDict()
        self._admission_bypasses = 0
        self._hot: OrderedDict[str, _Block] = OrderedDict()  # LRU .. MRU
        self._cold: dict[str, _Block] = {}
        self._puts = self._hot_hits = self._cold_hits = 0
        self._promotions = self._evictions = 0
        self._bytes_promoted = self._bytes_evicted = 0

    # -- accounting ----------------------------------------------------
    @property
    def _hot_bytes(self) -> int:
        return sum(b.size for b in self._hot.values())

    @property
    def _cold_bytes(self) -> int:
        return sum(b.size for b in self._cold.values())

    def stats(self) -> TierStats:
        return TierStats(
            hot_bytes=self._hot_bytes,
            cold_bytes=self._cold_bytes,
            hot_blocks=len(self._hot),
            cold_blocks=len(self._cold),
            pinned_hot_bytes=sum(b.size for b in self._hot.values() if b.pinned),
            puts=self._puts,
            hot_hits=self._hot_hits,
            cold_hits=self._cold_hits,
            promotions=self._promotions,
            evictions=self._evictions,
            bytes_promoted=self._bytes_promoted,
            bytes_evicted=self._bytes_evicted,
            admission_bypasses=self._admission_bypasses,
            ghost_entries=len(self._ghost),
        )

    def tier_of(self, key: str) -> str | None:
        _check_key(key)
        if key in self._hot:
            return "hot"
        if key in self._cold:
            return "cold"
        return None

    # -- internal planning (no mutation until a plan is feasible) ------
    def _plan_evictions(self, need_free: int, exclude: str | None = None) -> list[str] | None:
        """LRU unpinned hot keys freeing >= need_free bytes, or None."""
        if need_free <= 0:
            return []
        plan: list[str] = []
        freed = 0
        for key, block in self._hot.items():  # LRU first
            if key == exclude or block.pinned:
                continue
            plan.append(key)
            freed += block.size
            if freed >= need_free:
                return plan
        return None

    def _apply_evictions(self, plan: list[str]) -> int:
        moved = 0
        for key in plan:
            block = self._hot.pop(key)
            self._cold[key] = block
            moved += block.size
            self._evictions += 1
        self._bytes_evicted += moved
        return moved

    @staticmethod
    def _verify(key: str, block: _Block) -> bytes:
        if hashlib.sha256(block.payload).hexdigest() != block.sha256:
            raise KVTieringError(f"integrity check failed for block {key!r}")
        return block.payload

    # -- operations ------------------------------------------------------
    def put(self, key: str, payload: bytes, *, pin: bool = False) -> str:
        """Store an immutable block; returns the tier it landed in."""
        _check_key(key)
        if not isinstance(payload, bytes) or not payload:
            raise KVTieringError("payload must be non-empty bytes")
        if pin is not True and pin is not False:
            raise KVTieringError("pin must be a bool")
        if key in self._hot or key in self._cold:
            raise KVTieringError(f"duplicate key {key!r}: blocks are immutable")
        block = _Block(payload, hashlib.sha256(payload).hexdigest(), pinned=pin)
        # Prefer hot: plan evictions, check cold can absorb them.
        if block.size <= self._hot_cap:
            plan = self._plan_evictions(self._hot_bytes + block.size - self._hot_cap)
            if plan is not None:
                evicted_bytes = sum(self._hot[k].size for k in plan)
                if self._cold_bytes + evicted_bytes <= self._cold_cap:
                    self._apply_evictions(plan)
                    self._hot[key] = block
                    self._puts += 1
                    return "hot"
        # Fall back to cold directly (oversized for hot, pinned pressure,
        # or cold cannot absorb evictions but can absorb this block).
        if block.size <= self._cold_cap and self._cold_bytes + block.size <= self._cold_cap:
            if pin:
                raise KVTieringError("cannot pin a block that lands in cold tier")
            self._cold[key] = block
            self._puts += 1
            return "cold"
        raise KVTieringError(
            f"block {key!r} ({block.size} B) fits neither tier under current "
            "pinned/capacity pressure; nothing stored"
        )

    def get(self, key: str, *, promote: bool = True) -> bytes:
        """Return the exact bytes; cold blocks promote unless bypassed."""
        _check_key(key)
        if promote is not True and promote is not False:
            raise KVTieringError("promote must be a bool")
        block = self._hot.get(key)
        if block is not None:
            payload = self._verify(key, block)
            self._hot.move_to_end(key)
            self._hot_hits += 1
            return payload
        block = self._cold.get(key)
        if block is None:
            raise KVTieringError(f"unknown key {key!r}")
        payload = self._verify(key, block)  # verify before any mutation
        if promote and self._ghost_cap > 0 and key not in self._ghost:
            # First touch: remember the key, read cold in place.
            self._ghost[key] = None
            while len(self._ghost) > self._ghost_cap:
                self._ghost.popitem(last=False)
            self._cold_hits += 1
            self._admission_bypasses += 1
            return payload
        if not promote:
            self._cold_hits += 1
            return payload
        if block.size > self._hot_cap:
            raise KVTieringError(
                f"block {key!r} larger than hot tier; read with promote=False"
            )
        plan = self._plan_evictions(self._hot_bytes + block.size - self._hot_cap)
        if plan is None:
            raise KVTieringError(
                "promotion infeasible: pinned hot blocks leave no room; "
                "state unchanged (read with promote=False)"
            )
        evicted_bytes = sum(self._hot[k].size for k in plan)
        if self._cold_bytes - block.size + evicted_bytes > self._cold_cap:
            raise KVTieringError(
                "promotion infeasible: cold tier cannot absorb evictions; "
                "state unchanged (read with promote=False)"
            )
        self._apply_evictions(plan)
        del self._cold[key]
        self._ghost.pop(key, None)
        self._hot[key] = block
        self._cold_hits += 1
        self._promotions += 1
        self._bytes_promoted += block.size
        return payload

    def pin(self, key: str) -> None:
        _check_key(key)
        block = self._hot.get(key)
        if block is None:
            raise KVTieringError(f"only hot blocks can be pinned ({key!r} is not hot)")
        block.pinned = True

    def unpin(self, key: str) -> None:
        _check_key(key)
        block = self._hot.get(key)
        if block is None:
            raise KVTieringError(f"only hot blocks can be unpinned ({key!r} is not hot)")
        block.pinned = False

    def delete(self, key: str) -> None:
        _check_key(key)
        self._ghost.pop(key, None)
        if self._hot.pop(key, None) is None and self._cold.pop(key, None) is None:
            raise KVTieringError(f"unknown key {key!r}")

    def verify_all(self) -> int:
        """Verify every block's SHA-256; returns the block count."""
        count = 0
        for tier in (self._hot, self._cold):
            for key, block in tier.items():
                self._verify(key, block)
                count += 1
        return count
