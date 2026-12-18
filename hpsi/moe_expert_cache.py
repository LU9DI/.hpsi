"""Opt-in exact MoE expert streaming cache planner (stdlib only).

Gap: every queued/merged HPSI slice assumes a dense model (Qwen2.5-7B
geometry). Trillion-parameter models are Mixture-of-Experts: expert
weights dominate total memory, yet only top-k experts per token/layer
activate. Keeping all experts resident defeats the HPSI goal; loading
the routed set per step from compressed storage only works if residency
is planned under a hard byte budget.

Exactness contract: this planner NEVER drops, substitutes or
approximates a routed expert. A step plan guarantees every routed
expert is resident before compute, so the math (and quality) is
identical to a fully-resident model; the cache policy only changes
bytes loaded. If one step's routed set plus pinned shared experts
exceeds the budget, planning raises instead of silently degrading.

Fail-closed / opt-in: construction raises unless ``enabled=True``;
all inputs are validated before any mutation, so a rejected step
leaves cache state and stats untouched. Nothing imports this module
yet; defaults elsewhere are unchanged. Sizes are caller-declared byte
counts (e.g. compressed tile sizes) -- no weights are read or allocated
here, so ``downloaded_bytes=0`` for any synthetic evidence.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, Mapping, Tuple

ExpertKey = Tuple[int, int]  # (layer, expert_id)


class ExpertCacheError(ValueError):
    """Raised on any invalid input or impossible residency plan."""


def _check_int(name: str, value: object, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ExpertCacheError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ExpertCacheError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_key(key: object) -> ExpertKey:
    if not isinstance(key, tuple) or len(key) != 2:
        raise ExpertCacheError(f"expert key must be (layer, expert_id), got {key!r}")
    layer = _check_int("layer", key[0], minimum=0)
    expert = _check_int("expert_id", key[1], minimum=0)
    return (layer, expert)


@dataclass(frozen=True)
class StepPlan:
    """Residency plan for one MoE layer step (all routed experts resident)."""

    loads: Tuple[ExpertKey, ...]       # experts to load, in routed order
    evictions: Tuple[ExpertKey, ...]   # experts evicted, LRU-first
    hits: Tuple[ExpertKey, ...]        # routed experts already resident
    resident_bytes: int                # total resident bytes after the step
    bytes_to_load: int


@dataclass(frozen=True)
class CacheStats:
    steps: int
    hits: int
    misses: int
    evictions: int
    bytes_loaded: int
    peak_resident_bytes: int


class ExpertCache:
    """LRU residency planner for MoE experts under a hard byte budget.

    ``expert_sizes`` maps ``(layer, expert_id)`` to its stored size in
    bytes. ``shared`` experts (always-on shared experts in architectures
    that have them) are pinned resident from construction and count
    against the budget; they are never evicted.
    """

    def __init__(
        self,
        expert_sizes: Mapping[ExpertKey, int],
        budget_bytes: int,
        *,
        shared: Iterable[ExpertKey] = (),
        policy: str = "lfu",
        aging_interval: int = 512,
        enabled: bool = False,
    ) -> None:
        if enabled is not True:
            raise ExpertCacheError("ExpertCache is opt-in: pass enabled=True")
        self._budget = _check_int("budget_bytes", budget_bytes, minimum=1)
        if policy not in ("lru", "lfu"):
            raise ExpertCacheError(f"policy must be 'lru' or 'lfu', got {policy!r}")
        self._policy = policy
        self._aging_interval = _check_int("aging_interval", aging_interval, minimum=1)
        self._counts: Dict[ExpertKey, int] = {}
        self._last_used: Dict[ExpertKey, int] = {}
        self._clock = 0
        if not isinstance(expert_sizes, Mapping) or not expert_sizes:
            raise ExpertCacheError("expert_sizes must be a non-empty mapping")
        self._sizes: Dict[ExpertKey, int] = {}
        for key, size in expert_sizes.items():
            checked = _check_key(key)
            if checked in self._sizes:
                raise ExpertCacheError(f"duplicate expert key {checked}")
            self._sizes[checked] = _check_int(
                f"size of {checked}", size, minimum=1
            )
        shared_keys = []
        seen = set()
        for key in shared:
            checked = _check_key(key)
            if checked not in self._sizes:
                raise ExpertCacheError(f"shared expert {checked} not in registry")
            if checked in seen:
                raise ExpertCacheError(f"duplicate shared expert {checked}")
            seen.add(checked)
            shared_keys.append(checked)
        self._shared: FrozenSet[ExpertKey] = frozenset(shared_keys)
        shared_bytes = sum(self._sizes[k] for k in shared_keys)
        if shared_bytes > self._budget:
            raise ExpertCacheError(
                f"shared experts need {shared_bytes} bytes > budget {self._budget}"
            )
        # OrderedDict as LRU: front = least recently used. Shared experts
        # are resident but kept out of the LRU so they can never evict.
        self._lru: "OrderedDict[ExpertKey, None]" = OrderedDict()
        self._resident_bytes = shared_bytes
        self._steps = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._bytes_loaded = shared_bytes  # initial pinned load counts
        self._peak = shared_bytes

    # -- introspection -------------------------------------------------
    @property
    def budget_bytes(self) -> int:
        return self._budget

    @property
    def resident_bytes(self) -> int:
        return self._resident_bytes

    def resident(self) -> FrozenSet[ExpertKey]:
        return frozenset(self._shared) | frozenset(self._lru)

    def stats(self) -> CacheStats:
        return CacheStats(
            steps=self._steps,
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            bytes_loaded=self._bytes_loaded,
            peak_resident_bytes=self._peak,
        )

    # -- planning ------------------------------------------------------
    def plan_step(self, layer: int, expert_ids: Iterable[int]) -> StepPlan:
        """Plan one layer step; every routed expert ends up resident.

        Duplicate ids (several tokens routing to the same expert) are
        deduplicated. Raises ``ExpertCacheError`` -- with no mutation --
        on unknown experts or when the routed set cannot fit alongside
        the pinned shared experts.
        """
        layer = _check_int("layer", layer, minimum=0)
        if isinstance(expert_ids, (str, bytes)) or expert_ids is None:
            raise ExpertCacheError("expert_ids must be an iterable of ints")
        routed = []
        seen = set()
        for eid in expert_ids:
            key = (layer, _check_int("expert_id", eid, minimum=0))
            if key not in self._sizes:
                raise ExpertCacheError(f"unknown expert {key}")
            if key not in seen:
                seen.add(key)
                routed.append(key)
        if not routed:
            raise ExpertCacheError("expert_ids must be non-empty")

        routed_bytes = sum(self._sizes[k] for k in routed if k not in self._shared)
        shared_bytes = sum(self._sizes[k] for k in self._shared)
        if routed_bytes + shared_bytes > self._budget:
            raise ExpertCacheError(
                f"routed set needs {routed_bytes + shared_bytes} bytes "
                f"> budget {self._budget}; refusing to drop an expert"
            )

        hits = tuple(k for k in routed if k in self._shared or k in self._lru)
        loads = tuple(k for k in routed if k not in self._shared and k not in self._lru)
        load_bytes = sum(self._sizes[k] for k in loads)

        # Compute evictions (LRU-first, never routed/shared) before mutating.
        evictions = []
        projected = self._resident_bytes + load_bytes
        if projected > self._budget:
            candidates = [k for k in self._lru if k not in seen]
            if self._policy == "lfu":
                # Cyclic layer-by-layer access makes pure LRU thrash to a
                # 0% hit rate (measured in the bench); LFU keeps each
                # layer's hot experts. Ties break by least-recent use.
                candidates.sort(key=lambda k: (self._counts.get(k, 0),
                                               self._last_used.get(k, 0)))
            for key in candidates:  # lru: OrderedDict front = LRU
                if projected <= self._budget:
                    break
                evictions.append(key)
                projected -= self._sizes[key]
            if projected > self._budget:  # unreachable given fit check; fail closed
                raise ExpertCacheError("cannot fit routed set within budget")

        # Mutate: evict, load, then touch routed experts in routed order
        # so the last routed expert is most-recently-used.
        for key in evictions:
            del self._lru[key]
        for key in loads:
            self._lru[key] = None
        self._clock += 1
        for key in routed:
            self._counts[key] = self._counts.get(key, 0) + 1
            self._last_used[key] = self._clock
            if key in self._lru:
                self._lru.move_to_end(key)
        if self._policy == "lfu" and self._clock % self._aging_interval == 0:
            # Age frequencies so a drifted hot set can be displaced.
            self._counts = {k: v // 2 for k, v in self._counts.items() if v // 2}
        self._resident_bytes = projected
        self._steps += 1
        self._hits += len(hits)
        self._misses += len(loads)
        self._evictions += len(evictions)
        self._bytes_loaded += load_bytes
        self._peak = max(self._peak, projected)
        assert self._resident_bytes <= self._budget
        assert all(k in self._shared or k in self._lru for k in routed)
        return StepPlan(
            loads=loads,
            evictions=tuple(evictions),
            hits=hits,
            resident_bytes=projected,
            bytes_to_load=load_bytes,
        )
