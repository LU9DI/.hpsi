"""Opt-in heavy-hitter (H2O-style) KV eviction policy. Stdlib only.

Gap: the queued streaming KV window (night16) keeps sink + recent
positions blindly -- a position that every later token attends to
(a "needle": system instruction, entity definition) is evicted as
soon as it leaves the recent window. This policy instead accumulates
per-position attention mass and evicts the lowest-mass evictable
position, while sink and recent positions are protected.

Semantics (fail-closed, deterministic):
- Positions must be appended in strictly increasing order, one
  ``step`` per new position. ``masses`` maps already-retained
  positions (plus optionally the new one) to the attention mass they
  received at this step; masses must be finite and >= 0. Mass for a
  position that is not retained is rejected (it cannot be attended
  to if its KV is gone -- silently accepting it would corrupt the
  accounting).
- After adding the new position, while retained > capacity, evict
  the evictable position with lowest cumulative mass; ties evict the
  oldest position. Evictable = not sink (first ``sink_size``
  positions ever appended) and not in the recent window (last
  ``recent_size`` appended positions, including the new one).
- Scores are kept only for retained positions: score memory is
  O(capacity), never O(sequence length). An evicted position's score
  is forgotten and it can never return (same as H2O).
- Exact accounting: ``evicted_mass`` sums the cumulative mass each
  position had at eviction time; ``total_mass`` sums all mass ever
  observed. ``evicted_mass_fraction`` is a bookkeeping ratio only --
  it is NOT a quality/perplexity bound and makes no such claim.

Nothing imports this module yet; default behaviour is unchanged.
No weights, no model, no download.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class EvictionPlan:
    keep: tuple[int, ...]      # retained positions, ascending
    evicted: tuple[int, ...]   # positions evicted by this step


class HeavyHitterKVPolicy:
    def __init__(self, capacity: int, sink_size: int = 4,
                 recent_size: int = 64) -> None:
        for name, v in (("capacity", capacity), ("sink_size", sink_size),
                        ("recent_size", recent_size)):
            if not isinstance(v, int) or isinstance(v, bool):
                raise TypeError(f"{name} must be int")
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if sink_size < 0 or recent_size < 1:
            raise ValueError("sink_size >= 0 and recent_size >= 1 required")
        if sink_size + recent_size > capacity:
            raise ValueError(
                "sink_size + recent_size must be <= capacity "
                "(otherwise nothing is ever evictable)")
        self.capacity = capacity
        self.sink_size = sink_size
        self.recent_size = recent_size
        self._scores: dict[int, float] = {}   # retained only: O(capacity)
        self._sink: set[int] = set()
        self._appended: list[int] = []        # last recent_size positions
        self._last_position: int | None = None
        self._total_mass = 0.0
        self._evicted_mass = 0.0
        self._evicted_count = 0

    # -- introspection -------------------------------------------------
    @property
    def retained(self) -> tuple[int, ...]:
        return tuple(sorted(self._scores))

    @property
    def score_entries(self) -> int:
        return len(self._scores)

    @property
    def total_mass(self) -> float:
        return self._total_mass

    @property
    def evicted_mass(self) -> float:
        return self._evicted_mass

    @property
    def evicted_count(self) -> int:
        return self._evicted_count

    @property
    def evicted_mass_fraction(self) -> float:
        if self._total_mass == 0.0:
            return 0.0
        return self._evicted_mass / self._total_mass

    def retained_bytes(self, bytes_per_position: int) -> int:
        if not isinstance(bytes_per_position, int) or bytes_per_position < 0:
            raise ValueError("bytes_per_position must be a non-negative int")
        return len(self._scores) * bytes_per_position

    def score(self, position: int) -> float:
        if position not in self._scores:
            raise KeyError(f"position {position} is not retained")
        return self._scores[position]

    # -- core ----------------------------------------------------------
    def step(self, position: int,
             masses: dict[int, float] | None = None) -> EvictionPlan:
        if not isinstance(position, int) or isinstance(position, bool):
            raise TypeError("position must be int")
        if self._last_position is not None and position <= self._last_position:
            raise ValueError("positions must be strictly increasing")
        masses = masses or {}
        # Validate everything before mutating (fail-closed, atomic step).
        for pos, mass in masses.items():
            if not isinstance(pos, int) or isinstance(pos, bool):
                raise TypeError("mass keys must be int positions")
            if pos != position and pos not in self._scores:
                raise ValueError(
                    f"mass for non-retained position {pos}: its KV is "
                    "gone, it cannot receive attention")
            if (not isinstance(mass, (int, float))
                    or isinstance(mass, bool)
                    or not math.isfinite(mass) or mass < 0):
                raise ValueError("masses must be finite numbers >= 0")

        self._last_position = position
        self._scores[position] = 0.0
        if len(self._sink) < self.sink_size:
            self._sink.add(position)
        self._appended.append(position)
        if len(self._appended) > self.recent_size:
            del self._appended[: len(self._appended) - self.recent_size]
        for pos, mass in masses.items():
            self._scores[pos] += float(mass)
            self._total_mass += float(mass)

        recent = set(self._appended)
        evicted: list[int] = []
        while len(self._scores) > self.capacity:
            evictable = [p for p in self._scores
                         if p not in self._sink and p not in recent]
            if not evictable:  # unreachable given constructor check
                raise RuntimeError("no evictable position despite capacity")
            victim = min(evictable, key=lambda p: (self._scores[p], p))
            self._evicted_mass += self._scores.pop(victim)
            self._evicted_count += 1
            evicted.append(victim)
        return EvictionPlan(keep=self.retained, evicted=tuple(evicted))
