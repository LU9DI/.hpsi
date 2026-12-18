"""Sparse logit penalties for streamed lm_head tiles (opt-in, fail-closed).

Gap: the queued sampler (temperature/top-k/top-p over streamed lm_head
tiles) has no repetition/frequency/presence penalty and no
no-repeat-ngram ban.  The naive implementations materialize a dense
``[vocab]`` logit/penalty vector, which defeats tile streaming: at a
synthetic vocab of 151936 that is 607744 B of float32 per step before
sampling even starts, and an O(vocab) scan per token regardless of how
few distinct tokens have actually been seen.

This module keeps only sparse state -- a count per distinct retained
token plus the retained history needed for n-gram bans -- and applies
penalties to one lm_head tile at a time.  ``apply_tile`` bisects a
lazily rebuilt sorted list of penalized ids, so a tile touches only
the penalized ids that fall inside it; untouched logits are returned
bit-identical.  Semantics match the dense reference exactly:

* repetition penalty (CTRL style): ``logit / p`` if ``logit > 0``
  else ``logit * p``, applied once per distinct seen token;
* frequency penalty: ``logit - frequency_penalty * count``;
* presence penalty: ``logit - presence_penalty`` if ``count > 0``;
* no-repeat-ngram: tokens that would complete an n-gram already in
  the retained history are set to ``-inf`` (ban wins over penalties).

History is bounded by ``max_history_tokens`` with oldest-first
eviction (counts decremented accordingly), so resident state is
O(max_history_tokens), independent of generation length.  Note the
consequence: penalties/bans only see the retained window.

Opt-in: construction raises unless ``enabled=True``; nothing imports
this module yet and defaults elsewhere are unchanged.  All validation
runs before any mutation (``observe_many`` and ``apply_tile`` are
atomic on failure).  Pure stdlib; no model, weights, or network.
"""

from __future__ import annotations

import bisect
import math
from collections import deque

__all__ = ["SparseLogitPenalties"]


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class SparseLogitPenalties:
    """Sparse repetition/frequency/presence + no-repeat-ngram state."""

    def __init__(
        self,
        vocab_size: int,
        *,
        enabled: bool = False,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        no_repeat_ngram_size: int = 0,
        max_history_tokens: int = 4096,
    ) -> None:
        if enabled is not True:
            raise ValueError("SparseLogitPenalties is opt-in: pass enabled=True")
        if not _is_int(vocab_size) or vocab_size <= 0:
            raise ValueError("vocab_size must be a positive int")
        for name, value in (
            ("repetition_penalty", repetition_penalty),
            ("frequency_penalty", frequency_penalty),
            ("presence_penalty", presence_penalty),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a real number")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if float(repetition_penalty) <= 0.0:
            raise ValueError("repetition_penalty must be > 0")
        if not _is_int(no_repeat_ngram_size) or not (
            no_repeat_ngram_size == 0 or no_repeat_ngram_size >= 2
        ):
            raise ValueError("no_repeat_ngram_size must be 0 (off) or >= 2")
        if not _is_int(max_history_tokens) or max_history_tokens <= 0:
            raise ValueError("max_history_tokens must be a positive int")
        if no_repeat_ngram_size > max_history_tokens:
            raise ValueError("no_repeat_ngram_size exceeds max_history_tokens")

        self.vocab_size = vocab_size
        self.repetition_penalty = float(repetition_penalty)
        self.frequency_penalty = float(frequency_penalty)
        self.presence_penalty = float(presence_penalty)
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.max_history_tokens = max_history_tokens

        self._history: deque[int] = deque()
        self._counts: dict[int, int] = {}
        self._sorted_ids: list[int] = []
        self._sorted_dirty = False
        self._banned_cache: frozenset[int] = frozenset()
        self._banned_dirty = True
        self._touched_total = 0

    # -- state -----------------------------------------------------

    def _validate_token(self, token: object) -> int:
        if not _is_int(token) or not 0 <= token < self.vocab_size:
            raise ValueError(f"token id out of range: {token!r}")
        return token

    def observe(self, token: int) -> None:
        self.observe_many([token])

    def observe_many(self, tokens) -> None:
        """Record tokens atomically: validate all before mutating."""
        validated = [self._validate_token(t) for t in tokens]
        for token in validated:
            if len(self._history) == self.max_history_tokens:
                oldest = self._history.popleft()
                remaining = self._counts[oldest] - 1
                if remaining:
                    self._counts[oldest] = remaining
                else:
                    del self._counts[oldest]
                    self._sorted_dirty = True
            self._history.append(token)
            if token not in self._counts:
                self._sorted_dirty = True
            self._counts[token] = self._counts.get(token, 0) + 1
        if validated:
            self._banned_dirty = True

    def reset(self) -> None:
        self._history.clear()
        self._counts.clear()
        self._sorted_ids = []
        self._sorted_dirty = False
        self._banned_cache = frozenset()
        self._banned_dirty = True
        self._touched_total = 0

    @property
    def history_len(self) -> int:
        return len(self._history)

    @property
    def unique_tokens(self) -> int:
        return len(self._counts)

    def count(self, token: int) -> int:
        return self._counts.get(self._validate_token(token), 0)

    def banned_tokens(self) -> frozenset[int]:
        """Tokens completing an already-seen n-gram (retained window)."""
        if not self._banned_dirty:
            return self._banned_cache
        n = self.no_repeat_ngram_size
        banned: set[int] = set()
        if n and len(self._history) >= n:
            history = list(self._history)
            suffix = history[-(n - 1):]
            # Every earlier occurrence of the current (n-1)-suffix bans
            # the token that followed it.
            for i in range(len(history) - n + 1):
                if history[i:i + n - 1] == suffix:
                    banned.add(history[i + n - 1])
        self._banned_cache = frozenset(banned)
        self._banned_dirty = False
        return self._banned_cache

    # -- application -----------------------------------------------

    def _penalized_ids_in(self, start: int, end: int) -> list[int]:
        if self._sorted_dirty:
            self._sorted_ids = sorted(self._counts)
            self._sorted_dirty = False
        lo = bisect.bisect_left(self._sorted_ids, start)
        hi = bisect.bisect_left(self._sorted_ids, end)
        return self._sorted_ids[lo:hi]

    def apply_tile(self, tile_start: int, logits) -> list[float]:
        """Return a penalized copy of one lm_head tile.

        Only penalized/banned ids inside ``[tile_start, tile_start +
        len(logits))`` are touched; every other entry is bit-identical
        to the input.  The input sequence is never mutated, and any
        validation failure leaves internal state unchanged.
        """
        if not _is_int(tile_start) or tile_start < 0:
            raise ValueError("tile_start must be a non-negative int")
        values = list(logits)
        end = tile_start + len(values)
        if end > self.vocab_size:
            raise ValueError("tile exceeds vocab_size")
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("logits must be real numbers")
            if not math.isfinite(float(value)):
                raise ValueError("logits must be finite")

        out = [float(v) for v in values]
        if not values:
            return out

        banned = self.banned_tokens()
        touched = 0
        for token in self._penalized_ids_in(tile_start, end):
            idx = token - tile_start
            logit = out[idx]
            if self.repetition_penalty != 1.0:
                if logit > 0.0:
                    logit = logit / self.repetition_penalty
                else:
                    logit = logit * self.repetition_penalty
            logit -= self.frequency_penalty * self._counts[token]
            logit -= self.presence_penalty
            out[idx] = logit
            touched += 1
        for token in banned:
            if tile_start <= token < end:
                out[token - tile_start] = -math.inf
                touched += 1
        self._touched_total += touched
        return out

    def stats(self) -> dict:
        """Bounded-state accounting (formula, not measured RSS)."""
        # history: 8 B/token slot; counts: ~72 B/entry dict estimate;
        # sorted ids: 8 B/entry.  Stated as an estimate, not a claim.
        resident = (
            len(self._history) * 8
            + len(self._counts) * 80
            + len(self._sorted_ids) * 8
        )
        return {
            "vocab_size": self.vocab_size,
            "history_len": len(self._history),
            "unique_tokens": len(self._counts),
            "banned_tokens": len(self.banned_tokens()),
            "max_history_tokens": self.max_history_tokens,
            "dense_float32_bytes": self.vocab_size * 4,
            "sparse_resident_bytes_estimate": resident,
            "touched_total": self._touched_total,
        }
