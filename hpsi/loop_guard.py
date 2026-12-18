"""Degenerate-loop guard for streamed decode (opt-in, fail-closed).

Detects an exact periodic cycle in the generated suffix (period
1..max_period repeated at least min_repeats times) and reports it.
It never alters tokens/logits and never stops generation itself:
the caller decides (stop / penalize / ignore). Rationale for HPSI:
every token of a streamed heavy model costs a full forward over
streamed weights, so a loop wastes the scarcest resource; an exact
cycle is provably detectable with O(max_period*min_repeats) memory.

False positives are real: legitimate repetition (lists, tables,
code, refrains) can be exactly periodic. Defaults (min_repeats>=3)
only reduce, not eliminate, that risk. No quality claim.
Stdlib only. Construction raises unless enabled=True (default path
unchanged; nothing imports this module).
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass

__all__ = ["LoopGuard", "Verdict"]


@dataclass(frozen=True)
class Verdict:
    detected: bool
    period: int = 0          # 0 when not detected
    repeats: int = 0         # full repeats of the cycle in suffix
    cycle: tuple = ()        # the repeating token tuple
    position: int = 0        # total tokens fed when verdict issued


def _check_int(name, v, lo, hi):
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ValueError(f"{name} must be int in [{lo},{hi}], got {v!r}")


class LoopGuard:
    def __init__(self, *, enabled=False, max_period=32, min_repeats=4,
                 max_token_id=2**31 - 1):
        if enabled is not True:
            raise ValueError("LoopGuard is opt-in: pass enabled=True")
        _check_int("max_period", max_period, 1, 4096)
        _check_int("min_repeats", min_repeats, 2, 1024)
        _check_int("max_token_id", max_token_id, 0, 2**63 - 1)
        self.max_period, self.min_repeats = max_period, min_repeats
        self.max_token_id = max_token_id
        # Enough tail to prove min_repeats of the longest period, plus
        # one extra period to count repeats beyond the threshold.
        self._cap = max_period * (min_repeats + 1)
        self._tail = deque(maxlen=self._cap)
        self._fed = 0
        self._detections = 0
        self._first_detection_at = None

    def _validate(self, token):
        if (isinstance(token, bool) or not isinstance(token, int)
                or not 0 <= token <= self.max_token_id):
            raise ValueError(f"invalid token id: {token!r}")

    def feed(self, token) -> Verdict:
        self._validate(token)  # validate before any mutation
        self._tail.append(token)
        self._fed += 1
        tail = list(self._tail)
        n = len(tail)
        # Smallest period first: the fundamental cycle, not a multiple.
        for p in range(1, self.max_period + 1):
            need = p * self.min_repeats
            if n < need:
                break
            cycle = tail[n - p:]
            # Count full repeats backwards from the suffix end.
            repeats = 1
            end = n - p
            while end - p >= 0 and tail[end - p:end] == cycle:
                repeats += 1
                end -= p
            if repeats >= self.min_repeats:
                self._detections += 1
                if self._first_detection_at is None:
                    self._first_detection_at = self._fed
                return Verdict(True, p, repeats, tuple(cycle), self._fed)
        return Verdict(False, position=self._fed)

    def feed_many(self, tokens) -> Verdict:
        """Feed until first detection (early exit) or exhaustion.
        All tokens validated first: invalid input mutates nothing."""
        toks = list(tokens)
        for t in toks:
            self._validate(t)
        verdict = Verdict(False, position=self._fed)
        for t in toks:
            verdict = self.feed(t)
            if verdict.detected:
                break
        return verdict

    def reset(self):
        self._tail.clear()
        self._fed = self._detections = 0
        self._first_detection_at = None

    def stats(self):
        return {"fed": self._fed, "detections": self._detections,
                "first_detection_at": self._first_detection_at,
                "tail_len": len(self._tail), "tail_cap": self._cap,
                "max_period": self.max_period,
                "min_repeats": self.min_repeats}
