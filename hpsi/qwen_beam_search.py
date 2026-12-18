"""Opt-in exact beam-search state machine for streamed decode (night19).

Gap: the queued Qwen path has greedy generation (night7) and a
temperature/top-k/top-p sampler (night5), paged KV with copy-on-write
fork (night12) built for "beam candidates", and sparse logit penalties
(night18) -- but nothing that actually keeps/prunes beam hypotheses.
The only ``beam`` in the tree is encoder-side additive-codebook beam
search (``codec.encode_additive_beam``), a different problem.

Design, shaped by the streamed lm_head: the caller never materializes
a dense ``[beam, vocab]`` log-prob matrix. Each step it supplies, per
live beam, a sparse candidate list ``[(token_id, logprob), ...]``
(e.g. the top-k surviving the streamed tiles, after penalties). This
module owns only hypothesis bookkeeping:

* cumulative log-prob + GNMT length penalty
  ``score = cum / ((5 + len) / 6) ** alpha`` (alpha=0 -> raw cum);
* deterministic expansion/pruning: rank by normalized score, ties by
  (parent beam index, token id), so runs are reproducible;
* EOS handling: EOS expansions move to the finished pool (EOS token
  included in ``tokens``), never occupy a live slot; EOS candidates
  are suppressed while ``len < min_new_tokens``;
* ``parent_indices`` on every step: which previous live beam each new
  live beam descends from, so the caller can fork/reorder paged KV
  (night12 CoW) instead of copying caches;
* termination: ``done`` when no live beams remain, ``max_new_tokens``
  is reached, or (``early_stopping=True``) at least ``beam_width``
  hypotheses finished and the best finished normalized score is >=
  the best live normalized score. Note the last rule is the standard
  heuristic, not an optimality proof: with alpha > 0 a live beam's
  normalized score can still rise as it lengthens. With alpha = 0 it
  is exact, since cumulative log-prob never increases.

Exactness boundary: beam search is exact *given the supplied
candidates*. If the caller supplies only top-k per beam, a token
outside every top-k cannot be chosen -- that truncation is the
caller's, stated here, not hidden. Supplying the full vocabulary per
beam makes pruning the only approximation (beam width itself).

Opt-in and fail-closed: construction raises unless ``enabled=True``
(default behaviour elsewhere unchanged; nothing imports this yet).
Every step validates ALL rows before mutating any state: row count
must equal the live beam count, tokens unique per row and in range,
log-probs finite and <= 0 (small epsilon for float round-off), rows
non-empty after EOS suppression. Pure stdlib; no model, no weights.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MAX_BEAM_WIDTH = 64
MAX_NEW_TOKENS = 32768
_LOGPROB_EPS = 1e-6


def _require_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class Hypothesis:
    tokens: tuple
    cum_logprob: float
    score: float          # length-penalized
    finished: bool
    parent_index: int     # index into previous step's live beams; -1 at start


@dataclass(frozen=True)
class BeamStep:
    live: tuple           # tuple[Hypothesis], ranked best-first
    finished: tuple       # tuple[Hypothesis], ranked best-first (all so far)
    parent_indices: tuple # per live beam: previous live index (KV reorder)
    done: bool
    step_index: int       # tokens generated so far (== len of live tokens)


class BeamSearch:
    """Sparse-candidate beam search. See module docstring."""

    def __init__(self, *, beam_width, eos_token_ids, max_new_tokens,
                 length_penalty=0.0, min_new_tokens=0, vocab_size=None,
                 early_stopping=False, enabled=False):
        if enabled is not True:
            raise ValueError("BeamSearch is opt-in: pass enabled=True")
        beam_width = _require_int(beam_width, "beam_width")
        if not 1 <= beam_width <= MAX_BEAM_WIDTH:
            raise ValueError(f"beam_width must be in 1..{MAX_BEAM_WIDTH}")
        max_new_tokens = _require_int(max_new_tokens, "max_new_tokens")
        if not 1 <= max_new_tokens <= MAX_NEW_TOKENS:
            raise ValueError(f"max_new_tokens must be in 1..{MAX_NEW_TOKENS}")
        min_new_tokens = _require_int(min_new_tokens, "min_new_tokens")
        if not 0 <= min_new_tokens <= max_new_tokens:
            raise ValueError("min_new_tokens must be in 0..max_new_tokens")
        if isinstance(length_penalty, bool) or not isinstance(
                length_penalty, (int, float)) \
                or not math.isfinite(length_penalty) or length_penalty < 0:
            raise ValueError("length_penalty must be a finite number >= 0")
        if vocab_size is not None:
            vocab_size = _require_int(vocab_size, "vocab_size")
            if vocab_size < 1:
                raise ValueError("vocab_size must be >= 1")
        eos = frozenset(_require_int(t, "eos_token_id")
                        for t in eos_token_ids)
        if not eos:
            raise ValueError("eos_token_ids must be non-empty")
        if any(t < 0 or (vocab_size is not None and t >= vocab_size)
               for t in eos):
            raise ValueError("eos_token_id out of range")
        if not isinstance(early_stopping, bool):
            raise ValueError("early_stopping must be a bool")

        self.beam_width = beam_width
        self.eos_token_ids = eos
        self.max_new_tokens = max_new_tokens
        self.length_penalty = float(length_penalty)
        self.min_new_tokens = min_new_tokens
        self.vocab_size = vocab_size
        self.early_stopping = early_stopping
        self._live = [Hypothesis((), 0.0, 0.0, False, -1)]
        self._finished = []
        self._step = 0
        self._done = False

    # -- scoring ------------------------------------------------------
    def _score(self, cum, length):
        if self.length_penalty == 0.0 or length == 0:
            return cum
        return cum / (((5.0 + length) / 6.0) ** self.length_penalty)

    # -- state --------------------------------------------------------
    @property
    def done(self):
        return self._done

    @property
    def live(self):
        return tuple(self._live)

    @property
    def finished(self):
        return tuple(sorted(self._finished,
                             key=lambda h: (-h.score, h.tokens)))

    def best(self, n=1):
        """Top-n hypotheses overall (finished first-class, then live)."""
        n = _require_int(n, "n")
        if n < 1:
            raise ValueError("n must be >= 1")
        pool = list(self.finished) + list(self._live)
        pool.sort(key=lambda h: (-h.score, not h.finished, h.tokens))
        return tuple(pool[:n])

    # -- step ---------------------------------------------------------
    def step(self, candidate_rows):
        """Advance one token. ``candidate_rows[i]`` = sparse
        ``[(token_id, logprob), ...]`` for live beam ``i``."""
        if self._done:
            raise ValueError("beam search already done")
        rows = [list(r) for r in candidate_rows]
        if len(rows) != len(self._live):
            raise ValueError(
                f"expected {len(self._live)} candidate rows, got {len(rows)}")
        # Validate everything before any mutation (fail-closed/atomic).
        # EOS may close a hypothesis once its length reaches min_new_tokens.
        suppress_eos = (self._step + 1) < self.min_new_tokens
        cleaned = []
        for i, row in enumerate(rows):
            seen = set()
            out = []
            for item in row:
                token, logprob = item
                token = _require_int(token, "token_id")
                if token < 0 or (self.vocab_size is not None
                                 and token >= self.vocab_size):
                    raise ValueError(f"token_id {token} out of range")
                if token in seen:
                    raise ValueError(f"duplicate token {token} in row {i}")
                seen.add(token)
                if isinstance(logprob, bool) or not isinstance(
                        logprob, (int, float)) \
                        or not math.isfinite(logprob) \
                        or logprob > _LOGPROB_EPS:
                    raise ValueError(
                        f"logprob must be finite and <= 0, got {logprob!r}")
                if suppress_eos and token in self.eos_token_ids:
                    continue
                out.append((token, min(0.0, float(logprob))))
            if not out:
                raise ValueError(f"candidate row {i} empty"
                                 + (" after EOS suppression"
                                    if suppress_eos else ""))
            cleaned.append(out)

        expansions = []   # (rank_key, hypothesis)
        new_finished = []
        for parent_index, (hyp, row) in enumerate(zip(self._live, cleaned)):
            for token, logprob in row:
                cum = hyp.cum_logprob + logprob
                tokens = hyp.tokens + (token,)
                score = self._score(cum, len(tokens))
                cand = Hypothesis(tokens, cum, score,
                                  token in self.eos_token_ids, parent_index)
                key = (-score, parent_index, token)
                if cand.finished:
                    new_finished.append((key, cand))
                else:
                    expansions.append((key, cand))
        expansions.sort(key=lambda kv: kv[0])
        new_live = [h for _, h in expansions[:self.beam_width]]

        self._finished.extend(h for _, h in new_finished)
        self._live = new_live
        self._step += 1
        if not new_live or self._step >= self.max_new_tokens:
            self._done = True
        elif self.early_stopping and len(self._finished) >= self.beam_width:
            best_fin = max(h.score for h in self._finished)
            if best_fin >= max(h.score for h in new_live):
                self._done = True
        return BeamStep(
            live=tuple(new_live),
            finished=self.finished,
            parent_indices=tuple(h.parent_index for h in new_live),
            done=self._done,
            step_index=self._step,
        )
