"""Streaming target-logprob / NLL / perplexity over lm_head tiles.

Opt-in, standalone, stdlib-only. Nothing imports this module yet and no
default behaviour changes.

Motivation: measuring quality (the G9-style gate) needs the log-probability
of the *target* token at each position. With a streamed lm_head the logits
arrive tile by tile; materialising the full ``[vocab]`` row per position
just to score it defeats the streaming design. This module consumes tiles
in a single pass, keeps only O(1) state per position (online logsumexp),
and never builds a dense logit row.

Exactness: logsumexp is computed with the standard online max-shift
recurrence, so the result equals the dense computation up to float64
summation order. If the caller also supplies ``target_logit`` up front
(e.g. from a single lm_head row lookup), the target rank (logits strictly
greater, plus ties) is counted exactly in the same O(1)-state pass and the
supplied value is validated against the streamed tile; without it the
rank fields are ``None`` rather than buffering logits to compute them.

Fail-closed: tiles for one position must cover ``[0, vocab_size)`` exactly
once (any order, any tile sizes), every logit must be a finite real number,
and the target id must be in range. Any violation raises
:class:`StreamingLogprobError` and no partial result is returned.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple

__all__ = [
    "StreamingLogprobError",
    "PositionScore",
    "CorpusScore",
    "score_position",
    "score_positions",
]


class StreamingLogprobError(ValueError):
    """Raised on any invalid geometry, tile coverage, or logit value."""


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise StreamingLogprobError(f"{name} must be an int, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class PositionScore:
    """Exact score of one target token against one streamed logit row."""

    target_id: int
    target_logit: float
    logsumexp: float
    logprob: float  # target_logit - logsumexp, <= 0
    nll: float  # -logprob, >= 0
    rank_strictly_greater: int | None  # logits > target_logit, if known upfront
    ties: int | None  # logits == target_logit excl. target, if known upfront
    vocab_size: int
    tiles_seen: int
    dense_logits_materialized: int = 0


@dataclass(frozen=True)
class CorpusScore:
    """Aggregate over scored positions; mergeable across shards."""

    token_count: int
    total_nll: float
    ignored_count: int = 0

    def __post_init__(self) -> None:
        _check_int("token_count", self.token_count)
        _check_int("ignored_count", self.ignored_count)
        if self.token_count < 0 or self.ignored_count < 0:
            raise StreamingLogprobError("counts must be >= 0")
        if isinstance(self.total_nll, bool) or not isinstance(self.total_nll, (int, float)):
            raise StreamingLogprobError("total_nll must be a real number")
        if not math.isfinite(self.total_nll) or self.total_nll < 0:
            raise StreamingLogprobError("total_nll must be finite and >= 0")
        if self.token_count == 0 and self.total_nll != 0:
            raise StreamingLogprobError("total_nll must be 0 when token_count is 0")

    @property
    def mean_nll(self) -> float:
        if self.token_count == 0:
            raise StreamingLogprobError("mean_nll undefined for 0 scored tokens")
        return self.total_nll / self.token_count

    @property
    def perplexity(self) -> float:
        mean = self.mean_nll
        # exp overflow guard: report inf rather than raising OverflowError.
        return math.inf if mean > 709.0 else math.exp(mean)

    @property
    def bits_per_token(self) -> float:
        return self.mean_nll / math.log(2.0)

    def merge(self, other: "CorpusScore") -> "CorpusScore":
        if not isinstance(other, CorpusScore):
            raise StreamingLogprobError("can only merge another CorpusScore")
        return CorpusScore(
            token_count=self.token_count + other.token_count,
            total_nll=self.total_nll + other.total_nll,
            ignored_count=self.ignored_count + other.ignored_count,
        )


def score_position(
    tiles: Iterable[Tuple[int, Sequence[float]]],
    *,
    vocab_size: int,
    target_id: int,
    target_logit: float | None = None,
) -> PositionScore:
    """Score ``target_id`` from logit ``tiles`` of ``(start, values)``.

    Tiles may arrive in any order and with any sizes, but together must
    cover ``[0, vocab_size)`` exactly once. ``tiles`` is consumed once, so
    generators (a real lm_head streamer) are accepted. Only O(1) state is
    kept besides a coverage bitmap of ``vocab_size`` bits.
    """
    _check_int("vocab_size", vocab_size)
    _check_int("target_id", target_id)
    if vocab_size <= 0:
        raise StreamingLogprobError("vocab_size must be > 0")
    if not 0 <= target_id < vocab_size:
        raise StreamingLogprobError("target_id out of range")

    covered = bytearray((vocab_size + 7) // 8)
    covered_count = 0
    tiles_seen = 0
    target_logit_seen: float | None = None

    # Online logsumexp state: running max and sum of exp(x - max).
    run_max = -math.inf
    run_sum = 0.0
    known_logit: float | None = None
    if target_logit is not None:
        if isinstance(target_logit, bool) or not isinstance(target_logit, (int, float)):
            raise StreamingLogprobError("target_logit must be a real number")
        known_logit = float(target_logit)
        if not math.isfinite(known_logit):
            raise StreamingLogprobError("target_logit must be finite")
    greater = 0
    ties = 0

    for tile in tiles:
        try:
            start, values = tile
        except (TypeError, ValueError) as exc:
            raise StreamingLogprobError("each tile must be a (start, values) pair") from exc
        _check_int("tile start", start)
        if isinstance(values, (str, bytes, bytearray)):
            raise StreamingLogprobError("tile values must be a sequence of numbers")
        try:
            vals = list(values)
        except TypeError as exc:
            raise StreamingLogprobError("tile values must be iterable") from exc
        if not vals:
            raise StreamingLogprobError("tile must not be empty")
        end = start + len(vals)
        if start < 0 or end > vocab_size:
            raise StreamingLogprobError("tile range out of bounds")
        for offset in range(start, end):
            byte_i, bit = divmod(offset, 8)
            if covered[byte_i] >> bit & 1:
                raise StreamingLogprobError(f"logit index {offset} covered twice")
            covered[byte_i] |= 1 << bit
        covered_count += len(vals)
        tiles_seen += 1

        floats: list[float] = []
        for v in vals:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise StreamingLogprobError("logits must be real numbers")
            fv = float(v)
            if not math.isfinite(fv):
                raise StreamingLogprobError("logits must be finite")
            floats.append(fv)

        if start <= target_id < end:
            seen = floats[target_id - start]
            if known_logit is not None and seen != known_logit:
                raise StreamingLogprobError(
                    "supplied target_logit does not match streamed tile"
                )
            target_logit_seen = seen
        if known_logit is not None:
            for i, fv in enumerate(floats):
                if start + i == target_id:
                    continue
                if fv > known_logit:
                    greater += 1
                elif fv == known_logit:
                    ties += 1

        tile_max = max(floats)
        if tile_max > run_max:
            run_sum = run_sum * math.exp(run_max - tile_max) if run_sum else 0.0
            run_max = tile_max
        run_sum += math.fsum(math.exp(fv - run_max) for fv in floats)

    if tiles_seen == 0:
        raise StreamingLogprobError("no tiles supplied")
    if covered_count != vocab_size:
        raise StreamingLogprobError(
            f"tiles cover {covered_count} of {vocab_size} logits"
        )
    assert target_logit_seen is not None  # full coverage implies target seen
    logsumexp = run_max + math.log(run_sum)
    logprob = target_logit_seen - logsumexp
    return PositionScore(
        target_id=target_id,
        target_logit=target_logit_seen,
        logsumexp=logsumexp,
        logprob=logprob,
        nll=-logprob,
        rank_strictly_greater=greater if known_logit is not None else None,
        ties=ties if known_logit is not None else None,
        vocab_size=vocab_size,
        tiles_seen=tiles_seen,
        dense_logits_materialized=0,
    )


def score_positions(
    positions: Iterable[Tuple[Iterable[Tuple[int, Sequence[float]]], int]],
    *,
    vocab_size: int,
    ignore_index: int | None = None,
) -> CorpusScore:
    """Aggregate ``(tiles, target_id)`` positions into a :class:`CorpusScore`.

    Positions whose target equals ``ignore_index`` are skipped without
    consuming their tiles (label masking, e.g. prompt tokens). At least one
    position must be scored; an all-ignored or empty input fails closed.
    """
    _check_int("vocab_size", vocab_size)
    if vocab_size <= 0:
        raise StreamingLogprobError("vocab_size must be > 0")
    if ignore_index is not None:
        _check_int("ignore_index", ignore_index)

    total_nll = 0.0
    token_count = 0
    ignored = 0
    for item in positions:
        try:
            tiles, target_id = item
        except (TypeError, ValueError) as exc:
            raise StreamingLogprobError(
                "each position must be a (tiles, target_id) pair"
            ) from exc
        _check_int("target_id", target_id)
        if ignore_index is not None and target_id == ignore_index:
            ignored += 1
            continue
        score = score_position(tiles, vocab_size=vocab_size, target_id=target_id)
        total_nll += score.nll
        token_count += 1
    if token_count == 0:
        raise StreamingLogprobError("no positions scored (empty or all ignored)")
    return CorpusScore(
        token_count=token_count, total_nll=total_nll, ignored_count=ignored
    )
