"""Opt-in exact split-KV attention partials (FlashDecoding-style merge).

Gap: the queued tiled attention (night10) is a single sequential pass with
online softmax, and block-sparse attention (night33) skips certified KV
blocks.  Neither exposes the *partial* softmax state as a mergeable value.
That is what a streamed/offloaded KV cache needs when shards arrive out of
order, are read in parallel, or live in different tiers: each shard reduces
to a small partial ``(m, l, acc)`` -- running max, sum of exp(score - m),
and the unnormalised value accumulator -- and partials merge exactly
(associative/commutative up to float64 summation order) without ever
materialising dense scores or the full KV.

Resident state is O(heads * head_dim), independent of sequence length and
of the number of splits when partials are folded as shards arrive.

Stdlib only, strict opt-in (``enabled=True`` exactly; ``1`` does not
count), fail-closed: any malformed input raises :class:`SplitKVError`
before a result is produced.  Nothing imports this module yet; defaults
elsewhere are unchanged.  Reference implementation: no speed claim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "SplitKVError",
    "PartialAttention",
    "partial_attention",
    "merge_partials",
    "split_ranges",
    "SplitKVDecoder",
    "partial_state_bytes",
]


class SplitKVError(ValueError):
    """Raised on any invalid input; no partial result is returned."""


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise SplitKVError("split-KV is opt-in: pass enabled=True exactly")


def _check_vector(vec, dim: int | None, what: str) -> tuple[float, ...]:
    if isinstance(vec, (str, bytes)) or not hasattr(vec, "__iter__"):
        raise SplitKVError(f"{what} must be a sequence of numbers")
    out = []
    for x in vec:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise SplitKVError(f"{what} contains a non-number")
        fx = float(x)
        if not math.isfinite(fx):
            raise SplitKVError(f"{what} contains NaN/inf")
        out.append(fx)
    if not out:
        raise SplitKVError(f"{what} must be non-empty")
    if dim is not None and len(out) != dim:
        raise SplitKVError(f"{what} dim {len(out)} != expected {dim}")
    return tuple(out)


def _check_scale(scale: float | None, dim: int) -> float:
    if scale is None:
        return 1.0 / math.sqrt(dim)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise SplitKVError("scale must be a number")
    s = float(scale)
    if not math.isfinite(s) or s <= 0.0:
        raise SplitKVError("scale must be positive and finite")
    return s


@dataclass(frozen=True)
class PartialAttention:
    """Mergeable softmax partial for one query head.

    Invariant: ``count == 0`` iff ``m == -inf``, ``l == 0`` and ``acc``
    is all zeros (the merge identity).  Otherwise ``m`` is the max score
    seen, ``l = sum(exp(score - m)) > 0`` and
    ``acc = sum(exp(score - m) * v)``.
    """

    m: float
    l: float
    acc: tuple[float, ...]
    count: int

    def __post_init__(self) -> None:
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count < 0:
            raise SplitKVError("count must be a non-negative int")
        acc = _check_vector(self.acc, None, "acc")
        object.__setattr__(self, "acc", acc)
        for name in ("m", "l"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise SplitKVError(f"{name} must be a number")
            object.__setattr__(self, name, float(v))
        if math.isnan(self.m) or math.isnan(self.l) or self.l < 0.0 or math.isinf(self.l):
            raise SplitKVError("invalid m/l")
        if self.count == 0:
            if self.m != -math.inf or self.l != 0.0 or any(a != 0.0 for a in acc):
                raise SplitKVError("empty partial must be the merge identity")
        else:
            if not math.isfinite(self.m) or self.l <= 0.0:
                raise SplitKVError("non-empty partial needs finite m and l > 0")

    @property
    def head_dim(self) -> int:
        return len(self.acc)

    def finalize(self) -> tuple[float, ...]:
        """Normalised attention output; fail-closed on the empty partial."""
        if self.count == 0:
            raise SplitKVError("cannot finalize an empty partial (no KV tokens)")
        return tuple(a / self.l for a in self.acc)

    def to_entry(self) -> dict:
        return {
            "m": None if self.count == 0 else self.m,  # JSON-safe identity
            "l": self.l,
            "acc": list(self.acc),
            "count": self.count,
        }

    @classmethod
    def from_entry(cls, entry) -> "PartialAttention":
        if not isinstance(entry, dict) or set(entry) != {"m", "l", "acc", "count"}:
            raise SplitKVError("entry must have exactly m/l/acc/count")
        m = -math.inf if entry["m"] is None else entry["m"]
        return cls(m=m, l=entry["l"], acc=tuple(entry["acc"]) if hasattr(entry["acc"], "__iter__") and not isinstance(entry["acc"], (str, bytes)) else entry["acc"], count=entry["count"])


def partial_state_bytes(heads: int, head_dim: int) -> int:
    """Resident bytes of one partial per head (float64 m, l, acc)."""
    for v, name in ((heads, "heads"), (head_dim, "head_dim")):
        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
            raise SplitKVError(f"{name} must be a positive int")
    return heads * (head_dim + 2) * 8


def partial_attention(query, keys, values, *, enabled: bool = False, scale=None) -> PartialAttention:
    """Reduce one KV shard to a partial for a single query head.

    ``keys``/``values`` are sequences of equal-length vectors (one shard;
    may be empty, yielding the merge identity).  Scores are never stored
    beyond the running state.
    """
    _require_enabled(enabled)
    q = _check_vector(query, None, "query")
    dim = len(q)
    s = _check_scale(scale, dim)
    if isinstance(keys, (str, bytes)) or isinstance(values, (str, bytes)):
        raise SplitKVError("keys/values must be sequences of vectors")
    try:
        ks = [_check_vector(k, dim, "key") for k in keys]
        vs = [_check_vector(v, dim, "value") for v in values]
    except TypeError as exc:
        raise SplitKVError("keys/values must be iterable") from exc
    if len(ks) != len(vs):
        raise SplitKVError("keys/values length mismatch")
    if not ks:
        return PartialAttention(m=-math.inf, l=0.0, acc=(0.0,) * dim, count=0)
    scores = [s * sum(qi * ki for qi, ki in zip(q, k)) for k in ks]
    m = max(scores)
    acc = [0.0] * dim
    l = 0.0
    for score, v in zip(scores, vs):
        w = math.exp(score - m)
        l += w
        for i in range(dim):
            acc[i] += w * v[i]
    return PartialAttention(m=m, l=l, acc=tuple(acc), count=len(ks))


def merge_partials(partials, *, enabled: bool = False) -> PartialAttention:
    """Merge partials exactly, in any order.  Empty partials are identity.

    Fail-closed: no partials at all, mixed head dims, or non-partial
    items raise.  Merging only empty partials returns the identity
    (finalizing it then raises).
    """
    _require_enabled(enabled)
    try:
        items = list(partials)
    except TypeError as exc:
        raise SplitKVError("partials must be iterable") from exc
    if not items:
        raise SplitKVError("no partials to merge")
    for p in items:
        if not isinstance(p, PartialAttention):
            raise SplitKVError("merge_partials expects PartialAttention items")
    dim = items[0].head_dim
    if any(p.head_dim != dim for p in items):
        raise SplitKVError("mixed head dims in partials")
    live = [p for p in items if p.count > 0]
    if not live:
        return PartialAttention(m=-math.inf, l=0.0, acc=(0.0,) * dim, count=0)
    m = max(p.m for p in live)
    acc = [0.0] * dim
    l = 0.0
    count = 0
    for p in live:
        w = math.exp(p.m - m)  # <= 1; underflow to 0 is exact enough (term < 1e-300 rel.)
        l += w * p.l
        count += p.count
        for i in range(dim):
            acc[i] += w * p.acc[i]
    return PartialAttention(m=m, l=l, acc=tuple(acc), count=count)


def split_ranges(seq_len: int, n_splits: int) -> list[tuple[int, int]]:
    """Balanced [start, end) ranges; empty ranges when splits > seq_len."""
    for v, name in ((seq_len, "seq_len"), (n_splits, "n_splits")):
        if isinstance(v, bool) or not isinstance(v, int):
            raise SplitKVError(f"{name} must be an int")
    if seq_len < 0 or n_splits <= 0:
        raise SplitKVError("seq_len >= 0 and n_splits > 0 required")
    base, rem = divmod(seq_len, n_splits)
    out, start = [], 0
    for i in range(n_splits):
        end = start + base + (1 if i < rem else 0)
        out.append((start, end))
        start = end
    return out


class SplitKVDecoder:
    """Stream KV shards (any order) into per-head running partials.

    ``decode_heads`` takes shards of ``(keys_by_kv_head, values_by_kv_head)``
    where each is a list, per KV head, of token vectors.  Query head ``h``
    reads KV head ``h // group_size`` (GQA).  Only one shard plus the
    per-head partials are resident; ``dense_scores_materialized`` stays 0.
    """

    def __init__(self, *, enabled: bool = False, scale=None):
        _require_enabled(enabled)
        self._scale = scale
        self.stats = {"shards": 0, "tokens": 0, "dense_scores_materialized": 0,
                      "partial_state_bytes": 0}

    def decode(self, query, shards) -> tuple[float, ...]:
        return self.decode_heads([query], [([k], [v]) for k, v in shards], group_size=1)[0]

    def decode_heads(self, queries, shards, *, group_size: int = 1) -> list[tuple[float, ...]]:
        if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
            raise SplitKVError("group_size must be a positive int")
        qs = [_check_vector(q, None, "query") for q in queries]
        if not qs:
            raise SplitKVError("at least one query head required")
        dim = len(qs[0])
        if any(len(q) != dim for q in qs):
            raise SplitKVError("mixed query dims")
        if len(qs) % group_size != 0:
            raise SplitKVError("query heads must divide by group_size")
        kv_heads = len(qs) // group_size
        running: list[PartialAttention | None] = [None] * len(qs)
        n_shards = n_tokens = 0
        for shard in shards:
            try:
                keys_by_head, values_by_head = shard
            except (TypeError, ValueError) as exc:
                raise SplitKVError("shard must be (keys_by_kv_head, values_by_kv_head)") from exc
            if len(keys_by_head) != kv_heads or len(values_by_head) != kv_heads:
                raise SplitKVError("shard KV-head count mismatch")
            shard_tokens = None
            for kv in range(kv_heads):
                if len(keys_by_head[kv]) != len(values_by_head[kv]):
                    raise SplitKVError("shard keys/values length mismatch")
                if shard_tokens is None:
                    shard_tokens = len(keys_by_head[kv])
                elif len(keys_by_head[kv]) != shard_tokens:
                    raise SplitKVError("ragged shard across KV heads")
                for g in range(group_size):
                    h = kv * group_size + g
                    part = partial_attention(qs[h], keys_by_head[kv],
                                             values_by_head[kv],
                                             enabled=True, scale=self._scale)
                    running[h] = part if running[h] is None else merge_partials(
                        [running[h], part], enabled=True)
            n_shards += 1
            n_tokens += shard_tokens or 0
        if n_tokens == 0:
            raise SplitKVError("no KV tokens in any shard")
        self.stats = {"shards": n_shards, "tokens": n_tokens,
                      "dense_scores_materialized": 0,
                      "partial_state_bytes": partial_state_bytes(len(qs), dim)}
        return [p.finalize() for p in running]  # type: ignore[union-attr]
