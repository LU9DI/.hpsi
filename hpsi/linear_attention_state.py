"""Opt-in gated linear-attention recurrent state (shadow, stdlib).

Idea: replace the per-token KV cache ``O(T * 2d)`` with a fixed-size
recurrent state ``S`` (``d x d``) plus normalizer ``z`` (``d``), i.e.
``O(d^2 + d)`` bytes independent of context length ``T``.  With the
positive feature map ``phi(x) = elu(x) + 1`` (Katharopoulos et al.
style) and an optional scalar decay ``alpha`` in ``(0, 1]``:

    S_t = alpha * S_{t-1} + phi(k_t) v_t^T
    z_t = alpha * z_{t-1} + phi(k_t)
    o_t = (phi(q_t)^T S_t) / (phi(q_t)^T z_t)     (update-then-query)

This is *exactly* the causal parallel form
``o_t = sum_{i<=t} alpha^(t-i) (phi(q_t).phi(k_i)) v_i /
        sum_{i<=t} alpha^(t-i) (phi(q_t).phi(k_i))``
-- an algebraic identity, verified against a direct O(T^2) reference
in the tests/benchmark, not an approximation of itself.  It is,
however, an approximation of softmax attention, and a lossy one:
measured honestly in the benchmark.  The state is also *larger* than
a KV cache below the break-even context ``T* ~ (d+1)/2`` tokens.
No claim about real model quality, perplexity or latency; byte counts
are accounting, not timings, and no model was downloaded or run.

Strict opt-in (``enabled=True`` exactly; ``1`` rejected), fail-closed:
any invalid input or tampered entry raises
:class:`LinearAttentionError` with no partial result.  Nothing imports
this module by default; default behaviour is unchanged.
``downloaded_bytes`` is always 0.
"""
from __future__ import annotations

import hashlib
import json
import math

__all__ = [
    "LinearAttentionError",
    "LinearAttentionState",
    "HEADER_BYTES",
    "phi",
    "parallel_reference",
    "state_bytes",
    "kv_cache_bytes",
    "breakeven_tokens",
]

HEADER_BYTES = 16  # fixed accounting header in state_bytes()
_MAX_DIM = 512
_KIND = "hpsi-linear-attention-state"
_VERSION = 1


class LinearAttentionError(ValueError):
    """Raised for any invalid input or tampered entry (fail-closed)."""


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise LinearAttentionError("opt-in required: enabled=True exactly")


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(v)


def _check_dim(dim: object) -> int:
    if isinstance(dim, bool) or not isinstance(dim, int) \
            or not 1 <= dim <= _MAX_DIM:
        raise LinearAttentionError(f"dim must be int in [1, {_MAX_DIM}]")
    return dim


def _check_decay(decay: object) -> float:
    if not _is_number(decay) or not 0.0 < float(decay) <= 1.0:
        raise LinearAttentionError("decay must be a finite number in (0, 1]")
    return float(decay)


def _check_vector(vec: object, dim: int, name: str) -> list[float]:
    if not isinstance(vec, (list, tuple)) or len(vec) != dim:
        raise LinearAttentionError(f"{name} must be a sequence of length {dim}")
    out = []
    for v in vec:
        if not _is_number(v):
            raise LinearAttentionError(f"{name} entries must be finite numbers")
        out.append(float(v))
    return out


def phi(x: float) -> float:
    """Positive feature map ``elu(x) + 1``; always ``> 0`` for finite x."""
    if not _is_number(x):
        raise LinearAttentionError("phi input must be a finite number")
    x = float(x)
    return x + 1.0 if x > 0.0 else math.exp(x)


def state_bytes(dim: int, dtype_bytes: int = 2) -> int:
    """Accounted resident bytes of the recurrent state (S + z + header)."""
    dim = _check_dim(dim)
    if isinstance(dtype_bytes, bool) or dtype_bytes not in (1, 2, 4, 8):
        raise LinearAttentionError("dtype_bytes must be one of 1, 2, 4, 8")
    return HEADER_BYTES + (dim * dim + dim) * dtype_bytes


def kv_cache_bytes(tokens: int, dim: int, dtype_bytes: int = 2) -> int:
    """Accounted resident bytes of a dense K+V cache for ``tokens``."""
    dim = _check_dim(dim)
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        raise LinearAttentionError("tokens must be a non-negative int")
    if isinstance(dtype_bytes, bool) or dtype_bytes not in (1, 2, 4, 8):
        raise LinearAttentionError("dtype_bytes must be one of 1, 2, 4, 8")
    return 2 * tokens * dim * dtype_bytes


def breakeven_tokens(dim: int, dtype_bytes: int = 2) -> int:
    """Smallest T where the KV cache is strictly larger than the state."""
    dim = _check_dim(dim)
    lo, hi = 0, 1
    while kv_cache_bytes(hi, dim, dtype_bytes) <= state_bytes(dim, dtype_bytes):
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if kv_cache_bytes(mid, dim, dtype_bytes) > state_bytes(dim, dtype_bytes):
            hi = mid
        else:
            lo = mid + 1
    return lo


class LinearAttentionState:
    """Fixed-size gated linear-attention state for one head (shadow)."""

    __slots__ = ("_dim", "_decay", "_s", "_z", "_count", "_max_outer")

    def __init__(self, dim, decay=1.0, *, enabled=False):
        _require_enabled(enabled)
        self._dim = _check_dim(dim)
        self._decay = _check_decay(decay)
        self._s = [[0.0] * self._dim for _ in range(self._dim)]
        self._z = [0.0] * self._dim
        self._count = 0
        self._max_outer = 0.0

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def decay(self) -> float:
        return self._decay

    @property
    def count(self) -> int:
        return self._count

    def update(self, key, value) -> None:
        """Absorb one token: ``S = alpha*S + phi(k) v^T``, ``z`` likewise."""
        k = _check_vector(key, self._dim, "key")
        v = _check_vector(value, self._dim, "value")
        pk = [phi(x) for x in k]
        a = self._decay
        for i in range(self._dim):
            row = self._s[i]
            c = pk[i]
            for j in range(self._dim):
                row[j] = a * row[j] + c * v[j]
            self._z[i] = a * self._z[i] + c
        outer = math.sqrt(sum(c * c for c in pk)) * \
            math.sqrt(sum(x * x for x in v))
        if outer > self._max_outer:
            self._max_outer = outer
        self._count += 1

    def query(self, query_vec) -> list[float]:
        """Output for ``q`` against all tokens absorbed so far.

        Fail-closed on an empty state.  The denominator is strictly
        positive once ``count >= 1`` because ``phi > 0`` componentwise
        and ``decay > 0``, so no division guard is silently applied.
        """
        q = _check_vector(query_vec, self._dim, "query")
        if self._count == 0:
            raise LinearAttentionError("query on empty state")
        pq = [phi(x) for x in q]
        denom = sum(pq[i] * self._z[i] for i in range(self._dim))
        if not denom > 0.0 or not math.isfinite(denom):
            raise LinearAttentionError("non-positive denominator")
        out = []
        for j in range(self._dim):
            num = sum(pq[i] * self._s[i][j] for i in range(self._dim))
            out.append(num / denom)
        if not all(math.isfinite(x) for x in out):
            raise LinearAttentionError("non-finite output")
        return out

    def certificate(self) -> dict:
        """Exact state accounting: norm, rigorous bound, byte counts.

        ``||S||_F <= max_i ||phi(k_i) v_i^T||_F * sum_{m<count} alpha^m``
        by the triangle inequality on the decayed outer-product sum.
        """
        norm = math.sqrt(sum(x * x for row in self._s for x in row))
        if self._decay == 1.0:
            geom = float(self._count)
        else:
            geom = (1.0 - self._decay ** self._count) / (1.0 - self._decay)
        return {
            "dim": self._dim,
            "decay": self._decay,
            "count": self._count,
            "state_frobenius_norm": norm,
            "state_norm_bound": self._max_outer * geom,
            "max_outer_norm": self._max_outer,
            "effective_horizon": (None if self._decay == 1.0
                                  else 1.0 / (1.0 - self._decay)),
            "state_bytes_fp16": state_bytes(self._dim, 2),
            "kv_cache_bytes_fp16": kv_cache_bytes(self._count, self._dim, 2),
            "breakeven_tokens_fp16": breakeven_tokens(self._dim, 2),
            "downloaded_bytes": 0,
        }

    # -- serialization -------------------------------------------------
    def to_entry(self) -> dict:
        entry = {
            "kind": _KIND,
            "version": _VERSION,
            "shadow": True,
            "downloaded_bytes": 0,
            "dim": self._dim,
            "decay": self._decay,
            "count": self._count,
            "max_outer_norm": self._max_outer,
            "s": [list(row) for row in self._s],
            "z": list(self._z),
        }
        entry["checksum"] = _checksum(entry)
        return entry

    @classmethod
    def from_entry(cls, entry, *, enabled=False):
        _require_enabled(enabled)
        if not isinstance(entry, dict):
            raise LinearAttentionError("entry must be a dict")
        if entry.get("kind") != _KIND or entry.get("version") != _VERSION:
            raise LinearAttentionError("entry kind/version mismatch")
        if entry.get("shadow") is not True:
            raise LinearAttentionError("entry must be shadow")
        if entry.get("downloaded_bytes") != 0:
            raise LinearAttentionError("entry downloaded_bytes must be 0")
        checksum = entry.get("checksum")
        if not isinstance(checksum, str) or checksum != _checksum(
                {k: v for k, v in entry.items() if k != "checksum"}):
            raise LinearAttentionError("entry checksum mismatch")
        dim = _check_dim(entry.get("dim"))
        decay = _check_decay(entry.get("decay"))
        count = entry.get("count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise LinearAttentionError("entry count must be a non-negative int")
        max_outer = entry.get("max_outer_norm")
        if not _is_number(max_outer) or float(max_outer) < 0.0:
            raise LinearAttentionError("entry max_outer_norm invalid")
        raw_s, raw_z = entry.get("s"), entry.get("z")
        if not isinstance(raw_s, list) or len(raw_s) != dim:
            raise LinearAttentionError("entry s shape mismatch")
        s = [_check_vector(row, dim, "s row") for row in raw_s]
        z = _check_vector(raw_z, dim, "z")
        # Consistency invariants of any state reachable via update():
        # empty <=> all zero; non-empty => z strictly positive (phi > 0).
        if count == 0:
            if any(x != 0.0 for row in s for x in row) or any(z) \
                    or float(max_outer) != 0.0:
                raise LinearAttentionError("empty entry must be all zero")
        elif any(x <= 0.0 for x in z) or float(max_outer) <= 0.0:
            raise LinearAttentionError("non-empty entry needs z > 0")
        obj = cls(dim, decay, enabled=True)
        obj._s, obj._z = s, z
        obj._count = count
        obj._max_outer = float(max_outer)
        return obj


def _checksum(entry_without_checksum: dict) -> str:
    canonical = json.dumps(entry_without_checksum, sort_keys=True,
                           separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parallel_reference(queries, keys, values, decay=1.0, *, enabled=False):
    """Direct O(T^2) causal parallel form; exactness oracle for tests.

    Token ``t`` attends to ``i <= t`` with weight
    ``alpha^(t-i) * phi(q_t).phi(k_i)``, matching update-then-query.
    """
    _require_enabled(enabled)
    decay = _check_decay(decay)
    if not isinstance(queries, (list, tuple)) or not queries:
        raise LinearAttentionError("queries must be a non-empty sequence")
    if len(keys) != len(queries) or len(values) != len(queries):
        raise LinearAttentionError("queries/keys/values length mismatch")
    dim = len(queries[0]) if isinstance(queries[0], (list, tuple)) else 0
    dim = _check_dim(dim)
    qs = [_check_vector(q, dim, "query") for q in queries]
    ks = [_check_vector(k, dim, "key") for k in keys]
    vs = [_check_vector(v, dim, "value") for v in values]
    pqs = [[phi(x) for x in q] for q in qs]
    pks = [[phi(x) for x in k] for k in ks]
    out = []
    for t in range(len(qs)):
        num = [0.0] * dim
        denom = 0.0
        for i in range(t + 1):
            w = decay ** (t - i) * sum(pqs[t][d] * pks[i][d]
                                        for d in range(dim))
            denom += w
            for j in range(dim):
                num[j] += w * vs[i][j]
        if not denom > 0.0:
            raise LinearAttentionError("non-positive denominator")
        out.append([x / denom for x in num])
    return out
