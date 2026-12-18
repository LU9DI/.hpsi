"""Opt-in low-rank latent KV storage with exact residual certificate.

Standalone staging slice (stdlib only, nothing imports this yet, default
behaviour unchanged). Idea: instead of keeping every K (or V) vector at
full head_dim, keep its coordinates in a shared orthonormal basis of
rank r << d (basis derived offline from calibration KV -- deriving that
basis from real model KV is a follow-up, not done here). The residual
norm ||x - B B^T x|| is computed *exactly* at encode time, so the
reconstruction error of every stored token is known, not estimated:
if it exceeds the caller's tolerance the token is stored exactly
(fallback) or encoding fails closed, per caller choice. Nothing is
evicted and no token is approximated beyond the stated tolerance.

Distinct from queued slices: int8 KV quantizes each element in place;
paged/prefix KV are exact reuse; streaming window evicts; certified
block-sparse skips reads but keeps full KV resident. This reduces
*resident* bytes per token, at a bounded, per-token-certified error.

Byte accounting is a labelled model (fp16 latent/exact values, basis
fp16 amortised over stored tokens, fixed per-entry overhead), not a
measurement of any real container. No quality/latency claim.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


class LatentKVError(ValueError):
    """Fail-closed error: no partial entry/result is produced."""


def _check_vector(vec, dim, name):
    if isinstance(vec, (str, bytes)) or not hasattr(vec, "__len__"):
        raise LatentKVError(f"{name} must be a sequence of numbers")
    if len(vec) != dim:
        raise LatentKVError(f"{name} length {len(vec)} != dim {dim}")
    out = []
    for v in vec:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise LatentKVError(f"{name} contains non-numeric/bool value")
        fv = float(v)
        if not math.isfinite(fv):
            raise LatentKVError(f"{name} contains NaN/inf")
        out.append(fv)
    return tuple(out)


@dataclass(frozen=True)
class LatentEntry:
    mode: str  # "latent" or "exact"
    latent: tuple | None  # rank-r coordinates when mode == "latent"
    exact: tuple | None  # full vector when mode == "exact"
    residual_norm: float  # exact ||x - decode(entry)|| at encode time
    vector_norm: float


class LatentKVCodec:
    """Encode/decode K or V vectors against one shared orthonormal basis.

    enabled=True (strict bool) is required: opt-in, fail-closed.
    max_rel_residual in (0, 1): latent storage only when
    residual_norm <= max_rel_residual * ||x|| (zero vector: residual 0).
    allow_exact_fallback: store over-tolerance tokens exactly; when
    False, encoding such a token raises instead of approximating.
    """

    ENTRY_OVERHEAD_BYTES = 8  # mode flag + residual fp32 + padding (model)

    def __init__(self, basis, *, enabled=False, max_rel_residual=0.05,
                 allow_exact_fallback=True, orthonormal_tol=1e-6):
        if enabled is not True:
            raise LatentKVError("opt-in required: enabled=True (strict)")
        if isinstance(max_rel_residual, bool) or not isinstance(
                max_rel_residual, (int, float)):
            raise LatentKVError("max_rel_residual must be a number")
        if not (0.0 < float(max_rel_residual) < 1.0):
            raise LatentKVError("max_rel_residual must be in (0, 1)")
        if not isinstance(allow_exact_fallback, bool):
            raise LatentKVError("allow_exact_fallback must be bool")
        if isinstance(basis, (str, bytes)) or not hasattr(basis, "__len__"):
            raise LatentKVError("basis must be a sequence of vectors")
        if len(basis) == 0:
            raise LatentKVError("basis must be non-empty")
        first = basis[0]
        if isinstance(first, (str, bytes)) or not hasattr(first, "__len__"):
            raise LatentKVError("basis vectors must be sequences")
        dim = len(first)
        if dim == 0:
            raise LatentKVError("basis vectors must be non-empty")
        if len(basis) >= dim:
            raise LatentKVError(
                "rank must be < dim, otherwise latent saves nothing")
        rows = tuple(_check_vector(b, dim, "basis vector") for b in basis)
        # Orthonormality is what makes the residual certificate exact
        # (projection theorem); a non-orthonormal basis fails closed.
        for i, bi in enumerate(rows):
            for j, bj in enumerate(rows):
                dot = sum(a * b for a, b in zip(bi, bj))
                want = 1.0 if i == j else 0.0
                if abs(dot - want) > orthonormal_tol:
                    raise LatentKVError(
                        f"basis not orthonormal: <b{i},b{j}>={dot!r}")
        self._basis = rows
        self.dim = dim
        self.rank = len(rows)
        self.max_rel_residual = float(max_rel_residual)
        self.allow_exact_fallback = allow_exact_fallback

    def encode(self, vector) -> LatentEntry:
        x = _check_vector(vector, self.dim, "vector")
        latent = tuple(sum(bi * xi for bi, xi in zip(b, x))
                       for b in self._basis)
        recon = [0.0] * self.dim
        for coeff, b in zip(latent, self._basis):
            for k in range(self.dim):
                recon[k] += coeff * b[k]
        residual = math.sqrt(sum((xi - ri) ** 2
                                 for xi, ri in zip(x, recon)))
        norm = math.sqrt(sum(xi * xi for xi in x))
        if residual <= self.max_rel_residual * norm:
            return LatentEntry("latent", latent, None, residual, norm)
        if not self.allow_exact_fallback:
            raise LatentKVError(
                f"residual {residual:.6g} exceeds tolerance "
                f"{self.max_rel_residual:.6g}*||x||={norm:.6g}; "
                "refusing to approximate (fallback disabled)")
        return LatentEntry("exact", None, x, 0.0, norm)

    def decode(self, entry) -> tuple:
        if not isinstance(entry, LatentEntry):
            raise LatentKVError("entry must be a LatentEntry")
        if entry.mode == "exact":
            return _check_vector(entry.exact, self.dim, "exact entry")
        if entry.mode != "latent":
            raise LatentKVError(f"unknown entry mode {entry.mode!r}")
        latent = _check_vector(entry.latent, self.rank, "latent entry")
        recon = [0.0] * self.dim
        for coeff, b in zip(latent, self._basis):
            for k in range(self.dim):
                recon[k] += coeff * b[k]
        return tuple(recon)

    def logit_error_bound(self, query, entry) -> float:
        """Bound on |q.x/sqrt(d) - q.decode(entry)/sqrt(d)|.

        Cauchy-Schwarz with the exact stored residual; 0 for exact
        entries. Conditional only on the entry being this codec's.
        """
        q = _check_vector(query, self.dim, "query")
        if not isinstance(entry, LatentEntry):
            raise LatentKVError("entry must be a LatentEntry")
        if (isinstance(entry.residual_norm, bool)
                or not math.isfinite(entry.residual_norm)
                or entry.residual_norm < 0):
            raise LatentKVError("entry residual_norm invalid")
        qnorm = math.sqrt(sum(v * v for v in q))
        return qnorm * entry.residual_norm / math.sqrt(self.dim)

    # --- labelled byte model (fp16 values), not a measurement ---
    def entry_bytes(self, entry) -> int:
        if not isinstance(entry, LatentEntry):
            raise LatentKVError("entry must be a LatentEntry")
        values = self.rank if entry.mode == "latent" else self.dim
        if entry.mode not in ("latent", "exact"):
            raise LatentKVError(f"unknown entry mode {entry.mode!r}")
        return 2 * values + self.ENTRY_OVERHEAD_BYTES

    @property
    def basis_bytes(self) -> int:
        return 2 * self.rank * self.dim

    def resident_bytes(self, entries) -> dict:
        entries = list(entries)
        latent = sum(1 for e in entries
                     if isinstance(e, LatentEntry) and e.mode == "latent")
        exact = sum(1 for e in entries
                    if isinstance(e, LatentEntry) and e.mode == "exact")
        if latent + exact != len(entries):
            raise LatentKVError("entries must all be LatentEntry")
        stored = sum(self.entry_bytes(e) for e in entries)
        baseline = 2 * self.dim * len(entries)  # fp16 full KV
        total = stored + self.basis_bytes
        return {
            "tokens": len(entries),
            "latent_tokens": latent,
            "exact_fallback_tokens": exact,
            "basis_bytes": self.basis_bytes,
            "stored_bytes": stored,
            "total_resident_bytes": total,
            "fp16_baseline_bytes": baseline,
            "ratio_vs_fp16": (total / baseline) if baseline else None,
            "dense_materialized": 0,
        }
