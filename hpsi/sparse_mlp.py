"""Opt-in certified sparse MLP down-projection tile skipping (HPSI).

Standalone staging slice (night29, local only). Stdlib only; nothing
imports this module yet, so the default path is unchanged.

Idea: in a streamed transformer the MLP down-projection
``y = W @ h`` (``W`` is ``[out_dim, in_dim]``, ``h`` the SwiGLU
intermediate activations) forces fetching/decompressing every column
block of ``W`` per token, even when whole blocks of ``h`` are zero or
negligible. This module plans, *before any fetch*, which column blocks
must be fetched and which can be skipped:

- Exact mode (``eps=0``): a block is skipped only when every ``h[i]``
  in it is exactly ``0.0``. The result is mathematically identical to
  the dense product (only float summation order may differ).
- Bounded mode (``eps>0``): a block is skipped when every ``|h[i]|``
  in it is ``<= eps``. Using per-column metadata ``col_abs_max[i] =
  max_j |W[j][i]|`` (precomputable at encode time, one float per
  column), the skipped contribution is certified:
  ``|err_j| <= sum_{skipped i} |h[i]| * col_abs_max[i]`` for every
  output ``j``. If a caller-supplied ``max_certified_error`` budget is
  exceeded, planning fails closed (raises) so the caller falls back to
  fetching everything instead of silently degrading quality.

Columns inside a fetched block are always applied exactly, including
small-but-nonzero activations, so the certificate covers only skipped
blocks and stays tight.

Fail-closed throughout: no opt-in, bad shapes, non-finite/bool/string
values, missing/extra/overlapping tiles, or an over-budget certificate
raise :class:`SparseMLPError` with no partial result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = ["SparseMLPError", "FetchPlan", "SparseDownProj",
           "sparse_mlp_memory_plan"]


class SparseMLPError(ValueError):
    """Raised on any invalid input or over-budget certificate."""


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(v)


@dataclass(frozen=True)
class FetchPlan:
    """Which column blocks to fetch for one activation vector."""

    block_size: int
    fetch_blocks: tuple  # tuple[int, ...] block indices, ascending
    skipped_blocks: tuple
    certified_error_bound: float  # uniform bound on |err_j|, all j
    exact: bool  # True when bound == 0 (nothing nonzero skipped)
    active_columns: int  # columns with |h[i]| > eps
    fetched_elements: int  # out_dim * fetched column count
    dense_elements: int  # out_dim * in_dim


@dataclass
class SparseDownProj:
    """Planner + applier for streamed sparse down-projection.

    ``col_abs_max`` is required when ``eps > 0`` (the certificate needs
    it); in exact mode it may be omitted.
    """

    in_dim: int
    out_dim: int
    enabled: bool = False
    eps: float = 0.0
    max_certified_error: float | None = None
    col_abs_max: tuple | None = None
    _applies: int = field(default=0, init=False, repr=False)
    _elements_fetched: int = field(default=0, init=False, repr=False)
    _elements_dense: int = field(default=0, init=False, repr=False)

    def __post_init__(self):
        if self.enabled is not True:
            raise SparseMLPError("opt-in required: pass enabled=True")
        for name in ("in_dim", "out_dim"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                raise SparseMLPError(f"{name} must be a positive int")
        if not _is_number(self.eps) or self.eps < 0:
            raise SparseMLPError("eps must be a finite number >= 0")
        self.eps = float(self.eps)
        if self.max_certified_error is not None:
            if not _is_number(self.max_certified_error) \
                    or self.max_certified_error < 0:
                raise SparseMLPError(
                    "max_certified_error must be finite and >= 0")
            self.max_certified_error = float(self.max_certified_error)
        if self.eps > 0 and self.col_abs_max is None:
            raise SparseMLPError(
                "eps > 0 requires col_abs_max metadata for the "
                "error certificate (fail-closed)")
        if self.col_abs_max is not None:
            cam = tuple(self.col_abs_max)
            if len(cam) != self.in_dim:
                raise SparseMLPError(
                    "col_abs_max length must equal in_dim")
            if any(not _is_number(v) or v < 0 for v in cam):
                raise SparseMLPError(
                    "col_abs_max entries must be finite and >= 0")
            self.col_abs_max = tuple(float(v) for v in cam)

    # -- planning -----------------------------------------------------

    def _validate_h(self, h) -> list:
        h = list(h)
        if len(h) != self.in_dim:
            raise SparseMLPError(
                f"h length {len(h)} != in_dim {self.in_dim}")
        if any(not _is_number(v) for v in h):
            raise SparseMLPError("h entries must be finite numbers")
        return [float(v) for v in h]

    def plan(self, h, block_size: int) -> FetchPlan:
        """Decide fetch/skip blocks for ``h`` without touching weights."""
        if not isinstance(block_size, int) \
                or isinstance(block_size, bool) or block_size <= 0:
            raise SparseMLPError("block_size must be a positive int")
        h = self._validate_h(h)
        n_blocks = -(-self.in_dim // block_size)
        fetch, skipped = [], []
        bound_terms = []
        active = 0
        fetched_cols = 0
        for b in range(n_blocks):
            lo = b * block_size
            hi = min(lo + block_size, self.in_dim)
            block_active = 0
            for i in range(lo, hi):
                if abs(h[i]) > self.eps:
                    block_active += 1
            active += block_active
            if block_active:
                fetch.append(b)
                fetched_cols += hi - lo
            else:
                skipped.append(b)
                if self.col_abs_max is not None:
                    bound_terms.extend(
                        abs(h[i]) * self.col_abs_max[i]
                        for i in range(lo, hi))
                elif any(h[i] != 0.0 for i in range(lo, hi)):
                    # eps == 0 and no metadata: a skipped block is
                    # all-exact-zeros by construction, so this is
                    # unreachable; keep the guard fail-closed anyway.
                    raise SparseMLPError(
                        "nonzero activation would be skipped without "
                        "a certificate")
        bound = math.fsum(bound_terms)
        if self.max_certified_error is not None \
                and bound > self.max_certified_error:
            raise SparseMLPError(
                f"certified error bound {bound!r} exceeds budget "
                f"{self.max_certified_error!r}; fetch everything "
                f"(fail-closed)")
        return FetchPlan(
            block_size=block_size,
            fetch_blocks=tuple(fetch),
            skipped_blocks=tuple(skipped),
            certified_error_bound=bound,
            exact=(bound == 0.0),
            active_columns=active,
            fetched_elements=self.out_dim * fetched_cols,
            dense_elements=self.out_dim * self.in_dim,
        )

    # -- applying -----------------------------------------------------

    def apply(self, h, plan: FetchPlan, tiles) -> list:
        """Compute ``y = W @ h`` consuming only the planned blocks.

        ``tiles`` is an iterable of ``(block_index, rows)`` where
        ``rows`` is ``out_dim`` sequences, each of width equal to the
        block's column count, holding ``W[j][lo:hi]``. Tiles must cover
        exactly ``plan.fetch_blocks`` (any order); missing, extra,
        duplicated or ragged tiles raise with no partial result and do
        not count as an apply.
        """
        if not isinstance(plan, FetchPlan):
            raise SparseMLPError("plan must come from plan()")
        h = self._validate_h(h)
        # Re-derive the plan for this h: a stale/foreign plan must not
        # silently skip blocks this h needs.
        fresh = self.plan(h, plan.block_size)
        if fresh.fetch_blocks != plan.fetch_blocks \
                or fresh.certified_error_bound \
                != plan.certified_error_bound:
            raise SparseMLPError(
                "plan does not match this h (stale plan, fail-closed)")
        want = set(plan.fetch_blocks)
        seen = set()
        partials = [[] for _ in range(self.out_dim)]
        for item in tiles:
            try:
                block_index, rows = item
            except (TypeError, ValueError) as exc:
                raise SparseMLPError(
                    "each tile must be (block_index, rows)") from exc
            if not isinstance(block_index, int) \
                    or isinstance(block_index, bool) \
                    or block_index not in want:
                raise SparseMLPError(
                    f"unexpected tile block {block_index!r} "
                    f"(not in fetch plan)")
            if block_index in seen:
                raise SparseMLPError(
                    f"duplicate tile block {block_index}")
            seen.add(block_index)
            lo = block_index * plan.block_size
            hi = min(lo + plan.block_size, self.in_dim)
            width = hi - lo
            rows = [list(r) for r in rows]
            if len(rows) != self.out_dim:
                raise SparseMLPError(
                    f"tile block {block_index}: {len(rows)} rows "
                    f"!= out_dim {self.out_dim}")
            for j, row in enumerate(rows):
                if len(row) != width:
                    raise SparseMLPError(
                        f"tile block {block_index} row {j}: width "
                        f"{len(row)} != {width} (ragged)")
                if any(not _is_number(v) for v in row):
                    raise SparseMLPError(
                        f"tile block {block_index} row {j}: "
                        f"non-finite/non-numeric weight")
                partials[j].extend(
                    float(row[k]) * h[lo + k] for k in range(width))
        if seen != want:
            raise SparseMLPError(
                f"missing tile blocks {sorted(want - seen)}")
        y = [math.fsum(p) for p in partials]
        self._applies += 1
        self._elements_fetched += plan.fetched_elements
        self._elements_dense += plan.dense_elements
        return y

    def stats(self) -> dict:
        return {
            "applies": self._applies,
            "elements_fetched": self._elements_fetched,
            "elements_dense": self._elements_dense,
            "dense_materialized": 0,
        }


def sparse_mlp_memory_plan(in_dim: int, out_dim: int,
                           block_size: int, bytes_per_elem: int = 2,
                           meta_bytes_per_col: int = 4) -> dict:
    """Byte formula (no allocation): dense fetch vs one-block resident.

    Resident state while applying is one fetched block plus the
    ``col_abs_max`` metadata (one float per column) and ``h``/``y``;
    the dense matrix is never materialized.
    """
    for name, v in (("in_dim", in_dim), ("out_dim", out_dim),
                    ("block_size", block_size),
                    ("bytes_per_elem", bytes_per_elem),
                    ("meta_bytes_per_col", meta_bytes_per_col)):
        if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
            raise SparseMLPError(f"{name} must be a positive int")
    return {
        "dense_fetch_bytes": in_dim * out_dim * bytes_per_elem,
        "one_block_bytes": min(block_size, in_dim) * out_dim
        * bytes_per_elem,
        "metadata_bytes": in_dim * meta_bytes_per_col,
        "activation_bytes": (in_dim + out_dim) * 4,
        "dense_materialized_bytes": 0,
    }
