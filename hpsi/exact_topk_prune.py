"""Opt-in exact top-k over streamed lm_head tiles, skipping whole tiles.

Standalone staging slice (night30, local only). Stdlib only; nothing
imports this module yet, so the default path is unchanged.

Gap: the queued streamed lm_head (night5) computes top-k by fetching
*every* vocab tile per token. For a 151936x3584 head that is ~1.09 GB
of fp16 weights touched per generated token even though greedy/top-k
decoding only needs the k largest logits.

Idea (branch-and-bound, exact -- not approximate): at encode time,
store per tile a centroid ``c`` (mean row, one hidden-dim vector) and
radius ``r = max_i ||W_i - c||``. For a hidden state ``h`` every logit
in the tile obeys, by Cauchy-Schwarz,

    logit_i = h . W_i = h . c + h . (W_i - c) <= h . c + ||h|| * r

so ``bound(tile) = h.c + ||h||*r`` is a certified upper bound computed
*without fetching the tile*. Tiles are visited in decreasing bound;
once k candidates are known and the next tile's bound is strictly
below the current k-th logit, no row in any remaining tile can enter
the top-k (ties included: bound == threshold still fetches), and the
search stops. The returned top-k is identical to the dense oracle
(sorted by ``(-logit, token_id)``), while skipped tiles are never
fetched/decompressed and the dense ``[vocab]`` logit vector is never
materialized (``dense_materialized=0``).

Metadata cost is one centroid per tile: for tile=1024 rows that is
1/1024 of the tile's weights. Metadata is trusted encode-time data
(same stance as night29's ``col_abs_max``); rows of *fetched* tiles
are checked against their tile bound and a violation fails closed,
but a lying bound on a *skipped* tile cannot be detected without
fetching it -- integrity of metadata itself is the Merkle slice's job
(night24), not this module's. No lm_head bias is supported (Qwen2.5
lm_head has none); a biased head must fold bias into metadata first.

Fail-closed: no opt-in, bad shapes, non-finite/bool/string values,
non-contiguous tile coverage, provider shape errors, or a bound
violation on a fetched tile raise :class:`ExactTopkError` with no
partial result.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

__all__ = ["ExactTopkError", "TileMeta", "TopkResult", "ExactTopkPruner",
           "build_tile_meta", "exact_topk_memory_plan"]


class ExactTopkError(ValueError):
    """Raised on any invalid input or bound violation."""


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(v)


def _check_vector(vec, dim, what):
    if isinstance(vec, (str, bytes)) or not hasattr(vec, "__len__") \
            or not hasattr(vec, "__iter__"):
        raise ExactTopkError(f"{what} must be a sequence of numbers")
    vals = list(vec)
    if len(vals) != dim:
        raise ExactTopkError(f"{what} length {len(vals)} != dim {dim}")
    if not all(_is_number(v) for v in vals):
        raise ExactTopkError(f"{what} has non-finite/bool/non-number value")
    return [float(v) for v in vals]


@dataclass(frozen=True)
class TileMeta:
    """Encode-time metadata for one contiguous vocab tile."""

    start: int          # first token id in tile
    count: int          # rows in tile (>=1)
    centroid: tuple     # tuple[float, ...], length == hidden dim
    radius: float       # max_i ||W_i - centroid||, >= 0


@dataclass(frozen=True)
class TopkResult:
    topk: tuple         # tuple[(token_id, logit), ...] by (-logit, id)
    fetched_tiles: tuple    # tile indices, in visit order
    skipped_tiles: tuple    # tile indices never fetched
    fetched_rows: int
    dense_materialized: int = 0


def build_tile_meta(start, rows):
    """Encode-time helper: centroid+radius for one tile's rows."""
    if not isinstance(start, int) or isinstance(start, bool) or start < 0:
        raise ExactTopkError("start must be a non-negative int")
    rows = list(rows)
    if not rows:
        raise ExactTopkError("tile must have at least one row")
    dim = len(rows[0]) if hasattr(rows[0], "__len__") else 0
    if dim < 1:
        raise ExactTopkError("rows must be non-empty sequences")
    checked = [_check_vector(r, dim, "row") for r in rows]
    centroid = tuple(math.fsum(r[j] for r in checked) / len(checked)
                     for j in range(dim))
    radius = 0.0
    for r in checked:
        d = math.sqrt(math.fsum((r[j] - centroid[j]) ** 2
                                for j in range(dim)))
        radius = max(radius, d)
    return TileMeta(start=start, count=len(checked),
                    centroid=centroid, radius=radius)


class ExactTopkPruner:
    """Exact top-k fetching only tiles that can still win."""

    def __init__(self, vocab_size, dim, tiles, *, enabled=False):
        if enabled is not True:
            raise ExactTopkError("opt-in required: enabled=True")
        for name, v in (("vocab_size", vocab_size), ("dim", dim)):
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise ExactTopkError(f"{name} must be a positive int")
        tiles = list(tiles)
        if not tiles:
            raise ExactTopkError("at least one tile required")
        expect = 0
        for t in tiles:
            if not isinstance(t, TileMeta):
                raise ExactTopkError("tiles must be TileMeta")
            if t.start != expect:
                raise ExactTopkError(
                    f"tiles must cover vocab contiguously: expected "
                    f"start {expect}, got {t.start}")
            if not isinstance(t.count, int) or isinstance(t.count, bool) \
                    or t.count < 1:
                raise ExactTopkError("tile count must be a positive int")
            _check_vector(t.centroid, dim, "centroid")
            if not _is_number(t.radius) or t.radius < 0:
                raise ExactTopkError("radius must be finite and >= 0")
            expect += t.count
        if expect != vocab_size:
            raise ExactTopkError(
                f"tiles cover {expect} rows != vocab_size {vocab_size}")
        self.vocab_size = vocab_size
        self.dim = dim
        self.tiles = tuple(tiles)
        self.stats = {"calls": 0, "fetched_tiles": 0, "skipped_tiles": 0,
                      "fetched_rows": 0}

    def _bound(self, tile, h, h_norm):
        raw = math.fsum(h[j] * tile.centroid[j] for j in range(self.dim)) \
            + h_norm * tile.radius
        # Inflate slightly so float rounding can never make the
        # certificate optimistic.
        return raw + 1e-9 * (1.0 + abs(raw))

    def topk(self, hidden, k, provider):
        """provider(tile_index) -> sequence of `count` rows (dim each).

        Returns TopkResult identical to dense top-k. Provider is never
        called for skipped tiles.
        """
        if not isinstance(k, int) or isinstance(k, bool) \
                or not 1 <= k <= self.vocab_size:
            raise ExactTopkError("k must be an int in [1, vocab_size]")
        if not callable(provider):
            raise ExactTopkError("provider must be callable")
        h = _check_vector(hidden, self.dim, "hidden")
        h_norm = math.sqrt(math.fsum(v * v for v in h))
        if h_norm == 0.0:
            # No bias: every logit is exactly 0, top-k = smallest ids.
            result = TopkResult(
                topk=tuple((i, 0.0) for i in range(k)),
                fetched_tiles=(),
                skipped_tiles=tuple(range(len(self.tiles))),
                fetched_rows=0)
            self._record(result)
            return result
        bounds = [self._bound(t, h, h_norm) for t in self.tiles]
        order = sorted(range(len(self.tiles)),
                       key=lambda i: (-bounds[i], self.tiles[i].start))
        heap = []  # (logit, -token_id); heap[0] is worst kept
        fetched = []
        for idx in order:
            if len(heap) == k and bounds[idx] < heap[0][0]:
                break  # remaining bounds only smaller: cannot enter
            tile = self.tiles[idx]
            rows = provider(idx)
            if isinstance(rows, (str, bytes)) \
                    or not hasattr(rows, "__len__"):
                raise ExactTopkError("provider must return row sequence")
            rows = list(rows)
            if len(rows) != tile.count:
                raise ExactTopkError(
                    f"tile {idx}: provider returned {len(rows)} rows, "
                    f"expected {tile.count}")
            fetched.append(idx)
            tol = 1e-6 * (1.0 + abs(bounds[idx]))
            for off, row in enumerate(rows):
                vals = _check_vector(row, self.dim, f"tile {idx} row")
                logit = math.fsum(h[j] * vals[j] for j in range(self.dim))
                if logit > bounds[idx] + tol:
                    raise ExactTopkError(
                        f"tile {idx} row {off}: logit {logit} exceeds "
                        f"certified bound {bounds[idx]} (bad metadata)")
                token = tile.start + off
                entry = (logit, -token)
                if len(heap) < k:
                    heapq.heappush(heap, entry)
                elif entry > heap[0]:
                    heapq.heapreplace(heap, entry)
        fetched_set = set(fetched)
        topk = tuple(sorted(((-neg, logit) for logit, neg in heap),
                            key=lambda p: (-p[1], p[0])))
        result = TopkResult(
            topk=topk,
            fetched_tiles=tuple(fetched),
            skipped_tiles=tuple(i for i in range(len(self.tiles))
                                if i not in fetched_set),
            fetched_rows=sum(self.tiles[i].count for i in fetched))
        self._record(result)
        return result

    def _record(self, result):
        self.stats["calls"] += 1
        self.stats["fetched_tiles"] += len(result.fetched_tiles)
        self.stats["skipped_tiles"] += len(result.skipped_tiles)
        self.stats["fetched_rows"] += result.fetched_rows


def exact_topk_memory_plan(vocab_size, dim, tile_rows, *, dtype_bytes=2,
                           meta_dtype_bytes=2):
    """Byte formula only; allocates nothing, runs no model."""
    for name, v in (("vocab_size", vocab_size), ("dim", dim),
                    ("tile_rows", tile_rows), ("dtype_bytes", dtype_bytes),
                    ("meta_dtype_bytes", meta_dtype_bytes)):
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise ExactTopkError(f"{name} must be a positive int")
    n_tiles = -(-vocab_size // tile_rows)
    return {
        "vocab_size": vocab_size, "dim": dim, "tile_rows": tile_rows,
        "n_tiles": n_tiles,
        "dense_fetch_bytes_per_token": vocab_size * dim * dtype_bytes,
        "one_tile_fetch_bytes": min(tile_rows, vocab_size) * dim
        * dtype_bytes,
        "metadata_bytes_total": n_tiles * (dim * meta_dtype_bytes + 8),
        "dense_logits_materialized_bytes": 0,
    }
