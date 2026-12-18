"""Opt-in streaming LoRA delta: y += (alpha/rank) * B @ (A @ x), tile by tile.

The base weight stays compressed/streamed by the existing HPSI path; this
module adds a low-rank adapter WITHOUT ever materializing the dense merged
weight or dense delta [out_dim, in_dim] (dense_delta_materialized = 0).
A-tiles are [rank, tile_width] column blocks of A, B-tiles are
[tile_height, rank] row blocks of B; both may arrive in any order/size but
coverage of [0, in_dim) / [0, out_dim) must be exact. Fail-closed: any
gap, overlap, overrun, non-finite/bool value or shape error raises
LoRAStreamError and no partial result is returned. Stdlib only.
Nothing imports this yet; defaults elsewhere are unchanged.
"""
import math

__all__ = ["LoRAStreamError", "LoRAStream", "lora_memory_plan"]


class LoRAStreamError(ValueError):
    pass


def _pos_int(name, v):
    if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
        raise LoRAStreamError(f"{name} must be a positive int, got {v!r}")
    return v


def _finite(name, v):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise LoRAStreamError(f"{name} must be a finite number, got {v!r}")
    return float(v)


def lora_memory_plan(in_dim, out_dim, rank, bytes_per_elem=4):
    """Exact byte accounting (formula only, allocates nothing)."""
    _pos_int("in_dim", in_dim); _pos_int("out_dim", out_dim)
    _pos_int("rank", rank); _pos_int("bytes_per_elem", bytes_per_elem)
    if rank > min(in_dim, out_dim):
        raise LoRAStreamError("rank must be <= min(in_dim, out_dim)")
    dense = in_dim * out_dim * bytes_per_elem
    adapter = rank * (in_dim + out_dim) * bytes_per_elem
    return {
        "dense_delta_bytes": dense,
        "adapter_bytes": adapter,
        "ratio_dense_over_adapter": dense / adapter,
        "hidden_state_bytes": rank * bytes_per_elem,
        "dense_delta_materialized": 0,
    }


class LoRAStream:
    """Streaming exact LoRA delta application (opt-in)."""

    def __init__(self, in_dim, out_dim, rank, alpha=None, enabled=False):
        if enabled is not True:
            raise LoRAStreamError("LoRAStream is opt-in: pass enabled=True")
        self.in_dim = _pos_int("in_dim", in_dim)
        self.out_dim = _pos_int("out_dim", out_dim)
        self.rank = _pos_int("rank", rank)
        if self.rank > min(self.in_dim, self.out_dim):
            raise LoRAStreamError("rank must be <= min(in_dim, out_dim)")
        self.alpha = float(self.rank) if alpha is None else _finite("alpha", alpha)
        if self.alpha == 0.0:
            raise LoRAStreamError("alpha must be non-zero")
        self.scale = self.alpha / self.rank
        self.stats = {"a_tiles": 0, "b_tiles": 0, "peak_tile_elems": 0,
                      "dense_delta_materialized": 0, "applies": 0}

    def _check_tile(self, start, rows, n_rows, dim, label):
        if isinstance(start, bool) or not isinstance(start, int) or start < 0:
            raise LoRAStreamError(f"{label} tile start invalid: {start!r}")
        if not isinstance(rows, (list, tuple)) or len(rows) != n_rows:
            raise LoRAStreamError(f"{label} tile must have {n_rows} rows")
        width = None
        clean = []
        for row in rows:
            if not isinstance(row, (list, tuple)) or not row:
                raise LoRAStreamError(f"{label} tile row must be a non-empty sequence")
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise LoRAStreamError(f"{label} tile is ragged")
            clean.append([_finite(f"{label} value", v) for v in row])
        span = width if label == "A" else n_rows
        if start + span > dim:
            raise LoRAStreamError(f"{label} tile overruns dim {dim}")
        self.stats["peak_tile_elems"] = max(
            self.stats["peak_tile_elems"], n_rows * width)
        return start, span, clean

    @staticmethod
    def _claim(covered, start, span, label):
        for i in range(start, start + span):
            if covered[i]:
                raise LoRAStreamError(f"{label} tile overlap at {i}")
            covered[i] = 1

    def apply(self, x, a_tiles, b_tiles):
        """Return delta y (list, out_dim). a_tiles/b_tiles: iterables of
        (start, rows). Consumed once each; exact coverage required."""
        if not isinstance(x, (list, tuple)) or len(x) != self.in_dim:
            raise LoRAStreamError(f"x must have length {self.in_dim}")
        xv = [_finite("x value", v) for v in x]

        # Phase A: h = A @ x, accumulated per rank row with fsum terms.
        terms = [[] for _ in range(self.rank)]
        covered = bytearray(self.in_dim)
        n_a = 0
        for tile in a_tiles:
            if not isinstance(tile, (list, tuple)) or len(tile) != 2:
                raise LoRAStreamError("A tile must be (start, rows)")
            start, span, rows = self._check_tile(tile[0], tile[1], self.rank,
                                                 self.in_dim, "A")
            self._claim(covered, start, span, "A")
            for r in range(self.rank):
                terms[r].extend(rows[r][j] * xv[start + j] for j in range(span))
            n_a += 1
        if not all(covered):
            raise LoRAStreamError("A tiles do not cover [0, in_dim) exactly")
        h = [math.fsum(t) for t in terms]

        # Phase B: delta = scale * B @ h, filled per output row block.
        delta = [None] * self.out_dim
        covered = bytearray(self.out_dim)
        n_b = 0
        for tile in b_tiles:
            if not isinstance(tile, (list, tuple)) or len(tile) != 2:
                raise LoRAStreamError("B tile must be (start, rows)")
            rows_in = tile[1]
            if not isinstance(rows_in, (list, tuple)) or not rows_in:
                raise LoRAStreamError("B tile must have >=1 row")
            start, span, rows = self._check_tile(tile[0], rows_in,
                                                 len(rows_in), self.out_dim, "B")
            if any(len(r) != self.rank for r in rows):
                raise LoRAStreamError("B tile rows must have length rank")
            self._claim(covered, start, span, "B")
            for i, row in enumerate(rows):
                delta[start + i] = self.scale * math.fsum(
                    row[r] * h[r] for r in range(self.rank))
            n_b += 1
        if not all(covered) or any(v is None for v in delta):
            raise LoRAStreamError("B tiles do not cover [0, out_dim) exactly")
        self.stats["a_tiles"] += n_a
        self.stats["b_tiles"] += n_b
        self.stats["applies"] += 1
        return delta
