"""Wanda-style activation-aware N:M structured pruning, opt-in.

Gap this fills: every queued compression slice keeps every weight and
shrinks its representation -- RTN/GPTQ (night43), AWQ (night37),
SmoothQuant W8A8 (night44), SpQR outliers (night35), LoftQ (night38),
double-quant scales (night31), LUT matvec (night42). None *removes*
weights. Structured N:M sparsity (keep N of each consecutive M along
the input dimension, classically 2:4) halves the stored weight count
in a pattern hardware can exploit, but pruning by weight magnitude
alone ignores that output error from dropping ``W_ij`` scales with
the activation magnitude on channel ``j``: error term is ``W_ij*x_j``.

Method (Wanda family, Sun et al. 2023; stdlib reference): score each
weight by ``|W_ij| * ||X_j||`` where ``||X_j||`` is the calibration
activation norm of input channel ``j``, keep the top-N scores in each
consecutive group of M, drop the rest to exact zero. Kept values are
stored as symmetric signed int codes (``bits`` configurable, per-row
scale); the kept-position pattern of each group is one combination
index of ``ceil(log2(C(M,N)))`` bits (3 bits for 2:4, vs 4 bits for
two raw 2-bit offsets). ``matvec`` walks groups and kept entries only;
no dense dequantized matrix is materialized
(``dense_materialized = 0``). Calibration norms are consumed at encode
time and are *not* stored in the entry.

Baselines in-module for honest A/B at matched bytes:
``encode_magnitude`` (same N:M + int codes, score ``|W_ij|`` only --
identical byte count) and ``encode_dense`` (no pruning, int codes at
a chosen bit width, e.g. dense int3 ~= 2:4+int4 bytes).

Honest limits, by construction: the score is only as good as the
calibration. With uniform activation norms Wanda degenerates exactly
to magnitude pruning (no gain, tested). If the heavy channels move
between calibration and deployment, Wanda keeps the wrong weights and
can be *worse* than magnitude (benchmark negative). Pruning is lossy
and irreversible -- unlike quantization error it zeroes whole terms,
and no fine-tuning/recovery is implemented. The 2:4 pattern's speed
benefit needs sparse tensor-core kernels; this Python reference is
not faster than dense and makes no latency, quality or perplexity
claim. Per-row scales are coarse (group scales are a follow-up).

Fail-closed, stdlib only, nothing imports this module by default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations

__all__ = ["WandaError", "WandaNMPruner", "PrunedEntry", "DenseEntry"]


class WandaError(ValueError):
    """Raised on any invalid input or corrupted entry (fail-closed)."""


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(v)


def _validate_matrix(matrix):
    if not isinstance(matrix, (list, tuple)) or not matrix:
        raise WandaError("matrix must be a non-empty list of rows")
    cols = None
    rows = []
    for row in matrix:
        if not isinstance(row, (list, tuple)) or not row:
            raise WandaError("each row must be a non-empty list")
        if cols is None:
            cols = len(row)
        elif len(row) != cols:
            raise WandaError("ragged matrix")
        if not all(_is_number(v) for v in row):
            raise WandaError("matrix entries must be finite numbers")
        rows.append([float(v) for v in row])
    return rows, len(rows), cols


def _validate_vector(vec, length, name, *, nonnegative=False):
    if not isinstance(vec, (list, tuple)) or len(vec) != length:
        raise WandaError(f"{name} must have length {length}")
    if not all(_is_number(v) for v in vec):
        raise WandaError(f"{name} entries must be finite numbers")
    out = [float(v) for v in vec]
    if nonnegative and any(v < 0 for v in out):
        raise WandaError(f"{name} entries must be >= 0")
    return out


@dataclass
class PrunedEntry:
    kind: str                 # "wanda" | "magnitude"
    rows: int
    cols: int
    n: int
    m: int
    bits: int
    combo_bits: int
    row_scales: list          # float per row
    combos: list              # per row: combination index per group
    codes: list               # per row: kept int codes, group order
    stats: dict = field(default_factory=dict)  # encode-time, not stored

    @property
    def stored_bytes(self) -> int:
        groups = self.rows * (self.cols // self.m)
        kept = groups * self.n
        payload_bits = kept * self.bits + groups * self.combo_bits
        return (payload_bits + 7) // 8 + 4 * self.rows  # fp32 row scales

    @property
    def bits_per_weight(self) -> float:
        return 8.0 * self.stored_bytes / (self.rows * self.cols)


@dataclass
class DenseEntry:
    kind: str                 # "dense"
    rows: int
    cols: int
    bits: int
    row_scales: list
    codes: list               # per row: int code per column
    stats: dict = field(default_factory=dict)

    @property
    def stored_bytes(self) -> int:
        return (self.rows * self.cols * self.bits + 7) // 8 + 4 * self.rows

    @property
    def bits_per_weight(self) -> float:
        return 8.0 * self.stored_bytes / (self.rows * self.cols)


class WandaNMPruner:
    """Opt-in strict: ``enabled=True`` exactly (``1`` does not serve)."""

    def __init__(self, *, enabled=False, n=2, m=4, bits=4):
        if enabled is not True:
            raise WandaError("opt-in required: enabled=True exactly")
        for name, v in (("n", n), ("m", m), ("bits", bits)):
            if not isinstance(v, int) or isinstance(v, bool):
                raise WandaError(f"{name} must be an int")
        if not (1 <= n < m <= 16):
            raise WandaError("need 1 <= n < m <= 16")
        if not (2 <= bits <= 8):
            raise WandaError("bits must be in 2..8")
        self.n, self.m, self.bits = n, m, bits
        self._combos = list(combinations(range(m), n))
        self.combo_bits = max(1, math.ceil(math.log2(len(self._combos))))
        self.dense_materialized = 0

    # -- encode ------------------------------------------------------
    def _encode_pruned(self, matrix, norms, kind):
        rows, r, c = _validate_matrix(matrix)
        if c % self.m:
            raise WandaError(f"cols ({c}) must be a multiple of m ({self.m})")
        if norms is None:
            norms = [1.0] * c
        else:
            norms = _validate_vector(norms, c, "act_norms", nonnegative=True)
        qmax = (1 << (self.bits - 1)) - 1
        all_combos, all_codes, scales = [], [], []
        pruned_energy = kept_energy = 0.0
        for row in rows:
            kept_pos = []
            row_combos = []
            for g in range(0, c, self.m):
                scores = [abs(row[g + j]) * norms[g + j]
                          for j in range(self.m)]
                # top-n, ties broken by lower offset (deterministic)
                order = sorted(range(self.m),
                               key=lambda j: (-scores[j], j))[:self.n]
                keep = tuple(sorted(order))
                row_combos.append(self._combos.index(keep))
                kept_pos.extend(g + j for j in keep)
                for j in range(self.m):
                    e = (row[g + j] * norms[g + j]) ** 2
                    if j in keep:
                        kept_energy += e
                    else:
                        pruned_energy += e
            absmax = max((abs(row[j]) for j in kept_pos), default=0.0)
            scale = absmax / qmax if absmax > 0 else 1.0
            scales.append(scale)
            all_combos.append(row_combos)
            all_codes.append([max(-qmax - 1, min(qmax, round(row[j] / scale)))
                              for j in kept_pos])
        total = pruned_energy + kept_energy
        return PrunedEntry(
            kind=kind, rows=r, cols=c, n=self.n, m=self.m, bits=self.bits,
            combo_bits=self.combo_bits, row_scales=scales,
            combos=all_combos, codes=all_codes,
            stats={"pruned_score_energy_fraction":
                   pruned_energy / total if total > 0 else 0.0,
                   "kept_fraction": self.n / self.m})

    def encode(self, matrix, act_norms):
        """Wanda encode; ``act_norms`` (calibration ||X_j||) required."""
        if act_norms is None:
            raise WandaError("act_norms required (use encode_magnitude "
                             "for the calibration-free baseline)")
        return self._encode_pruned(matrix, act_norms, "wanda")

    def encode_magnitude(self, matrix):
        """Baseline: identical format/bytes, score = |W| only."""
        return self._encode_pruned(matrix, None, "magnitude")

    def encode_dense(self, matrix, *, bits=None):
        """Baseline: no pruning, symmetric int codes per row."""
        rows, r, c = _validate_matrix(matrix)
        b = self.bits if bits is None else bits
        if not isinstance(b, int) or isinstance(b, bool) or not (2 <= b <= 8):
            raise WandaError("bits must be an int in 2..8")
        qmax = (1 << (b - 1)) - 1
        scales, all_codes = [], []
        for row in rows:
            absmax = max(abs(v) for v in row)
            scale = absmax / qmax if absmax > 0 else 1.0
            scales.append(scale)
            all_codes.append([max(-qmax - 1, min(qmax, round(v / scale)))
                              for v in row])
        return DenseEntry(kind="dense", rows=r, cols=c, bits=b,
                          row_scales=scales, codes=all_codes)

    # -- decode / matvec ---------------------------------------------
    def _check_pruned(self, e):
        if not isinstance(e, PrunedEntry) or e.kind not in ("wanda", "magnitude"):
            raise WandaError("not a pruned entry")
        if (e.n, e.m, e.bits) != (self.n, self.m, self.bits):
            raise WandaError("entry n/m/bits mismatch this pruner")
        groups = e.cols // e.m if e.m else 0
        if e.rows < 1 or e.cols < 1 or e.cols % e.m \
                or len(e.row_scales) != e.rows \
                or len(e.combos) != e.rows or len(e.codes) != e.rows:
            raise WandaError("corrupted entry shape")
        qmax = (1 << (e.bits - 1)) - 1
        for i in range(e.rows):
            if not _is_number(e.row_scales[i]) or e.row_scales[i] <= 0:
                raise WandaError("corrupted row scale")
            if len(e.combos[i]) != groups \
                    or len(e.codes[i]) != groups * e.n:
                raise WandaError("corrupted entry row length")
            if any(not isinstance(k, int) or isinstance(k, bool)
                   or not (0 <= k < len(self._combos)) for k in e.combos[i]):
                raise WandaError("corrupted combination index")
            if any(not isinstance(k, int) or isinstance(k, bool)
                   or not (-qmax - 1 <= k <= qmax) for k in e.codes[i]):
                raise WandaError("corrupted code out of range")

    def _check_dense(self, e):
        if not isinstance(e, DenseEntry) or e.kind != "dense":
            raise WandaError("not a dense entry")
        if e.rows < 1 or e.cols < 1 or not (2 <= e.bits <= 8) \
                or len(e.row_scales) != e.rows or len(e.codes) != e.rows:
            raise WandaError("corrupted entry shape")
        qmax = (1 << (e.bits - 1)) - 1
        for i in range(e.rows):
            if not _is_number(e.row_scales[i]) or e.row_scales[i] <= 0:
                raise WandaError("corrupted row scale")
            if len(e.codes[i]) != e.cols or any(
                    not isinstance(k, int) or isinstance(k, bool)
                    or not (-qmax - 1 <= k <= qmax) for k in e.codes[i]):
                raise WandaError("corrupted dense row")

    def kept_positions(self, entry, row):
        self._check_pruned(entry)
        if not isinstance(row, int) or isinstance(row, bool) \
                or not (0 <= row < entry.rows):
            raise WandaError("row out of range")
        pos = []
        for g, combo_idx in enumerate(entry.combos[row]):
            pos.extend(g * entry.m + j for j in self._combos[combo_idx])
        return pos

    def matvec(self, entry, x):
        """y = W_hat @ x walking kept entries only (dense = 0)."""
        if isinstance(entry, PrunedEntry):
            self._check_pruned(entry)
            x = _validate_vector(x, entry.cols, "x")
            out = []
            for i in range(entry.rows):
                acc, k = 0.0, 0
                for g, combo_idx in enumerate(entry.combos[i]):
                    for j in self._combos[combo_idx]:
                        acc += entry.codes[i][k] * x[g * entry.m + j]
                        k += 1
                out.append(entry.row_scales[i] * acc)
            return out
        if isinstance(entry, DenseEntry):
            self._check_dense(entry)
            x = _validate_vector(x, entry.cols, "x")
            return [entry.row_scales[i] * sum(
                        code * xj for code, xj in zip(entry.codes[i], x))
                    for i in range(entry.rows)]
        raise WandaError("unknown entry type")
