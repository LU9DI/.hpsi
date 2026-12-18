"""Hessian-aware sequential weight quantization (GPTQ-style), opt-in.

Gap this fills: every queued low-bit slice quantizes each weight
independently (round-to-nearest, RTN) or reshapes the problem before
RTN (AWQ channel scaling night37, SpQR outliers night35, LoftQ
low-rank+residual night38, double-quantized scales night31). None of
them uses the *correlation between input channels*: when activations
are correlated, the rounding error made in column ``i`` can be
compensated by adjusting the still-unquantized columns ``j > i``, so
the layer output ``W x`` -- the thing quality actually depends on --
moves far less than the weights do. That is the mechanism that lets
3-4 bit weights keep quality, i.e. more compression at equal quality
(the HPSI objective: smaller memory/GPU, AI working the same).

Method (OBS/GPTQ family, stdlib reference): with calibration Hessian
``H = E[x x^T]`` (from caller-supplied activations or directly),
columns are quantized left to right; after fixing column ``i`` the
error is pushed into the remaining columns through the Cholesky
factor ``U`` of ``H^-1`` (``U`` upper triangular):

    err_i = (w_i - q_i) / U[i][i]
    w_j  -= err_i * U[i][j]        for j > i, every row

This greedily minimises the calibration objective
``sum_rows delta^T H delta`` with ``delta = W - Q`` (expected squared
output error under the calibration distribution). Group scales are
static, computed from the original matrix (per row, per group,
symmetric), so the stored format is identical to plain RTN at the
same bits/group: same bytes, only the codes differ. ``encode_rtn``
produces the RTN baseline in the same format for honest A/B.

Honest limits, by construction: with ``H = I`` (uncorrelated,
equal-variance channels) ``U = I`` and this is *exactly* RTN -- no
gain. The gain lives entirely in calibration correlation, so shifted
held-out activations can erase or reverse it (benchmark negatives).
Encode is O(cols^3) for the inverse/Cholesky plus O(rows*cols^2)
error feedback in this Python reference; it is an offline encode-time
cost, capped fail-closed, and no latency claim is made. Runtime
``matvec`` dequantizes on the fly, ``dense_materialized = 0``.

Fail-closed, stdlib only, nothing imports this module by default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


class HessianQuantError(ValueError):
    """Raised on any invalid input or corrupted entry (fail-closed)."""


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


@dataclass(frozen=True)
class HessianEntry:
    rows: int
    cols: int
    bits: int
    group_size: int
    method: str  # "gptq" or "rtn"
    codes: tuple  # tuple[tuple[int, ...], ...] symmetric signed codes
    group_scales: tuple  # tuple[tuple[float, ...], ...] per row/group
    damp_used: float  # absolute damping added to diag(H); 0.0 for RTN
    dead_columns: int  # calibration diag(H) == 0 columns (GPTQ only)
    dense_materialized: int = 0


def _validate_matrix(matrix, name="matrix"):
    if not isinstance(matrix, (list, tuple)) or not matrix:
        raise HessianQuantError(f"{name} must be a non-empty list of rows")
    cols = None
    out = []
    for row in matrix:
        if not isinstance(row, (list, tuple)) or not row:
            raise HessianQuantError(f"{name} rows must be non-empty lists")
        if cols is None:
            cols = len(row)
        elif len(row) != cols:
            raise HessianQuantError(f"{name} is ragged")
        clean = []
        for v in row:
            if not _is_number(v) or not math.isfinite(v):
                raise HessianQuantError(f"{name} has non-finite/non-number")
            clean.append(float(v))
        out.append(clean)
    return out, len(out), cols


def _cholesky_lower(a):
    """Lower Cholesky factor; raises unless ``a`` is SPD."""
    n = len(a)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                if s <= 0.0 or not math.isfinite(s):
                    raise HessianQuantError("matrix is not positive definite")
                L[i][j] = math.sqrt(s)
            else:
                L[i][j] = s / L[j][j]
    return L


def _inverse_from_cholesky(L):
    """Inverse of A = L L^T via triangular solves against identity."""
    n = len(L)
    inv = [[0.0] * n for _ in range(n)]
    for col in range(n):
        y = [0.0] * n
        for i in range(n):
            rhs = 1.0 if i == col else 0.0
            y[i] = (rhs - sum(L[i][k] * y[k] for k in range(i))) / L[i][i]
        x = [0.0] * n
        for i in range(n - 1, -1, -1):
            x[i] = (y[i] - sum(L[k][i] * x[k] for k in range(i + 1, n))) / L[i][i]
        for i in range(n):
            inv[i][col] = x[i]
    # Symmetrize away float asymmetry.
    return [[0.5 * (inv[i][j] + inv[j][i]) for j in range(n)] for i in range(n)]


class HessianQuantizer:
    """Opt-in encoder/matvec. ``enabled=True`` (exactly) is required."""

    MAX_COLS = 512  # reference O(cols^3) encode cap, fail-closed

    def __init__(self, *, enabled=False, bits=4, group_size=64,
                 damp_ratio=0.01):
        if enabled is not True:
            raise HessianQuantError("opt-in required: enabled=True exactly")
        if not isinstance(bits, int) or isinstance(bits, bool) \
                or not 2 <= bits <= 8:
            raise HessianQuantError("bits must be an int in [2, 8]")
        if not isinstance(group_size, int) or isinstance(group_size, bool) \
                or not 8 <= group_size <= 512:
            raise HessianQuantError("group_size must be an int in [8, 512]")
        if not _is_number(damp_ratio) or not math.isfinite(damp_ratio) \
                or not 0.0 < damp_ratio <= 1.0:
            raise HessianQuantError("damp_ratio must be in (0, 1]")
        self.bits = bits
        self.group_size = group_size
        self.damp_ratio = float(damp_ratio)
        self.qmax = (1 << (bits - 1)) - 1

    # -- format helpers -------------------------------------------------
    def _group_scales(self, w, rows, cols):
        groups = (cols + self.group_size - 1) // self.group_size
        scales = []
        for r in range(rows):
            row_max = max(abs(v) for v in w[r])
            row_scales = []
            for g in range(groups):
                seg = w[r][g * self.group_size:(g + 1) * self.group_size]
                peak = max(abs(v) for v in seg)
                if peak == 0.0:
                    peak = row_max  # error feedback may push values here
                row_scales.append(peak / self.qmax if peak > 0 else 1.0)
            scales.append(row_scales)
        return scales

    def _quantize_value(self, v, scale):
        code = int(round(v / scale))
        return max(-self.qmax, min(self.qmax, code))

    def byte_plan(self, rows, cols):
        for v, name in ((rows, "rows"), (cols, "cols")):
            if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                raise HessianQuantError(f"{name} must be a positive int")
        groups = (cols + self.group_size - 1) // self.group_size
        code_bytes = (rows * cols * self.bits + 7) // 8
        scale_bytes = rows * groups * 2  # fp16 scales, modelled
        total = code_bytes + scale_bytes
        return {
            "rows": rows, "cols": cols, "bits": self.bits,
            "group_size": self.group_size,
            "code_bytes": code_bytes, "scale_bytes_fp16_modelled": scale_bytes,
            "total_bytes": total,
            "bits_per_weight": total * 8.0 / (rows * cols),
            "dense_materialized": 0, "downloaded_bytes": 0,
        }

    # -- calibration ----------------------------------------------------
    @staticmethod
    def hessian_from_activations(activations, cols):
        x, samples, width = _validate_matrix(activations, "activations")
        if width != cols:
            raise HessianQuantError("activations width != matrix cols")
        h = [[0.0] * cols for _ in range(cols)]
        for sample in x:
            for i in range(cols):
                xi = sample[i]
                if xi == 0.0:
                    continue
                hi = h[i]
                for j in range(i, cols):
                    hi[j] += xi * sample[j]
        for i in range(cols):
            for j in range(i, cols):
                h[i][j] /= samples
                h[j][i] = h[i][j]
        return h

    def _prepare_hessian(self, hessian, cols):
        h, rows, width = _validate_matrix(hessian, "hessian")
        if rows != cols or width != cols:
            raise HessianQuantError("hessian must be cols x cols")
        for i in range(cols):
            if h[i][i] < 0.0:
                raise HessianQuantError("hessian diag must be >= 0")
            for j in range(i + 1, cols):
                tol = 1e-9 * max(1.0, abs(h[i][j]), abs(h[j][i]))
                if abs(h[i][j] - h[j][i]) > tol:
                    raise HessianQuantError("hessian must be symmetric")
                avg = 0.5 * (h[i][j] + h[j][i])
                h[i][j] = h[j][i] = avg
        dead = sum(1 for i in range(cols) if h[i][i] == 0.0)
        mean_diag = sum(h[i][i] for i in range(cols)) / cols
        if mean_diag <= 0.0:
            raise HessianQuantError("hessian has no observed channel")
        damp = self.damp_ratio * mean_diag
        for i in range(cols):
            h[i][i] += damp
        return h, damp, dead

    # -- encode ---------------------------------------------------------
    def encode_rtn(self, matrix):
        """Round-to-nearest baseline, identical stored format."""
        w, rows, cols = _validate_matrix(matrix)
        scales = self._group_scales(w, rows, cols)
        codes = tuple(
            tuple(self._quantize_value(w[r][c], scales[r][c // self.group_size])
                  for c in range(cols))
            for r in range(rows))
        return HessianEntry(rows, cols, self.bits, self.group_size, "rtn",
                            codes, tuple(tuple(s) for s in scales), 0.0, 0)

    def encode(self, matrix, *, hessian=None, activations=None):
        """GPTQ-style sequential quantization with error feedback."""
        if (hessian is None) == (activations is None):
            raise HessianQuantError("pass exactly one of hessian/activations")
        w, rows, cols = _validate_matrix(matrix)
        if cols > self.MAX_COLS:
            raise HessianQuantError(
                f"cols>{self.MAX_COLS}: reference encode cap (fail-closed)")
        if activations is not None:
            hessian = self.hessian_from_activations(activations, cols)
        h, damp, dead = self._prepare_hessian(hessian, cols)
        scales = self._group_scales(w, rows, cols)
        # U = upper Cholesky factor of H^-1.
        hinv = _inverse_from_cholesky(_cholesky_lower(h))
        lower = _cholesky_lower(hinv)
        u = [[lower[j][i] for j in range(cols)] for i in range(cols)]

        work = [row[:] for row in w]  # encode-time working copy (caller's W)
        codes = [[0] * cols for _ in range(rows)]
        for i in range(cols):
            if u[i][i] == 0.0:
                raise HessianQuantError("singular Cholesky factor")
            for r in range(rows):
                scale = scales[r][i // self.group_size]
                code = self._quantize_value(work[r][i], scale)
                codes[r][i] = code
                err = (work[r][i] - code * scale) / u[i][i]
                if err != 0.0:
                    wr, ui = work[r], u[i]
                    for j in range(i + 1, cols):
                        wr[j] -= err * ui[j]
        return HessianEntry(rows, cols, self.bits, self.group_size, "gptq",
                            tuple(tuple(c) for c in codes),
                            tuple(tuple(s) for s in scales), damp, dead)

    # -- use ------------------------------------------------------------
    def _validate_entry(self, entry):
        if not isinstance(entry, HessianEntry):
            raise HessianQuantError("entry must be a HessianEntry")
        if entry.bits != self.bits or entry.group_size != self.group_size:
            raise HessianQuantError("entry config does not match quantizer")
        if entry.method not in ("gptq", "rtn"):
            raise HessianQuantError("unknown entry method")
        groups = (entry.cols + self.group_size - 1) // self.group_size
        if len(entry.codes) != entry.rows or len(entry.group_scales) != entry.rows:
            raise HessianQuantError("corrupted entry: row count")
        for r in range(entry.rows):
            if len(entry.codes[r]) != entry.cols \
                    or len(entry.group_scales[r]) != groups:
                raise HessianQuantError("corrupted entry: shape")
            for s in entry.group_scales[r]:
                if not _is_number(s) or not math.isfinite(s) or s <= 0:
                    raise HessianQuantError("corrupted entry: scale")
            for code in entry.codes[r]:
                if not isinstance(code, int) or isinstance(code, bool) \
                        or not -self.qmax <= code <= self.qmax:
                    raise HessianQuantError("corrupted entry: code out of range")

    def matvec(self, entry, x):
        self._validate_entry(entry)
        if not isinstance(x, (list, tuple)) or len(x) != entry.cols:
            raise HessianQuantError("x length != cols")
        for v in x:
            if not _is_number(v) or not math.isfinite(v):
                raise HessianQuantError("x has non-finite/non-number")
        out = []
        for r in range(entry.rows):
            total = 0.0
            codes, scales = entry.codes[r], entry.group_scales[r]
            for c in range(entry.cols):
                total += codes[c] * scales[c // self.group_size] * float(x[c])
            out.append(total)
        return out

    def calibration_objective(self, entry, matrix, hessian):
        """sum_rows delta^T H delta for delta = W - Q (exact, labelled)."""
        self._validate_entry(entry)
        w, rows, cols = _validate_matrix(matrix)
        if rows != entry.rows or cols != entry.cols:
            raise HessianQuantError("matrix shape != entry shape")
        h, hrows, hwidth = _validate_matrix(hessian, "hessian")
        if hrows != cols or hwidth != cols:
            raise HessianQuantError("hessian must be cols x cols")
        total = 0.0
        for r in range(rows):
            delta = [w[r][c] - entry.codes[r][c]
                     * entry.group_scales[r][c // self.group_size]
                     for c in range(cols)]
            for i in range(cols):
                if delta[i] == 0.0:
                    continue
                total += delta[i] * sum(h[i][j] * delta[j] for j in range(cols))
        return total
