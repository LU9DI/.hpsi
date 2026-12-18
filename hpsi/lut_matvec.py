"""Opt-in LUT (lookup-table) matvec over bit-plane weight codes.

Gap this fills: every queued/merged slice still *dequantizes* each
weight (code -> float) and multiplies it by the activation, per token.
That is exactly what HPSI wants to avoid ("access the memory without
decompressing it").  This slice never reconstructs a weight and never
multiplies by one:

* Weights are stored as unsigned ``bits``-wide codes per row-group
  (symmetric grid, ``w ~= scale * (code - offset)``), rearranged into
  bit-planes: for a group of ``g`` input columns and bit ``k``,
  ``mask[row][group][k]`` has bit ``p`` set iff column ``p`` of the
  group has bit ``k`` set in its code.  Same bit count as the codes.
* Per token, one activation table is built per group:
  ``table_g[mask] = sum of x[group_start + p] for p in mask``
  (``2**g`` entries, shared by *all* rows).
* The matvec is then pure table lookup + addition::

      y_r = sum_g scale_rg * (sum_k 2**k * table_g[mask_rgk]
                              - offset * sum(x_g))

  Algebraically identical to the dequantized matvec (only floating
  summation order differs); there is no per-weight multiply and no
  dense weight materialization (``dense_materialized = 0``).

Trade-off (honest): lookups are ``rows * groups * bits`` versus
``rows * cols`` multiplies, so the win needs ``bits < group_size``
and enough rows to amortize building ``groups * 2**g`` table entries
per token.  Small matrices / wide codes lose; ``ops_plan`` reports
both sides so the caller can decide.  This is a stdlib reference
implementation: operation counts are exact, wall-clock in Python is
NOT a latency claim (a real kernel would vectorize the lookups).

Opt-in and fail-closed: construction raises unless ``enabled is
True`` (``1`` does not count); invalid shapes, codes, scales or
activations raise :class:`LutMatvecError` with no partial result.
Nothing imports this module yet; defaults elsewhere are unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["LutMatvec", "LutMatvecError", "EncodedLutWeights"]


class LutMatvecError(ValueError):
    """Raised on any invalid input; no partial result is produced."""


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_finite_number(v) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v))


@dataclass(frozen=True)
class EncodedLutWeights:
    """Bit-plane masks + per-row-group scales.  No dense weights."""

    rows: int
    cols: int
    bits: int
    group_size: int
    # scales[row][scale_group_index]  (decoupled from the LUT group:
    # a scale per 8 weights would cost 2 extra bits/weight)
    scales: tuple
    # masks[row][group][bit] -> int with group_size bits
    masks: tuple
    scale_group: int = 64
    dense_materialized: int = 0


class LutMatvec:
    """Encode a matrix once; run lookup-only matvecs per token."""

    def __init__(self, enabled=False, bits=4, group_size=8,
                 scale_group=64):
        if enabled is not True:
            raise LutMatvecError("LutMatvec is opt-in: pass enabled=True")
        if not _is_int(bits) or not 1 <= bits <= 8:
            raise LutMatvecError("bits must be an int in [1, 8]")
        if not _is_int(group_size) or not 2 <= group_size <= 16:
            raise LutMatvecError("group_size must be an int in [2, 16]")
        if (not _is_int(scale_group) or scale_group < group_size
                or scale_group % group_size != 0):
            raise LutMatvecError(
                "scale_group must be a multiple of group_size")
        self.bits = bits
        self.group_size = group_size
        self.scale_group = scale_group
        self.levels = 1 << bits
        self.offset = (self.levels - 1) / 2.0

    # -- encode -----------------------------------------------------
    def encode(self, matrix) -> EncodedLutWeights:
        if not isinstance(matrix, (list, tuple)) or not matrix:
            raise LutMatvecError("matrix must be a non-empty list of rows")
        cols = None
        for row in matrix:
            if not isinstance(row, (list, tuple)) or not row:
                raise LutMatvecError("each row must be a non-empty sequence")
            if cols is None:
                cols = len(row)
            elif len(row) != cols:
                raise LutMatvecError("matrix is ragged")
            for v in row:
                if not _is_finite_number(v):
                    raise LutMatvecError("weights must be finite numbers")
        g = self.group_size
        groups = (cols + g - 1) // g
        scale_groups = (cols + self.scale_group - 1) // self.scale_group
        all_scales, all_masks = [], []
        for row in matrix:
            row_scales = []
            for si in range(scale_groups):
                chunk = row[si * self.scale_group:(si + 1) * self.scale_group]
                peak = max(abs(float(v)) for v in chunk)
                row_scales.append(peak / self.offset if peak > 0 else 1.0)
            row_masks = []
            for gi in range(groups):
                chunk = row[gi * g:(gi + 1) * g]
                scale = row_scales[(gi * g) // self.scale_group]
                codes = []
                for v in chunk:
                    code = int(round(float(v) / scale + self.offset))
                    codes.append(min(self.levels - 1, max(0, code)))
                masks = []
                for k in range(self.bits):
                    mask = 0
                    for p, code in enumerate(codes):
                        if (code >> k) & 1:
                            mask |= 1 << p
                    masks.append(mask)
                row_masks.append(tuple(masks))
            all_scales.append(tuple(row_scales))
            all_masks.append(tuple(row_masks))
        return EncodedLutWeights(
            rows=len(matrix), cols=cols, bits=self.bits,
            group_size=g, scale_group=self.scale_group,
            scales=tuple(all_scales),
            masks=tuple(all_masks))

    # -- validation of a (possibly hand-built / corrupted) encoding --
    def _validate(self, enc) -> None:
        if not isinstance(enc, EncodedLutWeights):
            raise LutMatvecError("expected EncodedLutWeights")
        if (enc.bits != self.bits or enc.group_size != self.group_size
                or enc.scale_group != self.scale_group):
            raise LutMatvecError("encoding bits/group_size mismatch")
        if not _is_int(enc.rows) or enc.rows <= 0:
            raise LutMatvecError("rows must be a positive int")
        if not _is_int(enc.cols) or enc.cols <= 0:
            raise LutMatvecError("cols must be a positive int")
        groups = (enc.cols + enc.group_size - 1) // enc.group_size
        scale_groups = (enc.cols + enc.scale_group - 1) // enc.scale_group
        if len(enc.scales) != enc.rows or len(enc.masks) != enc.rows:
            raise LutMatvecError("encoding row count mismatch")
        for r in range(enc.rows):
            if (len(enc.scales[r]) != scale_groups
                    or len(enc.masks[r]) != groups):
                raise LutMatvecError("encoding group count mismatch")
            for scale in enc.scales[r]:
                if not _is_finite_number(scale) or scale <= 0:
                    raise LutMatvecError("scale must be finite and > 0")
            for gi in range(groups):
                width = min(enc.group_size, enc.cols - gi * enc.group_size)
                if len(enc.masks[r][gi]) != enc.bits:
                    raise LutMatvecError("mask bit-plane count mismatch")
                for mask in enc.masks[r][gi]:
                    if not _is_int(mask) or not 0 <= mask < (1 << width):
                        raise LutMatvecError("mask out of range for group")

    # -- matvec: lookups + adds only, no weight multiply -------------
    def matvec(self, enc, x):
        self._validate(enc)
        if not isinstance(x, (list, tuple)) or len(x) != enc.cols:
            raise LutMatvecError("x length must equal cols")
        for v in x:
            if not _is_finite_number(v):
                raise LutMatvecError("activations must be finite numbers")
        g = enc.group_size
        groups = (enc.cols + g - 1) // g
        tables, group_sums = [], []
        for gi in range(groups):
            chunk = [float(v) for v in x[gi * g:(gi + 1) * g]]
            width = len(chunk)
            table = [0.0] * (1 << width)
            for mask in range(1, 1 << width):
                low = mask & (-mask)
                p = low.bit_length() - 1
                table[mask] = table[mask ^ low] + chunk[p]
            tables.append(table)
            group_sums.append(table[(1 << width) - 1])
        out = []
        for r in range(enc.rows):
            total = 0.0
            for gi in range(groups):
                acc = -self.offset * group_sums[gi]
                table = tables[gi]
                for k, mask in enumerate(enc.masks[r][gi]):
                    acc += (1 << k) * table[mask]
                total += enc.scales[r][(gi * g) // enc.scale_group] * acc
            if not math.isfinite(total):
                raise LutMatvecError("matvec overflowed to non-finite")
            out.append(total)
        return out

    # -- accounting ---------------------------------------------------
    def ops_plan(self, rows, cols):
        """Exact operation counts: LUT path vs dequantize+multiply."""
        if not _is_int(rows) or rows <= 0 or not _is_int(cols) or cols <= 0:
            raise LutMatvecError("rows/cols must be positive ints")
        g = self.group_size
        groups = (cols + g - 1) // g
        last_width = cols - (groups - 1) * g
        table_entries = (groups - 1) * (1 << g) + (1 << last_width)
        lookups = rows * groups * self.bits
        return {
            "rows": rows, "cols": cols, "bits": self.bits,
            "group_size": g, "groups": groups,
            "direct_weight_multiplies": rows * cols,
            "lut_lookups": lookups,
            "lut_table_entries_per_token": table_entries,
            "lut_total_ops": lookups + table_entries,
            "ops_ratio_vs_direct": (lookups + table_entries) / (rows * cols),
            "weight_multiplies_in_lut_path": 0,
            "dense_materialized": 0,
        }

    def byte_plan(self, rows, cols):
        """Stored bytes (formula): packed masks = codes, fp16 scales."""
        if not _is_int(rows) or rows <= 0 or not _is_int(cols) or cols <= 0:
            raise LutMatvecError("rows/cols must be positive ints")
        groups = (cols + self.group_size - 1) // self.group_size
        scale_groups = (cols + self.scale_group - 1) // self.scale_group
        mask_bytes = (rows * cols * self.bits + 7) // 8
        scale_bytes = rows * scale_groups * 2  # fp16 modeled
        header = 16
        return {
            "mask_bytes": mask_bytes, "scale_bytes_fp16": scale_bytes,
            "header_bytes": header,
            "total_bytes": mask_bytes + scale_bytes + header,
            "bits_per_weight": (mask_bytes + scale_bytes + header) * 8
                               / (rows * cols),
            "lut_runtime_bytes_fp32": groups * (1 << self.group_size) * 4,
            "downloaded_bytes": 0,
        }
