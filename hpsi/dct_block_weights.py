"""Opt-in DCT-II block transform coding of weight rows (shadow, stdlib).

Idea: split each weight row into blocks of ``block`` columns, apply the
orthonormal DCT-II to each block, keep only the first ``keep`` (lowest
frequency) coefficients, quantize those to int8 with one fp16-accounted
scale per block, and discard the rest.  Because the DCT is orthonormal,
Parseval holds exactly: the squared reconstruction error of a block is
the energy of the discarded coefficients plus the quantization error of
the kept ones -- an exact residual certificate at encode time.

Matvec never materializes the dense reconstructed matrix: for each
activation block ``x_b`` its DCT ``X_b`` is computed once and the row
output accumulates ``sum_j c_hat[j] * X_b[j]`` over kept ``j`` only,
which equals ``w_hat . x`` for the reconstructed row ``w_hat``.

This only helps when weight rows are smooth/correlated along columns
(energy concentrated at low frequencies).  For iid weights the energy
is spread uniformly over frequencies and discarding coefficients is
pure loss -- measured honestly in the benchmark.  No claim about real
model weights, quality, perplexity or latency.

Strict opt-in (``enabled=True`` exactly; ``1`` rejected), fail-closed:
any invalid input raises :class:`DctBlockError` with no partial result.
Nothing imports this module by default; default behaviour is unchanged.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct

__all__ = ["DctBlockError", "DctBlockWeights", "dct_matrix", "HEADER_BYTES"]

HEADER_BYTES = 16  # fixed accounting header in stored_bytes()
_MAX_ROWS = 4096
_MAX_COLS = 16384
_ALLOWED_BLOCKS = (4, 8, 16, 32, 64)


class DctBlockError(ValueError):
    """Raised for any invalid input or tampered entry (fail-closed)."""


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise DctBlockError("opt-in required: enabled=True exactly")


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def dct_matrix(block: int) -> list[list[float]]:
    """Orthonormal DCT-II matrix C with C[k][n] for frequency k, sample n."""
    if isinstance(block, bool) or not isinstance(block, int) or block not in _ALLOWED_BLOCKS:
        raise DctBlockError(f"block must be one of {_ALLOWED_BLOCKS}")
    scale = math.sqrt(2.0 / block)
    return [
        [
            scale * (1.0 / math.sqrt(2.0) if k == 0 else 1.0)
            * math.cos(math.pi * k * (2 * n + 1) / (2 * block))
            for n in range(block)
        ]
        for k in range(block)
    ]


def _fp16(v: float) -> float:
    """Round to IEEE-754 binary16 so encode/decode agree with the entry."""
    return struct.unpack("<e", struct.pack("<e", v))[0]


class DctBlockWeights:
    """DCT block-coded weight matrix (rows x cols), shadow reference."""

    __slots__ = ("_rows", "_cols", "_block", "_keep", "_codes", "_scales",
                 "_residual_norms")

    def __init__(self, rows, cols, block, keep, codes, scales, residual_norms):
        self._rows, self._cols, self._block, self._keep = rows, cols, block, keep
        self._codes, self._scales = codes, scales
        self._residual_norms = residual_norms

    # -- construction -------------------------------------------------
    @classmethod
    def encode(cls, matrix, *, block=16, keep=4, enabled=False):
        _require_enabled(enabled)
        if isinstance(block, bool) or not isinstance(block, int) or block not in _ALLOWED_BLOCKS:
            raise DctBlockError(f"block must be one of {_ALLOWED_BLOCKS}")
        if isinstance(keep, bool) or not isinstance(keep, int) or not (1 <= keep <= block):
            raise DctBlockError("keep must be an int in [1, block]")
        if not isinstance(matrix, (list, tuple)) or not (1 <= len(matrix) <= _MAX_ROWS):
            raise DctBlockError("matrix must be a non-empty list of rows")
        cols = None
        for row in matrix:
            if not isinstance(row, (list, tuple)) or len(row) == 0:
                raise DctBlockError("each row must be a non-empty list")
            if cols is None:
                cols = len(row)
                if cols > _MAX_COLS or cols % block != 0:
                    raise DctBlockError("cols must be <= 16384 and divisible by block")
            elif len(row) != cols:
                raise DctBlockError("ragged matrix")
            if not all(_is_number(v) for v in row):
                raise DctBlockError("weights must be finite non-bool numbers")
        rows = len(matrix)
        nblocks = cols // block
        C = dct_matrix(block)
        codes: list[list[list[int]]] = []
        scales: list[list[float]] = []
        residual_norms: list[float] = []
        for row in matrix:
            row_codes, row_scales, resid2 = [], [], 0.0
            for b in range(nblocks):
                seg = row[b * block:(b + 1) * block]
                coeffs = [sum(C[k][n] * seg[n] for n in range(block))
                          for k in range(block)]
                kept = coeffs[:keep]
                peak = max((abs(c) for c in kept), default=0.0)
                scale = _fp16(peak / 127.0) if peak > 0 else 0.0
                if peak > 0 and (scale == 0.0 or not math.isfinite(scale)):
                    raise DctBlockError("scale under/overflow in fp16")
                blk_codes = []
                for c in kept:
                    q = 0 if scale == 0.0 else max(-127, min(127, round(c / scale)))
                    blk_codes.append(q)
                    resid2 += (c - q * scale) ** 2
                resid2 += sum(c * c for c in coeffs[keep:])  # Parseval-exact
                row_codes.append(blk_codes)
                row_scales.append(scale)
            codes.append(row_codes)
            scales.append(row_scales)
            residual_norms.append(math.sqrt(resid2))
        return cls(rows, cols, block, keep, codes, scales, residual_norms)

    # -- properties / accounting --------------------------------------
    @property
    def shape(self):
        return (self._rows, self._cols)

    @property
    def block(self):
        return self._block

    @property
    def keep(self):
        return self._keep

    @property
    def residual_norms(self):
        """Exact ||w - w_hat|| per row at encode time (None after load).

        Not stored in the entry (storing it would cost bytes); it is a
        certificate the encoder can check/report, not payload.
        """
        return None if self._residual_norms is None else list(self._residual_norms)

    def stored_bytes(self) -> int:
        nblocks = self._cols // self._block
        codes = self._rows * nblocks * self._keep          # int8 each
        scales = self._rows * nblocks * 2                  # fp16 each
        return HEADER_BYTES + codes + scales

    def bits_per_weight(self) -> float:
        return 8.0 * self.stored_bytes() / (self._rows * self._cols)

    def error_bound(self, row: int, x_norm: float) -> float:
        """|(w-w_hat).x| <= ||w-w_hat|| * ||x|| (Cauchy-Schwarz)."""
        if self._residual_norms is None:
            raise DctBlockError("residual certificate not stored in entry")
        if isinstance(row, bool) or not isinstance(row, int) or not (0 <= row < self._rows):
            raise DctBlockError("row out of range")
        if not _is_number(x_norm) or x_norm < 0:
            raise DctBlockError("x_norm must be a finite non-negative number")
        return self._residual_norms[row] * float(x_norm)

    # -- decode / matvec ----------------------------------------------
    def reconstruct_row(self, row: int) -> list[float]:
        if isinstance(row, bool) or not isinstance(row, int) or not (0 <= row < self._rows):
            raise DctBlockError("row out of range")
        C, block, keep = dct_matrix(self._block), self._block, self._keep
        out: list[float] = []
        for b, blk_codes in enumerate(self._codes[row]):
            scale = self._scales[row][b]
            coeffs = [q * scale for q in blk_codes] + [0.0] * (block - keep)
            out.extend(sum(C[k][n] * coeffs[k] for k in range(block))
                       for n in range(block))
        return out

    def matvec(self, x) -> list[float]:
        """y = W_hat x via kept coefficients only; W_hat never built."""
        if not isinstance(x, (list, tuple)) or len(x) != self._cols:
            raise DctBlockError("x length must equal cols")
        if not all(_is_number(v) for v in x):
            raise DctBlockError("x must be finite non-bool numbers")
        C, block, keep = dct_matrix(self._block), self._block, self._keep
        nblocks = self._cols // block
        # DCT of each activation block, kept frequencies only.
        x_coeffs = []
        for b in range(nblocks):
            seg = x[b * block:(b + 1) * block]
            x_coeffs.append([sum(C[k][n] * seg[n] for n in range(block))
                             for k in range(keep)])
        y = []
        for r in range(self._rows):
            total = 0.0
            for b in range(nblocks):
                scale = self._scales[r][b]
                if scale == 0.0:
                    continue
                total += scale * sum(q * xc for q, xc
                                     in zip(self._codes[r][b], x_coeffs[b]))
            y.append(total)
        return y

    # -- serialization --------------------------------------------------
    def _payload(self) -> bytes:
        flat_codes = bytes((q + 127) for row in self._codes
                           for blk in row for q in blk)
        flat_scales = b"".join(struct.pack("<e", s)
                                for row in self._scales for s in row)
        return flat_codes + flat_scales

    def to_entry(self) -> dict:
        return {
            "kind": "hpsi_dct_block_weights",
            "version": 1,
            "shadow": True,
            "downloaded_bytes": 0,
            "rows": self._rows, "cols": self._cols,
            "block": self._block, "keep": self._keep,
            "codes": [[list(blk) for blk in row] for row in self._codes],
            "scales": [list(row) for row in self._scales],
            "checksum": hashlib.sha256(self._payload()).hexdigest(),
        }

    @classmethod
    def from_entry(cls, entry, *, enabled=False):
        _require_enabled(enabled)
        if not isinstance(entry, dict):
            raise DctBlockError("entry must be a dict")
        if entry.get("kind") != "hpsi_dct_block_weights" or entry.get("version") != 1:
            raise DctBlockError("unknown kind/version")
        if entry.get("shadow") is not True or entry.get("downloaded_bytes") != 0:
            raise DctBlockError("shadow/downloaded_bytes mismatch")
        rows, cols = entry.get("rows"), entry.get("cols")
        block, keep = entry.get("block"), entry.get("keep")
        for v in (rows, cols, block, keep):
            if isinstance(v, bool) or not isinstance(v, int):
                raise DctBlockError("shape fields must be ints")
        if not (1 <= rows <= _MAX_ROWS and 1 <= cols <= _MAX_COLS):
            raise DctBlockError("shape out of range")
        if block not in _ALLOWED_BLOCKS or cols % block != 0 or not (1 <= keep <= block):
            raise DctBlockError("block/keep invalid")
        nblocks = cols // block
        codes, scales = entry.get("codes"), entry.get("scales")
        if not isinstance(codes, list) or len(codes) != rows:
            raise DctBlockError("codes shape mismatch")
        if not isinstance(scales, list) or len(scales) != rows:
            raise DctBlockError("scales shape mismatch")
        for r in range(rows):
            if not isinstance(codes[r], list) or len(codes[r]) != nblocks:
                raise DctBlockError("codes shape mismatch")
            if not isinstance(scales[r], list) or len(scales[r]) != nblocks:
                raise DctBlockError("scales shape mismatch")
            for b in range(nblocks):
                blk = codes[r][b]
                if not isinstance(blk, list) or len(blk) != keep:
                    raise DctBlockError("codes shape mismatch")
                if any(isinstance(q, bool) or not isinstance(q, int)
                       or not (-127 <= q <= 127) for q in blk):
                    raise DctBlockError("code out of int8 range")
                s = scales[r][b]
                if not _is_number(s) or s < 0 or _fp16(float(s)) != float(s):
                    raise DctBlockError("scale must be a non-negative fp16 value")
                if s == 0 and any(q != 0 for q in blk):
                    raise DctBlockError("zero scale with non-zero codes")
        obj = cls(rows, cols, block, keep,
                  [[list(blk) for blk in row] for row in codes],
                  [[float(s) for s in row] for row in scales], None)
        if entry.get("checksum") != hashlib.sha256(obj._payload()).hexdigest():
            raise DctBlockError("checksum mismatch (tampered entry)")
        return obj
