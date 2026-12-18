"""Opt-in progressive bit-plane matvec / certified argmax (HPSI night40).

Idea: store a weight matrix (e.g. an lm_head) as ``bits`` bit-planes,
most-significant plane first, with one scale per row.  A greedy decode
step only needs ``argmax(W @ x)``, not every logit.  After reading the
top ``p`` planes each code is known up to a remainder in
``[0, 2**(bits-p) - 1]``, so every logit lies in an exact interval
whose width depends only on ``x`` and the row scale.  As soon as the
leader's lower bound beats every rival's upper bound (with exact
smallest-id tie-breaking), the argmax is *certified identical* to the
full quantized oracle and the remaining planes are never read /
decompressed.  If the margin is too small, all planes are read and the
result is still exact w.r.t. the quantized matrix -- the saving is
data-dependent and is reported, never assumed.

Honesty: quantization itself is lossy unless the weights lie exactly
on the grid; the encode certificate reports the exact max error and
``bit_identical``.  This slice does not claim the quantized argmax
equals the fp32 argmax, nor that real lm_head margins certify early.

Stdlib only, standalone, nothing imports this module by default.
Fail-closed: strict ``enabled=True`` opt-in, invalid shapes/values,
corrupted/truncated planes or checksum mismatch raise
``BitplaneError`` with no partial result.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

__all__ = ["BitplaneError", "BitplaneMatrix", "ArgmaxResult", "byte_plan"]


class BitplaneError(ValueError):
    pass


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


@dataclass
class ArgmaxResult:
    token_id: int
    planes_read: int
    bits: int
    certified_early: bool
    bytes_read_model: int
    dense_bytes_fp16_model: int
    margin_lower_bound: float  # leader lo - best rival hi at stop (inf-ish if 1 row)
    dense_materialized: int = 0
    downloaded_bytes: int = 0


@dataclass
class BitplaneMatrix:
    rows: int
    dim: int
    bits: int
    scales: tuple  # per-row float
    planes: tuple  # tuple[bytes], MSB first, packed bits row-major
    checksums: tuple  # sha256 hex per plane
    max_abs_error: float = 0.0
    bit_identical: bool = False
    _enabled: bool = field(default=False, repr=False)

    # ---- encode -----------------------------------------------------
    @classmethod
    def encode(cls, weights, *, bits=8, enabled=False):
        if enabled is not True:
            raise BitplaneError("opt-in required: enabled=True (strict)")
        if isinstance(bits, bool) or not isinstance(bits, int) or not (2 <= bits <= 16):
            raise BitplaneError("bits must be int in [2, 16]")
        if not isinstance(weights, (list, tuple)) or not weights:
            raise BitplaneError("weights must be a non-empty list of rows")
        dim = None
        for row in weights:
            if not isinstance(row, (list, tuple)) or not row:
                raise BitplaneError("each row must be a non-empty list")
            if dim is None:
                dim = len(row)
            elif len(row) != dim:
                raise BitplaneError("ragged matrix")
            for v in row:
                if not _is_number(v):
                    raise BitplaneError("weights must be finite numbers, no bool")
        rows = len(weights)
        qmax = (1 << (bits - 1)) - 1
        offset_const = 1 << (bits - 1)
        scales, codes = [], []
        max_err = 0.0
        for row in weights:
            peak = max(abs(float(v)) for v in row)
            scale = peak / qmax if peak > 0 else 1.0
            scales.append(scale)
            row_codes = []
            for v in row:
                code = int(round(float(v) / scale))
                code = max(-offset_const, min(qmax, code))
                err = abs(float(v) - code * scale)
                if err > max_err:
                    max_err = err
                row_codes.append(code + offset_const)  # unsigned offset binary
            codes.append(row_codes)
        n = rows * dim
        plane_len = (n + 7) // 8
        planes = []
        for p in range(bits):
            shift = bits - 1 - p
            buf = bytearray(plane_len)
            idx = 0
            for row_codes in codes:
                for off in row_codes:
                    if (off >> shift) & 1:
                        buf[idx >> 3] |= 1 << (7 - (idx & 7))
                    idx += 1
            planes.append(bytes(buf))
        return cls(
            rows=rows, dim=dim, bits=bits, scales=tuple(scales),
            planes=tuple(planes),
            checksums=tuple(hashlib.sha256(pl).hexdigest() for pl in planes),
            max_abs_error=max_err, bit_identical=(max_err == 0.0),
            _enabled=True,
        )

    # ---- validation -------------------------------------------------
    def _validate(self):
        if self._enabled is not True:
            raise BitplaneError("opt-in required: construct via encode(enabled=True)")
        if isinstance(self.bits, bool) or not isinstance(self.bits, int) or not (2 <= self.bits <= 16):
            raise BitplaneError("corrupt bits")
        if not (isinstance(self.rows, int) and self.rows > 0
                and isinstance(self.dim, int) and self.dim > 0):
            raise BitplaneError("corrupt shape")
        if len(self.scales) != self.rows or any(
                not _is_number(s) or s <= 0 for s in self.scales):
            raise BitplaneError("corrupt scales")
        plane_len = (self.rows * self.dim + 7) // 8
        if len(self.planes) != self.bits or len(self.checksums) != self.bits:
            raise BitplaneError("corrupt plane count")
        for pl, chk in zip(self.planes, self.checksums):
            if not isinstance(pl, (bytes, bytearray)) or len(pl) != plane_len:
                raise BitplaneError("corrupt/truncated plane")
            if hashlib.sha256(bytes(pl)).hexdigest() != chk:
                raise BitplaneError("plane checksum mismatch")

    def _validate_x(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != self.dim:
            raise BitplaneError("x length must equal dim")
        if any(not _is_number(v) for v in x):
            raise BitplaneError("x must be finite numbers, no bool")
        return [float(v) for v in x]

    # ---- core -------------------------------------------------------
    def _partials_after(self, x, planes_read):
        """Per-row partial logits from the top `planes_read` planes.

        Remainder of each code lies in [0, 2**(bits-planes_read)-1].
        Only per-row state is kept; no dense weight matrix is built.
        """
        offset_const = 1 << (self.bits - 1)
        sum_x = sum(x)
        partial = [self.scales[i] * (-offset_const) * sum_x for i in range(self.rows)]
        for p in range(planes_read):
            plane = self.planes[p]
            weight = 1 << (self.bits - 1 - p)
            idx = 0
            for i in range(self.rows):
                acc = 0.0
                for j in range(self.dim):
                    if (plane[idx >> 3] >> (7 - (idx & 7))) & 1:
                        acc += x[j]
                    idx += 1
                partial[i] += self.scales[i] * weight * acc
        return partial

    def matvec(self, x):
        """Exact logits of the quantized matrix, reading all planes."""
        self._validate()
        x = self._validate_x(x)
        return self._partials_after(x, self.bits)

    def argmax(self, x):
        """Certified argmax, reading planes MSB-first until certified."""
        self._validate()
        x = self._validate_x(x)
        pos = sum(v for v in x if v > 0)
        neg = sum(v for v in x if v < 0)
        plane_bytes = (self.rows * self.dim + 7) // 8
        scale_bytes = 2 * self.rows  # fp16 scale per row, modeled
        offset_const = 1 << (self.bits - 1)
        partial = [self.scales[i] * (-offset_const) * sum(x)
                   for i in range(self.rows)]
        for p in range(1, self.bits + 1):
            plane = self.planes[p - 1]
            weight = 1 << (self.bits - p)
            idx = 0
            for i in range(self.rows):
                acc = 0.0
                for j in range(self.dim):
                    if (plane[idx >> 3] >> (7 - (idx & 7))) & 1:
                        acc += x[j]
                    idx += 1
                partial[i] += self.scales[i] * weight * acc
            if p == self.bits:
                best = max(range(self.rows), key=lambda i: (partial[i], -i))
                rival = max((partial[i] for i in range(self.rows) if i != best),
                            default=-math.inf)
                return ArgmaxResult(
                    token_id=best, planes_read=p, bits=self.bits,
                    certified_early=False,
                    bytes_read_model=p * plane_bytes + scale_bytes,
                    dense_bytes_fp16_model=self.rows * self.dim * 2,
                    margin_lower_bound=partial[best] - rival)
            rem = (1 << (self.bits - p)) - 1
            lo, hi = [], []
            for i in range(self.rows):
                eps = 1e-9 * (1.0 + abs(partial[i]) + self.scales[i] * rem * (pos - neg))
                lo.append(partial[i] + self.scales[i] * rem * neg - eps)
                hi.append(partial[i] + self.scales[i] * rem * pos + eps)
            # Candidate leader: highest lower bound, smallest id on tie.
            leader = max(range(self.rows), key=lambda i: (lo[i], -i))
            margin = math.inf
            certified = True
            for i in range(self.rows):
                if i == leader:
                    continue
                # i < leader wins ties, so leader must beat it strictly;
                # i > leader loses ties, >= suffices. Bounds are already
                # eps-inflated, so >= on inflated bounds is safe.
                gap = lo[leader] - hi[i]
                margin = min(margin, gap)
                if gap < 0 or (i < leader and gap == 0):
                    certified = False
                    break
            if certified:
                return ArgmaxResult(
                    token_id=leader, planes_read=p, bits=self.bits,
                    certified_early=True,
                    bytes_read_model=p * plane_bytes + scale_bytes,
                    dense_bytes_fp16_model=self.rows * self.dim * 2,
                    margin_lower_bound=margin)
        raise BitplaneError("unreachable")  # pragma: no cover

    def stored_bytes_model(self):
        plane_bytes = (self.rows * self.dim + 7) // 8
        return self.bits * plane_bytes + 2 * self.rows + 32  # + header/checksums model


def byte_plan(rows, dim, bits, planes_read):
    """Labeled byte formula only; allocates nothing."""
    for name, v in (("rows", rows), ("dim", dim), ("bits", bits),
                    ("planes_read", planes_read)):
        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
            raise BitplaneError(f"{name} must be a positive int")
    if not (2 <= bits <= 16) or planes_read > bits:
        raise BitplaneError("bits in [2,16], planes_read <= bits")
    plane_bytes = (rows * dim + 7) // 8
    return {
        "plane_bytes": plane_bytes,
        "stored_bytes_model": bits * plane_bytes + 2 * rows + 32,
        "bytes_read_model": planes_read * plane_bytes + 2 * rows,
        "dense_bytes_fp16_model": rows * dim * 2,
        "dense_materialized": 0,
        "downloaded_bytes": 0,
    }
