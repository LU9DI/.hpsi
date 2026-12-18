"""Opt-in 1-bit fine-tune delta (BitDelta-style) over a shared base.

A fine-tuned checkpoint differs from its base by ``delta = tuned - base``.
Instead of storing a second full copy, this reference stores, per group of
``group`` consecutive columns in a row, one fp16 scale
``alpha = mean(|delta|)`` over the group and one sign bit per weight
(1 = ``+alpha``, 0 = ``-alpha``).  Storage is ``1 + 16/group`` bits per
weight (1.125 bpw at group=128) *on top of a base that must already be
resident/shared* -- the delta alone is not a model.

``apply_delta(x)`` computes ``delta_hat @ x`` directly from the sign bits
(``alpha * (sum of x over '+' positions - sum over '-' positions)`` per
group) without materializing a dense delta matrix.  It is exact with
respect to the encoded delta; the approximation is only the sign
quantization itself, whose error is measured, not hidden (see benchmark).

Stdlib only, standalone staging: nothing imports this module by default.
Strict opt-in (``enabled=True`` exactly; ``1`` does not count) and
fail-closed: any invalid input raises :class:`BitDeltaError` and no
partial result is produced.  No download, no model weights.
"""

from __future__ import annotations

import math
import struct

__all__ = ["BitDelta", "BitDeltaError"]


class BitDeltaError(ValueError):
    """Raised on any invalid input or corrupt entry (fail-closed)."""


def _check_enabled(enabled: object) -> None:
    if enabled is not True:
        raise BitDeltaError("opt-in required: pass enabled=True exactly")


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _validate_matrix(m: object, name: str) -> tuple[int, int]:
    if not isinstance(m, (list, tuple)) or len(m) == 0:
        raise BitDeltaError(f"{name} must be a non-empty list of rows")
    cols = None
    for row in m:
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise BitDeltaError(f"{name} rows must be non-empty lists")
        if cols is None:
            cols = len(row)
        elif len(row) != cols:
            raise BitDeltaError(f"{name} is ragged")
        for v in row:
            if not _is_number(v) or not math.isfinite(float(v)):
                raise BitDeltaError(f"{name} contains a non-finite/non-number")
    assert cols is not None
    return len(m), cols


def _fp16(v: float) -> float:
    """Round to fp16 (the stored scale precision) exactly."""
    try:
        return struct.unpack("<e", struct.pack("<e", v))[0]
    except (OverflowError, struct.error) as exc:
        raise BitDeltaError(f"scale {v!r} not representable in fp16") from exc


class BitDelta:
    """Encoded 1-bit delta.  Construct via :meth:`encode`/:meth:`from_entry`."""

    def __init__(self, rows: int, cols: int, group: int,
                 sign_bits: bytes, scales: tuple[float, ...]) -> None:
        # Private by convention: callers use encode/from_entry, which
        # validate everything before reaching here.
        self.rows = rows
        self.cols = cols
        self.group = group
        self._sign_bits = sign_bits
        self._scales = scales
        self.dense_delta_materialized = 0

    # -- construction ----------------------------------------------------
    @classmethod
    def encode(cls, base, tuned, *, group: int = 128,
               enabled: bool = False) -> "BitDelta":
        _check_enabled(enabled)
        if isinstance(group, bool) or not isinstance(group, int) or group <= 0:
            raise BitDeltaError("group must be a positive int")
        rows, cols = _validate_matrix(base, "base")
        rows2, cols2 = _validate_matrix(tuned, "tuned")
        if (rows, cols) != (rows2, cols2):
            raise BitDeltaError("base and tuned shapes differ")
        if cols % group != 0:
            raise BitDeltaError("cols must be a multiple of group")
        ngroups = cols // group
        scales: list[float] = []
        bits = bytearray((rows * cols + 7) // 8)
        idx = 0
        for r in range(rows):
            deltas = [float(tuned[r][c]) - float(base[r][c])
                      for c in range(cols)]
            for g in range(ngroups):
                chunk = deltas[g * group:(g + 1) * group]
                alpha = _fp16(math.fsum(abs(d) for d in chunk) / group)
                scales.append(alpha)
                for d in chunk:
                    # Canonical zero group: all sign bits 0 (decode is 0
                    # regardless, so a nonzero bit there means corruption).
                    if alpha > 0.0 and d >= 0.0:
                        bits[idx >> 3] |= 1 << (idx & 7)
                    idx += 1
        return cls(rows, cols, group, bytes(bits), tuple(scales))

    @classmethod
    def from_entry(cls, entry, *, enabled: bool = False) -> "BitDelta":
        _check_enabled(enabled)
        if not isinstance(entry, dict):
            raise BitDeltaError("entry must be a dict")
        if set(entry) != {"rows", "cols", "group", "sign_bits_hex", "scales"}:
            raise BitDeltaError("entry keys must be exactly rows/cols/group/"
                                "sign_bits_hex/scales")
        rows, cols, group = entry["rows"], entry["cols"], entry["group"]
        for name, v in (("rows", rows), ("cols", cols), ("group", group)):
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise BitDeltaError(f"{name} must be a positive int")
        if cols % group != 0:
            raise BitDeltaError("cols must be a multiple of group")
        hexs = entry["sign_bits_hex"]
        if not isinstance(hexs, str):
            raise BitDeltaError("sign_bits_hex must be a str")
        try:
            sign_bits = bytes.fromhex(hexs)
        except ValueError as exc:
            raise BitDeltaError("sign_bits_hex is not valid hex") from exc
        if len(sign_bits) != (rows * cols + 7) // 8:
            raise BitDeltaError("sign_bits length does not match shape")
        pad = len(sign_bits) * 8 - rows * cols
        if pad and sign_bits[-1] >> (8 - pad):
            raise BitDeltaError("padding bits must be zero")
        scales_in = entry["scales"]
        if not isinstance(scales_in, (list, tuple)):
            raise BitDeltaError("scales must be a list")
        if len(scales_in) != rows * (cols // group):
            raise BitDeltaError("scales length does not match shape")
        scales: list[float] = []
        for s in scales_in:
            if not _is_number(s) or not math.isfinite(float(s)) or float(s) < 0:
                raise BitDeltaError("scales must be finite and >= 0")
            if _fp16(float(s)) != float(s):
                raise BitDeltaError("scale is not exactly fp16-representable")
            scales.append(float(s))
        # Canonical zero groups carry no sign bits.
        ngroups = cols // group
        for r in range(rows):
            for g in range(ngroups):
                if scales[r * ngroups + g] == 0.0:
                    start = r * cols + g * group
                    for i in range(start, start + group):
                        if sign_bits[i >> 3] >> (i & 7) & 1:
                            raise BitDeltaError(
                                "non-canonical sign bit in zero-scale group")
        return cls(rows, cols, group, sign_bits, tuple(scales))

    def to_entry(self) -> dict:
        return {
            "rows": self.rows,
            "cols": self.cols,
            "group": self.group,
            "sign_bits_hex": self._sign_bits.hex(),
            "scales": list(self._scales),
        }

    # -- accounting --------------------------------------------------------
    @property
    def stored_bytes(self) -> int:
        """Sign bits + fp16 scales (header excluded, declared)."""
        return len(self._sign_bits) + 2 * len(self._scales)

    @property
    def bits_per_weight(self) -> float:
        return 8.0 * self.stored_bytes / (self.rows * self.cols)

    # -- use ---------------------------------------------------------------
    def _sign(self, idx: int) -> int:
        return 1 if (self._sign_bits[idx >> 3] >> (idx & 7)) & 1 else -1

    def apply_delta(self, x) -> list[float]:
        """Return ``delta_hat @ x`` without materializing the dense delta."""
        if not isinstance(x, (list, tuple)) or len(x) != self.cols:
            raise BitDeltaError("x length must equal cols")
        for v in x:
            if not _is_number(v) or not math.isfinite(float(v)):
                raise BitDeltaError("x contains a non-finite/non-number")
        ngroups = self.cols // self.group
        out: list[float] = []
        for r in range(self.rows):
            total = 0.0
            for g in range(ngroups):
                alpha = self._scales[r * ngroups + g]
                if alpha == 0.0:
                    continue
                start = g * self.group
                signed = math.fsum(
                    self._sign(r * self.cols + c) * float(x[c])
                    for c in range(start, start + self.group))
                total += alpha * signed
            out.append(total)
        return out

    def matvec_with_base(self, base_y, x) -> list[float]:
        """``base @ x`` (computed by the caller) plus the encoded delta."""
        if not isinstance(base_y, (list, tuple)) or len(base_y) != self.rows:
            raise BitDeltaError("base_y length must equal rows")
        for v in base_y:
            if not _is_number(v) or not math.isfinite(float(v)):
                raise BitDeltaError("base_y contains a non-finite/non-number")
        dy = self.apply_delta(x)
        return [float(b) + d for b, d in zip(base_y, dy)]

    def error_stats(self, base, tuned) -> dict:
        """Relative Frobenius / max error of delta_hat vs the true delta."""
        rows, cols = _validate_matrix(base, "base")
        rows2, cols2 = _validate_matrix(tuned, "tuned")
        if (rows, cols) != (self.rows, self.cols) or (rows2, cols2) != (rows, cols):
            raise BitDeltaError("shape does not match this delta")
        ngroups = cols // self.group
        err2 = 0.0
        ref2 = 0.0
        max_err = 0.0
        for r in range(rows):
            for c in range(cols):
                d = float(tuned[r][c]) - float(base[r][c])
                alpha = self._scales[r * ngroups + c // self.group]
                hat = alpha * self._sign(r * cols + c) if alpha else 0.0
                err2 += (d - hat) ** 2
                ref2 += d * d
                max_err = max(max_err, abs(d - hat))
        return {
            "rel_frobenius_error": math.sqrt(err2 / ref2) if ref2 else 0.0,
            "max_abs_error": max_err,
            "delta_frobenius": math.sqrt(ref2),
        }
