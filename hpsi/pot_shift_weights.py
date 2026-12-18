"""Opt-in power-of-two (PoT) shift-add weight coding (shadow, stdlib).

Idea: every stored weight is ``scale * sign * 2**e`` with integer
``e <= 0``, one fp16-accounted scale per group of columns, and a 3- or
4-bit code per weight (zero, plus signed magnitudes ``2**0 .. 2**-6``
for 4 bits).  The matvec never materializes the dense reconstructed
matrix and needs no per-weight multiplication: ``w_hat . x`` per group
is ``scale * sum(sign * ldexp(x_j, e_j))`` -- a shift (exact in binary
floating point, barring over/underflow) and an add per nonzero code,
plus one multiply by the group scale.  This is the DeepShift-style
execution model: weights stay compressed while being used.

Levels are dense near zero and sparse near the group peak, so this
only helps for peaked/heavy-tailed weight distributions (e.g.
Laplace-like).  For uniform or Gaussian weights an equal-bytes uniform
int4 grid is expected to win -- measured honestly in the benchmark.
No claim about real model weights, quality, perplexity or latency;
op counts are arithmetic counts, not timings.

Strict opt-in (``enabled=True`` exactly; ``1`` rejected), fail-closed:
any invalid input or tampered entry raises :class:`PotShiftError`
with no partial result.  Nothing imports this module by default;
default behaviour is unchanged.  ``downloaded_bytes`` is always 0.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct

__all__ = ["PotShiftError", "PotShiftWeights", "HEADER_BYTES", "level_of_code"]

HEADER_BYTES = 16  # fixed accounting header in stored_bytes()
_MAX_ROWS = 4096
_MAX_COLS = 16384
_ALLOWED_BITS = (3, 4)
_ALLOWED_GROUPS = (8, 16, 32, 64)
_KIND = "hpsi-pot-shift-weights"
_VERSION = 1


class PotShiftError(ValueError):
    """Raised for any invalid input or tampered entry (fail-closed)."""


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise PotShiftError("opt-in required: enabled=True exactly")


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _fp16(v: float) -> float:
    """Round to IEEE-754 binary16 so encode/decode agree with the entry."""
    return struct.unpack("<e", struct.pack("<e", v))[0]


def _magnitudes(bits: int) -> int:
    """Number of nonzero magnitudes: 3 for 3 bits, 7 for 4 bits."""
    return (1 << (bits - 1)) - 1


def level_of_code(code: int, bits: int) -> float:
    """Signed level (multiple of the group scale) for a code.

    Code 0 is zero; codes 1..M are +2**-(code-1); codes M+1..2M are
    -2**-(code-1-M), where M = 2**(bits-1)-1.  The remaining code
    (2M+1 .. 2**bits-1, i.e. 7 or 15) is invalid and rejected.
    """
    if isinstance(bits, bool) or bits not in _ALLOWED_BITS:
        raise PotShiftError(f"bits must be one of {_ALLOWED_BITS}")
    if isinstance(code, bool) or not isinstance(code, int):
        raise PotShiftError("code must be an int")
    m = _magnitudes(bits)
    if code == 0:
        return 0.0
    if 1 <= code <= m:
        return math.ldexp(1.0, -(code - 1))
    if m + 1 <= code <= 2 * m:
        return -math.ldexp(1.0, -(code - 1 - m))
    raise PotShiftError(f"code {code} invalid for {bits} bits")


def _nearest_code(normalized: float, bits: int) -> int:
    """Code whose level is nearest (absolute) to ``normalized``.

    Ties resolve to the smaller magnitude (deterministic, documented).
    """
    m = _magnitudes(bits)
    best_code, best_key = 0, (abs(normalized), 0.0)
    for k in range(m):
        mag = math.ldexp(1.0, -k)
        for code, level in ((k + 1, mag), (m + k + 1, -mag)):
            key = (abs(normalized - level), mag)
            if key < best_key:
                best_code, best_key = code, key
    return best_code


class PotShiftWeights:
    """PoT shift-add coded weight matrix (rows x cols), shadow reference."""

    __slots__ = ("_rows", "_cols", "_bits", "_group", "_codes", "_scales",
                 "_residual_norms")

    def __init__(self, rows, cols, bits, group, codes, scales, residual_norms):
        self._rows, self._cols = rows, cols
        self._bits, self._group = bits, group
        self._codes, self._scales = codes, scales
        self._residual_norms = residual_norms

    # -- construction -------------------------------------------------
    @classmethod
    def encode(cls, matrix, *, bits=4, group=32, enabled=False):
        _require_enabled(enabled)
        if isinstance(bits, bool) or bits not in _ALLOWED_BITS:
            raise PotShiftError(f"bits must be one of {_ALLOWED_BITS}")
        if isinstance(group, bool) or group not in _ALLOWED_GROUPS:
            raise PotShiftError(f"group must be one of {_ALLOWED_GROUPS}")
        if not isinstance(matrix, (list, tuple)) or not (1 <= len(matrix) <= _MAX_ROWS):
            raise PotShiftError("matrix must be a non-empty list of rows")
        cols = None
        for row in matrix:
            if not isinstance(row, (list, tuple)) or len(row) == 0:
                raise PotShiftError("each row must be a non-empty list")
            if cols is None:
                cols = len(row)
                if cols > _MAX_COLS or cols % group != 0:
                    raise PotShiftError("cols must be <= 16384 and divisible by group")
            elif len(row) != cols:
                raise PotShiftError("ragged matrix")
            if not all(_is_number(v) for v in row):
                raise PotShiftError("weights must be finite non-bool numbers")
        rows = len(matrix)
        ngroups = cols // group
        codes: list[list[int]] = []
        scales: list[list[float]] = []
        residual_norms: list[float] = []
        for row in matrix:
            row_codes: list[int] = []
            row_scales: list[float] = []
            resid2 = 0.0
            for g in range(ngroups):
                seg = row[g * group:(g + 1) * group]
                peak = max(abs(v) for v in seg)
                if peak == 0.0:
                    row_scales.append(0.0)
                    row_codes.extend([0] * group)
                    continue
                try:
                    scale = _fp16(peak)
                except (OverflowError, struct.error) as exc:
                    raise PotShiftError("group peak overflows fp16 scale") from exc
                if scale == 0.0 or not math.isfinite(scale):
                    raise PotShiftError("group peak under/overflows fp16 scale")
                row_scales.append(scale)
                for v in seg:
                    code = _nearest_code(v / scale, bits)
                    row_codes.append(code)
                    resid2 += (v - scale * level_of_code(code, bits)) ** 2
            codes.append(row_codes)
            scales.append(row_scales)
            residual_norms.append(math.sqrt(resid2))
        return cls(rows, cols, bits, group, codes, scales, residual_norms)

    # -- properties ---------------------------------------------------
    @property
    def rows(self) -> int:
        return self._rows

    @property
    def cols(self) -> int:
        return self._cols

    @property
    def bits(self) -> int:
        return self._bits

    @property
    def group(self) -> int:
        return self._group

    @property
    def residual_norms(self) -> list[float]:
        """Exact per-row ||w - w_hat|| from encode (not stored in entry)."""
        return list(self._residual_norms)

    @property
    def downloaded_bytes(self) -> int:
        return 0

    def stored_bytes(self) -> int:
        code_bytes = -(-self._rows * self._cols * self._bits // 8)
        scale_bytes = self._rows * (self._cols // self._group) * 2
        return HEADER_BYTES + code_bytes + scale_bytes

    def bits_per_weight(self) -> float:
        return self.stored_bytes() * 8 / (self._rows * self._cols)

    def nonzero_codes(self) -> int:
        return sum(1 for row in self._codes for c in row if c != 0)

    def op_counts(self) -> dict:
        """Arithmetic counts for one matvec (not a latency claim)."""
        ngroups = self._cols // self._group
        return {
            "shift_adds": self.nonzero_codes(),
            "scale_multiplies": self._rows * ngroups,
            "dense_multiplies_baseline": self._rows * self._cols,
        }

    # -- use ----------------------------------------------------------
    def reconstruct_row(self, r: int) -> list[float]:
        if isinstance(r, bool) or not isinstance(r, int) or not (0 <= r < self._rows):
            raise PotShiftError("row index out of range")
        out = []
        for j, code in enumerate(self._codes[r]):
            scale = self._scales[r][j // self._group]
            out.append(scale * level_of_code(code, self._bits))
        return out

    def matvec(self, x) -> list[float]:
        """y = W_hat x via shifts/adds only; W_hat never materialized."""
        if not isinstance(x, (list, tuple)) or len(x) != self._cols:
            raise PotShiftError("x must be a list of length cols")
        if not all(_is_number(v) for v in x):
            raise PotShiftError("x must contain finite non-bool numbers")
        m = _magnitudes(self._bits)
        y: list[float] = []
        for r in range(self._rows):
            total = 0.0
            for g in range(self._cols // self._group):
                scale = self._scales[r][g]
                if scale == 0.0:
                    continue
                acc = 0.0
                base = g * self._group
                for j in range(base, base + self._group):
                    code = self._codes[r][j]
                    if code == 0:
                        continue
                    if code <= m:
                        acc += math.ldexp(x[j], -(code - 1))
                    else:
                        acc -= math.ldexp(x[j], -(code - 1 - m))
                total += scale * acc
            y.append(total)
        if not all(math.isfinite(v) for v in y):
            raise PotShiftError("matvec result not finite (overflow)")
        return y

    # -- serialization ------------------------------------------------
    def to_entry(self) -> dict:
        entry = {
            "kind": _KIND,
            "version": _VERSION,
            "shadow": True,
            "downloaded_bytes": 0,
            "rows": self._rows,
            "cols": self._cols,
            "bits": self._bits,
            "group": self._group,
            "codes": [list(row) for row in self._codes],
            "scales": [list(row) for row in self._scales],
        }
        entry["checksum"] = _checksum(entry)
        return entry

    @classmethod
    def from_entry(cls, entry, *, enabled=False):
        _require_enabled(enabled)
        if not isinstance(entry, dict):
            raise PotShiftError("entry must be a dict")
        if entry.get("kind") != _KIND or entry.get("version") != _VERSION:
            raise PotShiftError("entry kind/version mismatch")
        if entry.get("shadow") is not True:
            raise PotShiftError("entry must be shadow=True")
        if entry.get("downloaded_bytes") != 0:
            raise PotShiftError("entry downloaded_bytes must be 0")
        rows, cols = entry.get("rows"), entry.get("cols")
        bits, group = entry.get("bits"), entry.get("group")
        if isinstance(bits, bool) or bits not in _ALLOWED_BITS:
            raise PotShiftError(f"bits must be one of {_ALLOWED_BITS}")
        if isinstance(group, bool) or group not in _ALLOWED_GROUPS:
            raise PotShiftError(f"group must be one of {_ALLOWED_GROUPS}")
        if (isinstance(rows, bool) or not isinstance(rows, int)
                or not (1 <= rows <= _MAX_ROWS)):
            raise PotShiftError("rows out of range")
        if (isinstance(cols, bool) or not isinstance(cols, int)
                or not (1 <= cols <= _MAX_COLS) or cols % group != 0):
            raise PotShiftError("cols out of range or not divisible by group")
        codes, scales = entry.get("codes"), entry.get("scales")
        ngroups = cols // group
        if (not isinstance(codes, list) or len(codes) != rows
                or any(not isinstance(r, list) or len(r) != cols for r in codes)):
            raise PotShiftError("codes shape mismatch")
        if (not isinstance(scales, list) or len(scales) != rows
                or any(not isinstance(r, list) or len(r) != ngroups for r in scales)):
            raise PotShiftError("scales shape mismatch")
        for r in range(rows):
            for code in codes[r]:
                level_of_code(code, bits)  # rejects invalid/bool codes
            for g in range(ngroups):
                scale = scales[r][g]
                if not _is_number(scale) or scale < 0:
                    raise PotShiftError("scale must be a finite non-negative number")
                try:
                    if _fp16(scale) != scale:
                        raise PotShiftError("scale must be fp16-representable")
                except (OverflowError, struct.error) as exc:
                    raise PotShiftError("scale must be fp16-representable") from exc
                group_codes = codes[r][g * group:(g + 1) * group]
                if scale == 0.0 and any(c != 0 for c in group_codes):
                    raise PotShiftError("zero scale with nonzero codes")
                if scale > 0.0 and all(c == 0 for c in group_codes):
                    raise PotShiftError("positive scale with all-zero codes (not encodable)")
        if entry.get("checksum") != _checksum(entry):
            raise PotShiftError("entry checksum mismatch")
        # Residual norms are an encode-time certificate, not stored;
        # a restored entry reports them as unknown (empty list).
        return cls(rows, cols, bits, group,
                   [list(r) for r in codes], [list(r) for r in scales], [])


def _checksum(entry: dict) -> str:
    payload = {k: v for k, v in entry.items() if k != "checksum"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
