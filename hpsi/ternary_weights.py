"""Opt-in ternary weight codec (BitNet-style {-1,0,+1}, 5 trits/byte).

Reference implementation, stdlib only. Nothing imports this module;
the default path is unchanged. Strict opt-in: ``enabled=True`` exactly
(``1`` does not count), fail-closed on any malformed input or entry.

Codes are packed base-3, five trits per byte (3**5=243 <= 256), so
stored codes cost 8/5 = 1.6 bits/weight before per-group fp16 scales.
Bytes 243..255 are invalid and rejected on decode. Per group of
``group`` weights one fp16 scale is stored; a weight reconstructs as
``code * scale``. Two scale/threshold rules:

- ``absmean``: scale = mean(|w|) over the group, code =
  clip(round(w/scale), -1, 1) (BitNet b1.58 rule).
- ``mse``: threshold delta chosen from deterministic candidates
  (quantiles of |w| in the group) minimizing group MSE, with the
  closed-form optimal scale = mean(|w| for |w| > delta) for that
  assignment. Encode cost is higher; decode format is identical.

Encode uses the fp16-rounded scale for assignment, so decode is exact
with respect to the stored entry. No dense weight matrix is built by
``matvec`` (codes are unpacked row by row, transiently).
"""
import math
import struct

__all__ = ["TernaryError", "TernaryWeights", "pack_trits", "unpack_trits"]


class TernaryError(ValueError):
    pass


def _fp16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def _check_enabled(enabled):
    if enabled is not True:
        raise TernaryError("opt-in required: enabled=True exactly")


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(v)


def pack_trits(codes):
    """codes: iterable of -1/0/+1 -> bytes, 5 trits per byte."""
    codes = list(codes)
    for c in codes:
        if c not in (-1, 0, 1) or isinstance(c, bool):
            raise TernaryError("trit must be -1, 0 or +1")
    out = bytearray()
    for i in range(0, len(codes), 5):
        chunk = codes[i:i + 5]
        chunk = chunk + [0] * (5 - len(chunk))  # pad trit = code 0
        val = 0
        for c in reversed(chunk):
            val = val * 3 + (c + 1)
        out.append(val)
    return bytes(out)


def unpack_trits(data, count):
    if not isinstance(data, (bytes, bytearray)):
        raise TernaryError("packed trits must be bytes")
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise TernaryError("count must be a non-negative int")
    if len(data) != (count + 4) // 5:
        raise TernaryError("packed length does not match count")
    out = []
    for b in data:
        if b > 242:
            raise TernaryError("invalid packed byte (>242)")
        for _ in range(5):
            out.append(b % 3 - 1)
            b //= 3
    out = out[:count]
    return out


def _encode_group(ws, mode):
    if all(w == 0 for w in ws):
        return [0] * len(ws), 0.0
    if mode == "absmean":
        scale = _fp16(sum(abs(w) for w in ws) / len(ws))
        if scale == 0:
            raise TernaryError("scale underflows fp16")
        codes = [max(-1, min(1, round(w / scale))) for w in ws]
        return codes, scale
    # mse: candidate thresholds = sorted unique |w| quantiles + 0
    mags = sorted(abs(w) for w in ws)
    cands = {0.0}
    for q in range(0, 101, 5):
        cands.add(mags[min(len(mags) - 1, q * len(mags) // 100)])
    best = None
    for delta in sorted(cands):
        kept = [abs(w) for w in ws if abs(w) > delta]
        if not kept:
            codes, scale = [0] * len(ws), 0.0
        else:
            scale = _fp16(sum(kept) / len(kept))
            if scale == 0:
                continue
            codes = [(1 if w > delta else -1 if w < -delta else 0)
                     for w in ws]
        err = sum((w - c * scale) ** 2 for w, c in zip(ws, codes))
        if best is None or err < best[0]:
            best = (err, codes, scale)
    return best[1], best[2]


class TernaryWeights:
    """Encoded matrix entry: packed trits + fp16 scale per group."""

    def __init__(self, rows, cols, group, packed, scales, mode):
        self.rows, self.cols, self.group = rows, cols, group
        self.packed, self.scales, self.mode = packed, scales, mode

    @classmethod
    def encode(cls, matrix, group=128, mode="absmean", enabled=False):
        _check_enabled(enabled)
        if mode not in ("absmean", "mse"):
            raise TernaryError("mode must be 'absmean' or 'mse'")
        if not isinstance(group, int) or isinstance(group, bool) \
                or group <= 0:
            raise TernaryError("group must be a positive int")
        if not isinstance(matrix, (list, tuple)) or not matrix:
            raise TernaryError("matrix must be a non-empty list of rows")
        cols = None
        codes_all, scales = [], []
        for row in matrix:
            if not isinstance(row, (list, tuple)) or not row:
                raise TernaryError("rows must be non-empty lists")
            if cols is None:
                cols = len(row)
                if cols % group != 0:
                    raise TernaryError("cols must be a multiple of group")
            elif len(row) != cols:
                raise TernaryError("ragged matrix")
            if not all(_num(v) for v in row):
                raise TernaryError("weights must be finite numbers, no bool")
            for i in range(0, cols, group):
                codes, scale = _encode_group(list(row[i:i + group]), mode)
                codes_all.extend(codes)
                scales.append(scale)
        return cls(len(matrix), cols, group,
                   pack_trits(codes_all), scales, mode)

    @classmethod
    def from_entry(cls, entry, enabled=False):
        _check_enabled(enabled)
        if not isinstance(entry, dict):
            raise TernaryError("entry must be a dict")
        try:
            rows, cols, group = entry["rows"], entry["cols"], entry["group"]
            packed, scales, mode = entry["packed"], entry["scales"], \
                entry["mode"]
        except KeyError as e:
            raise TernaryError(f"missing field {e}") from None
        for v in (rows, cols, group):
            if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                raise TernaryError("rows/cols/group must be positive ints")
        if cols % group != 0:
            raise TernaryError("group must divide cols")
        if mode not in ("absmean", "mse"):
            raise TernaryError("unknown mode")
        if not isinstance(scales, (list, tuple)) \
                or len(scales) != rows * (cols // group) \
                or not all(_num(s) and s >= 0 for s in scales):
            raise TernaryError("scales malformed")
        codes = unpack_trits(packed, rows * cols)  # validates bytes/len
        # padding trits in the final byte must be zero-code (digit 1)
        rem = (rows * cols) % 5
        if rem:
            tail = packed[-1]
            for _ in range(rem):
                tail //= 3
            digits = []
            t = tail
            for _ in range(5 - rem):
                digits.append(t % 3)
                t //= 3
            if any(d != 1 for d in digits):
                raise TernaryError("non-zero padding trits")
        del codes
        return cls(rows, cols, group, bytes(packed), list(scales), mode)

    def to_entry(self):
        return {"rows": self.rows, "cols": self.cols, "group": self.group,
                "packed": self.packed, "scales": list(self.scales),
                "mode": self.mode}

    def stored_bytes(self):
        return len(self.packed) + 2 * len(self.scales)

    def bits_per_weight(self):
        return 8.0 * self.stored_bytes() / (self.rows * self.cols)

    def sparsity(self):
        codes = unpack_trits(self.packed, self.rows * self.cols)
        return codes.count(0) / len(codes)

    def decode_row(self, r):
        if not isinstance(r, int) or isinstance(r, bool) \
                or not 0 <= r < self.rows:
            raise TernaryError("row index out of range")
        codes = unpack_trits(self.packed, self.rows * self.cols)
        codes = codes[r * self.cols:(r + 1) * self.cols]
        per = self.cols // self.group
        out = []
        for g in range(per):
            s = self.scales[r * per + g]
            out.extend(c * s for c in codes[g * self.group:(g + 1) * self.group])
        return out

    def matvec(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != self.cols \
                or not all(_num(v) for v in x):
            raise TernaryError("x must be finite numbers of length cols")
        codes = unpack_trits(self.packed, self.rows * self.cols)
        per = self.cols // self.group
        out = []
        for r in range(self.rows):
            acc = 0.0
            base = r * self.cols
            for g in range(per):
                s = self.scales[r * per + g]
                if s == 0:
                    continue
                seg = codes[base + g * self.group: base + (g + 1) * self.group]
                acc += s * sum(c * xv for c, xv in
                               zip(seg, x[g * self.group:(g + 1) * self.group])
                               if c)
            out.append(acc)
        return out
