"""Opt-in KIVI-style KV-cache quantization (reference, stdlib only).

Gap this fills: the queued int8 KV slice (night9) quantizes K and V
symmetrically per (head, token) at 8 bits. KIVI (Liu et al., 2024)
observes that K outliers are *channel*-structured (a few channels are
large for every token) while V outliers are not, so it quantizes

  * K per channel, grouped along the sequence (group of G tokens),
  * V per token, grouped along the channel dimension (group of G),

asymmetrically at 2 or 4 bits, and keeps the most recent R tokens in
full precision (residual buffer) because they are not yet grouped.
That structure is what makes 2-bit KV survivable; a per-token scheme
at 2 bits is destroyed by the outlier channels.

This module is a standalone reference: nothing imports it, the default
path is unchanged, and every entry point is opt-in (``enabled=True``
exactly; ``1`` does not count) and fail-closed (``KiviError``, no
partial result). Codes are really bit-packed; scale/min pairs are
stored as fp16 and encoding uses the fp16-rounded values, so decode
is exact w.r.t. the stored entry. ``attend`` runs online softmax over
quantized blocks + residual without materializing dense K/V
(``dense_materialized`` stays 0). No quality/latency claim: synthetic
evidence only, real-KV quality is gated cloud/CI work.
"""
import math
import struct

__all__ = ["KiviError", "KiviKVCache", "encode_block", "decode_block",
           "block_bytes"]


class KiviError(ValueError):
    pass


def _check_enabled(enabled):
    if enabled is not True:
        raise KiviError("opt-in required: enabled=True exactly")


def _num(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise KiviError("non-numeric value")
    x = float(x)
    if not math.isfinite(x):
        raise KiviError("non-finite value")
    return x


def _vec(v, dim=None):
    if not isinstance(v, (list, tuple)) or not v:
        raise KiviError("vector must be a non-empty list/tuple")
    out = [_num(x) for x in v]
    if dim is not None and len(out) != dim:
        raise KiviError("vector length mismatch")
    return out


def _matrix(m):
    if not isinstance(m, (list, tuple)) or not m:
        raise KiviError("matrix must be a non-empty list of rows")
    rows = [_vec(r) for r in m]
    dim = len(rows[0])
    if any(len(r) != dim for r in rows):
        raise KiviError("ragged matrix")
    return rows, dim


def _config(bits, group):
    if bits not in (2, 4) or isinstance(bits, bool):
        raise KiviError("bits must be 2 or 4")
    if isinstance(group, bool) or not isinstance(group, int) \
            or group not in (8, 16, 32, 64, 128):
        raise KiviError("group must be one of 8/16/32/64/128")


def _f16(x):
    try:
        return struct.unpack("<e", struct.pack("<e", x))[0]
    except (OverflowError, struct.error):
        raise KiviError("scale/min outside fp16 range")


def _quant_group(vals, bits):
    """Asymmetric affine quantize one group -> (codes, scale, mn).

    scale/mn are fp16-rounded first; encoding uses those exact values.
    A constant group has scale 0 and decodes exactly.
    """
    lo, hi = min(vals), max(vals)
    mn = _f16(lo)
    if hi == lo:
        return [0] * len(vals), 0.0, mn
    levels = (1 << bits) - 1
    scale = _f16((hi - lo) / levels)
    if scale <= 0.0 or not math.isfinite(scale):
        raise KiviError("degenerate scale")
    codes = []
    for v in vals:
        c = int(round((v - mn) / scale))
        codes.append(min(levels, max(0, c)))
    return codes, scale, mn


def _pack(codes, bits):
    per = 8 // bits
    if len(codes) % per:
        raise KiviError("code count not packable")
    out = bytearray()
    for i in range(0, len(codes), per):
        byte = 0
        for j in range(per):
            byte |= codes[i + j] << (j * bits)
        out.append(byte)
    return bytes(out)


def _unpack(data, count, bits):
    per = 8 // bits
    if not isinstance(data, (bytes, bytearray)) \
            or len(data) != count // per or count % per:
        raise KiviError("packed code length mismatch")
    mask = (1 << bits) - 1
    out = []
    for byte in data:
        for j in range(per):
            out.append((byte >> (j * bits)) & mask)
    return out


def encode_block(k_rows, v_rows, *, bits=2, group=32, enabled=False):
    """Quantize one block of exactly ``group`` tokens (single head).

    K: per channel over the group. V: per token over channel groups.
    Returns a plain dict entry (bytes + fp16 meta), JSON-hostile by
    design; validate on decode.
    """
    _check_enabled(enabled)
    _config(bits, group)
    k, dim = _matrix(k_rows)
    v, vdim = _matrix(v_rows)
    if vdim != dim or len(k) != group or len(v) != group:
        raise KiviError("block must be group x dim for both K and V")
    if dim % group:
        raise KiviError("dim must be a multiple of group (V grouping)")

    k_codes, k_meta = [], []
    for ch in range(dim):
        codes, scale, mn = _quant_group([k[t][ch] for t in range(group)],
                                        bits)
        k_codes.extend(codes)
        k_meta.append((scale, mn))
    v_codes, v_meta = [], []
    for t in range(group):
        for g0 in range(0, dim, group):
            codes, scale, mn = _quant_group(v[t][g0:g0 + group], bits)
            v_codes.extend(codes)
            v_meta.append((scale, mn))

    def meta_bytes(meta):
        return b"".join(struct.pack("<ee", s, m) for s, m in meta)

    return {
        "format": "kivi-kv-v1", "bits": bits, "group": group,
        "tokens": group, "dim": dim,
        "k_codes": _pack(k_codes, bits), "k_meta": meta_bytes(k_meta),
        "v_codes": _pack(v_codes, bits), "v_meta": meta_bytes(v_meta),
    }


def _meta(data, count):
    if not isinstance(data, (bytes, bytearray)) or len(data) != count * 4:
        raise KiviError("meta length mismatch")
    out = []
    for i in range(count):
        scale, mn = struct.unpack_from("<ee", data, i * 4)
        if not (math.isfinite(scale) and math.isfinite(mn)) or scale < 0:
            raise KiviError("corrupt meta")
        out.append((scale, mn))
    return out


def _validate_entry(entry, bits=None, group=None):
    if not isinstance(entry, dict) or entry.get("format") != "kivi-kv-v1":
        raise KiviError("not a kivi-kv-v1 entry")
    b, g, tok, dim = (entry.get("bits"), entry.get("group"),
                      entry.get("tokens"), entry.get("dim"))
    _config(b, g)
    if bits is not None and b != bits:
        raise KiviError("bits mismatch")
    if group is not None and g != group:
        raise KiviError("group mismatch")
    if tok != g or isinstance(dim, bool) or not isinstance(dim, int) \
            or dim <= 0 or dim % g:
        raise KiviError("corrupt shape")
    k_meta = _meta(entry.get("k_meta"), dim)
    v_meta = _meta(entry.get("v_meta"), tok * (dim // g))
    k_codes = _unpack(entry.get("k_codes"), tok * dim, b)
    v_codes = _unpack(entry.get("v_codes"), tok * dim, b)
    return b, g, tok, dim, k_codes, k_meta, v_codes, v_meta


def decode_block(entry, *, enabled=False):
    """Decode a block back to (k_rows, v_rows) float lists."""
    _check_enabled(enabled)
    b, g, tok, dim, kc, km, vc, vm = _validate_entry(entry)
    k = [[0.0] * dim for _ in range(tok)]
    for ch in range(dim):
        scale, mn = km[ch]
        for t in range(tok):
            k[t][ch] = mn + kc[ch * tok + t] * scale
    v = [[0.0] * dim for _ in range(tok)]
    idx = 0
    for t in range(tok):
        for gi, g0 in enumerate(range(0, dim, g)):
            scale, mn = vm[t * (dim // g) + gi]
            for ch in range(g0, g0 + g):
                v[t][ch] = mn + vc[idx] * scale
                idx += 1
    return k, v


def block_bytes(entry):
    _validate_entry(entry)
    return sum(len(entry[f]) for f in
               ("k_codes", "k_meta", "v_codes", "v_meta"))


class KiviKVCache:
    """Streaming single-head KV cache: quantized blocks + fp residual.

    Tokens land in the residual buffer (stored fp16-exact values);
    whenever the residual exceeds ``residual`` tokens by a full group,
    the oldest group is quantized into a block. ``attend(q)`` is exact
    online-softmax attention over the *dequantized* K/V, computed
    token by token; dense K/V is never materialized.
    """

    def __init__(self, dim, *, bits=2, group=32, residual=32,
                 enabled=False):
        _check_enabled(enabled)
        _config(bits, group)
        if isinstance(dim, bool) or not isinstance(dim, int) \
                or dim <= 0 or dim % group:
            raise KiviError("dim must be a positive multiple of group")
        if isinstance(residual, bool) or not isinstance(residual, int) \
                or residual < 0:
            raise KiviError("residual must be an int >= 0")
        self.dim, self.bits, self.group = dim, bits, group
        self.residual_cap = residual
        self.blocks = []
        self.residual = []          # list of (k_vec, v_vec), fp16-exact
        self.dense_materialized = 0

    @property
    def tokens(self):
        return len(self.blocks) * self.group + len(self.residual)

    def append(self, k_vec, v_vec):
        k = [_f16(x) for x in _vec(k_vec, self.dim)]
        v = [_f16(x) for x in _vec(v_vec, self.dim)]
        self.residual.append((k, v))
        while len(self.residual) >= self.residual_cap + self.group:
            chunk, self.residual = (self.residual[:self.group],
                                    self.residual[self.group:])
            self.blocks.append(encode_block(
                [c[0] for c in chunk], [c[1] for c in chunk],
                bits=self.bits, group=self.group, enabled=True))

    def stored_bytes(self):
        # residual: fp16 K + fp16 V per token
        return (sum(block_bytes(b) for b in self.blocks)
                + len(self.residual) * self.dim * 2 * 2)

    def _iter_kv(self):
        for entry in self.blocks:
            b, g, tok, dim, kc, km, vc, vm = _validate_entry(
                entry, self.bits, self.group)
            if dim != self.dim:
                raise KiviError("block dim mismatch")
            for t in range(tok):
                k = [km[ch][1] + kc[ch * tok + t] * km[ch][0]
                     for ch in range(dim)]
                v = [0.0] * dim
                base = t * dim
                for gi, g0 in enumerate(range(0, dim, g)):
                    scale, mn = vm[t * (dim // g) + gi]
                    for ch in range(g0, g0 + g):
                        v[ch] = mn + vc[base + ch] * scale
                yield k, v
        yield from self.residual

    def attend(self, q_vec):
        q = _vec(q_vec, self.dim)
        if self.tokens == 0:
            raise KiviError("attend on empty cache")
        scale = 1.0 / math.sqrt(self.dim)
        m, denom = -math.inf, 0.0
        acc = [0.0] * self.dim
        for k, v in self._iter_kv():
            s = sum(qi * ki for qi, ki in zip(q, k)) * scale
            if s > m:
                f = math.exp(m - s) if denom else 0.0
                acc = [a * f for a in acc]
                denom *= f
                m = s
            w = math.exp(s - m)
            denom += w
            for i in range(self.dim):
                acc[i] += w * v[i]
        return [a / denom for a in acc]
