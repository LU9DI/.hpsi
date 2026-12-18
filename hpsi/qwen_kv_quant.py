"""Int8-quantized GQA KV cache storage for the Qwen path (opt-in).

Bottleneck: the queued ``GQAKVCache`` stores K/V float32 at KV-head
geometry.  On Qwen2.5-7B geometry (28 layers, 4 KV heads, head_dim
128) that is 28*2*4*128*4 = 114,688 B/token, i.e. ~14.7 GB at a
131,072-token context -- larger than the compressed weights it sits
beside, and the first thing that breaks "heavy model on a small PC"
at long context.  Feature 072 measured int8 KV *error* on synthetic
tensors but shipped no cache; this module is the missing storage.

``QuantizedGQAKVCache`` keeps the same append interface and geometry
but stores int8 codes plus one float32 symmetric scale per
(kv_head, token) for K and for V separately: 28*2*4*(128+4) =
29,568 B/token (~3.88x smaller, ~3.79 GB at 131,072).  Reads are
chunked: ``keys_block``/``values_block`` refuse spans wider than
``max_block_positions``, so the full float32 KV is never
materialized (``dense_kv_bytes_materialized=0``; only bounded blocks).

This is LOSSY, unlike the bit-exact slices: per-element error is
bounded by scale/2 (round-to-nearest), and that bound is exact and
tested, but model-quality impact is NOT measured here and must not
be claimed.  Opt-in only; defaults unchanged, nothing imports this
module yet.  Fail-closed: every validation runs before any write, so
a rejected block leaves length and stored prefix untouched.

Synthetic evidence only -- no weights downloaded
(``downloaded_bytes=0``), FINAL_GO BLOCKED, G9
PASS_WITH_RESTRICTIONS unchanged.  Real-model KV quality is a
cloud/CI-only gated measurement, never the owner's PC.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hpsi.qwen_adapter import QwenConfig

QMAX = 127
DEFAULT_MAX_BLOCK_POSITIONS = 512


def _positive_int(value, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive int")
    return value


def quantized_kv_bytes(cfg: QwenConfig, seq_len: int, *,
                       layers: int = 1) -> int:
    """Stored K+V bytes: int8 codes + float32 scale per (head, token)."""
    seq_len = _positive_int(seq_len, "seq_len")
    layers = _positive_int(layers, "layers")
    per_token = 2 * cfg.num_key_value_heads * (cfg.head_dim + 4)
    return layers * seq_len * per_token


@dataclass(frozen=True)
class QuantizedKVStats:
    length: int
    capacity_bytes: int
    used_bytes: int
    float32_used_bytes: int
    saving_x: float
    dense_kv_bytes_materialized: int = 0
    downloaded_bytes: int = 0


class QuantizedGQAKVCache:
    """Per-layer int8 K/V cache at KV-head geometry, chunked reads."""

    def __init__(self, cfg: QwenConfig, max_seq: int, *,
                 max_block_positions: int = DEFAULT_MAX_BLOCK_POSITIONS):
        self.cfg = cfg
        self.max_seq = _positive_int(max_seq, "max_seq")
        self.max_block_positions = _positive_int(
            max_block_positions, "max_block_positions")
        kv, hd = cfg.num_key_value_heads, cfg.head_dim
        self._kq = np.zeros((kv, self.max_seq, hd), dtype=np.int8)
        self._vq = np.zeros((kv, self.max_seq, hd), dtype=np.int8)
        self._ks = np.zeros((kv, self.max_seq), dtype=np.float32)
        self._vs = np.zeros((kv, self.max_seq), dtype=np.float32)
        self.length = 0

    @property
    def capacity_bytes(self) -> int:
        return int(self._kq.nbytes + self._vq.nbytes
                   + self._ks.nbytes + self._vs.nbytes)

    @property
    def used_bytes(self) -> int:
        if not self.length:
            return 0
        return quantized_kv_bytes(self.cfg, self.length)

    def stats(self) -> QuantizedKVStats:
        f32 = (2 * self.cfg.num_key_value_heads * self.length
               * self.cfg.head_dim * 4)
        return QuantizedKVStats(
            length=self.length,
            capacity_bytes=self.capacity_bytes,
            used_bytes=self.used_bytes,
            float32_used_bytes=f32,
            saving_x=(f32 / self.used_bytes) if self.used_bytes else 0.0,
        )

    def reset(self) -> None:
        self.length = 0

    @staticmethod
    def _quantize(block: np.ndarray):
        """[seq, kv, hd] float32 -> (codes [kv, seq, hd], scales)."""
        x = block.transpose(1, 0, 2)                       # [kv, seq, hd]
        amax = np.max(np.abs(x), axis=2)                   # [kv, seq]
        scales = np.nextafter((amax / QMAX).astype(np.float32),
                              np.float32(np.inf))
        safe = np.where(scales > 0, scales, np.float32(1.0))
        codes = np.clip(np.rint(x / safe[:, :, None]),
                        -QMAX, QMAX).astype(np.int8)
        codes = np.where(scales[:, :, None] > 0, codes,
                         np.int8(0)).astype(np.int8)
        return codes, scales

    def append_block(self, k_block, v_block) -> None:
        """Append ``[seq, kv_heads, head_dim]`` float32 K/V; fail-closed."""
        k_block = np.asarray(k_block)
        v_block = np.asarray(v_block)
        kv, hd = self.cfg.num_key_value_heads, self.cfg.head_dim
        if k_block.ndim != 3 or k_block.shape[1:] != (kv, hd) \
                or k_block.shape[0] == 0:
            raise ValueError(
                f"k_block must be [seq>0, {kv}, {hd}], got {k_block.shape}")
        if v_block.shape != k_block.shape:
            raise ValueError(
                f"v_block shape {v_block.shape} != k_block {k_block.shape}")
        if k_block.dtype != np.float32 or v_block.dtype != np.float32:
            raise ValueError("KV input is float32-only; refusing silent cast")
        if not (np.all(np.isfinite(k_block))
                and np.all(np.isfinite(v_block))):
            raise ValueError("k_block/v_block contain non-finite values")
        seq = k_block.shape[0]
        if self.length + seq > self.max_seq:
            raise ValueError(
                f"KV cache overflow: {self.length}+{seq} > {self.max_seq}")
        kq, ks = self._quantize(k_block)
        vq, vs = self._quantize(v_block)
        s = self.length
        self._kq[:, s:s + seq] = kq
        self._vq[:, s:s + seq] = vq
        self._ks[:, s:s + seq] = ks
        self._vs[:, s:s + seq] = vs
        self.length = s + seq

    def _block(self, codes, scales, start, end) -> np.ndarray:
        if type(start) is not int or type(end) is not int \
                or not (0 <= start < end <= self.length):
            raise ValueError(
                f"span must satisfy 0<=start<end<={self.length}, "
                f"got [{start}, {end})")
        if end - start > self.max_block_positions:
            raise ValueError(
                f"span {end - start} > max_block_positions "
                f"{self.max_block_positions}; refusing dense KV read")
        return (codes[:, start:end].astype(np.float32)
                * scales[:, start:end][:, :, None])

    def keys_block(self, start: int, end: int) -> np.ndarray:
        """Dequantized K ``[kv_heads, end-start, head_dim]`` float32."""
        return self._block(self._kq, self._ks, start, end)

    def values_block(self, start: int, end: int) -> np.ndarray:
        return self._block(self._vq, self._vs, start, end)

    def scales_block(self, start: int, end: int):
        """(k_scales, v_scales) ``[kv_heads, end-start]`` for error bounds."""
        if type(start) is not int or type(end) is not int \
                or not (0 <= start < end <= self.length):
            raise ValueError("invalid span")
        return self._ks[:, start:end].copy(), self._vs[:, start:end].copy()
