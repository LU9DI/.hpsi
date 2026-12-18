"""Qwen2/Qwen2.5 adapter: SwiGLU + RMSNorm + GQA + RoPE, mmap streaming.

Slice scope (pre-registered in
``docs/decisions/2026-12-17-qwen25-7b-adapter-preregistration.md``):
prove the architectural primitives the Pythia path does not have --
SwiGLU MLP (gate/up/down), RMSNorm pre-norm, grouped-query attention
(28 Q heads sharing 4 KV heads on Qwen2.5-7B), full-dimension RoPE
(theta=1e6) and QKV biases -- plus a safetensors mmap tensor store
that streams one tensor at a time instead of loading ~15 GB of
weights into RAM.  No weights are downloaded by this module or its
smoke test; the 1-layer smoke is synthetic and reduced-geometry.
Real-model quality/latency gates stay unmeasured until a later,
separately gated run.  FINAL_GO remains BLOCKED.

NumPy is an optional extra (``hpsi[codec]``), same contract as
``hpsi.codec``: importing this module without NumPy fails closed.
"""

from __future__ import annotations

import json
import mmap
import struct
from dataclasses import dataclass, field
from pathlib import Path

try:
    import numpy as np
except ImportError as exc:  # NumPy is an optional extra, not core
    raise ImportError(
        "hpsi.qwen_adapter requires NumPy, which is an optional "
        "dependency: pip install 'hpsi[codec]'"
    ) from exc


@dataclass(frozen=True)
class QwenConfig:
    """Qwen2.5-7B geometry (Apache-2.0); defaults are the real model."""

    hidden_size: int = 3584
    intermediate_size: int = 18944
    num_hidden_layers: int = 28
    num_attention_heads: int = 28
    num_key_value_heads: int = 4
    vocab_size: int = 152064
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    tie_word_embeddings: bool = False

    def __post_init__(self) -> None:
        for name in (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "vocab_size",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive int")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must divide by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("Q heads must be a multiple of KV heads (GQA)")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        if not (self.rms_norm_eps > 0 and self.rope_theta > 0):
            raise ValueError("rms_norm_eps and rope_theta must be positive")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def gqa_group(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_dict(cls, raw: dict) -> "QwenConfig":
        """Fail-closed parse of a HF ``config.json`` dict."""
        if not isinstance(raw, dict):
            raise ValueError("config must be a dict")
        arch = raw.get("architectures")
        if arch is not None and arch != ["Qwen2ForCausalLM"]:
            raise ValueError(f"unsupported architectures {arch!r}")
        if raw.get("model_type", "qwen2") != "qwen2":
            raise ValueError(f"unsupported model_type {raw.get('model_type')!r}")
        if raw.get("hidden_act", "silu") != "silu":
            raise ValueError("Qwen SwiGLU requires hidden_act=silu")
        keys = (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "vocab_size",
            "rms_norm_eps",
            "rope_theta",
            "tie_word_embeddings",
        )
        return cls(**{k: raw[k] for k in keys if k in raw})


def layer_tensor_shapes(cfg: QwenConfig, layer: int) -> dict[str, tuple[int, ...]]:
    """HF safetensors names/shapes for one decoder layer."""
    if type(layer) is not int or not 0 <= layer < cfg.num_hidden_layers:
        raise ValueError(f"layer {layer!r} out of range")
    h, inter = cfg.hidden_size, cfg.intermediate_size
    q = cfg.num_attention_heads * cfg.head_dim
    kv = cfg.num_key_value_heads * cfg.head_dim
    p = f"model.layers.{layer}"
    return {
        f"{p}.input_layernorm.weight": (h,),
        f"{p}.self_attn.q_proj.weight": (q, h),
        f"{p}.self_attn.q_proj.bias": (q,),
        f"{p}.self_attn.k_proj.weight": (kv, h),
        f"{p}.self_attn.k_proj.bias": (kv,),
        f"{p}.self_attn.v_proj.weight": (kv, h),
        f"{p}.self_attn.v_proj.bias": (kv,),
        f"{p}.self_attn.o_proj.weight": (h, q),
        f"{p}.post_attention_layernorm.weight": (h,),
        f"{p}.mlp.gate_proj.weight": (inter, h),
        f"{p}.mlp.up_proj.weight": (inter, h),
        f"{p}.mlp.down_proj.weight": (h, inter),
    }


def layer_bytes_bf16(cfg: QwenConfig) -> int:
    """Stored bytes of one layer's tensors in BF16 (streaming budget)."""
    return 2 * sum(
        int(np.prod(shape)) for shape in layer_tensor_shapes(cfg, 0).values()
    )


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    var = np.mean(x * x, axis=-1, keepdims=True)
    return x * (1.0 / np.sqrt(var + eps)) * np.asarray(weight, dtype=np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (1.0 + np.exp(-x))


def swiglu(x: np.ndarray, gate: np.ndarray, up: np.ndarray, down: np.ndarray) -> np.ndarray:
    return (silu(x @ gate.T) * (x @ up.T)) @ down.T


def apply_rope(x: np.ndarray, positions: np.ndarray, theta: float) -> np.ndarray:
    """Full head_dim RoPE, HF rotate_half convention. x: [heads, seq, hd]."""
    hd = x.shape[-1]
    inv_freq = 1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float32) / hd))
    angles = np.outer(np.asarray(positions, dtype=np.float32), inv_freq)
    cos = np.concatenate([np.cos(angles), np.cos(angles)], axis=-1)[None]
    sin = np.concatenate([np.sin(angles), np.sin(angles)], axis=-1)[None]
    half = hd // 2
    rotated = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * cos + rotated * sin


@dataclass
class QwenLayerWeights:
    input_layernorm: np.ndarray
    q_proj: np.ndarray
    q_bias: np.ndarray
    k_proj: np.ndarray
    k_bias: np.ndarray
    v_proj: np.ndarray
    v_bias: np.ndarray
    o_proj: np.ndarray
    post_attention_layernorm: np.ndarray
    gate_proj: np.ndarray
    up_proj: np.ndarray
    down_proj: np.ndarray

    def validate(self, cfg: QwenConfig) -> None:
        shapes = layer_tensor_shapes(cfg, 0)
        expected = {
            "input_layernorm": shapes["model.layers.0.input_layernorm.weight"],
            "q_proj": shapes["model.layers.0.self_attn.q_proj.weight"],
            "q_bias": shapes["model.layers.0.self_attn.q_proj.bias"],
            "k_proj": shapes["model.layers.0.self_attn.k_proj.weight"],
            "k_bias": shapes["model.layers.0.self_attn.k_proj.bias"],
            "v_proj": shapes["model.layers.0.self_attn.v_proj.weight"],
            "v_bias": shapes["model.layers.0.self_attn.v_proj.bias"],
            "o_proj": shapes["model.layers.0.self_attn.o_proj.weight"],
            "post_attention_layernorm": shapes[
                "model.layers.0.post_attention_layernorm.weight"
            ],
            "gate_proj": shapes["model.layers.0.mlp.gate_proj.weight"],
            "up_proj": shapes["model.layers.0.mlp.up_proj.weight"],
            "down_proj": shapes["model.layers.0.mlp.down_proj.weight"],
        }
        for name, shape in expected.items():
            arr = np.asarray(getattr(self, name))
            if arr.shape != shape:
                raise ValueError(f"{name} shape {arr.shape} != expected {shape}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains non-finite values")


def gqa_attention(x: np.ndarray, w: QwenLayerWeights, cfg: QwenConfig) -> np.ndarray:
    """Causal GQA self-attention over [seq, hidden] (pre-normed input)."""
    seq = x.shape[0]
    hd, heads, kv_heads = cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads
    q = (x @ w.q_proj.T + w.q_bias).reshape(seq, heads, hd).transpose(1, 0, 2)
    k = (x @ w.k_proj.T + w.k_bias).reshape(seq, kv_heads, hd).transpose(1, 0, 2)
    v = (x @ w.v_proj.T + w.v_bias).reshape(seq, kv_heads, hd).transpose(1, 0, 2)
    positions = np.arange(seq)
    q = apply_rope(q, positions, cfg.rope_theta)
    k = apply_rope(k, positions, cfg.rope_theta)
    # Each KV head serves gqa_group Q heads (7 on Qwen2.5-7B).
    k = np.repeat(k, cfg.gqa_group, axis=0)
    v = np.repeat(v, cfg.gqa_group, axis=0)
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(float(hd))
    mask = np.triu(np.ones((seq, seq), dtype=bool), k=1)
    scores = np.where(mask[None], -np.inf, scores)
    scores = scores - scores.max(axis=-1, keepdims=True)
    attn = np.exp(scores)
    attn /= attn.sum(axis=-1, keepdims=True)
    out = (attn @ v).transpose(1, 0, 2).reshape(seq, heads * hd)
    return out @ w.o_proj.T


def forward_layer(x: np.ndarray, w: QwenLayerWeights, cfg: QwenConfig) -> np.ndarray:
    """One pre-norm Qwen decoder layer: RMSNorm->GQA, RMSNorm->SwiGLU."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != cfg.hidden_size or x.shape[0] == 0:
        raise ValueError(f"x must be [seq>0, {cfg.hidden_size}], got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("x contains non-finite values")
    w.validate(cfg)
    x = x + gqa_attention(rms_norm(x, w.input_layernorm, cfg.rms_norm_eps), w, cfg)
    h = rms_norm(x, w.post_attention_layernorm, cfg.rms_norm_eps)
    return x + swiglu(h, w.gate_proj, w.up_proj, w.down_proj)


_DTYPES = {"F32": np.dtype("<f4"), "F16": np.dtype("<f2"), "BF16": np.dtype("<u2")}


@dataclass
class MmapStats:
    tensors_read: int = 0
    bytes_touched: int = 0  # logical stored bytes of tensors requested
    peak_view_bytes: int = 0  # largest single tensor materialized/viewed


class SafetensorsMmapStore:
    """Read-only safetensors via mmap: stream tensors, never load all.

    Only the header is parsed up front.  ``get`` copies exactly one
    tensor out of the mapping as float32 (pages fault in on use; the
    copy lets the mapping close while callers hold the tensor).
    Callers streaming layer
    by layer hold one tensor at a time, so resident weight bytes stay
    bounded by the largest tensor, not the ~15 GB model.
    """

    def __init__(self, path: str | Path):
        self._path = Path(path)
        self._file = open(self._path, "rb")
        try:
            self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            if len(self._mm) < 8:
                raise ValueError("safetensors file too small for header length")
            (header_len,) = struct.unpack("<Q", self._mm[:8])
            if header_len <= 0 or 8 + header_len > len(self._mm):
                raise ValueError("safetensors header length out of bounds")
            header = json.loads(bytes(self._mm[8 : 8 + header_len]))
            if not isinstance(header, dict):
                raise ValueError("safetensors header must be an object")
            self._data_start = 8 + header_len
            self._index: dict[str, tuple[str, tuple[int, ...], int, int]] = {}
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                dtype, shape, offsets = meta["dtype"], tuple(meta["shape"]), meta["data_offsets"]
                if dtype not in _DTYPES:
                    raise ValueError(f"unsupported dtype {dtype!r} for {name}")
                start, end = int(offsets[0]), int(offsets[1])
                count = int(np.prod(shape)) if shape else 1
                if start < 0 or end < start or self._data_start + end > len(self._mm):
                    raise ValueError(f"tensor {name} offsets out of bounds")
                if end - start != count * _DTYPES[dtype].itemsize:
                    raise ValueError(f"tensor {name} byte size != shape*dtype")
                self._index[name] = (dtype, shape, start, end)
        except Exception:
            self.close()
            raise
        self.stats = MmapStats()

    def names(self) -> list[str]:
        return sorted(self._index)

    def shape(self, name: str) -> tuple[int, ...]:
        return self._index[name][1]  # KeyError fail-closed on unknown

    def get(self, name: str) -> np.ndarray:
        dtype, shape, start, end = self._index[name]
        raw = np.frombuffer(
            self._mm, dtype=_DTYPES[dtype],
            count=(end - start) // _DTYPES[dtype].itemsize,
            offset=self._data_start + start,
        ).reshape(shape)
        if dtype == "BF16":
            arr = (raw.astype(np.uint32) << 16).view(np.float32)
        else:
            arr = np.array(raw, dtype=np.float32)
        self.stats.tensors_read += 1
        self.stats.bytes_touched += end - start
        self.stats.peak_view_bytes = max(self.stats.peak_view_bytes, end - start)
        return arr

    def iter_layer(self, cfg: QwenConfig, layer: int):
        """Yield (name, array) for one layer, validating shapes first."""
        shapes = layer_tensor_shapes(cfg, layer)
        for name, shape in shapes.items():
            if self.shape(name) != shape:
                raise ValueError(f"{name} shape {self.shape(name)} != {shape}")
        for name in shapes:
            yield name, self.get(name)

    def close(self) -> None:
        mm = getattr(self, "_mm", None)
        if mm is not None:
            mm.close()
            self._mm = None
        fh = getattr(self, "_file", None)
        if fh is not None:
            fh.close()
            self._file = None

    def __enter__(self) -> "SafetensorsMmapStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
