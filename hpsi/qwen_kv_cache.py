"""GQA KV cache + incremental decode for the Qwen path (opt-in).

Bottleneck after the Qwen adapter (#167) and gate/up fusion (#169):
``hpsi.qwen_adapter.gqa_attention`` is full-sequence only.  Generating
one token at a time through it re-projects Q/K/V for the whole prefix
on every step, and it materializes the grouped KV heads expanded to
all Q heads (``np.repeat``: 7x on Qwen2.5-7B, 28 Q / 4 KV heads).

This module is the opt-in decode path; default paths are unchanged:

- ``GQAKVCache`` preallocates K/V once at KV-head geometry
  ``[kv_heads, max_seq, head_dim]`` float32 -- never expanded to Q
  heads (``expanded_kv_bytes_materialized=0`` in the stats);
- ``prefill_attention`` fills the cache from a prompt block (chunked
  prefill works: later blocks attend causally to earlier ones);
- ``decode_attention_step`` projects exactly one token, applies RoPE
  at its absolute position, appends its K/V and attends over the
  cache with grouped einsum (each KV head serves its Q group in
  place, no repeat);
- ``forward_layer_prefill`` / ``forward_layer_decode_step`` compose
  RMSNorm + cached attention + the block-fused gate/up SwiGLU (#169).

Fail-closed: cache overflow, position mismatch, wrong shapes,
non-float32 attention inputs/weights and non-finite values raise
before the cache is mutated, so a rejected step leaves the cache
exactly as it was.  Equivalence with the full-sequence reference is
numerical (grouped accumulation order), tested against
``gqa_attention`` / ``forward_layer`` on every prefix row.

Synthetic evidence only -- no weights downloaded, no real-model
quality/latency claim, FINAL_GO remains BLOCKED.  A real 7B run
stays cloud/CI-only and separately gated, never the owner's PC.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from hpsi.qwen_adapter import (
    QwenConfig,
    QwenLayerWeights,
    apply_rope,
    rms_norm,
)
from hpsi.qwen_gateup import swiglu_gateup_fused

# Pre-declared objective gate for the synthetic evidence manifest.
GATE_MAX_ABS_ERR = 1e-5
GATE_MIN_KV_SAVING_X = 4.0  # expanded/MHA KV bytes / cached KV bytes
GATE_MIN_PROJECTED_REDUCTION_X = 4.0  # naive re-projection / cached


def _positive_int(value, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive int")
    return value


def kv_cache_bytes(cfg: QwenConfig, seq_len: int, *, layers: int = 1,
                   itemsize: int = 4) -> int:
    """Stored K+V bytes at KV-head geometry (no Q-head expansion)."""
    seq_len = _positive_int(seq_len, "seq_len")
    layers = _positive_int(layers, "layers")
    itemsize = _positive_int(itemsize, "itemsize")
    return (layers * 2 * cfg.num_key_value_heads * seq_len
            * cfg.head_dim * itemsize)


@dataclass
class DecodeStats:
    tokens_projected: int = 0  # rows run through Q/K/V projections
    positions_attended: int = 0  # sum of cache lengths attended over
    expanded_kv_bytes_materialized: int = 0  # grouped einsum, no repeat
    cache_used_bytes: int = 0
    cache_capacity_bytes: int = 0


class GQAKVCache:
    """Preallocated per-layer K/V cache at KV-head geometry, float32."""

    def __init__(self, cfg: QwenConfig, max_seq: int):
        self.cfg = cfg
        self.max_seq = _positive_int(max_seq, "max_seq")
        shape = (cfg.num_key_value_heads, self.max_seq, cfg.head_dim)
        self._k = np.zeros(shape, dtype=np.float32)
        self._v = np.zeros(shape, dtype=np.float32)
        self.length = 0

    @property
    def capacity_bytes(self) -> int:
        return int(self._k.nbytes + self._v.nbytes)

    @property
    def used_bytes(self) -> int:
        return kv_cache_bytes(self.cfg, self.length) if self.length else 0

    def reset(self) -> None:
        self.length = 0

    def keys(self) -> np.ndarray:
        """View of cached K ``[kv_heads, length, head_dim]`` (RoPE'd)."""
        return self._k[:, : self.length]

    def values(self) -> np.ndarray:
        return self._v[:, : self.length]

    def append_block(self, k_block, v_block) -> None:
        """Append ``[seq, kv_heads, head_dim]`` K/V; fail-closed.

        Every check runs before any write, so a rejected block leaves
        ``length`` and the cached prefix untouched.
        """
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
            raise ValueError("KV cache is float32-only; refusing silent cast")
        if not (np.all(np.isfinite(k_block))
                and np.all(np.isfinite(v_block))):
            raise ValueError("k_block/v_block contain non-finite values")
        seq = k_block.shape[0]
        if self.length + seq > self.max_seq:
            raise ValueError(
                f"KV cache overflow: {self.length}+{seq} > {self.max_seq}")
        start = self.length
        self._k[:, start:start + seq] = k_block.transpose(1, 0, 2)
        self._v[:, start:start + seq] = v_block.transpose(1, 0, 2)
        self.length = start + seq


def _validate_block(x, w: QwenLayerWeights, cfg: QwenConfig,
                    cache: GQAKVCache) -> np.ndarray:
    if cache.cfg != cfg:
        raise ValueError("cache config != layer config")
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != cfg.hidden_size:
        raise ValueError(f"x must be [seq>0, {cfg.hidden_size}], got {x.shape}")
    if x.dtype != np.float32:
        raise ValueError("cached attention is float32-only; refusing cast")
    if not np.all(np.isfinite(x)):
        raise ValueError("x contains non-finite values")
    w.validate(cfg)
    for name in ("q_proj", "q_bias", "k_proj", "k_bias",
                 "v_proj", "v_bias", "o_proj"):
        if np.asarray(getattr(w, name)).dtype != np.float32:
            raise ValueError(f"{name} must be float32 on the cached path")
    if cache.length + x.shape[0] > cache.max_seq:
        raise ValueError(
            f"KV cache overflow: {cache.length}+{x.shape[0]} "
            f"> {cache.max_seq}")
    return x


def _attention_block(x, w, cfg, cache, stats) -> np.ndarray:
    """Project one block, append its K/V, attend grouped (no repeat)."""
    x = _validate_block(x, w, cfg, cache)
    seq = x.shape[0]
    heads, kv, hd = (cfg.num_attention_heads,
                     cfg.num_key_value_heads, cfg.head_dim)
    start = cache.length
    positions = np.arange(start, start + seq)
    q = (x @ w.q_proj.T + w.q_bias).reshape(seq, heads, hd)
    k = (x @ w.k_proj.T + w.k_bias).reshape(seq, kv, hd)
    v = (x @ w.v_proj.T + w.v_bias).reshape(seq, kv, hd)
    q = apply_rope(q.transpose(1, 0, 2), positions,
                   cfg.rope_theta).transpose(1, 0, 2)
    k = apply_rope(k.transpose(1, 0, 2), positions,
                   cfg.rope_theta).transpose(1, 0, 2)
    # append_block re-validates (finite/dtype/overflow) before writing.
    cache.append_block(np.ascontiguousarray(k, dtype=np.float32),
                       np.ascontiguousarray(v, dtype=np.float32))
    # Grouped attention in place: q [seq, kv, group, hd] against the
    # cached [kv, total, hd] -- the KV heads are never repeated.
    q_grouped = q.reshape(seq, kv, cfg.gqa_group, hd)
    scores = np.einsum("skgd,ktd->skgt", q_grouped, cache.keys())
    scores = scores * np.float32(1.0 / math.sqrt(hd))
    total = cache.length
    future = np.arange(total)[None, :] > positions[:, None]
    scores = np.where(future[:, None, None, :], -np.inf, scores)
    scores = scores - scores.max(axis=-1, keepdims=True)
    attn = np.exp(scores)
    attn /= attn.sum(axis=-1, keepdims=True)
    out = np.einsum("skgt,ktd->skgd", attn, cache.values())
    out = out.reshape(seq, heads * hd)
    if stats is not None:
        stats.tokens_projected += seq
        stats.positions_attended += seq * total
        stats.expanded_kv_bytes_materialized = 0
        stats.cache_used_bytes = cache.used_bytes
        stats.cache_capacity_bytes = cache.capacity_bytes
    return out @ w.o_proj.T


def prefill_attention(x, w, cfg, cache, stats=None) -> np.ndarray:
    """Causal GQA over a prompt block, filling ``cache`` for decode.

    ``x`` is pre-normed ``[seq, hidden]`` float32.  Calling again with
    the next block is chunked prefill: it attends to the cached
    prefix plus its own causal rows.
    """
    return _attention_block(x, w, cfg, cache, stats)


def decode_attention_step(x_token, w, cfg, cache, stats=None,
                          position=None) -> np.ndarray:
    """One decode token: project 1 row, append K/V, attend the cache.

    ``x_token`` is pre-normed ``[hidden]`` or ``[1, hidden]`` float32;
    returns ``[hidden]``.  ``position``, if given, must equal the
    current cache length (the token's absolute position) -- a
    mismatch fails closed before anything is appended.
    """
    if position is not None and position != cache.length:
        raise ValueError(
            f"position {position!r} != cache length {cache.length}")
    x = np.asarray(x_token)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[0] != 1:
        raise ValueError(f"x_token must be one token, got {x.shape}")
    return _attention_block(x, w, cfg, cache, stats)[0]


def forward_layer_prefill(x, w, cfg, cache, block_size=512,
                          stats=None) -> np.ndarray:
    """Qwen decoder layer over a prompt block, filling ``cache``."""
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != cfg.hidden_size:
        raise ValueError(f"x must be [seq>0, {cfg.hidden_size}], got {x.shape}")
    if x.dtype != np.float32 or not np.all(np.isfinite(x)):
        raise ValueError("x must be finite float32 on the cached path")
    attn = prefill_attention(
        rms_norm(x, w.input_layernorm, cfg.rms_norm_eps), w, cfg, cache,
        stats=stats)
    x = x + attn
    h = rms_norm(x, w.post_attention_layernorm, cfg.rms_norm_eps)
    return x + swiglu_gateup_fused(
        h, w.gate_proj, w.up_proj, w.down_proj, block_size=block_size)


def forward_layer_decode_step(x_token, w, cfg, cache, block_size=512,
                              stats=None, position=None) -> np.ndarray:
    """One-token Qwen decoder layer step against ``cache``.

    Returns ``[hidden]``; equals the last row of the full-sequence
    ``forward_layer`` over the same prefix (tested), while projecting
    exactly one token through Q/K/V and the MLP.
    """
    if position is not None and position != cache.length:
        raise ValueError(
            f"position {position!r} != cache length {cache.length}")
    x = np.asarray(x_token)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[0] != 1 or x.shape[1] != cfg.hidden_size:
        raise ValueError(f"x_token must be one [{cfg.hidden_size}] token")
    if x.dtype != np.float32 or not np.all(np.isfinite(x)):
        raise ValueError("x_token must be finite float32 on the cached path")
    attn = decode_attention_step(
        rms_norm(x, w.input_layernorm, cfg.rms_norm_eps)[0], w, cfg,
        cache, stats=stats)
    x = x + attn[None, :]
    h = rms_norm(x, w.post_attention_layernorm, cfg.rms_norm_eps)
    out = x + swiglu_gateup_fused(
        h, w.gate_proj, w.up_proj, w.down_proj, block_size=block_size)
    return out[0]


def _sha256(arr) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()


def build_kv_cache_evidence(seed=20261217, prefill=16, decode=16):
    """Deterministic synthetic evidence manifest (no downloaded weights).

    Reduced geometry with the real GQA ratio shape (8 Q / 2 KV heads,
    group 4): prefill 16 tokens, decode 16 one at a time, compare
    every row against full-sequence ``forward_layer``.  Gate
    pre-declared above: max_abs_err<=1e-5, KV saving>=4x vs the
    expanded/MHA layout, projected-token reduction>=4x vs naive
    full-prefix re-projection per decode step, expanded KV bytes=0.
    """
    from hpsi.qwen_adapter import forward_layer, layer_tensor_shapes

    cfg = QwenConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=8, num_key_value_heads=2, vocab_size=256)
    rng = np.random.default_rng(seed)
    shapes = layer_tensor_shapes(cfg, 0)
    arr = {name: (rng.standard_normal(shape) * 0.05).astype(np.float32)
           for name, shape in shapes.items()}
    p = "model.layers.0"
    w = QwenLayerWeights(
        input_layernorm=np.ones(cfg.hidden_size, dtype=np.float32),
        q_proj=arr[f"{p}.self_attn.q_proj.weight"],
        q_bias=arr[f"{p}.self_attn.q_proj.bias"],
        k_proj=arr[f"{p}.self_attn.k_proj.weight"],
        k_bias=arr[f"{p}.self_attn.k_proj.bias"],
        v_proj=arr[f"{p}.self_attn.v_proj.weight"],
        v_bias=arr[f"{p}.self_attn.v_proj.bias"],
        o_proj=arr[f"{p}.self_attn.o_proj.weight"],
        post_attention_layernorm=np.ones(cfg.hidden_size, dtype=np.float32),
        gate_proj=arr[f"{p}.mlp.gate_proj.weight"],
        up_proj=arr[f"{p}.mlp.up_proj.weight"],
        down_proj=arr[f"{p}.mlp.down_proj.weight"],
    )
    total = prefill + decode
    x = rng.standard_normal((total, cfg.hidden_size)).astype(np.float32)
    reference = forward_layer(x, w, cfg)
    cache = GQAKVCache(cfg, max_seq=total)
    stats = DecodeStats()
    rows = [forward_layer_prefill(x[:prefill], w, cfg, cache,
                                  block_size=32, stats=stats)]
    for i in range(prefill, total):
        rows.append(forward_layer_decode_step(
            x[i], w, cfg, cache, block_size=32, stats=stats)[None, :])
    cached = np.concatenate(rows, axis=0)
    max_abs_err = float(np.max(np.abs(cached - reference)))
    cached_bytes = kv_cache_bytes(cfg, total)
    expanded_bytes = (2 * cfg.num_attention_heads * total
                      * cfg.head_dim * 4)
    kv_saving_x = expanded_bytes / cached_bytes
    # Naive decode re-projects the whole prefix per generated token.
    naive_projected = prefill + sum(range(prefill + 1, total + 1))
    projected_reduction_x = naive_projected / stats.tokens_projected
    real = QwenConfig()
    verdict = (
        "PASSOU"
        if max_abs_err <= GATE_MAX_ABS_ERR
        and kv_saving_x >= GATE_MIN_KV_SAVING_X
        and projected_reduction_x >= GATE_MIN_PROJECTED_REDUCTION_X
        and stats.expanded_kv_bytes_materialized == 0
        and stats.tokens_projected == total
        else "REPROVOU"
    )
    return {
        "slice": "qwen-gqa-kv-cache-decode",
        "synthetic_only": True,
        "downloaded_bytes": 0,
        "final_go": "BLOCKED",
        "seed": seed,
        "shapes": {"hidden": cfg.hidden_size, "heads": cfg.num_attention_heads,
                   "kv_heads": cfg.num_key_value_heads,
                   "head_dim": cfg.head_dim, "prefill": prefill,
                   "decode": decode},
        "max_abs_err": max_abs_err,
        "cache_capacity_bytes": cache.capacity_bytes,
        "cache_used_bytes": cache.used_bytes,
        "expanded_kv_bytes_if_repeated": expanded_bytes,
        "expanded_kv_bytes_materialized": stats.expanded_kv_bytes_materialized,
        "kv_saving_x": kv_saving_x,
        "tokens_projected_cached": stats.tokens_projected,
        "tokens_projected_naive_recompute": naive_projected,
        "projected_reduction_x": projected_reduction_x,
        "real_qwen25_7b_kv_bytes_per_token_all_layers_f32":
            kv_cache_bytes(real, 1, layers=real.num_hidden_layers),
        "real_qwen25_7b_kv_bytes_ctx8192_all_layers_bf16":
            kv_cache_bytes(real, 8192, layers=real.num_hidden_layers,
                           itemsize=2),
        "gate": {
            "max_abs_err_lte": GATE_MAX_ABS_ERR,
            "kv_saving_x_gte": GATE_MIN_KV_SAVING_X,
            "projected_reduction_x_gte": GATE_MIN_PROJECTED_REDUCTION_X,
            "expanded_kv_bytes_materialized_eq": 0,
            "verdict": verdict,
        },
        "sha256": {"x": _sha256(x), "reference_out": _sha256(reference),
                   "cached_out": _sha256(cached)},
    }
