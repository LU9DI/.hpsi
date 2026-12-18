"""Tiled GQA attention with online softmax (opt-in, exact).

Bottleneck after the queued embed / KV / lm_head / generate / RoPE /
KV-quant slices: both attention paths on the tree materialize the
full score matrix -- ``hpsi.qwen_adapter.gqa_attention`` builds
``[heads, seq, seq]`` scores (and ``np.repeat``s K/V to every Q head),
and the queued KV prefill builds ``[block, kv_heads, group, total]``.
At Qwen2.5-7B geometry (28 Q heads) a 32k prefill score matrix is
28 * 32768**2 * 4 B = 120 GB float32 -- the context-length wall is
the score matrix, not the weights or the KV cache.

This opt-in module computes causal GQA attention in query blocks x
KV blocks with the online-softmax recurrence (running max / running
sum / rescaled accumulator), so:

- peak score residency is one ``[group, q_block, kv_block]`` tile,
  independent of sequence length (``dense_scores_bytes`` = 0);
- K/V are read once per KV head -- never ``np.repeat``ed to Q heads;
- fully-masked tiles (future under causality, or outside an optional
  sliding ``window``) are skipped without touching K/V values;
- ``q_start`` supports chunked prefill / decode against a longer
  cached KV prefix (query row ``i`` sits at position ``q_start+i``);
- math is the same softmax attention as the dense path; results
  differ only by float32 summation order (tested vs a dense oracle),
  so opting in does not change model semantics.  No quality or
  wall-clock claim is made here.

Defaults elsewhere are unchanged -- nothing imports this module yet;
wiring it into the adapter/KV/generate paths is a separate slice.

Fail-closed: shape/dtype/finiteness, GQA divisibility, block sizes,
``q_start``/``window`` ranges, and any query row with zero visible
keys all raise *before* any tile is computed.

Synthetic evidence only -- no weights downloaded
(``downloaded_bytes=0``), FINAL_GO remains BLOCKED, G9
PASS_WITH_RESTRICTIONS unchanged.  A real 7B run stays cloud/CI-only
and separately gated, never the owner's PC.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class TiledAttnStats:
    tiles_computed: int = 0
    tiles_skipped_masked: int = 0
    peak_score_tile_bytes: int = 0
    dense_scores_bytes_materialized: int = 0
    kv_rows_read: int = 0


def dense_score_bytes(heads: int, seq_q: int, seq_kv: int,
                      itemsize: int = 4) -> int:
    """Bytes the dense path would materialize for the score matrix."""
    for name, v in (("heads", heads), ("seq_q", seq_q), ("seq_kv", seq_kv),
                    ("itemsize", itemsize)):
        if type(v) is not int or v <= 0:
            raise ValueError(f"{name} must be a positive int")
    return heads * seq_q * seq_kv * itemsize


def _positive_int(value, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive int")
    return value


def _check(name: str, x) -> np.ndarray:
    arr = np.asarray(x)
    if arr.dtype != np.float32 or arr.ndim != 3:
        raise ValueError(f"{name} must be float32 [heads, seq, head_dim], "
                         f"got dtype={arr.dtype} shape={arr.shape}")
    if 0 in arr.shape:
        raise ValueError(f"{name} dimensions must be positive, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def tiled_gqa_attention(q, k, v, *, q_block: int = 64, kv_block: int = 64,
                        causal: bool = True, q_start: int = 0,
                        window: int | None = None,
                        stats: TiledAttnStats | None = None) -> np.ndarray:
    """Exact GQA attention, ``q`` [heads, seq_q, hd], ``k``/``v``
    [kv_heads, seq_kv, hd] -> [heads, seq_q, hd] float32.

    Query row ``i`` is at absolute position ``q_start + i``; with
    ``causal`` it sees keys ``<= q_start + i``; with ``window`` it
    additionally only sees keys ``> q_start + i - window``.
    """
    q = _check("q", q)
    k = _check("k", k)
    v = _check("v", v)
    heads, seq_q, hd = q.shape
    kv_heads, seq_kv, k_hd = k.shape
    if v.shape != k.shape:
        raise ValueError(f"v shape {v.shape} must equal k shape {k.shape}")
    if k_hd != hd:
        raise ValueError(f"k head_dim {k_hd} != q head_dim {hd}")
    if heads % kv_heads:
        raise ValueError("Q heads must be a multiple of KV heads (GQA)")
    q_block = _positive_int(q_block, "q_block")
    kv_block = _positive_int(kv_block, "kv_block")
    if type(causal) is not bool:
        raise ValueError("causal must be bool")
    if type(q_start) is not int or q_start < 0:
        raise ValueError("q_start must be a non-negative int")
    if window is not None:
        window = _positive_int(window, "window")
    # Every query row must see at least one key (fail before compute).
    first_pos, last_pos = q_start, q_start + seq_q - 1
    lo_visible = 0 if window is None else max(0, first_pos - window + 1)
    hi_visible = seq_kv - 1 if not causal else min(seq_kv - 1, first_pos)
    if lo_visible > hi_visible:
        raise ValueError("first query row has zero visible keys")
    if window is not None and last_pos - window >= seq_kv - 1:
        raise ValueError("last query row has zero visible keys (window)")

    group = heads // kv_heads
    scale = np.float32(1.0 / math.sqrt(hd))
    out = np.empty((heads, seq_q, hd), dtype=np.float32)

    for kv_head in range(kv_heads):
        qh = q[kv_head * group:(kv_head + 1) * group]      # [g, sq, hd]
        kh, vh = k[kv_head], v[kv_head]                    # [skv, hd]
        for qs in range(0, seq_q, q_block):
            qe = min(qs + q_block, seq_q)
            qb = qh[:, qs:qe]                              # [g, bq, hd]
            pos = q_start + qs + np.arange(qe - qs)        # [bq]
            acc = np.zeros((group, qe - qs, hd), dtype=np.float32)
            run_max = np.full((group, qe - qs), -np.inf, dtype=np.float32)
            run_sum = np.zeros((group, qe - qs), dtype=np.float32)
            for ks in range(0, seq_kv, kv_block):
                ke = min(ks + kv_block, seq_kv)
                if causal and ks > pos[-1]:
                    if stats is not None:
                        stats.tiles_skipped_masked += 1
                    continue
                if window is not None and ke - 1 <= pos[0] - window:
                    if stats is not None:
                        stats.tiles_skipped_masked += 1
                    continue
                scores = np.einsum("gqd,kd->gqk", qb, kh[ks:ke]) * scale
                key_pos = ks + np.arange(ke - ks)
                if causal:
                    scores = np.where(key_pos[None, None, :] > pos[None, :, None],
                                      np.float32(-np.inf), scores)
                if window is not None:
                    scores = np.where(key_pos[None, None, :] <= pos[None, :, None] - window,
                                      np.float32(-np.inf), scores)
                tile_max = scores.max(axis=-1)
                new_max = np.maximum(run_max, tile_max)
                # Rows whose tile is fully masked keep exp(-inf)=0 below;
                # guard the rescale factor against -inf - -inf = nan.
                finite = np.isfinite(new_max)
                safe_max = np.where(finite, new_max, np.float32(0.0))
                alpha = np.where(finite, np.exp(run_max - safe_max),
                                 np.float32(0.0)).astype(np.float32)
                alpha = np.where(np.isfinite(run_max), alpha, np.float32(0.0))
                p = np.exp(scores - safe_max[:, :, None]).astype(np.float32)
                p = np.where(np.isfinite(scores), p, np.float32(0.0))
                acc = acc * alpha[:, :, None] + np.einsum("gqk,kd->gqd", p, vh[ks:ke])
                run_sum = run_sum * alpha + p.sum(axis=-1)
                run_max = new_max
                if stats is not None:
                    stats.tiles_computed += 1
                    stats.kv_rows_read += ke - ks
                    stats.peak_score_tile_bytes = max(
                        stats.peak_score_tile_bytes, scores.nbytes)
            if not np.all(run_sum > 0):
                raise ValueError("query row with zero visible keys")
            out[kv_head * group:(kv_head + 1) * group, qs:qe] = \
                acc / run_sum[:, :, None]
    return out
