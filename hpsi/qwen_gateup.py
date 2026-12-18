"""Fused gate/up SwiGLU for the Qwen path: block-bounded intermediates.

Pre-registered slice (docs/decisions/2026-12-17-qwen-gateup-fusion.md):
the reference ``hpsi.qwen_adapter.swiglu`` materializes two full
``[seq, intermediate]`` activations (gate and up) plus their product
before the down projection.  On Qwen2.5-7B geometry that is
``seq * 18944`` float32 per buffer.  This module computes the same
SwiGLU in blocks over the intermediate dimension:

    out += (silu(x @ gate[block].T) * (x @ up[block].T)) @ down[:, block].T

so named activation buffers are bounded by ``seq * block_size``
instead of ``seq * intermediate``.  Weight slices are views (no dense
weight copy, no concatenated gate+up matrix): dense weight bytes
materialized = 0 on the fused path.  Accumulation order differs from
the reference, so equivalence is numerical (tested), not bitwise.

Safe fallback: non-float32 inputs fall back to the unfused reference
formula and say so in the stats; shape/non-finite/block errors fail
closed.  Synthetic evidence only -- no weights downloaded, no
real-model quality/latency claim, FINAL_GO remains BLOCKED.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

# Pre-declared objective gate for the synthetic evidence manifest.
GATE_MAX_ABS_ERR = 1e-5
GATE_MIN_INTERMEDIATE_REDUCTION = 4.0  # full / peak named buffers


@dataclass
class GateUpStats:
    blocks: int = 0
    peak_intermediate_bytes: int = 0  # named gate+up buffers, float32
    full_intermediate_bytes: int = 0  # reference gate+up buffers
    dense_weight_bytes_materialized: int = 0
    fallback_used: bool = False


def _validate(x, gate, up, down, block_size):
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("block_size must be a positive int")
    x, gate, up, down = (np.asarray(a) for a in (x, gate, up, down))
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"x must be [seq>0, hidden], got {x.shape}")
    if gate.ndim != 2 or up.shape != gate.shape:
        raise ValueError(f"gate/up must share [inter, hidden], got {gate.shape}/{up.shape}")
    inter, hidden = gate.shape
    if x.shape[1] != hidden or down.shape != (hidden, inter):
        raise ValueError(
            f"shape mismatch x{x.shape} gate{gate.shape} down{down.shape}"
        )
    for name, arr in (("x", x), ("gate", gate), ("up", up), ("down", down)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values")
    return x, gate, up, down


def swiglu_reference(x, gate, up, down):
    """Unfused reference: silu(x@gate.T) * (x@up.T) @ down.T (float32)."""
    x = np.asarray(x, dtype=np.float32)
    g = x @ np.asarray(gate, dtype=np.float32).T
    return (g / (1.0 + np.exp(-g)) * (x @ np.asarray(up, dtype=np.float32).T)) @ np.asarray(
        down, dtype=np.float32
    ).T


def swiglu_gateup_fused(x, gate, up, down, block_size=512, stats=None):
    """SwiGLU with gate/up fused per intermediate block.

    Returns float32 ``[seq, hidden]``.  If ``stats`` (GateUpStats) is
    given it is filled with block count, named-buffer peak vs the
    reference's full intermediate, dense bytes (0 fused) and whether
    the safe fallback ran.
    """
    x, gate, up, down = _validate(x, gate, up, down, block_size)
    seq, inter = x.shape[0], gate.shape[0]
    if stats is not None:
        stats.full_intermediate_bytes = 2 * seq * inter * 4
        stats.dense_weight_bytes_materialized = 0
    if any(a.dtype != np.float32 for a in (x, gate, up, down)):
        # Safe fallback: never silently cast-copy dense weights into a
        # fused layout; run the reference formula and disclose it.
        if stats is not None:
            stats.fallback_used = True
            stats.blocks = 1
            stats.peak_intermediate_bytes = stats.full_intermediate_bytes
        return swiglu_reference(x, gate, up, down)

    out = np.zeros((seq, gate.shape[1]), dtype=np.float32)
    peak = 0
    blocks = 0
    for start in range(0, inter, block_size):
        end = min(start + block_size, inter)
        g = x @ gate[start:end].T  # [seq, block] view-sliced weights
        u = x @ up[start:end].T
        peak = max(peak, g.nbytes + u.nbytes)
        # silu(g) * u, in place on g with a stable sigmoid:
        # s = exp(-|g|); sigmoid = 1/(1+s) if g>=0 else s/(1+s).
        s = np.exp(-np.abs(g))
        sig = np.where(g >= 0, 1.0 / (1.0 + s), s / (1.0 + s))
        g *= sig
        g *= u
        out += g @ down[:, start:end].T
        blocks += 1
    if stats is not None:
        stats.blocks = blocks
        stats.peak_intermediate_bytes = peak
        stats.fallback_used = False
    return out


def forward_layer_fused(x, w, cfg, block_size=512, stats=None):
    """Qwen decoder layer with fused gate/up MLP (opt-in path).

    Attention/RMSNorm are the adapter's; only the SwiGLU MLP swaps to
    the block-fused kernel.  Default ``forward_layer`` is unchanged.
    """
    from hpsi.qwen_adapter import gqa_attention, rms_norm

    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != cfg.hidden_size or x.shape[0] == 0:
        raise ValueError(f"x must be [seq>0, {cfg.hidden_size}], got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("x contains non-finite values")
    w.validate(cfg)
    x = x + gqa_attention(rms_norm(x, w.input_layernorm, cfg.rms_norm_eps), w, cfg)
    h = rms_norm(x, w.post_attention_layernorm, cfg.rms_norm_eps)
    return x + swiglu_gateup_fused(
        h, w.gate_proj, w.up_proj, w.down_proj, block_size=block_size, stats=stats
    )


def _sha256(arr) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()


def build_gateup_evidence(seed=20261217, seq=8, hidden=64, inter=256, block_size=32):
    """Deterministic synthetic evidence manifest (no downloaded weights).

    Gate pre-declared above: max_abs_err <= 1e-5, named intermediate
    reduction >= 4x, dense_weight_bytes_materialized == 0, no fallback.
    Hashes cover the exact float32 inputs/outputs of this run; BLAS
    summation order may vary by environment, so hashes are provenance
    for the recorded run, while the gate thresholds are the contract
    re-checked by tests in any environment.
    """
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((seq, hidden)).astype(np.float32)
    gate = (rng.standard_normal((inter, hidden)) * 0.05).astype(np.float32)
    up = (rng.standard_normal((inter, hidden)) * 0.05).astype(np.float32)
    down = (rng.standard_normal((hidden, inter)) * 0.05).astype(np.float32)
    stats = GateUpStats()
    fused = swiglu_gateup_fused(x, gate, up, down, block_size=block_size, stats=stats)
    ref = swiglu_reference(x, gate, up, down)
    max_abs = float(np.max(np.abs(fused - ref)))
    denom = float(np.max(np.abs(ref))) or 1.0
    reduction = stats.full_intermediate_bytes / stats.peak_intermediate_bytes
    passed = (
        max_abs <= GATE_MAX_ABS_ERR
        and reduction >= GATE_MIN_INTERMEDIATE_REDUCTION
        and stats.dense_weight_bytes_materialized == 0
        and not stats.fallback_used
    )
    return {
        "slice": "qwen-gateup-fusion",
        "synthetic_only": True,
        "downloaded_bytes": 0,
        "seed": seed,
        "shapes": {"seq": seq, "hidden": hidden, "intermediate": inter},
        "block_size": block_size,
        "blocks": stats.blocks,
        "sha256": {
            "x": _sha256(x), "gate": _sha256(gate), "up": _sha256(up),
            "down": _sha256(down), "fused_out": _sha256(fused),
            "reference_out": _sha256(ref),
        },
        "max_abs_err": max_abs,
        "max_rel_err_vs_ref_peak": max_abs / denom,
        "peak_intermediate_bytes": stats.peak_intermediate_bytes,
        "full_intermediate_bytes": stats.full_intermediate_bytes,
        "intermediate_reduction_x": reduction,
        "dense_weight_bytes_materialized": stats.dense_weight_bytes_materialized,
        "fallback_used": stats.fallback_used,
        "gate": {
            "max_abs_err_lte": GATE_MAX_ABS_ERR,
            "intermediate_reduction_x_gte": GATE_MIN_INTERMEDIATE_REDUCTION,
            "dense_weight_bytes_materialized_eq": 0,
            "verdict": "PASSOU" if passed else "FALHOU",
        },
        "final_go": "BLOCKED",
    }
