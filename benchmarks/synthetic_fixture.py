"""Deterministic synthetic fixture — PRE-G0 ONLY, never G0 evidence.

The alloc protocol prohibits downloading the real fixture/checkpoint
and reserves verdicts for fresh real slices. This fixture exists so
the encode -> container -> kernel -> perplexity path can be executed
and regression-tested with no external inputs. Any number produced
from it is synthetic/pre-G0: it cannot approve G0, substitute for
T17/T18 real-artifact evidence, or support a compression/quality
claim. See docs/decisions/2026-12-15-g0-09-proposal.md.
"""
from __future__ import annotations

import hashlib

import numpy as np

SEED = 20261215
VOCAB, HIDDEN, LAYERS = 64, 512, 1


def synthetic_weights(seed: int = SEED) -> dict[str, np.ndarray]:
    """GPT-NeoX-shaped weights (1 layer), fully determined by `seed`."""
    rng = np.random.default_rng(seed)
    w: dict[str, np.ndarray] = {}

    def mat(*shape: int) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.02).astype(np.float32)

    w["gpt_neox.embed_in.weight"] = mat(VOCAB, HIDDEN)
    w["embed_out.weight"] = mat(VOCAB, HIDDEN)
    for layer in range(LAYERS):
        p = f"gpt_neox.layers.{layer}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            w[p + norm + ".weight"] = np.ones(HIDDEN, np.float32)
            w[p + norm + ".bias"] = np.zeros(HIDDEN, np.float32)
        w[p + "attention.query_key_value.weight"] = mat(3 * HIDDEN, HIDDEN)
        w[p + "attention.query_key_value.bias"] = np.zeros(3 * HIDDEN, np.float32)
        w[p + "attention.dense.weight"] = mat(HIDDEN, HIDDEN)
        w[p + "attention.dense.bias"] = np.zeros(HIDDEN, np.float32)
        w[p + "mlp.dense_h_to_4h.weight"] = mat(4 * HIDDEN, HIDDEN)
        w[p + "mlp.dense_h_to_4h.bias"] = np.zeros(4 * HIDDEN, np.float32)
        w[p + "mlp.dense_4h_to_h.weight"] = mat(HIDDEN, 4 * HIDDEN)
        w[p + "mlp.dense_4h_to_h.bias"] = np.zeros(HIDDEN, np.float32)
    w["gpt_neox.final_layer_norm.weight"] = np.ones(HIDDEN, np.float32)
    w["gpt_neox.final_layer_norm.bias"] = np.zeros(HIDDEN, np.float32)
    return w


def synthetic_ids(n: int = 512, seed: int = SEED) -> np.ndarray:
    """Deterministic token ids in [0, VOCAB). Not real text."""
    return np.random.default_rng(seed + 1).integers(0, VOCAB, size=n)


def manifest(weights: dict[str, np.ndarray]) -> dict:
    """Content hashes so a synthetic run can prove which fixture it used."""
    return {
        "kind": "synthetic-pre-g0",
        "g0_evidence": False,
        "tensors": {
            name: hashlib.sha256(
                np.ascontiguousarray(arr, dtype=np.float32).tobytes()
            ).hexdigest()
            for name, arr in sorted(weights.items())
        },
    }
