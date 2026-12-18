"""Synthetic evidence for the end-to-end greedy generation loop.

Toy geometry only, deterministic synthetic weights, no download
(downloaded_bytes=0).  Verifies token-for-token equivalence with the
naive full-sequence oracle and prefill-chunk invariance.  This is
composition evidence, not a real-model quality/latency claim;
Qwen2.5-7B is NOT running and FINAL_GO remains BLOCKED.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from hpsi.qwen_adapter import QwenConfig, forward_layer, rms_norm
from hpsi.qwen_generate import (
    build_generate_evidence,
    generate_greedy,
    synthetic_model,
)


def main() -> int:
    evidence = build_generate_evidence()

    cfg = QwenConfig(hidden_size=64, intermediate_size=128,
                     num_hidden_layers=3, num_attention_heads=8,
                     num_key_value_heads=2, vocab_size=512)
    layers, embed_p, head_p, norm_w, dense_embed, dense_head = \
        synthetic_model(cfg)
    rng = np.random.default_rng(20261219)
    prompt = [int(t) for t in rng.integers(0, cfg.vocab_size, 37)]
    result = generate_greedy(
        cfg, layers, embed_provider=embed_p, lm_head_provider=head_p,
        final_norm_weight=norm_w, prompt_ids=prompt, max_new_tokens=24,
        prefill_chunk=8, tile_rows=64)

    ids, oracle = list(prompt), []
    for _ in range(24):
        hidden = dense_embed[ids].astype(np.float32)
        for w in layers:
            hidden = forward_layer(hidden, w, cfg)
        normed = rms_norm(hidden[-1], norm_w, cfg.rms_norm_eps)
        token = int(np.argmax(dense_head @ normed))
        oracle.append(token)
        ids.append(token)
    evidence["oracle_token_match"] = list(result.token_ids) == oracle
    if not evidence["oracle_token_match"]:
        evidence["verdict"] = "FALHOU"

    out = (Path(__file__).parent / "results"
           / "qwen_generate_loop_20261218.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(json.dumps(evidence, indent=2, sort_keys=True))
    return 0 if evidence["verdict"] == "PASSOU" else 1


if __name__ == "__main__":
    raise SystemExit(main())
