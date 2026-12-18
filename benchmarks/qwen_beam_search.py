"""Synthetic evidence for sparse-candidate beam search (night19).

No weights, no downloads (downloaded_bytes=0), no quality/latency/7B
claim. Compares candidate bookkeeping volume: dense [beam, vocab]
float32 log-probs per step vs sparse top-k rows actually consumed,
and checks the search recovers a planted best sequence exactly.
"""
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hpsi.qwen_beam_search import BeamSearch

VOCAB = 151936          # Qwen2.5 vocab geometry (formula only)
BEAM, TOPK, STEPS, EOS = 8, 32, 128, VOCAB - 1


def main():
    rng = random.Random(20261218)
    planted = [rng.randrange(VOCAB - 1) for _ in range(STEPS - 1)] + [EOS]
    bs = BeamSearch(beam_width=BEAM, eos_token_ids=[EOS],
                    max_new_tokens=STEPS, vocab_size=VOCAB, enabled=True)
    consumed = 0
    prefixes = [()]
    for step in range(STEPS):
        rows = []
        for prefix in prefixes:
            ids = set()
            while len(ids) < TOPK - 1:
                ids.add(rng.randrange(VOCAB - 1))
            # Planted continuation is near-certain from the planted prefix.
            nxt = planted[step] if prefix == tuple(planted[:step]) else EOS
            ids.discard(nxt)
            row = [(t, -rng.uniform(2.0, 9.0)) for t in ids]
            row.append((nxt, -0.001 if nxt != EOS or step == STEPS - 1
                        else -9.0))
            rows.append(row)
            consumed += len(row)
        result = bs.step(rows)
        prefixes = [h.tokens for h in result.live]
        if result.done:
            break
    best = bs.best(1)[0]
    dense_bytes_per_step = BEAM * VOCAB * 4
    out = {
        "synthetic": True,
        "downloaded_bytes": 0,
        "vocab_geometry": VOCAB,
        "beam_width": BEAM,
        "topk_per_beam": TOPK,
        "steps": STEPS,
        "candidates_consumed_total": consumed,
        "dense_candidates_per_step": BEAM * VOCAB,
        "dense_float32_bytes_per_step_avoided": dense_bytes_per_step,
        "sparse_candidates_per_step_max": BEAM * TOPK,
        "planted_sequence_recovered_exactly": best.tokens == tuple(planted),
        "best_finished": best.finished,
        "best_cum_logprob": round(best.cum_logprob, 6),
        "verdict": "PASSOU" if best.tokens == tuple(planted) else "FALHOU",
        "claims": "none: no quality/latency/7B claim; bookkeeping only",
    }
    print(json.dumps(out, indent=2))
    return 0 if out["verdict"] == "PASSOU" else 1


if __name__ == "__main__":
    raise SystemExit(main())
