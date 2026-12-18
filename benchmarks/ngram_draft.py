"""Synthetic, labelled evidence for the n-gram draft (downloaded_bytes=0).

Oracle simulation: a "target" whose true continuation is the next
tokens of a synthetic stream.  Each step the drafter proposes k
tokens; accepted = longest prefix matching the true continuation
(greedy-verifier semantics); the step emits accepted+1 tokens (bonus
token) per target forward.  This measures draft quality on synthetic
streams only -- NOT a real model, latency, or acceptance rate.
"""
import json
import random

from hpsi.ngram_draft import NGramDraft


def copy_heavy_stream(rng, n_chunks=400):
    """Prompt with repeated spans + generation copying from it (RAG-like)."""
    pool = [[rng.randrange(8000) for _ in range(rng.randrange(8, 30))]
            for _ in range(60)]
    prompt = []
    for _ in range(120):
        prompt.extend(rng.choice(pool))
    gen = []
    for _ in range(n_chunks):
        if rng.random() < 0.75:
            gen.extend(rng.choice(pool))
        else:
            gen.extend(rng.randrange(8000) for _ in range(rng.randrange(3, 12)))
    return prompt, gen


def novel_stream(rng, n=4000):
    """Control: uniform random tokens -- nothing to copy (negative case)."""
    return [rng.randrange(8000) for _ in range(2000)], \
           [rng.randrange(8000) for _ in range(n)]


def simulate(prompt, gen, k=8):
    d = NGramDraft(enabled=True, min_n=2, max_n=5, max_draft=k)
    d.extend(prompt)
    pos = forwards = proposed = accepted = nonempty = 0
    while pos < len(gen):
        p = d.propose(k)
        forwards += 1
        if p.tokens:
            nonempty += 1
            proposed += len(p.tokens)
            acc = 0
            while (acc < len(p.tokens) and pos + acc < len(gen)
                   and p.tokens[acc] == gen[pos + acc]):
                acc += 1
            accepted += acc
            d.record_outcome(acc)
            emit = gen[pos:pos + acc + 1]
        else:
            emit = gen[pos:pos + 1]
        d.extend(emit)
        pos += len(emit)
    st = d.stats()
    return {
        "gen_tokens": len(gen),
        "target_forwards": forwards,
        "tokens_per_forward": round(len(gen) / forwards, 3),
        "forwards_vs_autoregressive": round(forwards / len(gen), 3),
        "nonempty_proposals": nonempty,
        "proposed_tokens": proposed,
        "accepted_tokens": accepted,
        "acceptance_rate": round(accepted / proposed, 3) if proposed else None,
        "index_entries": st["index_entries"],
        "index_bytes_estimate": st["index_bytes_estimate"],
        "matched_n_hist": st["matched_n_hist"],
    }


if __name__ == "__main__":
    rng = random.Random(20261218)
    out = {"downloaded_bytes": 0, "weights_loaded": 0, "synthetic": True}
    for name, (prompt, gen) in {
        "copy_heavy": copy_heavy_stream(rng),
        "novel_control": novel_stream(rng),
    }.items():
        for k in (4, 8):
            out[f"{name}_k{k}"] = simulate(prompt, gen, k=k)
    print(json.dumps(out, indent=2))
