#!/usr/bin/env python3
"""Fixture v1-minimal + offline gate (<30s) + oracle PPL ablation / per-layer budget.

SYNTHETIC rehearsal only: deterministic in-memory pseudo-model, no download,
no canonical fixture, synthetic_is_evidence=false. It validates the *method*
(oracle one-layer-at-a-time ablation -> sensitivity -> bit-budget allocation
vs uniform, timed offline) so the same gate can run unchanged on the real
canonical fixture once Lucas provides it. It never establishes G0/G9/GO,
real perplexity, or rate-distortion on a real tensor.
Exit: 0 gate pass (local synthetic), 1 refused/fail.
"""
import hashlib, json, math, random, struct, sys, time

SEED, LAYERS, DIM, VOCAB, TOKENS = 20261216, 6, 24, 64, 512
LOW_BITS, AVG_BITS_BUDGET, TIME_BUDGET_S = 2, 4.0, 30.0
# Per-layer scale spread makes sensitivities genuinely differ (oracle signal).
LAYER_SCALES = [3.0, 0.4, 2.2, 0.3, 1.4, 0.5]

def build_fixture():
    rng = random.Random(SEED)
    weights = [[[rng.gauss(0, LAYER_SCALES[l]) for _ in range(DIM)]
                for _ in range(VOCAB)] for l in range(LAYERS)]
    corpus = [rng.randrange(VOCAB) for _ in range(TOKENS)]
    raw = b"".join(struct.pack("<f", w) for layer in weights
                   for row in layer for w in row)
    manifest = {"schema": "hpsi-fixture-v1-minimal/1", "synthetic": True,
                "synthetic_is_evidence": False, "seed": SEED,
                "layers": LAYERS, "dim": DIM, "vocab": VOCAB,
                "tokens": TOKENS, "weight_bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "canonical_fixture": "NOT-PRESENT (unchanged)"}
    return weights, corpus, manifest

def quantize(layer, bits):
    flat = [w for row in layer for w in row]
    peak = max(abs(w) for w in flat) or 1.0
    levels = (1 << bits) - 1
    step = 2 * peak / levels
    return [[round((w + peak) / step) * step - peak for w in row]
            for row in layer]

DIR = [[math.sin((t + 1) * (d + 1) * 0.37) / DIM for d in range(DIM)]
       for t in range(VOCAB)]

def contrib(layer):
    return [[sum(layer[v][d] * DIR[t][d] for d in range(DIM))
             for v in range(VOCAB)] for t in range(VOCAB)]

def perplexity_from(contribs, corpus):
    total = 0.0
    for i in range(len(corpus) - 1):
        t, nxt = corpus[i], corpus[i + 1]
        logits = [sum(c[t][v] for c in contribs) for v in range(VOCAB)]
        m = max(logits)
        total += m + math.log(sum(math.exp(x - m) for x in logits)) - logits[nxt]
    return math.exp(total / (len(corpus) - 1))

def allocate(sensitivities, avg_bits):
    """Greedy: start all at 2 bits, spend remaining budget where oracle
    sensitivity per extra bit is highest. Returns per-layer bits."""
    bits = [2] * LAYERS
    remaining = int(round(avg_bits * LAYERS)) - sum(bits)
    while remaining > 0:
        # Marginal gain proxy: sensitivity decays ~4^-bits (quant. MSE).
        l = max(range(LAYERS),
                key=lambda j: sensitivities[j] / (4 ** bits[j])
                if bits[j] < 8 else -1)
        bits[l] += 1; remaining -= 1
    return bits

def run_gate():
    t0 = time.monotonic()
    weights, corpus, manifest = build_fixture()
    base_contribs = [contrib(w) for w in weights]
    base_ppl = perplexity_from(base_contribs, corpus)
    # Oracle ablation: quantize exactly one layer at LOW_BITS, rest exact.
    ablation = []
    for l in range(LAYERS):
        trial = list(base_contribs)
        trial[l] = contrib(quantize(weights[l], LOW_BITS))
        ppl = perplexity_from(trial, corpus)
        ablation.append({"layer": l, "bits": LOW_BITS, "ppl": round(ppl, 4),
                         "delta_ppl": round(ppl - base_ppl, 4)})
    sens = [max(a["delta_ppl"], 0.0) for a in ablation]
    bits_alloc = allocate(sens, AVG_BITS_BUDGET)
    bits_uniform = [int(AVG_BITS_BUDGET)] * LAYERS
    ppl_alloc = perplexity_from(
        [contrib(quantize(weights[l], bits_alloc[l])) for l in range(LAYERS)],
        corpus)
    ppl_uniform = perplexity_from(
        [contrib(quantize(weights[l], bits_uniform[l])) for l in range(LAYERS)],
        corpus)
    elapsed = time.monotonic() - t0
    passed = elapsed < TIME_BUDGET_S and ppl_alloc <= ppl_uniform
    return {"schema": "hpsi-fixture-v1-minimal-gate/1",
            "verdict": "PASS-LOCAL-SYNTHETIC" if passed else "FAIL-LOCAL",
            "claims": {"g9_final_go": "NO-GO", "ci_green": "NO-GO",
                       "canonical_fixture_presence": "NO-GO",
                       "real_ppl": "NO-GO", "method_rehearsal": "GO-LOCAL"},
            "final_go": False, "g0_approved": False,
            "synthetic_is_evidence": False, "offline": True,
            "time_budget_s": TIME_BUDGET_S, "elapsed_s": round(elapsed, 3),
            "fixture": manifest, "base_ppl_synthetic": round(base_ppl, 4),
            "oracle_ablation": ablation,
            "avg_bits_budget": AVG_BITS_BUDGET,
            "bits_uniform": bits_uniform, "ppl_uniform_synthetic": round(ppl_uniform, 4),
            "bits_oracle_allocated": bits_alloc,
            "ppl_oracle_allocated_synthetic": round(ppl_alloc, 4),
            "allocation_gain_ppl": round(ppl_uniform - ppl_alloc, 4)}

if __name__ == "__main__":
    result = run_gate()
    print(json.dumps(result, indent=2, sort_keys=True))
    sys.exit(0 if result["verdict"] == "PASS-LOCAL-SYNTHETIC" else 1)
