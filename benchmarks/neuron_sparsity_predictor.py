"""Synthetic benchmark for the neuron-sparsity predictor (labelled).

PRE-DECLARED CRITERIA (written before measuring; downloaded_bytes=0,
no real model, no quality/latency/7B claim):

C1  Clustered regime (inputs from a low-dim latent manifold, the
    planted structure a predictor could exploit): held-out activation
    energy capture at k=10% of neurons >= 0.40 AND >= static-frequency
    top-k + 0.15.
C2  Negative control, isotropic regime (inputs iid Gaussian, no
    exploitable structure): predictor advantage over static at k=10%
    <= 0.05.  (If this failed, the clustered result would be suspect
    as leakage; passing means the predictor honestly collapses to
    ~static when there is nothing to predict from.)
C3  Sparse apply is exact on fetched neurons and zero elsewhere;
    a plan above the fetch-ratio cap is a dense fallback.
C4  Byte arithmetic: at k=10%, fetched gate+up bytes <= 11% of dense
    gate+up bytes and predictor head bytes <= 2% of dense gate+up
    bytes (7B-shaped geometry, arithmetic only).

Energy capture = sum |a_i| over fetched / sum |a_i| over all, averaged
over held-out inputs.  Baselines: static top-k by calibration mean
|a|; random expectation ~= k/neurons.
"""

import json
import math
import random

from hpsi.neuron_sparsity_predictor import NeuronSparsityPredictor

HIDDEN, NEURONS, RANK = 128, 512, 24
CAL, TEST = 500, 200


def make_mlp(seed=5):
    rng = random.Random(seed)
    gate = [[rng.gauss(0, 1 / math.sqrt(HIDDEN)) for _ in range(HIDDEN)]
            for _ in range(NEURONS)]
    up = [[rng.gauss(0, 1 / math.sqrt(HIDDEN)) for _ in range(HIDDEN)]
          for _ in range(NEURONS)]
    return gate, up


def dense_act(x, gate, up):
    out = []
    for grow, urow in zip(gate, up):
        g = sum(a * b for a, b in zip(grow, x))
        u = sum(a * b for a, b in zip(urow, x))
        out.append(g / (1 + math.exp(-g)) * u)
    return out


def clustered_xs(n, seed):
    struct = random.Random(20261218)  # fixed structure, samples vary
    rng = random.Random(seed)
    latent = 12
    mix = [[struct.gauss(0, 1 / math.sqrt(latent)) for _ in range(latent)]
           for _ in range(HIDDEN)]
    centers = [[struct.gauss(0, 1.5) for _ in range(latent)] for _ in range(8)]
    xs = []
    for _ in range(n):
        c = rng.choice(centers)
        z = [c[i] + rng.gauss(0, 0.5) for i in range(latent)]
        xs.append([sum(mix[h][i] * z[i] for i in range(latent))
                   + rng.gauss(0, 0.05) for h in range(HIDDEN)])
    return xs


def isotropic_xs(n, seed):
    rng = random.Random(seed)
    return [[rng.gauss(0, 1) for _ in range(HIDDEN)] for _ in range(n)]


def run_regime(gen, gate, up):
    cal_xs = gen(CAL, seed=11)
    cal_acts = [dense_act(x, gate, up) for x in cal_xs]
    pred = NeuronSparsityPredictor(HIDDEN, NEURONS, rank=RANK, enabled=True)
    pred.fit(cal_xs, cal_acts)
    static_order = sorted(range(NEURONS),
                          key=lambda n: -sum(abs(a[n]) for a in cal_acts))
    test_xs = gen(TEST, seed=99)
    test_acts = [dense_act(x, gate, up) for x in test_xs]
    results = {}
    for frac in (0.05, 0.10, 0.20):
        k = max(1, int(NEURONS * frac))
        pred_e = static_e = 0.0
        for x, a in zip(test_xs, test_acts):
            total = sum(abs(v) for v in a)
            plan = pred.plan(x, k)
            pred_e += sum(abs(a[i]) for i in plan.neurons) / total
            static_e += sum(abs(a[i]) for i in static_order[:k]) / total
        results[str(frac)] = {
            "k": k,
            "predictor_energy": pred_e / TEST,
            "static_energy": static_e / TEST,
            "random_expectation": k / NEURONS,
        }
    return pred, results


def main():
    gate, up = make_mlp()
    pred_c, clustered = run_regime(clustered_xs, gate, up)
    _, isotropic = run_regime(isotropic_xs, gate, up)

    # C3: exactness + dense fallback on one clustered input
    x = clustered_xs(1, seed=7)[0]
    dense = dense_act(x, gate, up)
    plan = pred_c.plan(x, 51)
    out = pred_c.apply_sparse(x, plan,
                              {i: gate[i] for i in plan.neurons},
                              {i: up[i] for i in plan.neurons})
    exact = all(abs(out[i] - dense[i]) < 1e-9 for i in plan.neurons) and \
        all(out[i] == 0.0 for i in range(NEURONS) if i not in plan.neurons)
    fallback = pred_c.plan(x, 400, max_fetch_ratio=0.5).dense_fallback

    # C4: 7B-shaped arithmetic (hidden 3584, intermediate 11008, fp16)
    big = NeuronSparsityPredictor(3584, 11008, rank=RANK, enabled=True)
    mem = big.memory_plan(1101)
    fetch_frac = mem["fetched_gate_up_bytes"] / mem["dense_gate_up_bytes"]
    head_frac = mem["predictor_head_bytes"] / mem["dense_gate_up_bytes"]

    c1 = (clustered["0.1"]["predictor_energy"] >= 0.40 and
          clustered["0.1"]["predictor_energy"] >=
          clustered["0.1"]["static_energy"] + 0.15)
    iso_adv = (isotropic["0.1"]["predictor_energy"] -
               isotropic["0.1"]["static_energy"])
    c2 = iso_adv <= 0.05
    c3 = exact and fallback
    c4 = fetch_frac <= 0.11 and head_frac <= 0.02

    report = {
        "label": "synthetic, planted-structure; no real model",
        "downloaded_bytes": 0,
        "geometry": {"hidden": HIDDEN, "neurons": NEURONS, "rank": RANK,
                     "calibration": CAL, "held_out": TEST},
        "clustered": clustered,
        "isotropic_negative_control": isotropic,
        "isotropic_advantage_at_10pct": iso_adv,
        "exact_on_fetched_zero_elsewhere": exact,
        "dense_fallback_above_cap": fallback,
        "byte_arithmetic_7b_shaped": {
            **mem, "fetch_fraction_of_dense": fetch_frac,
            "head_fraction_of_dense": head_frac},
        "criteria": {"C1": c1, "C2": c2, "C3": c3, "C4": c4},
        "verdict": "PASSOU" if all((c1, c2, c3, c4)) else "FALHOU",
    }
    with open("benchmark_neuron_sparsity_predictor.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
