"""Synthetic benchmark for speculative-tree attention (seed 88).

No model, no download (downloaded_bytes=0).  Criteria declared here,
before running:
  C1 exactness: on 200 seeded random trees, verify_greedy's emitted
     tokens equal an independent naive path-walk reference, and every
     mask row equals the brute-force ancestor set.
  C2 mask size at budget 121 (b=3, depth 4): bitpacked mask bytes
     < dense-bool bytes / 4.  (Chain needs 0 explicit mask bytes --
     declared negative, not hidden.)
  C3 crossover at equal node budget 121: low top-1 (0.5, coverage 0.8)
     tree expected emitted > chain + 1.0; high top-1 (0.95, coverage
     0.99) chain expected emitted > tree + 10.0.
  C4 Monte Carlo (4000 seeded trials on the real balanced tree,
     coverage 0.8/level) mean emitted within 0.08 of the analytic
     tree expectation.
"""
import json
import random

from hpsi.speculative_tree import (
    build_tree_plan,
    compare_tree_vs_chain,
    verify_greedy,
)

SEED = 88


def naive_reference(tokens, parents, target):
    children = {}
    for i, p in enumerate(parents):
        if p >= 0:
            children.setdefault(p, []).append(i)
    emitted, cur = [], 0
    while True:
        nxt = target[cur]
        match = [c for c in children.get(cur, []) if tokens[c] == nxt]
        if not match:
            emitted.append(nxt)
            return emitted
        emitted.append(nxt)
        cur = match[0]


def random_tree(rng):
    n = rng.randint(1, 80)
    tokens, parents = [rng.randint(0, 999)], [-1]
    used_sibling = {0: set()}
    for i in range(1, n):
        p = rng.randrange(i)
        # keep depth <= 32 automatically (n <= 80, retry shallow parent)
        depth, j = 0, p
        while parents[j] != -1:
            depth += 1
            j = parents[j]
        if depth >= 20:
            p = 0
        for _ in range(50):
            tok = rng.randint(0, 999)
            if tok not in used_sibling.setdefault(p, set()):
                break
        used_sibling[p].add(tok)
        used_sibling[i] = set()
        tokens.append(tok)
        parents.append(p)
    return tokens, parents


def main():
    rng = random.Random(SEED)

    # C1
    trials = 200
    for _ in range(trials):
        tokens, parents = random_tree(rng)
        plan = build_tree_plan(tokens, parents, prefix_len=rng.randint(0, 500),
                               enabled=True)
        for i in range(len(tokens)):
            expected, j = set(), i
            while j != -1:
                expected.add(j)
                j = parents[j]
            got = {j for j in range(len(tokens)) if plan.mask_bitmasks[i] >> j & 1}
            assert got == expected, "mask mismatch"
            assert plan.position_ids[i] == plan.prefix_len + plan.depths[i]
        target = [rng.randint(0, 999) for _ in tokens]
        v = verify_greedy(plan, target, enabled=True)
        assert list(v.emitted_tokens) == naive_reference(tokens, parents, target)
        assert v.retained_node_ids[0] == 0
        assert v.discarded_node_count == len(tokens) - len(v.retained_node_ids)
    c1 = True

    # C2 + C3
    low = compare_tree_vs_chain(121, 3, 0.5, 0.8, enabled=True)
    high = compare_tree_vs_chain(121, 3, 0.95, 0.99, enabled=True)
    c2 = low["tree_mask_bytes_bitpacked"] < low["tree_mask_bytes_dense_bool"] / 4
    c3 = (low["tree_expected_emitted"] > low["chain_expected_emitted"] + 1.0
          and high["chain_expected_emitted"] > high["tree_expected_emitted"] + 10.0)

    # C4: balanced b=3 depth=4 tree, unique tokens, coverage 0.8/level
    tokens, parents = [0], [-1]
    frontier = [0]
    next_tok = 1
    for _depth in range(4):
        new_frontier = []
        for p in frontier:
            for _ in range(3):
                tokens.append(next_tok)
                parents.append(p)
                new_frontier.append(len(tokens) - 1)
                next_tok += 1
        frontier = new_frontier
    plan = build_tree_plan(tokens, parents, prefix_len=0, enabled=True)
    assert plan.node_count == 121
    mc_trials = 4000
    total_emitted = 0
    for _ in range(mc_trials):
        target = []
        for i in range(plan.node_count):
            kids = plan.children[i]
            if kids and rng.random() < 0.8:
                target.append(plan.tokens[rng.choice(kids)])
            else:
                target.append(2_000_000 + i)  # outside the tree
        total_emitted += len(verify_greedy(plan, target, enabled=True).emitted_tokens)
    mc_mean = total_emitted / mc_trials
    c4 = abs(mc_mean - low["tree_expected_emitted"]) < 0.08

    result = {
        "label": "synthetic, seed 88, no model, no quality/PPL/latency claim",
        "downloaded_bytes": 0,
        "criteria": {
            "C1_exactness_200_random_trees": c1,
            "C2_bitpacked_mask_lt_dense_over_4": c2,
            "C3_crossover_both_directions": c3,
            "C4_monte_carlo_within_0.08_of_analytic": c4,
        },
        "budget_121_b3": {
            "tree_depth": low["tree_depth"],
            "tree_nodes": low["tree_nodes"],
            "chain_depth": low["chain_depth"],
            "mask_bytes_bitpacked": low["tree_mask_bytes_bitpacked"],
            "mask_bytes_dense_bool": low["tree_mask_bytes_dense_bool"],
            "chain_explicit_mask_bytes": low["chain_explicit_mask_bytes"],
        },
        "low_top1_0.5_coverage_0.8": {
            "tree_expected_emitted": round(low["tree_expected_emitted"], 4),
            "chain_expected_emitted": round(low["chain_expected_emitted"], 4),
            "winner": low["winner"],
            "monte_carlo_mean_emitted_4000": round(mc_mean, 4),
        },
        "high_top1_0.95_coverage_0.99": {
            "tree_expected_emitted": round(high["tree_expected_emitted"], 4),
            "chain_expected_emitted": round(high["chain_expected_emitted"], 4),
            "winner": high["winner"],
        },
        "negatives": [
            "chain needs 0 explicit mask bytes; tree mask is pure overhead vs chain",
            "equal node budget => tree is much shallower (depth 4 vs 120); "
            "high top-1 draft accuracy makes chain win by a wide margin",
            "draft-tree generation cost, target forward cost per node and "
            "KV compaction cost are not modelled; no latency claim",
            "greedy only; no sampling-distribution preservation claim",
            "analytic model assumes independent per-level match probability",
        ],
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    with open("benchmark_speculative_tree.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    assert all(result["criteria"].values()), "criteria failed"


if __name__ == "__main__":
    main()
