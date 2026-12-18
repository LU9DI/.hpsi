"""Synthetic evidence for MHA -> GQA KV-head merging (labelled synthetic).

Criteria C1-C9 are declared as constants below BEFORE any measurement.
No real model, no weights, no download: planted prototype KV heads plus
Gaussian noise, fixed seed.  Numbers say nothing about a real model.
"""

import json
import random

from hpsi.gqa_conversion import (
    GqaConversionError,
    assert_eval_error,
    exact_rel_error,
    kv_storage_bytes,
    plan_gqa_conversion,
)

SEED = 20261218
HEADS, PROTOS, SEQ, Q_TOKENS, D = 12, 3, 48, 12, 12

# Pre-declared criteria.
C1_MAX_GROUPS_NOISE05_TARGET10 = 3
C2_GROUPS_NOISE02_TARGET05 = 3
C3_MAX_GROUPS_NOISE05_TARGET05 = 6
C4_INDEPENDENT_GROUPS_TARGET20 = 12  # negative: no merge at all
C6_SHIFT_CEILING = 0.10
C7_MAX_STORAGE_RATIO_32_TO_8 = 0.251
C8_CERT_TOLERANCE = 1e-12
C9_IDENTICAL_GROUPS_TARGET0 = 1


def make_protos(rng, protos):
    pk = [[[rng.gauss(0, 1) for _ in range(D)] for _ in range(SEQ)] for _ in range(protos)]
    pv = [[[rng.gauss(0, 1) for _ in range(D)] for _ in range(SEQ)] for _ in range(protos)]
    return pk, pv


def sample(rng, pk, pv, noise):
    protos = len(pk)
    queries, keys, values = [], [], []
    for h in range(HEADS):
        p = h % protos
        keys.append([[x + rng.gauss(0, noise) for x in row] for row in pk[p]])
        values.append([[x + rng.gauss(0, noise) for x in row] for row in pv[p]])
        queries.append([[rng.gauss(0, 1) for _ in range(D)] for _ in range(Q_TOKENS)])
    return queries, keys, values


def main():
    results = {"synthetic": True, "seed": SEED, "downloaded_bytes": 0, "criteria": {}}

    rng = random.Random(SEED)
    pk, pv = make_protos(rng, PROTOS)
    planted_groups = ((0, 3, 6, 9), (1, 4, 7, 10), (2, 5, 8, 11))

    scenarios = {}
    for label, noise, target in (
        ("noise05_target10", 0.05, 0.10),
        ("noise02_target05", 0.02, 0.05),
        ("noise05_target05", 0.05, 0.05),
        ("noise10_target10", 0.10, 0.10),
        ("noise20_target10", 0.20, 0.10),
    ):
        rng_s = random.Random(SEED)
        pk_s, pv_s = make_protos(rng_s, PROTOS)
        q, k, v = sample(rng_s, pk_s, pv_s, noise)
        plan = plan_gqa_conversion(q, k, v, target, enabled=True)
        scenarios[label] = {
            "noise": noise,
            "target": target,
            "groups": plan.group_count,
            "kv_head_ratio": plan.group_count / HEADS,
            "rel_error_exact": plan.rel_error,
            "max_abs_deviation": plan.max_abs_deviation,
            "partition": [list(g) for g in plan.groups],
            "partition_is_planted": plan.groups == planted_groups,
        }
    results["scenarios"] = scenarios

    # Negative: fully independent KV heads.
    rng_i = random.Random(7)
    pk_i, pv_i = make_protos(rng_i, HEADS)
    q_i, k_i, v_i = sample(rng_i, pk_i, pv_i, 0.0)
    plan_i = plan_gqa_conversion(q_i, k_i, v_i, 0.20, enabled=True)
    results["independent_negative"] = {
        "target": 0.20,
        "groups": plan_i.group_count,
        "rel_error_exact": plan_i.rel_error,
    }

    # C5: demanding 3 groups at a 1% target on noise=0.05 must be refused.
    rng_c = random.Random(SEED)
    pk_c, pv_c = make_protos(rng_c, PROTOS)
    q_c, k_c, v_c = sample(rng_c, pk_c, pv_c, 0.05)
    try:
        plan_gqa_conversion(q_c, k_c, v_c, 0.01, max_groups=3, enabled=True)
        refused = False
    except GqaConversionError:
        refused = True
    results["max_groups_refusal"] = {"max_groups": 3, "target": 0.01, "refused": refused}

    # C6: shift guard. Plan from planted calibration; same-distribution eval
    # (same prototypes, fresh noise/queries) passes, independent eval refused.
    plan_main = plan_gqa_conversion(q_c, k_c, v_c, 0.10, enabled=True)
    rng_e = random.Random(4242)
    q_e, k_e, v_e = sample(rng_e, pk_c, pv_c, 0.05)
    rel_same, _ = assert_eval_error(
        q_e, k_e, v_e, plan_main.groups, C6_SHIFT_CEILING, enabled=True
    )
    try:
        assert_eval_error(q_i, k_i, v_i, plan_main.groups, C6_SHIFT_CEILING, enabled=True)
        shift_refused = False
        rel_shift = None
    except GqaConversionError:
        shift_refused = True
        rel_shift, _ = exact_rel_error(q_i, k_i, v_i, plan_main.groups, enabled=True)
    results["shift_guard"] = {
        "ceiling": C6_SHIFT_CEILING,
        "same_distribution_rel_error": rel_same,
        "independent_eval_rel_error": rel_shift,
        "independent_eval_refused": shift_refused,
    }

    # C7: declared-geometry KV storage (synthetic geometry, not a model).
    storage = kv_storage_bytes(
        layers=28, seq=8192, heads=32, groups=8, head_dim=128,
        bytes_per_elem=2, enabled=True,
    )
    results["storage_declared_geometry"] = {
        "layers": 28, "seq": 8192, "heads": 32, "groups": 8,
        "head_dim": 128, "bytes_per_elem": 2, **storage,
    }

    # C8: certificate recomputed through the public exact path.
    rel_re, _ = exact_rel_error(q_c, k_c, v_c, plan_main.groups, enabled=True)
    cert_diff = abs(rel_re - plan_main.rel_error)
    results["certificate_recompute_diff"] = cert_diff

    # C9: identical integer-valued KV heads merge fully at target 0.
    rng_id = random.Random(3)
    base_k = [[float(rng_id.randint(-4, 4)) for _ in range(4)] for _ in range(6)]
    base_v = [[float(rng_id.randint(-4, 4)) for _ in range(4)] for _ in range(6)]
    plan_id = plan_gqa_conversion(
        [[[rng_id.gauss(0, 1) for _ in range(4)] for _ in range(3)] for _ in range(4)],
        [[row[:] for row in base_k] for _ in range(4)],
        [[row[:] for row in base_v] for _ in range(4)],
        0.0,
        enabled=True,
    )
    results["identical_zero_target"] = {
        "groups": plan_id.group_count,
        "rel_error_exact": plan_id.rel_error,
    }

    criteria = {
        "C1_noise05_target10_groups<=3_and_planted_partition": (
            scenarios["noise05_target10"]["groups"] <= C1_MAX_GROUPS_NOISE05_TARGET10
            and scenarios["noise05_target10"]["partition_is_planted"]
            and scenarios["noise05_target10"]["rel_error_exact"] <= 0.10
        ),
        "C2_noise02_target05_groups==3": (
            scenarios["noise02_target05"]["groups"] == C2_GROUPS_NOISE02_TARGET05
            and scenarios["noise02_target05"]["rel_error_exact"] <= 0.05
        ),
        "C3_noise05_target05_groups<=6": (
            scenarios["noise05_target05"]["groups"] <= C3_MAX_GROUPS_NOISE05_TARGET05
            and scenarios["noise05_target05"]["rel_error_exact"] <= 0.05
        ),
        "C4_independent_no_merge_target20": (
            plan_i.group_count == C4_INDEPENDENT_GROUPS_TARGET20
        ),
        "C5_unreachable_max_groups_refused": refused,
        "C6_shift_guard": shift_refused and rel_same <= C6_SHIFT_CEILING,
        "C7_storage_ratio<=0.251_metadata_charged": (
            storage["ratio"] <= C7_MAX_STORAGE_RATIO_32_TO_8
            and storage["metadata_bytes"] > 0
        ),
        "C8_certificate_recompute": cert_diff <= C8_CERT_TOLERANCE,
        "C9_identical_merges_at_zero": (
            plan_id.group_count == C9_IDENTICAL_GROUPS_TARGET0
            and plan_id.rel_error == 0.0
        ),
    }
    results["criteria"] = criteria
    results["all_criteria_pass"] = all(criteria.values())

    with open("benchmark_gqa_conversion.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
        fh.write("\n")
    print(json.dumps(results, indent=2))
    if not results["all_criteria_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
