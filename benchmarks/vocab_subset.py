"""Synthetic, labelled evidence for night66. No model, downloaded_bytes=0.

Pre-declared criteria (constants below, fixed before measuring):
  C1 domain-support plan @0.999 keeps < 30% of vocab rows.
  C2 domain-support plan @0.99  keeps < 20% of vocab rows.
  C3 NEGATIVE full-support Zipf @0.999 keeps > 90% (tail kills the win).
  C4 NEGATIVE uniform eval coverage of the domain plan < 30%.
  C5 NEGATIVE disjoint-support eval coverage < 1% (shift = refusal).
  C6 kept logits/rows exact: max abs diff == 0.0.
  C7 storage ratio @0.999 (domain) < 0.30 incl. mapping overhead.
Scenarios are illustrative distributions, NOT measurements of any real
corpus/model: the win exists only if deployment support is truly
limited, which only real calibration counts can establish.
"""
import json
import random

from hpsi.vocab_subset import (
    VocabSubsetConfig, VocabSubsetError, eval_coverage, extract_rows,
    plan_vocab_subset, remap_tokens, storage_bytes, subset_logits,
)

ON = VocabSubsetConfig(enabled=True)
VOCAB = 32768
SUPPORT = 8192          # domain-active tokens; the rest have zero counts
ZIPF_S = 1.2
HIDDEN = 1024           # accounting geometry only
CRITERIA = {"C1_kept_frac_999_domain_lt": 0.30,
            "C2_kept_frac_99_domain_lt": 0.20,
            "C3_kept_frac_999_fullsupport_gt": 0.90,
            "C4_uniform_eval_cov_lt": 0.30,
            "C5_shifted_eval_cov_lt": 0.01,
            "C6_exact_max_abs_diff_eq": 0.0,
            "C7_storage_ratio_999_lt": 0.30}


def zipf_counts(support_ids, total=10_000_000):
    """Deterministic Zipf counts over support_ids (rank = list order)."""
    weights = [1.0 / (r + 1) ** ZIPF_S for r in range(len(support_ids))]
    scale = total / sum(weights)
    counts = [0] * VOCAB
    for tid, w in zip(support_ids, weights):
        counts[tid] = max(1, round(w * scale))
    return counts


def main():
    rng = random.Random(66)
    support = list(range(SUPPORT))
    rng.shuffle(support)               # kept ids scattered, not a prefix
    domain_counts = zipf_counts(support)
    full_counts = zipf_counts(list(range(VOCAB)))
    mandatory = [VOCAB - 1, VOCAB - 2]  # synthetic specials, zero count

    plans = {}
    for target in (0.99, 0.999):
        p = plan_vocab_subset(domain_counts, mandatory,
                              target_coverage=target, config=ON)
        plans[target] = p
    full_plan = plan_vocab_subset(full_counts, mandatory,
                                  target_coverage=0.999, config=ON)

    uniform_eval = [100] * VOCAB
    shifted_support = list(range(SUPPORT, 2 * SUPPORT))  # disjoint domain
    shifted_eval = zipf_counts(shifted_support)

    # Exactness on a small synthetic matrix/logits.
    small_counts = [1000 // (i + 1) + 1 for i in range(64)]
    small = plan_vocab_subset(small_counts, [63], target_coverage=0.95,
                              config=ON)
    rows = [[rng.gauss(0, 1) for _ in range(8)] for _ in range(64)]
    logits = [rng.gauss(0, 1) for _ in range(64)]
    extracted = extract_rows(rows, small)
    max_diff = max(
        [abs(a - b) for kept_row, tid in zip(extracted, small.kept_ids)
         for a, b in zip(kept_row, rows[tid])]
        + [abs(a - logits[t]) for a, t in
           zip(subset_logits(logits, small), small.kept_ids)])
    try:
        remap_tokens(plans[0.999], [shifted_support[0]])
        oov_refused = False
    except VocabSubsetError:
        oov_refused = True

    store = storage_bytes(plans[0.999], hidden_dim=HIDDEN,
                          bytes_per_elem=2, matrices=2)
    results = {
        "evidence": "SYNTHETIC ONLY (planted Zipf/support counts); no real "
                    "corpus/model, no quality/PPL/latency/7B claim",
        "downloaded_bytes": 0,
        "geometry": {"vocab": VOCAB, "domain_support": SUPPORT,
                     "zipf_s": ZIPF_S, "hidden_dim_accounting": HIDDEN,
                     "bytes_per_elem_accounting": 2, "matrices": 2},
        "domain_plan_0.99": {
            "kept": plans[0.99].kept_count,
            "kept_fraction": plans[0.99].kept_fraction,
            "calibration_coverage": plans[0.99].calibration_coverage},
        "domain_plan_0.999": {
            "kept": plans[0.999].kept_count,
            "kept_fraction": plans[0.999].kept_fraction,
            "calibration_coverage": plans[0.999].calibration_coverage,
            "storage": store},
        "NEGATIVE_full_support_zipf_0.999": {
            "kept": full_plan.kept_count,
            "kept_fraction": full_plan.kept_fraction},
        "NEGATIVE_uniform_eval_coverage_of_domain_plan":
            eval_coverage(plans[0.999], uniform_eval),
        "NEGATIVE_disjoint_support_eval_coverage":
            eval_coverage(plans[0.999], shifted_eval),
        "oov_token_refused_fail_closed": oov_refused,
        "exactness_max_abs_diff_kept_rows_and_logits": max_diff,
    }
    checks = {
        "C1": plans[0.999].kept_fraction < CRITERIA["C1_kept_frac_999_domain_lt"],
        "C2": plans[0.99].kept_fraction < CRITERIA["C2_kept_frac_99_domain_lt"],
        "C3": full_plan.kept_fraction > CRITERIA["C3_kept_frac_999_fullsupport_gt"],
        "C4": results["NEGATIVE_uniform_eval_coverage_of_domain_plan"]
              < CRITERIA["C4_uniform_eval_cov_lt"],
        "C5": results["NEGATIVE_disjoint_support_eval_coverage"]
              < CRITERIA["C5_shifted_eval_cov_lt"],
        "C6": max_diff == CRITERIA["C6_exact_max_abs_diff_eq"],
        "C7": store["ratio"] < CRITERIA["C7_storage_ratio_999_lt"],
    }
    results["criteria_predeclared"] = CRITERIA
    results["checks"] = checks
    results["all_checks_pass"] = all(checks.values()) and oov_refused
    print(json.dumps(results, indent=2))
    with open("benchmark_vocab_subset.json", "w") as f:
        json.dump(results, f, indent=2)
    if not results["all_checks_pass"]:
        raise SystemExit("pre-declared criteria FAILED -- see JSON")


if __name__ == "__main__":
    main()
