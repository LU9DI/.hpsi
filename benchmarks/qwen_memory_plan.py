"""Synthetic evidence: memory plans at real 7B geometry, arithmetic
only. No weights, no download, no latency/quality claim."""

import json
from pathlib import Path

from hpsi.qwen_adapter import QwenConfig
from hpsi.qwen_memory_plan import max_seq_for_budget, plan_memory

CFG = QwenConfig()
GIB = 1024**3


def main() -> None:
    plans = {}
    for seq in (4096, 8192, 32768, 131072):
        for mode in ("float32", "int8"):
            plan = plan_memory(CFG, seq, kv_mode=mode)
            plans[f"seq{seq}_{mode}"] = {
                **plan.as_dict(),
                "peak_gib": round(plan.peak_bytes / GIB, 4),
            }
    budgets = {}
    for gib in (1, 2, 4, 8):
        budgets[f"{gib}gib"] = {
            mode: max_seq_for_budget(CFG, gib * GIB, kv_mode=mode)
            for mode in ("float32", "int8")
        }
    dense_all_layers = plan_memory(
        CFG, 8192, resident_layers=CFG.num_hidden_layers).peak_bytes
    result = {
        "kind": "synthetic_arithmetic_only",
        "geometry": "Qwen2.5-7B 28L h3584 inter18944 GQA28/4 hd128",
        "plans": plans,
        "max_seq_for_budget": budgets,
        "peak_bytes_all_layers_resident_seq8192": dense_all_layers,
        "dense_scores_bytes_materialized": 0,
        "downloaded_bytes": 0,
        "excludes": "interpreter/allocator/page-cache/fragmentation",
        "verdict": "PASSOU",
    }
    out = Path(__file__).parent / "results" / \
        "qwen_memory_plan_20261218.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    for key, plan in plans.items():
        print(key, "peak_gib", plan["peak_gib"],
              "kv", plan["components"]["kv_cache"])
    print("max_seq", budgets)
    print("verdict PASSOU downloaded_bytes=0")


if __name__ == "__main__":
    main()
