"""Synthetic evidence for the offload pin-set planner (seed 81).
No model, no download: downloaded_bytes=0. Stall is the declared proxy
in hpsi_offload_pin_planner, not measured latency.

Pre-declared criteria:
C1 DP stall <= every baseline in every scenario.
C2 Heterogeneous layers at 25% VRAM: DP stall <= 0.80 x contiguous.
C3 Fast bus (transfer fully hidden): gain exactly 0, nothing pinned.
C4 Homogeneous layers: DP stall == contiguous stall (no free lunch).
"""
import json
import random

from hpsi.offload_pin_planner import plan_pin_set

U = 1048576
rng = random.Random(81)


def make(sizes_mib, computes):
    return [{"layer_id": f"L{i}", "bytes": int(s) * U, "compute_us": c}
            for i, (s, c) in enumerate(zip(sizes_mib, computes))]


def run(name, ls, budget_frac, bw, window=1):
    total = sum(l["bytes"] for l in ls)
    budget = int(total * budget_frac) // U * U
    plan = plan_pin_set(ls, budget, bw, window, U, enabled=True)
    return {"scenario": name, "budget_frac": budget_frac,
            "pinned": len(plan["pinned_layer_ids"]), "layers": len(ls),
            "stall_dp_us": round(plan["stall_us_per_token"], 1),
            "stall_contiguous_us": round(
                plan["baseline_stall_us"]["contiguous_prefix"], 1),
            "stall_largest_us": round(
                plan["baseline_stall_us"]["largest_first"], 1),
            "stall_none_us": round(plan["baseline_stall_us"]["pin_none"], 1),
            "compute_us": round(plan["total_compute_us"], 1)}


# Heterogeneous: MLP-heavy layers vary ~30x, compute weakly tied to size.
hetero = make([rng.randint(16, 512) for _ in range(64)],
              [rng.uniform(50, 400) for _ in range(64)])
homo = make([128] * 64, [200.0] * 64)
BW = 16000.0  # bytes/us, synthetic PCIe-class

results = [run("hetero", hetero, f, BW) for f in (0.10, 0.25, 0.50)]
results += [run("homo", homo, f, BW) for f in (0.25,)]
results += [run("hetero_fast_bus", hetero, 0.25, BW * 100)]
results += [run("hetero_window4", hetero, 0.25, BW, window=4)]
results += [run("hetero_tiny_budget", hetero, 0.01, BW)]
# Exploratory (added after seeing C2/C3 fail; criteria above unchanged):
# compute-heavy regime (large batch / prefill-like) and a bus fast enough
# to actually hide every transfer.
heavy = make([l["bytes"] // U for l in hetero],
             [c * 25 for c in (l["compute_us"] for l in hetero)])
results += [run("exploratory_compute_heavy", heavy, 0.25, BW)]
results += [run("exploratory_bus_x1000", hetero, 0.25, BW * 1000)]

h25 = results[1]
criteria = {
    "C1_dp_le_baselines": all(
        r["stall_dp_us"] <= min(r["stall_contiguous_us"],
                                r["stall_largest_us"],
                                r["stall_none_us"]) + 1e-6 for r in results),
    "C2_hetero25_dp_le_0.80_contiguous":
        h25["stall_dp_us"] <= 0.80 * h25["stall_contiguous_us"],
    "C3_fast_bus_zero_gain": results[4]["stall_none_us"] == 0.0
        and results[4]["pinned"] == 0,
    "C4_homo_dp_eq_contiguous":
        abs(results[3]["stall_dp_us"] - results[3]["stall_contiguous_us"]) < 1e-6,
}
out = {"seed": 81, "downloaded_bytes": 0, "synthetic": True,
       "results": results, "criteria": criteria}
with open("benchmark_offload_pin_planner.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
