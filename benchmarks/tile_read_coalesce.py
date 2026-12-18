"""Synthetic, labelled evidence. No model, no weights, no downloads.

Scenario (assumed, not measured): 28 layers (barriers) x 64 tiles of
256 KiB, 4 KiB metadata gap between tiles in the file, compute order
shuffled within each layer (seeded). Cost models are assumptions:
HDD seek 8 ms / 120 MB/s; NVMe seek 0.05 ms / 3000 MB/s.
Negative cases included: huge gaps with an oversized gap threshold
(waste can erase the gain) and NVMe (seek saving ~irrelevant).
"""
import json
import random

from hpsi.tile_read_coalesce import TileRequest, execute_plan, plan_tile_reads

LAYERS, TILES, TILE, GAP = 28, 64, 256 * 1024, 4096
rng = random.Random(20261218)
reqs, off = [], 0
for layer in range(LAYERS):
    layer_reqs = []
    for t in range(TILES):
        layer_reqs.append(TileRequest(f"L{layer}t{t}", off, TILE, layer))
        off += TILE + GAP
    rng.shuffle(layer_reqs)          # compute order != file order
    reqs.extend(layer_reqs)

plan = plan_tile_reads(reqs, enabled=True, max_gap_bytes=65536,
                       max_buffer_bytes=8 * 1024 * 1024)

# Exactness on a small synthetic blob (same layout shape, scaled down).
small, o = [], 0
for i in range(40):
    small.append(TileRequest(f"s{i}", o, 300, i // 10))
    o += 300 + 40
data = bytes((i * 31 + 7) % 256 for i in range(o))
shuffled = small[:]
random.Random(1).shuffle(shuffled)
sp = plan_tile_reads(shuffled, enabled=True, max_gap_bytes=64,
                     max_buffer_bytes=1024)
out = execute_plan(sp, lambda a, n: data[a:a + n], enabled=True)
exact = all(out[r.tile_id] == data[r.offset:r.offset + r.length]
            for r in small)

# Negative: 1 MiB gaps + 2 MiB threshold on NVMe -> waste beats seek saving.
neg, o = [], 0
for i in range(64):
    neg.append(TileRequest(f"n{i}", o, TILE, 0))
    o += TILE + 1024 * 1024
neg_shuffled = neg[:]
random.Random(2).shuffle(neg_shuffled)
neg_plan = plan_tile_reads(neg_shuffled, enabled=True,
                           max_gap_bytes=2 * 1024 * 1024,
                           max_buffer_bytes=64 * 1024 * 1024)
neg_naive, neg_planned = neg_plan.estimated_seconds(0.00005, 3000e6)

hdd_naive, hdd_planned = plan.estimated_seconds(0.008, 120e6)
nvme_naive, nvme_planned = plan.estimated_seconds(0.00005, 3000e6)

result = {
    "label": "synthetic_assumed_cost_model_not_measured",
    "downloaded_bytes": 0,
    "dense_materialized": 0,
    "scenario": {"layers": LAYERS, "tiles_per_layer": TILES,
                 "tile_bytes": TILE, "file_gap_bytes": GAP,
                 "order": "shuffled_within_layer_seeded"},
    "tiles": plan.tiles,
    "bytes_requested": plan.bytes_requested,
    "bytes_read": plan.bytes_read,
    "gap_bytes_wasted": plan.gap_bytes_wasted,
    "naive_reads": plan.naive_reads, "planned_reads": plan.planned_reads,
    "naive_seeks": plan.naive_seeks, "planned_seeks": plan.planned_seeks,
    "max_buffer_used": plan.max_buffer_used,
    "max_displacement": plan.max_displacement,
    "first_tile_bytes_before": plan.first_tile_bytes_before,
    "exact_bytes_small_case": exact,
    "hdd_assumed_8ms_120MBs": {"naive_s": hdd_naive, "planned_s": hdd_planned,
                               "ratio": hdd_naive / hdd_planned},
    "nvme_assumed_0.05ms_3000MBs": {"naive_s": nvme_naive,
                                    "planned_s": nvme_planned,
                                    "ratio": nvme_naive / nvme_planned},
    "negative_huge_gaps_nvme": {
        "gap_bytes_wasted": neg_plan.gap_bytes_wasted,
        "naive_s": neg_naive, "planned_s": neg_planned,
        "planned_worse": neg_planned > neg_naive},
    "verdict": "PASSOU" if exact and plan.planned_seeks < plan.naive_seeks
               and hdd_planned < hdd_naive else "FALHOU",
}
print(json.dumps(result, indent=2))
with open("benchmark_tile_read_coalesce.json", "w") as f:
    json.dump(result, f, indent=2)
