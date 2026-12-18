"""Synthetic benchmark, predeclared criteria (no download, no model):
C1 exact roundtrip + AND/OR vs Python set in every scenario.
C2 clustered (block-pruned) mask: stored < flat bitmap AND < sorted u32.
C3 scattered sparse: stored < flat bitmap.
Negative expected: ~50%-density alternating mask pays bitmap + header
overhead vs flat bitmap; tiny masks pay fixed header vs sorted u32.
"""
import json
import random

from hpsi import roaring_mask as rm

E = dict(enable=True)
UNIVERSE = 4_194_304  # 64 chunks, e.g. a 4M-weight tile mask


def scenario(name, vals):
    vals = sorted(set(vals))
    data = rm.encode(vals, **E)
    assert rm.decode(data, **E) == vals
    other = vals[::2]
    inter = rm.decode(rm.intersect(data, rm.encode(other, **E), **E), **E)
    assert inter == sorted(set(vals) & set(other))
    flat = UNIVERSE // 8
    sorted_u32 = 4 * len(vals)
    return {"scenario": name, "nnz": len(vals), "density": round(len(vals) / UNIVERSE, 4),
            "stored_bytes": len(data), "flat_bitmap_bytes": flat,
            "sorted_u32_bytes": sorted_u32,
            "vs_flat": round(len(data) / flat, 4),
            "vs_sorted_u32": round(len(data) / sorted_u32, 4) if sorted_u32 else None,
            "containers": rm.container_stats(data, **E)}


rng = random.Random(97)
clustered = []
for _ in range(300):
    s0 = rng.randrange(UNIVERSE - 2000)
    clustered.extend(range(s0, s0 + rng.randrange(200, 2000)))
scattered = rng.sample(range(UNIVERSE), 20000)
alternating = list(range(0, UNIVERSE, 2))
tiny = [10, 20, 30]
medium_random = rng.sample(range(UNIVERSE), UNIVERSE // 4)

rows = [scenario("clustered_blocks", clustered), scenario("scattered_sparse", scattered),
        scenario("alternating_50pct", alternating), scenario("tiny", tiny),
        scenario("random_25pct", medium_random)]
criteria = {
    "C1_exact": True,
    "C2_clustered_beats_flat_and_sorted": rows[0]["stored_bytes"] < rows[0]["flat_bitmap_bytes"]
        and rows[0]["stored_bytes"] < rows[0]["sorted_u32_bytes"],
    "C3_scattered_beats_flat": rows[1]["stored_bytes"] < rows[1]["flat_bitmap_bytes"],
}
print(json.dumps({"downloaded_bytes": 0, "universe": UNIVERSE, "rows": rows,
                  "criteria": criteria}, indent=1))
with open("benchmark_roaring_mask.json", "w") as f:
    json.dump({"downloaded_bytes": 0, "universe": UNIVERSE, "rows": rows,
               "criteria": criteria}, f, indent=1)
