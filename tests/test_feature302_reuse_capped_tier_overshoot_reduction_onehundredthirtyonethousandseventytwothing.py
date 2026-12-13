from benchmarks.feature302 import (
    reuse_capped_tier_overshoot_reduction_onehundredthirtyonethousandseventytwothing)
from benchmarks.feature301 import (
    reuse_capped_tier_overshoot_remaining_onehundredthirtyonethousandseventytwothing)


def test_overshoot_reduction_on_cap_onehundredthirtyonethousandseventytwothing():
    out = reuse_capped_tier_overshoot_reduction_onehundredthirtyonethousandseventytwothing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_onehundredthirtyonethousandseventytwothing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction"], 6)
            for k in (131072, 262144, 655360, 1310720)] == [112828.143751, 225666.618251, 564183.763545, 1128376.136048]
    for targets in out["reuse_capped_tier_overshoot_reduction_onehundredthirtyonethousandseventytwothing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction"] >= 0
                assert abs(cell["overshoot_reduction"]
                           - (cell["ratio_overshoot"]
                              - cell["onehundredthirtyonethousandseventytwohed_ratio_overshoot"])) < 1e-9
                assert abs(cell["overshoot_reduction"]
                           - cell["overshoot_reduction_share"]
                           * cell["ratio_overshoot"]) < 1e-6
    prev = reuse_capped_tier_overshoot_remaining_onehundredthirtyonethousandseventytwothing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_onehundredthirtyonethousandseventytwothing"]["0.65"]["512"]
    for k in (131072, 262144, 655360, 1310720):
        assert abs(cells[str(k)]["overshoot_reduction"]
                   + prev_cells[str(k)]["overshoot_remaining"]
                   - cells[str(k)]["ratio_overshoot"]) < 1e-6
