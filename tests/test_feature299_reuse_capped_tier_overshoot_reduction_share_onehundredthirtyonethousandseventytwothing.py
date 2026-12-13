from benchmarks.feature299 import (
    reuse_capped_tier_overshoot_reduction_share_onehundredthirtyonethousandseventytwothing)
from benchmarks.feature298 import (
    reuse_capped_tier_overshoot_remaining_share_onehundredthirtyonethousandseventytwothing)


def test_overshoot_reduction_share_on_cap_onehundredthirtyonethousandseventytwothing():
    out = reuse_capped_tier_overshoot_reduction_share_onehundredthirtyonethousandseventytwothing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_share_onehundredthirtyonethousandseventytwothing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction_share"], 6)
            for k in (131072, 262144, 655360, 1310720)] == [0.999993, 0.999993, 0.999996, 0.999994]
    for targets in out["reuse_capped_tier_overshoot_reduction_share_onehundredthirtyonethousandseventytwothing"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_reduction_share"] <= 1
                assert abs(cell["overshoot_reduction_share"]
                           - (1 - cell["overshoot_remaining_share"])) < 1e-12
                assert abs(cell["overshoot_reduction_share"]
                           - (1 - cell["onehundredthirtyonethousandseventytwohed_ratio_overshoot"]
                              / cell["ratio_overshoot"])) < 1e-12
    prev = reuse_capped_tier_overshoot_remaining_share_onehundredthirtyonethousandseventytwothing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_share_onehundredthirtyonethousandseventytwothing"]["0.65"]["512"]
    for k in (131072, 262144, 655360, 1310720):
        assert abs(cells[str(k)]["overshoot_reduction_share"]
                   - (1 - prev_cells[str(k)]["overshoot_remaining_share"])) < 1e-12
