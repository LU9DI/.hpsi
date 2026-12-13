from benchmarks.feature300 import (
    reuse_capped_tier_overshoot_growth_onehundredthirtyonethousandseventytwothing)
from benchmarks.feature299 import (
    reuse_capped_tier_overshoot_reduction_share_onehundredthirtyonethousandseventytwothing)


def test_overshoot_growth_on_cap_onehundredthirtyonethousandseventytwothing():
    out = reuse_capped_tier_overshoot_growth_onehundredthirtyonethousandseventytwothing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_onehundredthirtyonethousandseventytwothing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth"], 6)
            for k in (131072, 262144, 655360, 1310720)] == [-112828.143751, -225666.618251, -564183.763545, -1128376.136048]
    for targets in out["reuse_capped_tier_overshoot_growth_onehundredthirtyonethousandseventytwothing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth"] <= 0
                assert abs(cell["overshoot_growth"]
                           - (cell["onehundredthirtyonethousandseventytwohed_ratio_overshoot"]
                              - cell["ratio_overshoot"])) < 1e-9
                assert abs(cell["overshoot_growth"]
                           + cell["overshoot_reduction"]) < 1e-9
    prev = reuse_capped_tier_overshoot_reduction_share_onehundredthirtyonethousandseventytwothing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_reduction_share_onehundredthirtyonethousandseventytwothing"]["0.65"]["512"]
    for k in (131072, 262144, 655360, 1310720):
        assert abs(cells[str(k)]["overshoot_growth"]
                   + prev_cells[str(k)]["overshoot_reduction_share"]
                   * cells[str(k)]["ratio_overshoot"]) < 1e-6
