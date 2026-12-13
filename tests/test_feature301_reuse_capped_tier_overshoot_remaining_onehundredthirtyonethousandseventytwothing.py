from benchmarks.feature301 import (
    reuse_capped_tier_overshoot_remaining_onehundredthirtyonethousandseventytwothing)
from benchmarks.feature300 import (
    reuse_capped_tier_overshoot_growth_onehundredthirtyonethousandseventytwothing)


def test_overshoot_remaining_on_cap_onehundredthirtyonethousandseventytwothing():
    out = reuse_capped_tier_overshoot_remaining_onehundredthirtyonethousandseventytwothing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_onehundredthirtyonethousandseventytwothing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining"], 6)
            for k in (131072, 262144, 655360, 1310720)] == [0.749998, 1.610894, 2.47179, 6.776269]
    for targets in out["reuse_capped_tier_overshoot_remaining_onehundredthirtyonethousandseventytwothing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining"] >= 0
                assert abs(cell["overshoot_remaining"]
                           - cell["onehundredthirtyonethousandseventytwohed_ratio_overshoot"]) < 1e-9
                assert abs(cell["overshoot_remaining"]
                           - cell["overshoot_remaining_share"]
                           * cell["ratio_overshoot"]) < 1e-6
    prev = reuse_capped_tier_overshoot_growth_onehundredthirtyonethousandseventytwothing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_onehundredthirtyonethousandseventytwothing"]["0.65"]["512"]
    for k in (131072, 262144, 655360, 1310720):
        assert abs(cells[str(k)]["overshoot_remaining"]
                   - prev_cells[str(k)]["overshoot_growth"]
                   - cells[str(k)]["ratio_overshoot"]) < 1e-6
