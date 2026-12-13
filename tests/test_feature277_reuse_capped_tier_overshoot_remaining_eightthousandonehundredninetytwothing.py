from benchmarks.feature277 import (
    reuse_capped_tier_overshoot_remaining_eightthousandonehundredninetytwothing)
from benchmarks.feature276 import (
    reuse_capped_tier_overshoot_growth_eightthousandonehundredninetytwothing)


def test_overshoot_remaining_on_cap_eightthousandonehundredninetytwothing():
    out = reuse_capped_tier_overshoot_remaining_eightthousandonehundredninetytwothing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_eightthousandonehundredninetytwothing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining"], 6)
            for k in (8192, 16384, 40960, 81920)] == [0.749998, 1.610894, 2.47179, 6.776269]
    for targets in out["reuse_capped_tier_overshoot_remaining_eightthousandonehundredninetytwothing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining"] <= cell["ratio_overshoot"]
                assert abs(cell["overshoot_remaining"]
                           - cell["eightthousandonehundredninetytwohed_ratio_overshoot"]) < 1e-12
                assert abs(cell["overshoot_remaining"]
                           + cell["overshoot_reduction"]
                           - cell["ratio_overshoot"]) < 1e-9
    prev = reuse_capped_tier_overshoot_growth_eightthousandonehundredninetytwothing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_eightthousandonehundredninetytwothing"]["0.65"]["512"]
    for k in (8192, 16384, 40960, 81920):
        assert abs(cells[str(k)]["overshoot_remaining"]
                   - prev_cells[str(k)]["overshoot_remaining"]) < 1e-12
