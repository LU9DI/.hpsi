from benchmarks.feature273 import (
    reuse_capped_tier_overshoot_growth_share_eightthousandonehundredninetytwothing)
from benchmarks.feature267 import (
    reuse_capped_tier_overshoot_growth_share_fourthousandninetysixthing)


def test_overshoot_growth_share_on_cap_eightthousandonehundredninetytwothing():
    out = reuse_capped_tier_overshoot_growth_share_eightthousandonehundredninetytwothing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_share_eightthousandonehundredninetytwothing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth_share"], 6)
            for k in (8192, 16384, 40960, 81920)] == [-0.999893, -0.999886, -0.99993, -0.999904]
    for targets in out["reuse_capped_tier_overshoot_growth_share_eightthousandonehundredninetytwothing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth_share"] <= 0
                assert abs(cell["overshoot_growth_share"]
                           - (cell["overshoot_remaining_share"] - 1)) < 1e-12
                assert abs(cell["overshoot_growth_share"]
                           - (cell["eightthousandonehundredninetytwohed_ratio_overshoot"]
                              / cell["ratio_overshoot"] - 1)) < 1e-12
    prev = reuse_capped_tier_overshoot_growth_share_fourthousandninetysixthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_fourthousandninetysixthing"]["0.65"]["512"]
    for k in (8192, 16384, 40960, 81920):
        assert cells[str(k)]["overshoot_growth_share"] <= \
            prev_cells[str(k // 2)]["overshoot_growth_share"] + 1e-12
