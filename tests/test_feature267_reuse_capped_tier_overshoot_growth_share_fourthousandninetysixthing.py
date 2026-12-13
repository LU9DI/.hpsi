from benchmarks.feature267 import (
    reuse_capped_tier_overshoot_growth_share_fourthousandninetysixthing)
from benchmarks.feature261 import (
    reuse_capped_tier_overshoot_growth_share_twothousandfortyeighthing)


def test_overshoot_growth_share_on_cap_fourthousandninetysixthing():
    out = reuse_capped_tier_overshoot_growth_share_fourthousandninetysixthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_share_fourthousandninetysixthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth_share"], 6)
            for k in (4096, 8192, 20480, 40960)] == [-0.999787, -0.999771, -0.99986, -0.999808]
    for targets in out["reuse_capped_tier_overshoot_growth_share_fourthousandninetysixthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth_share"] <= 0
                assert abs(cell["overshoot_growth_share"]
                           - (cell["overshoot_remaining_share"] - 1)) < 1e-12
                assert abs(cell["overshoot_growth_share"]
                           - (cell["fourthousandninetysixhed_ratio_overshoot"]
                              / cell["ratio_overshoot"] - 1)) < 1e-12
    prev = reuse_capped_tier_overshoot_growth_share_twothousandfortyeighthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_twothousandfortyeighthing"]["0.65"]["512"]
    for k in (4096, 8192, 20480, 40960):
        assert cells[str(k)]["overshoot_growth_share"] <= \
            prev_cells[str(k // 2)]["overshoot_growth_share"] + 1e-12
