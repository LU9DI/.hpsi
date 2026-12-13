from benchmarks.feature243 import (
    reuse_capped_tier_overshoot_growth_share_twohundredfiftysixthing)
from benchmarks.feature237 import (
    reuse_capped_tier_overshoot_growth_share_onetwentyeighthing)


def test_overshoot_growth_share_on_cap_twohundredfiftysixthing():
    out = reuse_capped_tier_overshoot_growth_share_twohundredfiftysixthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_share_twohundredfiftysixthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth_share"], 6)
            for k in (256, 512, 1280, 2560)] == [-0.996428, -0.996257, -0.997735, -0.996911]
    for targets in out["reuse_capped_tier_overshoot_growth_share_twohundredfiftysixthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth_share"] <= 0
                assert abs(cell["overshoot_growth_share"]
                           - (cell["overshoot_remaining_share"] - 1)) < 1e-12
                assert abs(cell["overshoot_growth_share"]
                           - (cell["twohundredfiftysixed_ratio_overshoot"]
                              / cell["ratio_overshoot"] - 1)) < 1e-12
    prev = reuse_capped_tier_overshoot_growth_share_onetwentyeighthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_onetwentyeighthing"]["0.65"]["512"]
    for k in (256, 512, 1280, 2560):
        assert cells[str(k)]["overshoot_growth_share"] <= \
            prev_cells[str(k // 2)]["overshoot_growth_share"] + 1e-12
