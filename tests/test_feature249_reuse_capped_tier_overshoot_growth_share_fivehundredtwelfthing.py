from benchmarks.feature249 import (
    reuse_capped_tier_overshoot_growth_share_fivehundredtwelfthing)
from benchmarks.feature243 import (
    reuse_capped_tier_overshoot_growth_share_twohundredfiftysixthing)


def test_overshoot_growth_share_on_cap_fivehundredtwelfthing():
    out = reuse_capped_tier_overshoot_growth_share_fivehundredtwelfthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_share_fivehundredtwelfthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth_share"], 6)
            for k in (512, 1024, 2560, 5120)] == [-0.998257, -0.998151, -0.998873, -0.998459]
    for targets in out["reuse_capped_tier_overshoot_growth_share_fivehundredtwelfthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth_share"] <= 0
                assert abs(cell["overshoot_growth_share"]
                           - (cell["overshoot_remaining_share"] - 1)) < 1e-12
                assert abs(cell["overshoot_growth_share"]
                           - (cell["fivehundredtwelfthed_ratio_overshoot"]
                              / cell["ratio_overshoot"] - 1)) < 1e-12
    prev = reuse_capped_tier_overshoot_growth_share_twohundredfiftysixthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_twohundredfiftysixthing"]["0.65"]["512"]
    for k in (512, 1024, 2560, 5120):
        assert cells[str(k)]["overshoot_growth_share"] <= \
            prev_cells[str(k // 2)]["overshoot_growth_share"] + 1e-12
