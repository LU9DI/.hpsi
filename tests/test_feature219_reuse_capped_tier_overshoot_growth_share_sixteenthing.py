from benchmarks.feature219 import (
    reuse_capped_tier_overshoot_growth_share_sixteenthing)
from benchmarks.feature218 import (
    reuse_capped_tier_overshoot_reduction_eighthing)


def test_overshoot_growth_share_on_cap_sixteenthing():
    out = reuse_capped_tier_overshoot_growth_share_sixteenthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_share_sixteenthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth_share"], 6)
            for k in (16, 32, 80, 160)] == [-0.774957, -0.905834, -0.957697, -0.94677]
    for targets in out["reuse_capped_tier_overshoot_growth_share_sixteenthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth_share"] <= 1e-12
                assert abs(cell["overshoot_growth_share"]
                           - (cell["sixteenthed_ratio_overshoot"]
                              / cell["ratio_overshoot"] - 1)) < 1e-12
    prev = reuse_capped_tier_overshoot_reduction_eighthing(835.0, 1.404)
    assert prev["reuse_capped_tier_overshoot_reduction_eighthing"]
