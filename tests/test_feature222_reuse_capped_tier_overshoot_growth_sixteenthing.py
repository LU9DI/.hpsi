from benchmarks.feature222 import (
    reuse_capped_tier_overshoot_growth_sixteenthing)
from benchmarks.feature221 import (
    reuse_capped_tier_overshoot_reduction_share_sixteenthing)


def test_overshoot_growth_on_cap_sixteenthing():
    out = reuse_capped_tier_overshoot_growth_sixteenthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_sixteenthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth"], 6)
            for k in (16, 32, 80, 160)] == [-2.582687, -15.496125, -55.958228, -120.525413]
    for targets in out["reuse_capped_tier_overshoot_growth_sixteenthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth"] <= 1e-12
                assert abs(cell["overshoot_growth"]
                           - (cell["sixteenthed_ratio_overshoot"]
                              - cell["ratio_overshoot"])) < 1e-12
                assert abs(cell["overshoot_growth"]
                           + cell["overshoot_reduction"]) < 1e-12
    prev = reuse_capped_tier_overshoot_reduction_share_sixteenthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_reduction_share_sixteenthing"]["0.65"]["512"]
    for k in (16, 32, 80, 160):
        assert abs(cells[str(k)]["overshoot_growth"]
                   + prev_cells[str(k)]["overshoot_reduction_share"]
                   * cells[str(k)]["ratio_overshoot"]) < 1e-9
