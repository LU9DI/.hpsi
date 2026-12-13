from benchmarks.feature276 import (
    reuse_capped_tier_overshoot_growth_eightthousandonehundredninetytwothing)
from benchmarks.feature275 import (
    reuse_capped_tier_overshoot_reduction_share_eightthousandonehundredninetytwothing)


def test_overshoot_growth_on_cap_eightthousandonehundredninetytwothing():
    out = reuse_capped_tier_overshoot_growth_eightthousandonehundredninetytwothing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_eightthousandonehundredninetytwothing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth"], 6)
            for k in (8192, 16384, 40960, 81920)] == [-7041.266817, -14092.864383, -35249.378874, -70507.366707]
    for targets in out["reuse_capped_tier_overshoot_growth_eightthousandonehundredninetytwothing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth"] <= 0
                assert abs(cell["overshoot_growth"]
                           - (cell["eightthousandonehundredninetytwohed_ratio_overshoot"]
                              - cell["ratio_overshoot"])) < 1e-12
                assert abs(cell["overshoot_growth"]
                           + cell["overshoot_reduction"]) < 1e-12
    prev = reuse_capped_tier_overshoot_reduction_share_eightthousandonehundredninetytwothing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_reduction_share_eightthousandonehundredninetytwothing"]["0.65"]["512"]
    for k in (8192, 16384, 40960, 81920):
        assert abs(cells[str(k)]["overshoot_growth"]
                   + prev_cells[str(k)]["overshoot_reduction"]) < 1e-12
