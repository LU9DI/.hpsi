from benchmarks.feature240 import (
    reuse_capped_tier_overshoot_growth_onetwentyeighthing)
from benchmarks.feature239 import (
    reuse_capped_tier_overshoot_reduction_share_onetwentyeighthing)
from benchmarks.feature234 import (
    reuse_capped_tier_overshoot_growth_sixtyfourthing as growth_sixtyfourthing)


def test_overshoot_growth_on_cap_onetwentyeighthing():
    out = reuse_capped_tier_overshoot_growth_onetwentyeighthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_onetwentyeighthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth"], 6)
            for k in (128, 256, 640, 1280)] == [-99.003018, -208.336786, -538.05988, -1084.728719]
    for targets in out["reuse_capped_tier_overshoot_growth_onetwentyeighthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth"] <= 1e-12
                assert abs(cell["overshoot_growth"]
                           - (cell["onetwentyeighthed_ratio_overshoot"]
                              - cell["ratio_overshoot"])) < 1e-12
                assert abs(cell["overshoot_growth"]
                           + cell["overshoot_reduction_share"]
                           * cell["ratio_overshoot"]) < 1e-9
    prev = reuse_capped_tier_overshoot_reduction_share_onetwentyeighthing(835.0, 1.404)
    pcells = prev["reuse_capped_tier_overshoot_reduction_share_onetwentyeighthing"]["0.65"]["512"]
    for k in (128, 256, 640, 1280):
        assert abs(cells[str(k)]["overshoot_growth"]
                   + pcells[str(k)]["overshoot_reduction_share"]
                   * pcells[str(k)]["ratio_overshoot"]) < 1e-9
    prev2 = growth_sixtyfourthing(835.0, 1.404)
    p2 = prev2["reuse_capped_tier_overshoot_growth_sixtyfourthing"]["0.65"]["512"]
    for k in (128, 256, 640, 1280):
        assert cells[str(k)]["overshoot_growth"] <= \
            p2[str(k // 2)]["overshoot_growth"] + 1e-12
