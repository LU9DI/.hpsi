from benchmarks.feature241 import (
    reuse_capped_tier_overshoot_remaining_onetwentyeighthing)
from benchmarks.feature240 import (
    reuse_capped_tier_overshoot_growth_onetwentyeighthing)
from benchmarks.feature235 import (
    reuse_capped_tier_overshoot_remaining_sixtyfourthing as remaining_sixtyfourthing)


def test_overshoot_remaining_on_cap_onetwentyeighthing():
    out = reuse_capped_tier_overshoot_remaining_onetwentyeighthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_onetwentyeighthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining"], 6)
            for k in (128, 256, 640, 1280)] == [0.749998, 1.610894, 2.47179, 6.776269]
    for targets in out["reuse_capped_tier_overshoot_remaining_onetwentyeighthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining"] >= 0
                assert abs(cell["overshoot_remaining"]
                           - cell["onetwentyeighthed_ratio_overshoot"]) < 1e-12
                assert abs(cell["overshoot_remaining"]
                           - cell["overshoot_remaining_share"]
                           * cell["ratio_overshoot"]) < 1e-9
    prev = reuse_capped_tier_overshoot_growth_onetwentyeighthing(835.0, 1.404)
    pcells = prev["reuse_capped_tier_overshoot_growth_onetwentyeighthing"]["0.65"]["512"]
    for k in (128, 256, 640, 1280):
        assert abs(cells[str(k)]["overshoot_remaining"]
                   - pcells[str(k)]["ratio_overshoot"]
                   - pcells[str(k)]["overshoot_growth"]) < 1e-9
    prev2 = remaining_sixtyfourthing(835.0, 1.404)
    p2 = prev2["reuse_capped_tier_overshoot_remaining_sixtyfourthing"]["0.65"]["512"]
    for k in (128, 256, 640, 1280):
        assert abs(cells[str(k)]["overshoot_remaining"]
                   - p2[str(k // 2)]["overshoot_remaining"]) < 1e-12
