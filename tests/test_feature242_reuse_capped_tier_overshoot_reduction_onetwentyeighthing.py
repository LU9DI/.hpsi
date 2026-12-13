from benchmarks.feature242 import (
    reuse_capped_tier_overshoot_reduction_onetwentyeighthing)
from benchmarks.feature241 import (
    reuse_capped_tier_overshoot_remaining_onetwentyeighthing)
from benchmarks.feature236 import (
    reuse_capped_tier_overshoot_reduction_sixtyfourthing as reduction_sixtyfourthing)


def test_overshoot_reduction_on_cap_onetwentyeighthing():
    out = reuse_capped_tier_overshoot_reduction_onetwentyeighthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_onetwentyeighthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction"], 6)
            for k in (128, 256, 640, 1280)] == [99.003018, 208.336786, 538.05988, 1084.728719]
    for targets in out["reuse_capped_tier_overshoot_reduction_onetwentyeighthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction"] >= 0
                assert abs(cell["overshoot_reduction"]
                           - (cell["ratio_overshoot"]
                              - cell["onetwentyeighthed_ratio_overshoot"])) < 1e-12
                assert abs(cell["overshoot_reduction"]
                           - cell["overshoot_reduction_share"]
                           * cell["ratio_overshoot"]) < 1e-9
    prev = reuse_capped_tier_overshoot_remaining_onetwentyeighthing(835.0, 1.404)
    pcells = prev["reuse_capped_tier_overshoot_remaining_onetwentyeighthing"]["0.65"]["512"]
    for k in (128, 256, 640, 1280):
        assert abs(cells[str(k)]["overshoot_reduction"]
                   + pcells[str(k)]["overshoot_remaining"]
                   - pcells[str(k)]["ratio_overshoot"]) < 1e-9
    prev2 = reduction_sixtyfourthing(835.0, 1.404)
    p2 = prev2["reuse_capped_tier_overshoot_reduction_sixtyfourthing"]["0.65"]["512"]
    for k in (128, 256, 640, 1280):
        # same scaled cap (k/128 == (k/2)/64): remaining overshoot equal,
        # so reduction differs exactly by the unscaled overshoot difference
        assert abs((cells[str(k)]["overshoot_reduction"]
                    - p2[str(k // 2)]["overshoot_reduction"])
                   - (cells[str(k)]["ratio_overshoot"]
                      - p2[str(k // 2)]["ratio_overshoot"])) < 1e-9
