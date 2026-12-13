from benchmarks.feature239 import (
    reuse_capped_tier_overshoot_reduction_share_onetwentyeighthing)
from benchmarks.feature238 import (
    reuse_capped_tier_overshoot_remaining_share_onetwentyeighthing)
from benchmarks.feature233 import (
    reuse_capped_tier_overshoot_reduction_share_sixtyfourthing)


def test_overshoot_reduction_share_on_cap_onetwentyeighthing():
    out = reuse_capped_tier_overshoot_reduction_share_onetwentyeighthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_share_onetwentyeighthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction_share"], 6)
            for k in (128, 256, 640, 1280)] == [0.992481, 0.992327, 0.995427, 0.993792]
    for targets in out["reuse_capped_tier_overshoot_reduction_share_onetwentyeighthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction_share"] >= -1e-12
                assert abs(cell["overshoot_reduction_share"]
                           - (1 - cell["onetwentyeighthed_ratio_overshoot"]
                              / cell["ratio_overshoot"])) < 1e-12
                assert abs(cell["overshoot_reduction_share"]
                           + cell["overshoot_remaining_share"] - 1) < 1e-12
    prev = reuse_capped_tier_overshoot_remaining_share_onetwentyeighthing(835.0, 1.404)
    pcells = prev["reuse_capped_tier_overshoot_remaining_share_onetwentyeighthing"]["0.65"]["512"]
    for k in (128, 256, 640, 1280):
        assert abs(cells[str(k)]["overshoot_reduction_share"]
                   + pcells[str(k)]["overshoot_remaining_share"] - 1) < 1e-12
    prev2 = reuse_capped_tier_overshoot_reduction_share_sixtyfourthing(835.0, 1.404)
    p2 = prev2["reuse_capped_tier_overshoot_reduction_share_sixtyfourthing"]["0.65"]["512"]
    for k in (128, 256, 640, 1280):
        assert cells[str(k)]["overshoot_reduction_share"] >= \
            p2[str(k // 2)]["overshoot_reduction_share"] - 1e-12
