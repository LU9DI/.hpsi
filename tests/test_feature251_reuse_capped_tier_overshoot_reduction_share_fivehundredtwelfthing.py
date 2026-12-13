from benchmarks.feature251 import (
    reuse_capped_tier_overshoot_reduction_share_fivehundredtwelfthing)
from benchmarks.feature250 import (
    reuse_capped_tier_overshoot_remaining_share_fivehundredtwelfthing)


def test_overshoot_reduction_share_on_cap_fivehundredtwelfthing():
    out = reuse_capped_tier_overshoot_reduction_share_fivehundredtwelfthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_share_fivehundredtwelfthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction_share"], 6)
            for k in (512, 1024, 2560, 5120)] == [0.998257, 0.998151, 0.998873, 0.998459]
    for targets in out["reuse_capped_tier_overshoot_reduction_share_fivehundredtwelfthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_reduction_share"] <= 1
                assert abs(cell["overshoot_reduction_share"]
                           - (1 - cell["fivehundredtwelfthed_ratio_overshoot"]
                              / cell["ratio_overshoot"])) < 1e-12
    prev = reuse_capped_tier_overshoot_remaining_share_fivehundredtwelfthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_share_fivehundredtwelfthing"]["0.65"]["512"]
    for k in (512, 1024, 2560, 5120):
        assert abs(cells[str(k)]["overshoot_reduction_share"]
                   - (1 - prev_cells[str(k)]["overshoot_remaining_share"])) < 1e-12
