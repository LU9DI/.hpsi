from benchmarks.feature250 import (
    reuse_capped_tier_overshoot_remaining_share_fivehundredtwelfthing)
from benchmarks.feature249 import (
    reuse_capped_tier_overshoot_growth_share_fivehundredtwelfthing)


def test_overshoot_remaining_share_on_cap_fivehundredtwelfthing():
    out = reuse_capped_tier_overshoot_remaining_share_fivehundredtwelfthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_share_fivehundredtwelfthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining_share"], 6)
            for k in (512, 1024, 2560, 5120)] == [0.001743, 0.001849, 0.001127, 0.001541]
    for targets in out["reuse_capped_tier_overshoot_remaining_share_fivehundredtwelfthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_remaining_share"] <= 1
                assert abs(cell["overshoot_remaining_share"]
                           - (cell["overshoot_growth_share"] + 1)) < 1e-12
                assert abs(cell["overshoot_remaining_share"]
                           - cell["fivehundredtwelfthed_ratio_overshoot"]
                           / cell["ratio_overshoot"]) < 1e-12
    prev = reuse_capped_tier_overshoot_growth_share_fivehundredtwelfthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_fivehundredtwelfthing"]["0.65"]["512"]
    for k in (512, 1024, 2560, 5120):
        assert abs(cells[str(k)]["overshoot_remaining_share"]
                   - (prev_cells[str(k)]["overshoot_growth_share"] + 1)) < 1e-12
