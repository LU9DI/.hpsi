from benchmarks.feature220 import (
    reuse_capped_tier_overshoot_remaining_share_sixteenthing)
from benchmarks.feature219 import (
    reuse_capped_tier_overshoot_growth_share_sixteenthing)


def test_overshoot_remaining_share_on_cap_sixteenthing():
    out = reuse_capped_tier_overshoot_remaining_share_sixteenthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_share_sixteenthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining_share"], 6)
            for k in (16, 32, 80, 160)] == [0.225043, 0.094166, 0.042303, 0.05323]
    for targets in out["reuse_capped_tier_overshoot_remaining_share_sixteenthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining_share"] <= 1 + 1e-12
                assert abs(cell["overshoot_remaining_share"]
                           - cell["sixteenthed_ratio_overshoot"]
                           / cell["ratio_overshoot"]) < 1e-12
                assert abs(cell["overshoot_remaining_share"]
                           - (1 + cell["overshoot_growth_share"])) < 1e-12
    prev = reuse_capped_tier_overshoot_growth_share_sixteenthing(835.0, 1.404)
    assert prev["reuse_capped_tier_overshoot_growth_share_sixteenthing"]
