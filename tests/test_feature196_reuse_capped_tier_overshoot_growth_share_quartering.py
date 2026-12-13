from benchmarks.feature196 import (
    reuse_capped_tier_overshoot_growth_share_quartering)
from benchmarks.feature195 import (
    reuse_capped_tier_overshoot_growth_share_halving)


def test_overshoot_growth_share_on_cap_quartering():
    out = reuse_capped_tier_overshoot_growth_share_quartering(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_share_quartering"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth_share"], 6)
            for k in (4, 8, 20, 40)] == [-0.774957, -0.516638, -0.635229, -0.717587]
    for targets in out["reuse_capped_tier_overshoot_growth_share_quartering"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth_share"] <= 0
                assert abs(cell["overshoot_remaining_share"] - 1
                           - cell["overshoot_growth_share"]) < 1e-12
    # Quartering from cap 8 lands on the halving endpoint of cap 4:
    # same quartered/halved overshoot, checked both ways.
    prev = reuse_capped_tier_overshoot_growth_share_halving(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_halving"]["0.65"]["512"]
    assert abs(cells["8"]["quartered_ratio_overshoot"]
               - prev_cells["4"]["halved_ratio_overshoot"]) < 1e-12
