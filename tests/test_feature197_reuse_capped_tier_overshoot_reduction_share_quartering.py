from benchmarks.feature197 import (
    reuse_capped_tier_overshoot_reduction_share_quartering)
from benchmarks.feature196 import (
    reuse_capped_tier_overshoot_growth_share_quartering)


def test_overshoot_reduction_share_on_cap_quartering():
    out = reuse_capped_tier_overshoot_reduction_share_quartering(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_share_quartering"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction_share"], 6)
            for k in (4, 8, 20, 40)] == [0.774957, 0.516638, 0.635229, 0.717587]
    for targets in out["reuse_capped_tier_overshoot_reduction_share_quartering"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction_share"] >= 0
                assert abs(cell["overshoot_remaining_share"]
                           + cell["overshoot_reduction_share"] - 1) < 1e-12
    # Complement of Feature 196 growth share, checked both ways.
    prev = reuse_capped_tier_overshoot_growth_share_quartering(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_quartering"]["0.65"]["512"]
    for k in (4, 8, 20, 40):
        assert abs(cells[str(k)]["overshoot_reduction_share"]
                   + prev_cells[str(k)]["overshoot_growth_share"]) < 1e-12
