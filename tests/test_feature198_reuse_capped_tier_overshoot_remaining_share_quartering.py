from benchmarks.feature198 import (
    reuse_capped_tier_overshoot_remaining_share_quartering)
from benchmarks.feature197 import (
    reuse_capped_tier_overshoot_reduction_share_quartering)


def test_overshoot_remaining_share_on_cap_quartering():
    out = reuse_capped_tier_overshoot_remaining_share_quartering(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_share_quartering"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining_share"], 6)
            for k in (4, 8, 20, 40)] == [0.225043, 0.483362, 0.364771, 0.282413]
    for targets in out["reuse_capped_tier_overshoot_remaining_share_quartering"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_remaining_share"] <= 1
                assert abs(cell["overshoot_remaining_share"]
                           + cell["overshoot_reduction_share"] - 1) < 1e-12
    # Complement of Feature 197 reduction share, checked both ways.
    prev = reuse_capped_tier_overshoot_reduction_share_quartering(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_reduction_share_quartering"]["0.65"]["512"]
    for k in (4, 8, 20, 40):
        assert abs(cells[str(k)]["overshoot_remaining_share"]
                   + prev_cells[str(k)]["overshoot_reduction_share"] - 1) < 1e-12
