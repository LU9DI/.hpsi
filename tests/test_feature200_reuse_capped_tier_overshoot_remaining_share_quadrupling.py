from benchmarks.feature200 import (
    reuse_capped_tier_overshoot_remaining_share_quadrupling)
from benchmarks.feature198 import (
    reuse_capped_tier_overshoot_remaining_share_quartering)


def test_overshoot_remaining_share_on_cap_quadrupling():
    out = reuse_capped_tier_overshoot_remaining_share_quadrupling(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_share_quadrupling"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining_share"], 6)
            for k in (1, 2, 5, 10)] == [4.443593, 2.068842, 2.741442, 3.540914]
    for targets in out["reuse_capped_tier_overshoot_remaining_share_quadrupling"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining_share"] >= 1
                assert abs(cell["overshoot_remaining_share"] - 1
                           - cell["overshoot_growth_share"]) < 1e-12
    # Inverse of Feature 198 quartering, checked both ways:
    # remaining quadrupling from k times remaining quartering
    # from 4k == 1.
    prev = reuse_capped_tier_overshoot_remaining_share_quartering(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_share_quartering"]["0.65"]["512"]
    for k in (1, 2, 5, 10):
        assert abs(cells[str(k)]["overshoot_remaining_share"]
                   * prev_cells[str(4 * k)]["overshoot_remaining_share"]
                   - 1) < 1e-12
