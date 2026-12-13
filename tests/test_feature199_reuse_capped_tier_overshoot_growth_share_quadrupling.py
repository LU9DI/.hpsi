from benchmarks.feature199 import (
    reuse_capped_tier_overshoot_growth_share_quadrupling)
from benchmarks.feature196 import (
    reuse_capped_tier_overshoot_growth_share_quartering)


def test_overshoot_growth_share_on_cap_quadrupling():
    out = reuse_capped_tier_overshoot_growth_share_quadrupling(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_share_quadrupling"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth_share"], 6)
            for k in (1, 2, 5, 10)] == [3.443593, 1.068842, 1.741442, 2.540914]
    for targets in out["reuse_capped_tier_overshoot_growth_share_quadrupling"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth_share"] >= 0
                assert abs(cell["overshoot_growth_share"]
                           + cell["overshoot_reduction_share"]) < 1e-12
    # Inverse of Feature 196 quartering, checked both ways:
    # (1 + growth quadrupling from k) * (1 + growth quartering
    # from 4k) == 1.
    prev = reuse_capped_tier_overshoot_growth_share_quartering(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_quartering"]["0.65"]["512"]
    for k in (1, 2, 5, 10):
        assert abs((1 + cells[str(k)]["overshoot_growth_share"])
                   * (1 + prev_cells[str(4 * k)]["overshoot_growth_share"])
                   - 1) < 1e-12
