from benchmarks.feature201 import (
    reuse_capped_tier_overshoot_reduction_share_quadrupling)
from benchmarks.feature197 import (
    reuse_capped_tier_overshoot_reduction_share_quartering)


def test_overshoot_reduction_share_on_cap_quadrupling():
    out = reuse_capped_tier_overshoot_reduction_share_quadrupling(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_share_quadrupling"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction_share"], 6)
            for k in (1, 2, 5, 10)] == [-3.443593, -1.068842, -1.741442, -2.540914]
    for targets in out["reuse_capped_tier_overshoot_reduction_share_quadrupling"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction_share"] <= 0
                assert abs(cell["overshoot_reduction_share"]
                           + cell["overshoot_growth_share"]) < 1e-12
                assert abs(cell["overshoot_reduction_share"] - 1
                           + cell["overshoot_remaining_share"]) < 1e-12
    # Inverse of Feature 197 quartering, checked both ways:
    # (1 - reduction quadrupling from k) times
    # (1 - reduction quartering from 4k) == 1.
    prev = reuse_capped_tier_overshoot_reduction_share_quartering(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_reduction_share_quartering"]["0.65"]["512"]
    for k in (1, 2, 5, 10):
        assert abs((1 - cells[str(k)]["overshoot_reduction_share"])
                   * (1 - prev_cells[str(4 * k)]["overshoot_reduction_share"])
                   - 1) < 1e-12
