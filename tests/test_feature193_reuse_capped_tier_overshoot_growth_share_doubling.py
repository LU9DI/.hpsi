from benchmarks.feature193 import (
    reuse_capped_tier_overshoot_growth_share_doubling)
from benchmarks.feature189 import (
    reuse_capped_tier_overshoot_reduction_share_halving)


def test_overshoot_growth_share_on_cap_doubling():
    out = reuse_capped_tier_overshoot_growth_share_doubling(835.0, 1.404)
    prev = reuse_capped_tier_overshoot_reduction_share_halving(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_share_doubling"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth_share"], 6)
            for k in (1, 2, 5, 10)] == [1.147864, 1.068842, 1.741442, 0.0]
    for targets in out["reuse_capped_tier_overshoot_growth_share_doubling"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth_share"] >= 0
                assert abs(cell["overshoot_remaining_share"] - 1
                           - cell["overshoot_growth_share"]) < 1e-12
    # Inverse of Feature 189, both ways: growth share g at cap k
    # means reduction share g/(1+g) when halving back from 2k.
    prev_cells = prev[
        "reuse_capped_tier_overshoot_reduction_share_halving"]["0.65"]["512"]
    for k in (1, 2, 5, 10):
        g = cells[str(k)]["overshoot_growth_share"]
        assert abs(prev_cells[str(2 * k)]["overshoot_reduction_share"]
                   - g / (1 + g)) < 1e-12
