from benchmarks.feature194 import (
    reuse_capped_tier_overshoot_reduction_share_doubling)
from benchmarks.feature193 import (
    reuse_capped_tier_overshoot_growth_share_doubling)


def test_overshoot_reduction_share_on_cap_doubling():
    out = reuse_capped_tier_overshoot_reduction_share_doubling(835.0, 1.404)
    prev = reuse_capped_tier_overshoot_growth_share_doubling(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_share_doubling"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction_share"], 6)
            for k in (1, 2, 5, 10)] == [-1.147864, -1.068842, -1.741442, 0.0]
    for targets in out["reuse_capped_tier_overshoot_reduction_share_doubling"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction_share"] <= 0
                assert abs(1 - cell["overshoot_remaining_share"]
                           - cell["overshoot_reduction_share"]) < 1e-12
    # Negation of Feature 193, both ways.
    prev_cells = prev[
        "reuse_capped_tier_overshoot_growth_share_doubling"]["0.65"]["512"]
    for k in (1, 2, 5, 10):
        assert abs(cells[str(k)]["overshoot_reduction_share"]
                   + prev_cells[str(k)]["overshoot_growth_share"]) < 1e-12
