from benchmarks.feature195 import (
    reuse_capped_tier_overshoot_growth_share_halving)
from benchmarks.feature189 import (
    reuse_capped_tier_overshoot_reduction_share_halving)


def test_overshoot_growth_share_on_cap_halving():
    out = reuse_capped_tier_overshoot_growth_share_halving(835.0, 1.404)
    prev = reuse_capped_tier_overshoot_reduction_share_halving(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_share_halving"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth_share"], 6)
            for k in (2, 4, 10, 20)] == [-0.534421, -0.516638, -0.635229, 0.0]
    for targets in out["reuse_capped_tier_overshoot_growth_share_halving"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth_share"] <= 0
                assert abs(cell["overshoot_remaining_share"] - 1
                           - cell["overshoot_growth_share"]) < 1e-12
    # Negation of Feature 189, both ways.
    prev_cells = prev[
        "reuse_capped_tier_overshoot_reduction_share_halving"]["0.65"]["512"]
    for k in (2, 4, 10, 20):
        assert abs(cells[str(k)]["overshoot_growth_share"]
                   + prev_cells[str(k)]["overshoot_reduction_share"]) < 1e-12
