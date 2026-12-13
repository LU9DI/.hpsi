from benchmarks.feature192 import reuse_capped_tier_overshoot_reduction_halving
from benchmarks.feature191 import (
    reuse_capped_tier_overshoot_growth_doubling)


def test_absolute_overshoot_reduction_on_cap_halving():
    out = reuse_capped_tier_overshoot_reduction_halving(835.0, 1.404)
    prev = reuse_capped_tier_overshoot_growth_doubling(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_halving"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction"], 6)
            for k in (2, 4, 10, 20)] == [0.860896, 1.721792, 4.304479, 0.0]
    prev_cells = prev[
        "reuse_capped_tier_overshoot_growth_doubling"]["0.65"]["512"]
    for targets in out["reuse_capped_tier_overshoot_reduction_halving"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction"] >= 0
    # Inverse of Feature 191, both ways.
    for k in (1, 2, 5, 10):
        assert abs(cells[str(2 * k)]["overshoot_reduction"]
                   - prev_cells[str(k)]["overshoot_growth"]) < 1e-12
        assert abs(cells[str(2 * k)]["ratio_overshoot"]
                   - cells[str(2 * k)]["halved_ratio_overshoot"]
                   - cells[str(2 * k)]["overshoot_reduction"]) < 1e-12
