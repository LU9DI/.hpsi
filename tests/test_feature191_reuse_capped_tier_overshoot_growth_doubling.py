from benchmarks.feature191 import reuse_capped_tier_overshoot_growth_doubling
from benchmarks.feature190 import (
    reuse_capped_tier_overshoot_remaining_share_doubling)


def test_absolute_overshoot_growth_on_cap_doubling():
    out = reuse_capped_tier_overshoot_growth_doubling(835.0, 1.404)
    prev = reuse_capped_tier_overshoot_remaining_share_doubling(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_doubling"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth"], 6)
            for k in (1, 2, 5, 10)] == [0.860896, 1.721792, 4.304479, 0.0]
    prev_cells = prev[
        "reuse_capped_tier_overshoot_remaining_share_doubling"]["0.65"]["512"]
    for targets in out["reuse_capped_tier_overshoot_growth_doubling"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth"] >= 0
    # Absolute counterpart of Feature 190, both ways.
    for k in (1, 2, 5, 10):
        cell, prev_cell = cells[str(k)], prev_cells[str(k)]
        assert abs(cell["overshoot_growth"]
                   - cell["ratio_overshoot"]
                   * (prev_cell["overshoot_remaining_share"] - 1)) < 1e-12
        assert abs(cell["doubled_ratio_overshoot"]
                   - cell["ratio_overshoot"]
                   - cell["overshoot_growth"]) < 1e-12
