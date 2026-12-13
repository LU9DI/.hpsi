from benchmarks.feature203 import (
    reuse_capped_tier_overshoot_reduction_quartering)
from benchmarks.feature202 import (
    reuse_capped_tier_overshoot_growth_quadrupling)


def test_overshoot_reduction_on_cap_quartering():
    out = reuse_capped_tier_overshoot_reduction_quartering(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_quartering"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction"], 6)
            for k in (4, 8, 20, 40)] == [2.582687, 1.721792, 4.304479, 17.217916]
    for targets in out["reuse_capped_tier_overshoot_reduction_quartering"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction"] >= 0
                assert abs(cell["overshoot_reduction"]
                           - (cell["ratio_overshoot"]
                              - cell["quartered_ratio_overshoot"])) < 1e-12
    # Inverse of Feature 202, checked both ways: quartering from
    # cap 4k removes exactly the growth quadrupling from cap k adds.
    prev = reuse_capped_tier_overshoot_growth_quadrupling(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_quadrupling"]["0.65"]["512"]
    for k in (1, 2, 5, 10):
        assert abs(cells[str(4 * k)]["overshoot_reduction"]
                   - prev_cells[str(k)]["overshoot_growth"]) < 1e-9
