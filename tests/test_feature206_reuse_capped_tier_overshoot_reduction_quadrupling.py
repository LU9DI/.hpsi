from benchmarks.feature206 import (
    reuse_capped_tier_overshoot_reduction_quadrupling)
from benchmarks.feature205 import (
    reuse_capped_tier_overshoot_remaining_quadrupling)


def test_overshoot_reduction_on_cap_quadrupling():
    out = reuse_capped_tier_overshoot_reduction_quadrupling(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_quadrupling"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction"], 6)
            for k in (1, 2, 5, 10)] == [-2.582687, -1.721792, -4.304479, -17.217916]
    for targets in out["reuse_capped_tier_overshoot_reduction_quadrupling"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction"] <= 0
                assert abs(cell["overshoot_reduction"]
                           - (cell["ratio_overshoot"]
                              - cell["quadrupled_ratio_overshoot"])) < 1e-12
    # Complement of Feature 205, checked both ways: reduction
    # plus remaining equals the original overshoot.
    prev = reuse_capped_tier_overshoot_remaining_quadrupling(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_quadrupling"]["0.65"]["512"]
    for k in (1, 2, 5, 10):
        assert abs(cells[str(k)]["overshoot_reduction"]
                   + prev_cells[str(k)]["overshoot_remaining"]
                   - cells[str(k)]["ratio_overshoot"]) < 1e-9
