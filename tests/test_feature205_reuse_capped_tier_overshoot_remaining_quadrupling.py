from benchmarks.feature205 import (
    reuse_capped_tier_overshoot_remaining_quadrupling)
from benchmarks.feature202 import (
    reuse_capped_tier_overshoot_growth_quadrupling)


def test_overshoot_remaining_on_cap_quadrupling():
    out = reuse_capped_tier_overshoot_remaining_quadrupling(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_quadrupling"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining"], 6)
            for k in (1, 2, 5, 10)] == [3.332685, 3.332685, 6.776269, 23.994185]
    for targets in out["reuse_capped_tier_overshoot_remaining_quadrupling"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining"] >= cell["ratio_overshoot"]
                assert abs(cell["overshoot_remaining"]
                           - cell["quadrupled_ratio_overshoot"]) < 1e-12
    # Complement of Feature 202, checked both ways: growth plus
    # original overshoot equals this remaining.
    prev = reuse_capped_tier_overshoot_growth_quadrupling(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_quadrupling"]["0.65"]["512"]
    for k in (1, 2, 5, 10):
        assert abs(prev_cells[str(k)]["overshoot_growth"]
                   + cells[str(k)]["ratio_overshoot"]
                   - cells[str(k)]["overshoot_remaining"]) < 1e-9
