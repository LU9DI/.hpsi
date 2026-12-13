from benchmarks.feature204 import (
    reuse_capped_tier_overshoot_remaining_quartering)
from benchmarks.feature203 import (
    reuse_capped_tier_overshoot_reduction_quartering)


def test_overshoot_remaining_on_cap_quartering():
    out = reuse_capped_tier_overshoot_remaining_quartering(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_quartering"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining"], 6)
            for k in (4, 8, 20, 40)] == [0.749998, 1.610894, 2.47179, 6.776269]
    for targets in out["reuse_capped_tier_overshoot_remaining_quartering"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining"] >= 0
                assert abs(cell["overshoot_remaining"]
                           - cell["quartered_ratio_overshoot"]) < 1e-12
    # Complement of Feature 203, checked both ways: reduction
    # plus remaining equals the original overshoot.
    prev = reuse_capped_tier_overshoot_reduction_quartering(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_reduction_quartering"]["0.65"]["512"]
    for k in (4, 8, 20, 40):
        assert abs(prev_cells[str(k)]["overshoot_reduction"]
                   + cells[str(k)]["overshoot_remaining"]
                   - cells[str(k)]["ratio_overshoot"]) < 1e-9
