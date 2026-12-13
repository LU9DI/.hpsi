from benchmarks.feature217 import (
    reuse_capped_tier_overshoot_remaining_eighthing)
from benchmarks.feature216 import (
    reuse_capped_tier_overshoot_growth_eighthing)


def test_overshoot_remaining_on_cap_eighthing():
    out = reuse_capped_tier_overshoot_remaining_eighthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_eighthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining"], 6)
            for k in (8, 16, 40, 80)] == [0.749998, 1.610894, 2.47179, 6.776269]
    for targets in out["reuse_capped_tier_overshoot_remaining_eighthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_remaining"] <= cell["ratio_overshoot"] + 1e-12
                assert abs(cell["overshoot_remaining"]
                           - cell["eighthed_ratio_overshoot"]) < 1e-12
    prev = reuse_capped_tier_overshoot_growth_eighthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_eighthing"]["0.65"]["512"]
    for k in (8, 16, 40, 80):
        assert abs(cells[str(k)]["overshoot_remaining"]
                   - prev_cells[str(k)]["ratio_overshoot"]
                   - prev_cells[str(k)]["overshoot_growth"]) < 1e-9
