from benchmarks.feature223 import (
    reuse_capped_tier_overshoot_remaining_sixteenthing)
from benchmarks.feature222 import (
    reuse_capped_tier_overshoot_growth_sixteenthing)


def test_overshoot_remaining_on_cap_sixteenthing():
    out = reuse_capped_tier_overshoot_remaining_sixteenthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_sixteenthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining"], 6)
            for k in (16, 32, 80, 160)] == [0.749998, 1.610894, 2.47179, 6.776269]
    for targets in out["reuse_capped_tier_overshoot_remaining_sixteenthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining"] >= -1e-12
                assert abs(cell["overshoot_remaining"]
                           - cell["sixteenthed_ratio_overshoot"]) < 1e-12
                assert abs(cell["overshoot_remaining"]
                           + cell["overshoot_reduction"]
                           - cell["ratio_overshoot"]) < 1e-9
    prev = reuse_capped_tier_overshoot_growth_sixteenthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_sixteenthing"]["0.65"]["512"]
    for k in (16, 32, 80, 160):
        assert abs(cells[str(k)]["overshoot_remaining"]
                   - prev_cells[str(k)]["ratio_overshoot"]
                   - prev_cells[str(k)]["overshoot_growth"]) < 1e-9
