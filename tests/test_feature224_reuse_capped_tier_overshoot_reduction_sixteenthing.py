from benchmarks.feature224 import (
    reuse_capped_tier_overshoot_reduction_sixteenthing)
from benchmarks.feature223 import (
    reuse_capped_tier_overshoot_remaining_sixteenthing)


def test_overshoot_reduction_on_cap_sixteenthing():
    out = reuse_capped_tier_overshoot_reduction_sixteenthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_sixteenthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction"], 6)
            for k in (16, 32, 80, 160)] == [2.582687, 15.496125, 55.958228, 120.525413]
    for targets in out["reuse_capped_tier_overshoot_reduction_sixteenthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction"] >= -1e-12
                assert abs(cell["overshoot_reduction"]
                           + cell["sixteenthed_ratio_overshoot"]
                           - cell["ratio_overshoot"]) < 1e-9
    prev = reuse_capped_tier_overshoot_remaining_sixteenthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_sixteenthing"]["0.65"]["512"]
    for k in (16, 32, 80, 160):
        assert abs(cells[str(k)]["overshoot_reduction"]
                   + prev_cells[str(k)]["overshoot_remaining"]
                   - prev_cells[str(k)]["ratio_overshoot"]) < 1e-9
