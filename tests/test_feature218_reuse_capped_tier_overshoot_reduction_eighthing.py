from benchmarks.feature218 import (
    reuse_capped_tier_overshoot_reduction_eighthing)
from benchmarks.feature217 import (
    reuse_capped_tier_overshoot_remaining_eighthing)


def test_overshoot_reduction_on_cap_eighthing():
    out = reuse_capped_tier_overshoot_reduction_eighthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_eighthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction"], 6)
            for k in (8, 16, 40, 80)] == [2.582687, 1.721792, 21.522395, 51.653749]
    for targets in out["reuse_capped_tier_overshoot_reduction_eighthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction"] >= -1e-12
                assert abs(cell["overshoot_reduction"]
                           - (cell["ratio_overshoot"]
                              - cell["eighthed_ratio_overshoot"])) < 1e-12
    prev = reuse_capped_tier_overshoot_remaining_eighthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_eighthing"]["0.65"]["512"]
    for k in (8, 16, 40, 80):
        assert abs(cells[str(k)]["overshoot_reduction"]
                   + prev_cells[str(k)]["overshoot_remaining"]
                   - prev_cells[str(k)]["ratio_overshoot"]) < 1e-9
