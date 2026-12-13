from benchmarks.feature215 import (
    reuse_capped_tier_overshoot_reduction_share_eighthing)
from benchmarks.feature214 import (
    reuse_capped_tier_overshoot_remaining_share_eighthing)


def test_overshoot_reduction_share_on_cap_eighthing():
    out = reuse_capped_tier_overshoot_reduction_share_eighthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_share_eighthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction_share"], 6)
            for k in (8, 16, 40, 80)] == [0.774957, 0.516638, 0.896984, 0.884028]
    for targets in out["reuse_capped_tier_overshoot_reduction_share_eighthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_reduction_share"] <= 1
                assert abs(cell["overshoot_reduction_share"]
                           + cell["overshoot_remaining_share"] - 1) < 1e-12
    prev = reuse_capped_tier_overshoot_remaining_share_eighthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_share_eighthing"]["0.65"]["512"]
    for k in (8, 16, 40, 80):
        assert abs(cells[str(k)]["overshoot_reduction_share"]
                   + prev_cells[str(k)]["overshoot_remaining_share"] - 1) < 1e-12
