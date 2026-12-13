from benchmarks.feature214 import (
    reuse_capped_tier_overshoot_remaining_share_eighthing)
from benchmarks.feature213 import (
    reuse_capped_tier_overshoot_growth_share_eighthing)


def test_overshoot_remaining_share_on_cap_eighthing():
    out = reuse_capped_tier_overshoot_remaining_share_eighthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_share_eighthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining_share"], 6)
            for k in (8, 16, 40, 80)] == [0.225043, 0.483362, 0.103016, 0.115972]
    for targets in out["reuse_capped_tier_overshoot_remaining_share_eighthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_remaining_share"] <= 1
                assert abs(cell["overshoot_remaining_share"] - 1
                           - cell["overshoot_growth_share"]) < 1e-12
    prev = reuse_capped_tier_overshoot_growth_share_eighthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_eighthing"]["0.65"]["512"]
    for k in (8, 16, 40, 80):
        assert abs(cells[str(k)]["overshoot_remaining_share"] - 1
                   - prev_cells[str(k)]["overshoot_growth_share"]) < 1e-12
