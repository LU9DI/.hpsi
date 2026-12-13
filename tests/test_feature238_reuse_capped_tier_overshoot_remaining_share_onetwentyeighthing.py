from benchmarks.feature238 import (
    reuse_capped_tier_overshoot_remaining_share_onetwentyeighthing)
from benchmarks.feature237 import (
    reuse_capped_tier_overshoot_growth_share_onetwentyeighthing)


def test_overshoot_remaining_share_on_cap_onetwentyeighthing():
    out = reuse_capped_tier_overshoot_remaining_share_onetwentyeighthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_share_onetwentyeighthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining_share"], 6)
            for k in (128, 256, 640, 1280)] == [0.007519, 0.007673, 0.004573, 0.006208]
    for targets in out["reuse_capped_tier_overshoot_remaining_share_onetwentyeighthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_remaining_share"] <= 1
                assert abs(cell["overshoot_remaining_share"]
                           - (cell["overshoot_growth_share"] + 1)) < 1e-12
                assert abs(cell["overshoot_remaining_share"]
                           - cell["onetwentyeighthed_ratio_overshoot"]
                           / cell["ratio_overshoot"]) < 1e-12
    prev = reuse_capped_tier_overshoot_growth_share_onetwentyeighthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_onetwentyeighthing"]["0.65"]["512"]
    for k in (128, 256, 640, 1280):
        assert abs(cells[str(k)]["overshoot_remaining_share"]
                   - (prev_cells[str(k)]["overshoot_growth_share"] + 1)) < 1e-12
