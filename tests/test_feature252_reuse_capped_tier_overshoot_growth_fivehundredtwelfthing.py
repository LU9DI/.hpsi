from benchmarks.feature252 import (
    reuse_capped_tier_overshoot_growth_fivehundredtwelfthing)
from benchmarks.feature251 import (
    reuse_capped_tier_overshoot_reduction_share_fivehundredtwelfthing)


def test_overshoot_growth_on_cap_fivehundredtwelfthing():
    out = reuse_capped_tier_overshoot_growth_fivehundredtwelfthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_fivehundredtwelfthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth"], 6)
            for k in (512, 1024, 2560, 5120)] == [-429.587008, -869.504766, -2190.979832, -4390.568623]
    for targets in out["reuse_capped_tier_overshoot_growth_fivehundredtwelfthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth"] <= 0
                assert abs(cell["overshoot_growth"]
                           - (cell["fivehundredtwelfthed_ratio_overshoot"]
                              - cell["ratio_overshoot"])) < 1e-12
                assert abs(cell["overshoot_growth"]
                           + cell["overshoot_reduction"]) < 1e-12
    prev = reuse_capped_tier_overshoot_reduction_share_fivehundredtwelfthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_reduction_share_fivehundredtwelfthing"]["0.65"]["512"]
    for k in (512, 1024, 2560, 5120):
        assert abs(cells[str(k)]["overshoot_growth"]
                   + prev_cells[str(k)]["overshoot_reduction"]) < 1e-12
