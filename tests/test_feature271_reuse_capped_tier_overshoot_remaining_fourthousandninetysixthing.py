from benchmarks.feature271 import (
    reuse_capped_tier_overshoot_remaining_fourthousandninetysixthing)
from benchmarks.feature270 import (
    reuse_capped_tier_overshoot_growth_fourthousandninetysixthing)


def test_overshoot_remaining_on_cap_fourthousandninetysixthing():
    out = reuse_capped_tier_overshoot_remaining_fourthousandninetysixthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_fourthousandninetysixthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining"], 6)
            for k in (4096, 8192, 20480, 40960)] == [0.749998, 1.610894, 2.47179, 6.776269]
    for targets in out["reuse_capped_tier_overshoot_remaining_fourthousandninetysixthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining"] <= cell["ratio_overshoot"]
                assert abs(cell["overshoot_remaining"]
                           - cell["fourthousandninetysixhed_ratio_overshoot"]) < 1e-12
                assert abs(cell["overshoot_remaining"]
                           + cell["overshoot_reduction"]
                           - cell["ratio_overshoot"]) < 1e-9
    prev = reuse_capped_tier_overshoot_growth_fourthousandninetysixthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_fourthousandninetysixthing"]["0.65"]["512"]
    for k in (4096, 8192, 20480, 40960):
        assert abs(cells[str(k)]["overshoot_remaining"]
                   - prev_cells[str(k)]["overshoot_remaining"]) < 1e-12
