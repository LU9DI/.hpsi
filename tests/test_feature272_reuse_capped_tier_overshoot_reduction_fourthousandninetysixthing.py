from benchmarks.feature272 import (
    reuse_capped_tier_overshoot_reduction_fourthousandninetysixthing)
from benchmarks.feature271 import (
    reuse_capped_tier_overshoot_remaining_fourthousandninetysixthing)


def test_overshoot_reduction_on_cap_fourthousandninetysixthing():
    out = reuse_capped_tier_overshoot_reduction_fourthousandninetysixthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_fourthousandninetysixthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction"], 6)
            for k in (4096, 8192, 20480, 40960)] == [3515.037586, 7040.405921, 17618.232719, 35245.074395]
    for targets in out["reuse_capped_tier_overshoot_reduction_fourthousandninetysixthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction"] >= 0
                assert abs(cell["overshoot_reduction"]
                           - (cell["ratio_overshoot"]
                              - cell["fourthousandninetysixhed_ratio_overshoot"])) < 1e-9
                assert abs(cell["overshoot_reduction"]
                           + cell["overshoot_remaining"]
                           - cell["ratio_overshoot"]) < 1e-9
    prev = reuse_capped_tier_overshoot_remaining_fourthousandninetysixthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_fourthousandninetysixthing"]["0.65"]["512"]
    for k in (4096, 8192, 20480, 40960):
        assert abs(cells[str(k)]["overshoot_reduction"]
                   - prev_cells[str(k)]["overshoot_reduction"]) < 1e-12
