from benchmarks.feature260 import (
    reuse_capped_tier_overshoot_reduction_onethousandtwentyfourthing)
from benchmarks.feature259 import (
    reuse_capped_tier_overshoot_remaining_onethousandtwentyfourthing)


def test_overshoot_reduction_on_cap_onethousandtwentyfourthing():
    out = reuse_capped_tier_overshoot_reduction_onethousandtwentyfourthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_onethousandtwentyfourthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction"], 6)
            for k in (1024, 2048, 5120, 10240)] == [870.365662, 1751.062074, 4394.873102, 8798.355162]
    for targets in out["reuse_capped_tier_overshoot_reduction_onethousandtwentyfourthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction"] >= 0
                assert abs(cell["overshoot_reduction"]
                           - (cell["ratio_overshoot"]
                              - cell["onethousandtwentyfourthed_ratio_overshoot"])) < 1e-9
                assert abs(cell["overshoot_reduction"]
                           + cell["overshoot_growth"]) < 1e-9
    prev = reuse_capped_tier_overshoot_remaining_onethousandtwentyfourthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_onethousandtwentyfourthing"]["0.65"]["512"]
    for k in (1024, 2048, 5120, 10240):
        assert abs(cells[str(k)]["overshoot_reduction"]
                   - (prev_cells[str(k)]["ratio_overshoot"]
                      - prev_cells[str(k)]["overshoot_remaining"])) < 1e-9
