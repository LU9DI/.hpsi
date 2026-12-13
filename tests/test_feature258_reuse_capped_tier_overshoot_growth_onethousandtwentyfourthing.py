from benchmarks.feature258 import (
    reuse_capped_tier_overshoot_growth_onethousandtwentyfourthing)
from benchmarks.feature257 import (
    reuse_capped_tier_overshoot_reduction_share_onethousandtwentyfourthing)


def test_overshoot_growth_on_cap_onethousandtwentyfourthing():
    out = reuse_capped_tier_overshoot_growth_onethousandtwentyfourthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_onethousandtwentyfourthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth"], 6)
            for k in (1024, 2048, 5120, 10240)] == [-870.365662, -1751.062074, -4394.873102, -8798.355162]
    for targets in out["reuse_capped_tier_overshoot_growth_onethousandtwentyfourthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth"] <= 0
                assert abs(cell["overshoot_growth"]
                           - (cell["onethousandtwentyfourthed_ratio_overshoot"]
                              - cell["ratio_overshoot"])) < 1e-12
                assert abs(cell["overshoot_growth"]
                           + cell["overshoot_reduction"]) < 1e-12
    prev = reuse_capped_tier_overshoot_reduction_share_onethousandtwentyfourthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_reduction_share_onethousandtwentyfourthing"]["0.65"]["512"]
    for k in (1024, 2048, 5120, 10240):
        assert abs(cells[str(k)]["overshoot_growth"]
                   + prev_cells[str(k)]["overshoot_reduction"]) < 1e-12
