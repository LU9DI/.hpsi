from benchmarks.feature255 import (
    reuse_capped_tier_overshoot_growth_share_onethousandtwentyfourthing)
from benchmarks.feature249 import (
    reuse_capped_tier_overshoot_growth_share_fivehundredtwelfthing)


def test_overshoot_growth_share_on_cap_onethousandtwentyfourthing():
    out = reuse_capped_tier_overshoot_growth_share_onethousandtwentyfourthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_share_onethousandtwentyfourthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth_share"], 6)
            for k in (1024, 2048, 5120, 10240)] == [-0.999139, -0.999081, -0.999438, -0.99923]
    for targets in out["reuse_capped_tier_overshoot_growth_share_onethousandtwentyfourthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth_share"] <= 0
                assert abs(cell["overshoot_growth_share"]
                           - (cell["overshoot_remaining_share"] - 1)) < 1e-12
                assert abs(cell["overshoot_growth_share"]
                           - (cell["onethousandtwentyfourthed_ratio_overshoot"]
                              / cell["ratio_overshoot"] - 1)) < 1e-12
    prev = reuse_capped_tier_overshoot_growth_share_fivehundredtwelfthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_fivehundredtwelfthing"]["0.65"]["512"]
    for k in (1024, 2048, 5120, 10240):
        assert cells[str(k)]["overshoot_growth_share"] <= \
            prev_cells[str(k // 2)]["overshoot_growth_share"] + 1e-12
