from benchmarks.feature261 import (
    reuse_capped_tier_overshoot_growth_share_twothousandfortyeighthing)
from benchmarks.feature255 import (
    reuse_capped_tier_overshoot_growth_share_onethousandtwentyfourthing)


def test_overshoot_growth_share_on_cap_twothousandfortyeighthing():
    out = reuse_capped_tier_overshoot_growth_share_twothousandfortyeighthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_share_twothousandfortyeighthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth_share"], 6)
            for k in (2048, 4096, 10240, 20480)] == [-0.999572, -0.999542, -0.999719, -0.999615]
    for targets in out["reuse_capped_tier_overshoot_growth_share_twothousandfortyeighthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth_share"] <= 0
                assert abs(cell["overshoot_growth_share"]
                           - (cell["overshoot_remaining_share"] - 1)) < 1e-12
                assert abs(cell["overshoot_growth_share"]
                           - (cell["twothousandfortyeighthed_ratio_overshoot"]
                              / cell["ratio_overshoot"] - 1)) < 1e-12
    prev = reuse_capped_tier_overshoot_growth_share_onethousandtwentyfourthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_onethousandtwentyfourthing"]["0.65"]["512"]
    for k in (2048, 4096, 10240, 20480):
        assert cells[str(k)]["overshoot_growth_share"] <= \
            prev_cells[str(k // 2)]["overshoot_growth_share"] + 1e-12
