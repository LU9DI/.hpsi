from benchmarks.feature262 import (
    reuse_capped_tier_overshoot_remaining_share_twothousandfortyeighthing)
from benchmarks.feature256 import (
    reuse_capped_tier_overshoot_remaining_share_onethousandtwentyfourthing)


def test_overshoot_remaining_share_on_cap_twothousandfortyeighthing():
    out = reuse_capped_tier_overshoot_remaining_share_twothousandfortyeighthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_share_twothousandfortyeighthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining_share"], 6)
            for k in (2048, 4096, 10240, 20480)] == [0.000428, 0.000458, 0.000281, 0.000385]
    for targets in out["reuse_capped_tier_overshoot_remaining_share_twothousandfortyeighthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_remaining_share"] <= 1
                assert abs(cell["overshoot_remaining_share"]
                           - (cell["overshoot_growth_share"] + 1)) < 1e-12
                assert abs(cell["overshoot_remaining_share"]
                           - cell["twothousandfortyeighthed_ratio_overshoot"]
                           / cell["ratio_overshoot"]) < 1e-12
    prev = reuse_capped_tier_overshoot_remaining_share_onethousandtwentyfourthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_share_onethousandtwentyfourthing"]["0.65"]["512"]
    for k in (2048, 4096, 10240, 20480):
        assert cells[str(k)]["overshoot_remaining_share"] <= \
            prev_cells[str(k // 2)]["overshoot_remaining_share"] + 1e-12
