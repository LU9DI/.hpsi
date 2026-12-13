from benchmarks.feature257 import (
    reuse_capped_tier_overshoot_reduction_share_onethousandtwentyfourthing)
from benchmarks.feature256 import (
    reuse_capped_tier_overshoot_remaining_share_onethousandtwentyfourthing)


def test_overshoot_reduction_share_on_cap_onethousandtwentyfourthing():
    out = reuse_capped_tier_overshoot_reduction_share_onethousandtwentyfourthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_share_onethousandtwentyfourthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction_share"], 6)
            for k in (1024, 2048, 5120, 10240)] == [0.999139, 0.999081, 0.999438, 0.99923]
    for targets in out["reuse_capped_tier_overshoot_reduction_share_onethousandtwentyfourthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_reduction_share"] <= 1
                assert abs(cell["overshoot_reduction_share"]
                           - (1 - cell["onethousandtwentyfourthed_ratio_overshoot"]
                              / cell["ratio_overshoot"])) < 1e-12
    prev = reuse_capped_tier_overshoot_remaining_share_onethousandtwentyfourthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_share_onethousandtwentyfourthing"]["0.65"]["512"]
    for k in (1024, 2048, 5120, 10240):
        assert abs(cells[str(k)]["overshoot_reduction_share"]
                   - (1 - prev_cells[str(k)]["overshoot_remaining_share"])) < 1e-12
