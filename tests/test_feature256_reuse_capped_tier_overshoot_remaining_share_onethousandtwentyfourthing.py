from benchmarks.feature256 import (
    reuse_capped_tier_overshoot_remaining_share_onethousandtwentyfourthing)
from benchmarks.feature255 import (
    reuse_capped_tier_overshoot_growth_share_onethousandtwentyfourthing)


def test_overshoot_remaining_share_on_cap_onethousandtwentyfourthing():
    out = reuse_capped_tier_overshoot_remaining_share_onethousandtwentyfourthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_share_onethousandtwentyfourthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining_share"], 6)
            for k in (1024, 2048, 5120, 10240)] == [0.000861, 0.000919, 0.000562, 0.00077]
    for targets in out["reuse_capped_tier_overshoot_remaining_share_onethousandtwentyfourthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_remaining_share"] <= 1
                assert abs(cell["overshoot_remaining_share"]
                           - (1 + cell["overshoot_growth_share"])) < 1e-12
                assert abs(cell["overshoot_remaining_share"]
                           - cell["onethousandtwentyfourthed_ratio_overshoot"]
                           / cell["ratio_overshoot"]) < 1e-12
    prev = reuse_capped_tier_overshoot_growth_share_onethousandtwentyfourthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_onethousandtwentyfourthing"]["0.65"]["512"]
    for k in (1024, 2048, 5120, 10240):
        assert abs(cells[str(k)]["overshoot_remaining_share"]
                   - (1 + prev_cells[str(k)]["overshoot_growth_share"])) < 1e-12
