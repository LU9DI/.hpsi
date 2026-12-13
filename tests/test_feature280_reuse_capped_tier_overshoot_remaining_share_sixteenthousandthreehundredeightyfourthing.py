from benchmarks.feature280 import (
    reuse_capped_tier_overshoot_remaining_share_sixteenthousandthreehundredeightyfourthing)
from benchmarks.feature279 import (
    reuse_capped_tier_overshoot_growth_share_sixteenthousandthreehundredeightyfourthing)


def test_overshoot_remaining_share_on_cap_sixteenthousandthreehundredeightyfourthing():
    out = reuse_capped_tier_overshoot_remaining_share_sixteenthousandthreehundredeightyfourthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_share_sixteenthousandthreehundredeightyfourthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining_share"], 6)
            for k in (16384, 32768, 81920, 163840)] == [5.3e-05, 5.7e-05, 3.5e-05, 4.8e-05]
    for targets in out["reuse_capped_tier_overshoot_remaining_share_sixteenthousandthreehundredeightyfourthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_remaining_share"] <= 1
                assert abs(cell["overshoot_remaining_share"]
                           - (1 + cell["overshoot_growth_share"])) < 1e-12
                assert abs(cell["overshoot_remaining_share"]
                           - cell["sixteenthousandthreehundredeightyfourhed_ratio_overshoot"]
                           / cell["ratio_overshoot"]) < 1e-12
    prev = reuse_capped_tier_overshoot_growth_share_sixteenthousandthreehundredeightyfourthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_sixteenthousandthreehundredeightyfourthing"]["0.65"]["512"]
    for k in (16384, 32768, 81920, 163840):
        assert abs(cells[str(k)]["overshoot_remaining_share"]
                   - (1 + prev_cells[str(k)]["overshoot_growth_share"])) < 1e-12
