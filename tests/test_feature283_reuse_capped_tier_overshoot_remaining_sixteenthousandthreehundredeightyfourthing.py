from benchmarks.feature283 import (
    reuse_capped_tier_overshoot_remaining_sixteenthousandthreehundredeightyfourthing)
from benchmarks.feature282 import (
    reuse_capped_tier_overshoot_growth_sixteenthousandthreehundredeightyfourthing)


def test_overshoot_remaining_on_cap_sixteenthousandthreehundredeightyfourthing():
    out = reuse_capped_tier_overshoot_remaining_sixteenthousandthreehundredeightyfourthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_sixteenthousandthreehundredeightyfourthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining"], 6)
            for k in (16384, 32768, 81920, 163840)] == [0.749998, 1.610894, 2.47179, 6.776269]
    for targets in out["reuse_capped_tier_overshoot_remaining_sixteenthousandthreehundredeightyfourthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining"] <= cell["ratio_overshoot"]
                assert abs(cell["overshoot_remaining"]
                           - cell["sixteenthousandthreehundredeightyfourhed_ratio_overshoot"]) < 1e-12
                assert abs(cell["overshoot_remaining"]
                           + cell["overshoot_reduction"]
                           - cell["ratio_overshoot"]) < 1e-9
    prev = reuse_capped_tier_overshoot_growth_sixteenthousandthreehundredeightyfourthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_sixteenthousandthreehundredeightyfourthing"]["0.65"]["512"]
    for k in (16384, 32768, 81920, 163840):
        assert abs(cells[str(k)]["overshoot_remaining"]
                   - (cells[str(k)]["ratio_overshoot"] + prev_cells[str(k)]["overshoot_growth"])) < 1e-9
