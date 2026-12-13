from benchmarks.feature281 import (
    reuse_capped_tier_overshoot_reduction_share_sixteenthousandthreehundredeightyfourthing)
from benchmarks.feature280 import (
    reuse_capped_tier_overshoot_remaining_share_sixteenthousandthreehundredeightyfourthing)


def test_overshoot_reduction_share_on_cap_sixteenthousandthreehundredeightyfourthing():
    out = reuse_capped_tier_overshoot_reduction_share_sixteenthousandthreehundredeightyfourthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_share_sixteenthousandthreehundredeightyfourthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction_share"], 6)
            for k in (16384, 32768, 81920, 163840)] == [0.999947, 0.999943, 0.999965, 0.999952]
    for targets in out["reuse_capped_tier_overshoot_reduction_share_sixteenthousandthreehundredeightyfourthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_reduction_share"] <= 1
                assert abs(cell["overshoot_reduction_share"]
                           - (1 - cell["overshoot_remaining_share"])) < 1e-12
                assert abs(cell["overshoot_reduction_share"]
                           - (1 - cell["sixteenthousandthreehundredeightyfourhed_ratio_overshoot"]
                              / cell["ratio_overshoot"])) < 1e-12
    prev = reuse_capped_tier_overshoot_remaining_share_sixteenthousandthreehundredeightyfourthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_share_sixteenthousandthreehundredeightyfourthing"]["0.65"]["512"]
    for k in (16384, 32768, 81920, 163840):
        assert abs(cells[str(k)]["overshoot_reduction_share"]
                   - (1 - prev_cells[str(k)]["overshoot_remaining_share"])) < 1e-12
