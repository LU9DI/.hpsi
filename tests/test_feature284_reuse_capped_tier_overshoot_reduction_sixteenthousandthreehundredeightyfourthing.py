from benchmarks.feature284 import (
    reuse_capped_tier_overshoot_reduction_sixteenthousandthreehundredeightyfourthing)
from benchmarks.feature283 import (
    reuse_capped_tier_overshoot_remaining_sixteenthousandthreehundredeightyfourthing)


def test_overshoot_reduction_on_cap_sixteenthousandthreehundredeightyfourthing():
    out = reuse_capped_tier_overshoot_reduction_sixteenthousandthreehundredeightyfourthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_sixteenthousandthreehundredeightyfourthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction"], 6)
            for k in (16384, 32768, 81920, 163840)] == [14093.725279, 28197.781308, 70511.671186, 141031.951329]
    for targets in out["reuse_capped_tier_overshoot_reduction_sixteenthousandthreehundredeightyfourthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction"] >= 0
                assert abs(cell["overshoot_reduction"]
                           - (cell["ratio_overshoot"]
                              - cell["sixteenthousandthreehundredeightyfourhed_ratio_overshoot"])) < 1e-9
                assert abs(cell["overshoot_reduction"]
                           + cell["overshoot_remaining"]
                           - cell["ratio_overshoot"]) < 1e-9
    prev = reuse_capped_tier_overshoot_remaining_sixteenthousandthreehundredeightyfourthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_sixteenthousandthreehundredeightyfourthing"]["0.65"]["512"]
    for k in (16384, 32768, 81920, 163840):
        assert abs(cells[str(k)]["overshoot_reduction"]
                   - (cells[str(k)]["ratio_overshoot"] - prev_cells[str(k)]["overshoot_remaining"])) < 1e-9
