from benchmarks.feature279 import (
    reuse_capped_tier_overshoot_growth_share_sixteenthousandthreehundredeightyfourthing)
from benchmarks.feature273 import (
    reuse_capped_tier_overshoot_growth_share_eightthousandonehundredninetytwothing)


def test_overshoot_growth_share_on_cap_sixteenthousandthreehundredeightyfourthing():
    out = reuse_capped_tier_overshoot_growth_share_sixteenthousandthreehundredeightyfourthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_share_sixteenthousandthreehundredeightyfourthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth_share"], 6)
            for k in (16384, 32768, 81920, 163840)] == [-0.999947, -0.999943, -0.999965, -0.999952]
    for targets in out["reuse_capped_tier_overshoot_growth_share_sixteenthousandthreehundredeightyfourthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth_share"] <= 0
                assert abs(cell["overshoot_growth_share"]
                           - (cell["overshoot_remaining_share"] - 1)) < 1e-12
                assert abs(cell["overshoot_growth_share"]
                           - (cell["sixteenthousandthreehundredeightyfourhed_ratio_overshoot"]
                              / cell["ratio_overshoot"] - 1)) < 1e-12
    prev = reuse_capped_tier_overshoot_growth_share_eightthousandonehundredninetytwothing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_eightthousandonehundredninetytwothing"]["0.65"]["512"]
    for k in (16384, 32768, 81920, 163840):
        assert cells[str(k)]["overshoot_growth_share"] <= \
            prev_cells[str(k // 2)]["overshoot_growth_share"] + 1e-12
