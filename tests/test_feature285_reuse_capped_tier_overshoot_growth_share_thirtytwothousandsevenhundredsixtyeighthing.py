from benchmarks.feature285 import (
    reuse_capped_tier_overshoot_growth_share_thirtytwothousandsevenhundredsixtyeighthing)
from benchmarks.feature279 import (
    reuse_capped_tier_overshoot_growth_share_sixteenthousandthreehundredeightyfourthing)


def test_overshoot_growth_share_on_cap_thirtytwothousandsevenhundredsixtyeighthing():
    out = reuse_capped_tier_overshoot_growth_share_thirtytwothousandsevenhundredsixtyeighthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_share_thirtytwothousandsevenhundredsixtyeighthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth_share"], 6)
            for k in (32768, 65536, 163840, 327680)] == [-0.999973, -0.999971, -0.999982, -0.999976]
    for targets in out["reuse_capped_tier_overshoot_growth_share_thirtytwothousandsevenhundredsixtyeighthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth_share"] <= 0
                assert abs(cell["overshoot_growth_share"]
                           - (cell["overshoot_remaining_share"] - 1)) < 1e-12
                assert abs(cell["overshoot_growth_share"]
                           - (cell["thirtytwothousandsevenhundredsixtyeighthed_ratio_overshoot"]
                              / cell["ratio_overshoot"] - 1)) < 1e-12
    prev = reuse_capped_tier_overshoot_growth_share_sixteenthousandthreehundredeightyfourthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_sixteenthousandthreehundredeightyfourthing"]["0.65"]["512"]
    for k in (32768, 65536, 163840, 327680):
        assert cells[str(k)]["overshoot_growth_share"] <= \
            prev_cells[str(k // 2)]["overshoot_growth_share"] + 1e-12
