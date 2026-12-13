from benchmarks.feature309 import (
    reuse_capped_tier_overshoot_growth_share_fivehundredtwentyfourthousandtwohundredeightyeightthing)
from benchmarks.feature303 import (
    reuse_capped_tier_overshoot_growth_share_twohundredsixtytwothousandonehundredfortyfourthing)


def test_overshoot_growth_share_on_cap_fivehundredtwentyfourthousandtwohundredeightyeightthing():
    out = reuse_capped_tier_overshoot_growth_share_fivehundredtwentyfourthousandtwohundredeightyeightthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_share_fivehundredtwentyfourthousandtwohundredeightyeightthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth_share"], 6)
            for k in (524288, 1048576, 2621440, 5242880)] == [-0.999998, -0.999998, -0.999999, -0.999998]
    for targets in out["reuse_capped_tier_overshoot_growth_share_fivehundredtwentyfourthousandtwohundredeightyeightthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth_share"] <= 0
                assert abs(cell["overshoot_growth_share"]
                           - (cell["overshoot_remaining_share"] - 1)) < 1e-12
                assert abs(cell["overshoot_growth_share"]
                           - (cell["fivehundredtwentyfourthousandtwohundredeightyeighthed_ratio_overshoot"]
                              / cell["ratio_overshoot"] - 1)) < 1e-12
    prev = reuse_capped_tier_overshoot_growth_share_twohundredsixtytwothousandonehundredfortyfourthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_twohundredsixtytwothousandonehundredfortyfourthing"]["0.65"]["512"]
    for k in (524288, 1048576, 2621440, 5242880):
        assert cells[str(k)]["overshoot_growth_share"] <= \
            prev_cells[str(k // 2)]["overshoot_growth_share"] + 1e-12
