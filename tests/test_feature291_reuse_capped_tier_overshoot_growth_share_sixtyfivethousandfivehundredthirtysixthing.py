from benchmarks.feature291 import (
    reuse_capped_tier_overshoot_growth_share_sixtyfivethousandfivehundredthirtysixthing)
from benchmarks.feature285 import (
    reuse_capped_tier_overshoot_growth_share_thirtytwothousandsevenhundredsixtyeighthing)


def test_overshoot_growth_share_on_cap_sixtyfivethousandfivehundredthirtysixthing():
    out = reuse_capped_tier_overshoot_growth_share_sixtyfivethousandfivehundredthirtysixthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_share_sixtyfivethousandfivehundredthirtysixthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth_share"], 6)
            for k in (65536, 131072, 327680, 655360)] == [-0.999987, -0.999986, -0.999991, -0.999988]
    for targets in out["reuse_capped_tier_overshoot_growth_share_sixtyfivethousandfivehundredthirtysixthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth_share"] <= 0
                assert abs(cell["overshoot_growth_share"]
                           - (cell["overshoot_remaining_share"] - 1)) < 1e-12
                assert abs(cell["overshoot_growth_share"]
                           - (cell["sixtyfivethousandfivehundredthirtysixhed_ratio_overshoot"]
                              / cell["ratio_overshoot"] - 1)) < 1e-12
    prev = reuse_capped_tier_overshoot_growth_share_thirtytwothousandsevenhundredsixtyeighthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_thirtytwothousandsevenhundredsixtyeighthing"]["0.65"]["512"]
    for k in (65536, 131072, 327680, 655360):
        assert cells[str(k)]["overshoot_growth_share"] <= \
            prev_cells[str(k // 2)]["overshoot_growth_share"] + 1e-12
