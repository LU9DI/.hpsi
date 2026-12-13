from benchmarks.feature293 import (
    reuse_capped_tier_overshoot_reduction_share_sixtyfivethousandfivehundredthirtysixthing)
from benchmarks.feature292 import (
    reuse_capped_tier_overshoot_remaining_share_sixtyfivethousandfivehundredthirtysixthing)


def test_overshoot_reduction_share_on_cap_sixtyfivethousandfivehundredthirtysixthing():
    out = reuse_capped_tier_overshoot_reduction_share_sixtyfivethousandfivehundredthirtysixthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_share_sixtyfivethousandfivehundredthirtysixthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction_share"], 6)
            for k in (65536, 131072, 327680, 655360)] == [0.999987, 0.999986, 0.999991, 0.999988]
    for targets in out["reuse_capped_tier_overshoot_reduction_share_sixtyfivethousandfivehundredthirtysixthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_reduction_share"] <= 1
                assert abs(cell["overshoot_reduction_share"]
                           - (1 - cell["overshoot_remaining_share"])) < 1e-12
                assert abs(cell["overshoot_reduction_share"]
                           - (1 - cell["sixtyfivethousandfivehundredthirtysixhed_ratio_overshoot"]
                              / cell["ratio_overshoot"])) < 1e-12
    prev = reuse_capped_tier_overshoot_remaining_share_sixtyfivethousandfivehundredthirtysixthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_share_sixtyfivethousandfivehundredthirtysixthing"]["0.65"]["512"]
    for k in (65536, 131072, 327680, 655360):
        assert abs(cells[str(k)]["overshoot_reduction_share"]
                   - (1 - prev_cells[str(k)]["overshoot_remaining_share"])) < 1e-12
