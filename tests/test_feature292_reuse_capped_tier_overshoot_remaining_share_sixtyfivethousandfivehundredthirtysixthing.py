from benchmarks.feature292 import (
    reuse_capped_tier_overshoot_remaining_share_sixtyfivethousandfivehundredthirtysixthing)
from benchmarks.feature291 import (
    reuse_capped_tier_overshoot_growth_share_sixtyfivethousandfivehundredthirtysixthing)


def test_overshoot_remaining_share_on_cap_sixtyfivethousandfivehundredthirtysixthing():
    out = reuse_capped_tier_overshoot_remaining_share_sixtyfivethousandfivehundredthirtysixthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_share_sixtyfivethousandfivehundredthirtysixthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining_share"], 6)
            for k in (65536, 131072, 327680, 655360)] == [1.3e-05, 1.4e-05, 9e-06, 1.2e-05]
    for targets in out["reuse_capped_tier_overshoot_remaining_share_sixtyfivethousandfivehundredthirtysixthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_remaining_share"] <= 1
                assert abs(cell["overshoot_remaining_share"]
                           - (1 + cell["overshoot_growth_share"])) < 1e-12
                assert abs(cell["overshoot_remaining_share"]
                           - cell["sixtyfivethousandfivehundredthirtysixhed_ratio_overshoot"]
                           / cell["ratio_overshoot"]) < 1e-12
    prev = reuse_capped_tier_overshoot_growth_share_sixtyfivethousandfivehundredthirtysixthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_sixtyfivethousandfivehundredthirtysixthing"]["0.65"]["512"]
    for k in (65536, 131072, 327680, 655360):
        assert abs(cells[str(k)]["overshoot_remaining_share"]
                   - (1 + prev_cells[str(k)]["overshoot_growth_share"])) < 1e-12
