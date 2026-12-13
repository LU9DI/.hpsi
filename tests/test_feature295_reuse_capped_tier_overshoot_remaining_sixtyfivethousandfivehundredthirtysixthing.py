from benchmarks.feature295 import (
    reuse_capped_tier_overshoot_remaining_sixtyfivethousandfivehundredthirtysixthing)
from benchmarks.feature294 import (
    reuse_capped_tier_overshoot_growth_sixtyfivethousandfivehundredthirtysixthing)


def test_overshoot_remaining_on_cap_sixtyfivethousandfivehundredthirtysixthing():
    out = reuse_capped_tier_overshoot_remaining_sixtyfivethousandfivehundredthirtysixthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_sixtyfivethousandfivehundredthirtysixthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining"], 6)
            for k in (65536, 131072, 327680, 655360)] == [0.749998, 1.610894, 2.47179, 6.776269]
    for targets in out["reuse_capped_tier_overshoot_remaining_sixtyfivethousandfivehundredthirtysixthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining"] >= 0
                assert abs(cell["overshoot_remaining"]
                           - cell["sixtyfivethousandfivehundredthirtysixhed_ratio_overshoot"]) < 1e-9
                assert abs(cell["overshoot_remaining"]
                           - cell["overshoot_remaining_share"]
                           * cell["ratio_overshoot"]) < 1e-6
    prev = reuse_capped_tier_overshoot_growth_sixtyfivethousandfivehundredthirtysixthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_sixtyfivethousandfivehundredthirtysixthing"]["0.65"]["512"]
    for k in (65536, 131072, 327680, 655360):
        assert abs(cells[str(k)]["overshoot_remaining"]
                   - prev_cells[str(k)]["overshoot_growth"]
                   - cells[str(k)]["ratio_overshoot"]) < 1e-6
