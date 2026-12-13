from benchmarks.feature296 import (
    reuse_capped_tier_overshoot_reduction_sixtyfivethousandfivehundredthirtysixthing)
from benchmarks.feature295 import (
    reuse_capped_tier_overshoot_remaining_sixtyfivethousandfivehundredthirtysixthing)


def test_overshoot_reduction_on_cap_sixtyfivethousandfivehundredthirtysixthing():
    out = reuse_capped_tier_overshoot_reduction_sixtyfivethousandfivehundredthirtysixthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_sixtyfivethousandfivehundredthirtysixthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction"], 6)
            for k in (65536, 131072, 327680, 655360)] == [56408.476053, 112827.282855, 282085.425054, 564179.459066]
    for targets in out["reuse_capped_tier_overshoot_reduction_sixtyfivethousandfivehundredthirtysixthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction"] >= 0
                assert abs(cell["overshoot_reduction"]
                           - (cell["ratio_overshoot"]
                              - cell["sixtyfivethousandfivehundredthirtysixhed_ratio_overshoot"])) < 1e-9
                assert abs(cell["overshoot_reduction"]
                           - cell["overshoot_reduction_share"]
                           * cell["ratio_overshoot"]) < 1e-6
    prev = reuse_capped_tier_overshoot_remaining_sixtyfivethousandfivehundredthirtysixthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_sixtyfivethousandfivehundredthirtysixthing"]["0.65"]["512"]
    for k in (65536, 131072, 327680, 655360):
        assert abs(cells[str(k)]["overshoot_reduction"]
                   + prev_cells[str(k)]["overshoot_remaining"]
                   - cells[str(k)]["ratio_overshoot"]) < 1e-6
