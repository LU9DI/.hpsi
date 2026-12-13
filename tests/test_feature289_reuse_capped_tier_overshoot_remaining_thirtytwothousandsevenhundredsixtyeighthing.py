from benchmarks.feature289 import (
    reuse_capped_tier_overshoot_remaining_thirtytwothousandsevenhundredsixtyeighthing)
from benchmarks.feature288 import (
    reuse_capped_tier_overshoot_growth_thirtytwothousandsevenhundredsixtyeighthing)


def test_overshoot_remaining_on_cap_thirtytwothousandsevenhundredsixtyeighthing():
    out = reuse_capped_tier_overshoot_remaining_thirtytwothousandsevenhundredsixtyeighthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_thirtytwothousandsevenhundredsixtyeighthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining"], 6)
            for k in (32768, 65536, 163840, 327680)] == [0.749998, 1.610894, 2.47179, 6.776269]
    for targets in out["reuse_capped_tier_overshoot_remaining_thirtytwothousandsevenhundredsixtyeighthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining"] >= 0
                assert abs(cell["overshoot_remaining"]
                           - cell["thirtytwothousandsevenhundredsixtyeighthed_ratio_overshoot"]) < 1e-9
                assert abs(cell["overshoot_remaining"]
                           - cell["overshoot_remaining_share"]
                           * cell["ratio_overshoot"]) < 1e-6
    prev = reuse_capped_tier_overshoot_growth_thirtytwothousandsevenhundredsixtyeighthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_thirtytwothousandsevenhundredsixtyeighthing"]["0.65"]["512"]
    for k in (32768, 65536, 163840, 327680):
        assert abs(cells[str(k)]["overshoot_remaining"]
                   - prev_cells[str(k)]["overshoot_growth"]
                   - cells[str(k)]["ratio_overshoot"]) < 1e-6
