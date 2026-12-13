from benchmarks.feature290 import (
    reuse_capped_tier_overshoot_reduction_thirtytwothousandsevenhundredsixtyeighthing)
from benchmarks.feature289 import (
    reuse_capped_tier_overshoot_remaining_thirtytwothousandsevenhundredsixtyeighthing)


def test_overshoot_reduction_on_cap_thirtytwothousandsevenhundredsixtyeighthing():
    out = reuse_capped_tier_overshoot_reduction_thirtytwothousandsevenhundredsixtyeighthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_thirtytwothousandsevenhundredsixtyeighthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction"], 6)
            for k in (32768, 65536, 163840, 327680)] == [28198.642204, 56407.615157, 141036.255808, 282081.120575]
    for targets in out["reuse_capped_tier_overshoot_reduction_thirtytwothousandsevenhundredsixtyeighthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction"] >= 0
                assert abs(cell["overshoot_reduction"]
                           - (cell["ratio_overshoot"]
                              - cell["thirtytwothousandsevenhundredsixtyeighthed_ratio_overshoot"])) < 1e-9
                assert abs(cell["overshoot_reduction"]
                           - cell["overshoot_reduction_share"]
                           * cell["ratio_overshoot"]) < 1e-6
    prev = reuse_capped_tier_overshoot_remaining_thirtytwothousandsevenhundredsixtyeighthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_thirtytwothousandsevenhundredsixtyeighthing"]["0.65"]["512"]
    for k in (32768, 65536, 163840, 327680):
        assert abs(cells[str(k)]["overshoot_reduction"]
                   + prev_cells[str(k)]["overshoot_remaining"]
                   - cells[str(k)]["ratio_overshoot"]) < 1e-6
