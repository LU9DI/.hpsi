from benchmarks.feature288 import (
    reuse_capped_tier_overshoot_growth_thirtytwothousandsevenhundredsixtyeighthing)
from benchmarks.feature287 import (
    reuse_capped_tier_overshoot_reduction_share_thirtytwothousandsevenhundredsixtyeighthing)


def test_overshoot_growth_on_cap_thirtytwothousandsevenhundredsixtyeighthing():
    out = reuse_capped_tier_overshoot_growth_thirtytwothousandsevenhundredsixtyeighthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_thirtytwothousandsevenhundredsixtyeighthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth"], 6)
            for k in (32768, 65536, 163840, 327680)] == [-28198.642204, -56407.615157, -141036.255808, -282081.120575]
    for targets in out["reuse_capped_tier_overshoot_growth_thirtytwothousandsevenhundredsixtyeighthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth"] <= 0
                assert abs(cell["overshoot_growth"]
                           - (cell["thirtytwothousandsevenhundredsixtyeighthed_ratio_overshoot"]
                              - cell["ratio_overshoot"])) < 1e-9
                assert abs(cell["overshoot_growth"]
                           + cell["overshoot_reduction"]) < 1e-9
    prev = reuse_capped_tier_overshoot_reduction_share_thirtytwothousandsevenhundredsixtyeighthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_reduction_share_thirtytwothousandsevenhundredsixtyeighthing"]["0.65"]["512"]
    for k in (32768, 65536, 163840, 327680):
        assert abs(cells[str(k)]["overshoot_growth"]
                   + prev_cells[str(k)]["overshoot_reduction_share"]
                   * cells[str(k)]["ratio_overshoot"]) < 1e-6
