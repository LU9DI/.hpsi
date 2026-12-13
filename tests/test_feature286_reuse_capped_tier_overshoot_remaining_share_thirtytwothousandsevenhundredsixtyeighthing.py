from benchmarks.feature286 import (
    reuse_capped_tier_overshoot_remaining_share_thirtytwothousandsevenhundredsixtyeighthing)
from benchmarks.feature285 import (
    reuse_capped_tier_overshoot_growth_share_thirtytwothousandsevenhundredsixtyeighthing)


def test_overshoot_remaining_share_on_cap_thirtytwothousandsevenhundredsixtyeighthing():
    out = reuse_capped_tier_overshoot_remaining_share_thirtytwothousandsevenhundredsixtyeighthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_share_thirtytwothousandsevenhundredsixtyeighthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining_share"], 6)
            for k in (32768, 65536, 163840, 327680)] == [2.7e-05, 2.9e-05, 1.8e-05, 2.4e-05]
    for targets in out["reuse_capped_tier_overshoot_remaining_share_thirtytwothousandsevenhundredsixtyeighthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_remaining_share"] <= 1
                assert abs(cell["overshoot_remaining_share"]
                           - (1 + cell["overshoot_growth_share"])) < 1e-12
                assert abs(cell["overshoot_remaining_share"]
                           - cell["thirtytwothousandsevenhundredsixtyeighthed_ratio_overshoot"]
                           / cell["ratio_overshoot"]) < 1e-12
    prev = reuse_capped_tier_overshoot_growth_share_thirtytwothousandsevenhundredsixtyeighthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_thirtytwothousandsevenhundredsixtyeighthing"]["0.65"]["512"]
    for k in (32768, 65536, 163840, 327680):
        assert abs(cells[str(k)]["overshoot_remaining_share"]
                   - (1 + prev_cells[str(k)]["overshoot_growth_share"])) < 1e-12
