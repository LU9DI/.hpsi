from benchmarks.feature228 import (
    reuse_capped_tier_overshoot_growth_thirtyseconding)
from benchmarks.feature227 import (
    reuse_capped_tier_overshoot_reduction_share_thirtyseconding)


def test_overshoot_growth_on_cap_thirtyseconding():
    out = reuse_capped_tier_overshoot_growth_thirtyseconding(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_thirtyseconding"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth"], 6)
            for k in (32, 64, 160, 320)] == [-16.35702, -43.04479, -124.829892, -258.268743]
    for targets in out["reuse_capped_tier_overshoot_growth_thirtyseconding"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth"] <= 1e-12
                assert abs(cell["overshoot_growth"]
                           - (cell["thirtyseconded_ratio_overshoot"]
                              - cell["ratio_overshoot"])) < 1e-12
    prev = reuse_capped_tier_overshoot_reduction_share_thirtyseconding(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_reduction_share_thirtyseconding"]["0.65"]["512"]
    for k in (32, 64, 160, 320):
        assert abs(cells[str(k)]["overshoot_growth"]
                   + prev_cells[str(k)]["overshoot_reduction_share"]
                   * cells[str(k)]["ratio_overshoot"]) < 1e-9
