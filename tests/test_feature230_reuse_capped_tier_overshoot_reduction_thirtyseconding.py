from benchmarks.feature230 import (
    reuse_capped_tier_overshoot_reduction_thirtyseconding)
from benchmarks.feature229 import (
    reuse_capped_tier_overshoot_remaining_thirtyseconding)


def test_overshoot_reduction_on_cap_thirtyseconding():
    out = reuse_capped_tier_overshoot_reduction_thirtyseconding(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_thirtyseconding"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction_abs"], 6)
            for k in (32, 64, 160, 320)] == [16.35702, 43.04479, 124.829892, 258.268743]
    for targets in out["reuse_capped_tier_overshoot_reduction_thirtyseconding"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction_abs"] >= 0
                assert abs(cell["overshoot_reduction_abs"]
                           - cell["overshoot_reduction"]) < 1e-12
                assert abs(cell["overshoot_reduction_abs"]
                           + cell["thirtyseconded_ratio_overshoot"]
                           - cell["ratio_overshoot"]) < 1e-12
    prev = reuse_capped_tier_overshoot_remaining_thirtyseconding(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_thirtyseconding"]["0.65"]["512"]
    for k in (32, 64, 160, 320):
        assert abs(cells[str(k)]["overshoot_reduction_abs"]
                   + prev_cells[str(k)]["overshoot_remaining"]
                   - cells[str(k)]["ratio_overshoot"]) < 1e-9
