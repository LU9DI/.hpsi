from benchmarks.feature227 import (
    reuse_capped_tier_overshoot_reduction_share_thirtyseconding)
from benchmarks.feature226 import (
    reuse_capped_tier_overshoot_remaining_share_thirtyseconding)


def test_overshoot_reduction_share_on_cap_thirtyseconding():
    out = reuse_capped_tier_overshoot_reduction_share_thirtyseconding(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_share_thirtyseconding"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction_share"], 6)
            for k in (32, 64, 160, 320)] == [0.956158, 0.963926, 0.980583, 0.974434]
    for targets in out["reuse_capped_tier_overshoot_reduction_share_thirtyseconding"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction_share"] >= -1e-12
                assert abs(cell["overshoot_reduction_share"]
                           - (1 - cell["thirtyseconded_ratio_overshoot"]
                              / cell["ratio_overshoot"])) < 1e-12
                assert abs(cell["overshoot_reduction_share"]
                           + cell["overshoot_remaining_share"] - 1) < 1e-12
    prev = reuse_capped_tier_overshoot_remaining_share_thirtyseconding(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_share_thirtyseconding"]["0.65"]["512"]
    for k in (32, 64, 160, 320):
        assert abs(cells[str(k)]["overshoot_reduction_share"]
                   + prev_cells[str(k)]["overshoot_remaining_share"] - 1) < 1e-12
