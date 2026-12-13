from benchmarks.feature229 import (
    reuse_capped_tier_overshoot_remaining_thirtyseconding)
from benchmarks.feature227 import (
    reuse_capped_tier_overshoot_reduction_share_thirtyseconding)


def test_overshoot_remaining_on_cap_thirtyseconding():
    out = reuse_capped_tier_overshoot_remaining_thirtyseconding(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_thirtyseconding"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining"], 6)
            for k in (32, 64, 160, 320)] == [0.749998, 1.610894, 2.47179, 6.776269]
    for targets in out["reuse_capped_tier_overshoot_remaining_thirtyseconding"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining"] >= 0
                assert abs(cell["overshoot_remaining"]
                           - cell["thirtyseconded_ratio_overshoot"]) < 1e-12
                assert abs(cell["overshoot_remaining"] + cell["overshoot_reduction"]
                           - cell["ratio_overshoot"]) < 1e-12
    prev = reuse_capped_tier_overshoot_reduction_share_thirtyseconding(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_reduction_share_thirtyseconding"]["0.65"]["512"]
    for k in (32, 64, 160, 320):
        assert abs(cells[str(k)]["overshoot_remaining"]
                   - (1 - prev_cells[str(k)]["overshoot_reduction_share"])
                   * cells[str(k)]["ratio_overshoot"]) < 1e-9
