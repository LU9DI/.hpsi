from benchmarks.feature226 import (
    reuse_capped_tier_overshoot_remaining_share_thirtyseconding)
from benchmarks.feature225 import (
    reuse_capped_tier_overshoot_growth_share_thirtyseconding)
from benchmarks.feature220 import (
    reuse_capped_tier_overshoot_remaining_share_sixteenthing)


def test_overshoot_remaining_share_on_cap_thirtyseconding():
    out = reuse_capped_tier_overshoot_remaining_share_thirtyseconding(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_share_thirtyseconding"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining_share"], 6)
            for k in (32, 64, 160, 320)] == [0.043842, 0.036074, 0.019417, 0.025566]
    for targets in out["reuse_capped_tier_overshoot_remaining_share_thirtyseconding"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining_share"] <= 1 + 1e-12
                assert abs(cell["overshoot_remaining_share"]
                           - cell["thirtyseconded_ratio_overshoot"]
                           / cell["ratio_overshoot"]) < 1e-12
    growth = reuse_capped_tier_overshoot_growth_share_thirtyseconding(835.0, 1.404)
    gcells = growth["reuse_capped_tier_overshoot_growth_share_thirtyseconding"]["0.65"]["512"]
    for k in (32, 64, 160, 320):
        assert abs(cells[str(k)]["overshoot_remaining_share"]
                   - (1 + gcells[str(k)]["overshoot_growth_share"])) < 1e-12
    prev = reuse_capped_tier_overshoot_remaining_share_sixteenthing(835.0, 1.404)
    assert abs(cells["32"]["thirtyseconded_ratio_overshoot"] - prev["reuse_capped_tier_overshoot_remaining_share_sixteenthing"]["0.65"]["512"]["16"]["sixteenthed_ratio_overshoot"]) < 1e-12
