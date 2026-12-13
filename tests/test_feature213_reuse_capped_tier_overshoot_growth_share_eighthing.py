from benchmarks.feature213 import (
    reuse_capped_tier_overshoot_growth_share_eighthing)
from benchmarks.feature196 import (
    reuse_capped_tier_overshoot_growth_share_quartering)


def test_overshoot_growth_share_on_cap_eighthing():
    out = reuse_capped_tier_overshoot_growth_share_eighthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_share_eighthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth_share"], 6)
            for k in (8, 16, 40, 80)] == [-0.774957, -0.516638, -0.896984, -0.884028]
    for targets in out["reuse_capped_tier_overshoot_growth_share_eighthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth_share"] <= 0
                assert abs(cell["overshoot_remaining_share"] - 1
                           - cell["overshoot_growth_share"]) < 1e-12
    # Eighthing from cap 16 lands on the quartering endpoint of
    # cap 8: same eighthed/quartered overshoot, both ways.
    prev = reuse_capped_tier_overshoot_growth_share_quartering(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_quartering"]["0.65"]["512"]
    assert abs(cells["16"]["eighthed_ratio_overshoot"]
               - prev_cells["8"]["quartered_ratio_overshoot"]) < 1e-12
