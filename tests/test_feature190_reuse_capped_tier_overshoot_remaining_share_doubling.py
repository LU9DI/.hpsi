from benchmarks.feature190 import (
    reuse_capped_tier_overshoot_remaining_share_doubling)
from benchmarks.feature188 import (
    reuse_capped_tier_overshoot_remaining_share_halving)


def test_remaining_share_at_least_one_on_cap_doubling():
    out = reuse_capped_tier_overshoot_remaining_share_doubling(835.0, 1.404)
    prev = reuse_capped_tier_overshoot_remaining_share_halving(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_share_doubling"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining_share"], 6)
            for k in (1, 2, 5, 10)] == [2.147864, 2.068842,
                                         2.741442, 1.0]
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_share_halving"]["0.65"]["512"]
    for targets in out["reuse_capped_tier_overshoot_remaining_share_doubling"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining_share"] >= 1
                assert cell["overshoot_growth_share"] >= 0
    # Inverse of Feature 188, both ways: doubling then halving
    # back returns the original overshoot share.
    for k in (1, 2, 5, 10):
        assert abs(cells[str(k)]["overshoot_remaining_share"]
                   * prev_cells[str(2 * k)]["overshoot_remaining_share"] - 1) < 1e-12
        assert abs(1 / cells[str(k)]["overshoot_remaining_share"]
                   - prev_cells[str(2 * k)]["overshoot_remaining_share"]) < 1e-12
