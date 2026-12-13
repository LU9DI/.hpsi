from benchmarks.feature189 import (
    reuse_capped_tier_overshoot_reduction_share_halving)
from benchmarks.feature188 import (
    reuse_capped_tier_overshoot_remaining_share_halving)


def test_reduction_share_in_unit_interval_on_cap_halving():
    out = reuse_capped_tier_overshoot_reduction_share_halving(835.0, 1.404)
    prev = reuse_capped_tier_overshoot_remaining_share_halving(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_share_halving"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction_share"], 6)
            for k in (2, 4, 10, 20)] == [0.534421, 0.516638,
                                          0.635229, 0.0]
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_share_halving"]["0.65"]["512"]
    for targets in out["reuse_capped_tier_overshoot_reduction_share_halving"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_reduction_share"] <= 1
    # Cross-check against Feature 188, both ways.
    for k in (2, 4, 10, 20):
        assert abs(cells[str(k)]["overshoot_reduction_share"]
                   + prev_cells[str(k)]["overshoot_remaining_share"] - 1) < 1e-12
        assert abs((1 - cells[str(k)]["overshoot_reduction_share"])
                   - prev_cells[str(k)]["overshoot_remaining_share"]) < 1e-12
