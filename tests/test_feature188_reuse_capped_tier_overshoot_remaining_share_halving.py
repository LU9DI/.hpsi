from benchmarks.feature188 import (
    reuse_capped_tier_overshoot_remaining_share_halving)
from benchmarks.feature187 import (
    reuse_capped_tier_decode_encode_ratio_halving_change)


def test_remaining_share_in_unit_interval_on_cap_halving():
    out = reuse_capped_tier_overshoot_remaining_share_halving(835.0, 1.404)
    prev = reuse_capped_tier_decode_encode_ratio_halving_change(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_share_halving"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining_share"], 6)
            for k in (2, 4, 10, 20)] == [0.465579, 0.483362,
                                          0.364771, 1.0]
    for targets in out["reuse_capped_tier_overshoot_remaining_share_halving"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_remaining_share"] <= 1
                assert abs(cell["overshoot_remaining_share"]
                           + cell["overshoot_reduction_share"] - 1) < 1e-12
    # Cross-check against Feature 187 overshoots, both ways.
    prev_cells = prev["reuse_capped_tier_decode_encode_ratio_halving_change"]["0.65"]["512"]
    for k in (2, 4, 10, 20):
        assert abs(cells[str(k)]["ratio_overshoot"]
                   - prev_cells[str(k)]["ratio_overshoot"]) < 1e-12
        assert abs(cells[str(k)]["overshoot_remaining_share"]
                   * prev_cells[str(k)]["ratio_overshoot"]
                   - prev_cells[str(k)]["halved_ratio_overshoot"]) < 1e-12
