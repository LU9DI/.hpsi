from benchmarks.feature187 import (
    reuse_capped_tier_decode_encode_ratio_halving_change)
from benchmarks.feature186 import reuse_capped_tier_ratio_halving_change


def test_ratio_never_rises_on_cap_halving():
    out = reuse_capped_tier_decode_encode_ratio_halving_change(835.0, 1.404)
    prev = reuse_capped_tier_ratio_halving_change(835.0, 1.404)
    cells = out["reuse_capped_tier_decode_encode_ratio_halving_change"]["0.65"]["512"]
    assert [round(cells[str(k)]["ratio_change"], 6)
            for k in (2, 4, 10, 20)] == [-0.860896, -1.721792,
                                          -4.304479, 0.0]
    for targets in out["reuse_capped_tier_decode_encode_ratio_halving_change"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["ratio_change"] <= 0
                assert cell["ratio_change_factor"] <= 1
                assert cell["halved_ratio_overshoot"] >= 0
    # Exact inverse of Feature 186 ratio, both ways.
    prev_cells = prev["reuse_capped_tier_ratio_halving_change"]["0.65"]["512"]
    for k in (2, 4, 10, 20):
        assert abs(cells[str(k)]["decode_encode_share_ratio"]
                   * prev_cells[str(k)]["encode_decode_share_ratio"] - 1) < 1e-12
        assert abs(cells[str(k)]["halved_decode_encode_share_ratio"]
                   * prev_cells[str(k)]["halved_encode_decode_share_ratio"] - 1) < 1e-12
