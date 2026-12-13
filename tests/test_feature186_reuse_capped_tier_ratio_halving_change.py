from benchmarks.feature186 import reuse_capped_tier_ratio_halving_change
from benchmarks.feature185 import reuse_capped_tier_ratio_gap_halving_change


def test_ratio_never_falls_on_cap_halving():
    out = reuse_capped_tier_ratio_halving_change(835.0, 1.404)
    prev = reuse_capped_tier_ratio_gap_halving_change(835.0, 1.404)
    cells = out["reuse_capped_tier_ratio_halving_change"]["0.65"]["512"]
    assert [round(cells[str(k)]["ratio_change"], 6)
            for k in (2, 4, 10, 20)] == [0.006382, 0.010371,
                                          0.01936, 0.0]
    for targets in out["reuse_capped_tier_ratio_halving_change"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["ratio_change"] >= 0
                assert cell["ratio_change_factor"] >= 1
    # Exact negation of Feature 185 gap change, both ways.
    prev_cells = prev["reuse_capped_tier_ratio_gap_halving_change"]["0.65"]["512"]
    for k in (2, 4, 10, 20):
        assert abs(cells[str(k)]["ratio_change"]
                   + prev_cells[str(k)]["ratio_gap_change"]) < 1e-12
