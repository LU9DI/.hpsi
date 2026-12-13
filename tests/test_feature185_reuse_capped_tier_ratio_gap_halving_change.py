from benchmarks.feature185 import reuse_capped_tier_ratio_gap_halving_change
from benchmarks.feature184 import reuse_capped_tier_attainment_halving_change


def test_ratio_gap_never_grows_on_cap_halving():
    out = reuse_capped_tier_ratio_gap_halving_change(835.0, 1.404)
    prev = reuse_capped_tier_attainment_halving_change(835.0, 1.404)
    cells = out["reuse_capped_tier_ratio_gap_halving_change"]["0.65"]["512"]
    assert [round(cells[str(k)]["ratio_gap_change"], 6)
            for k in (2, 4, 10, 20)] == [-0.006382, -0.010371,
                                          -0.01936, 0.0]
    for targets in out["reuse_capped_tier_ratio_gap_halving_change"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["ratio_gap_change"] <= 0
                assert cell["ratio_gap_change_factor"] <= 1
                assert cell["halved_ratio_gap"] >= 0
    # Complement check vs Feature 184 attainment at cap 2.
    cell = cells["2"]
    prev_cell = prev["reuse_capped_tier_attainment_halving_change"]["0.65"]["512"]["2"]
    assert abs(cell["halved_ratio_gap"] / cell["ratio_ceiling"]
               + prev_cell["halved_ratio_ceiling_attainment"] - 1) < 1e-12
