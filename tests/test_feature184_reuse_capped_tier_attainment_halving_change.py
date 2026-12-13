from benchmarks.feature184 import reuse_capped_tier_attainment_halving_change
from benchmarks.feature179 import reuse_capped_tier_ratio_attainment_change


def test_attainment_never_falls_on_cap_halving():
    out = reuse_capped_tier_attainment_halving_change(835.0, 1.404)
    prev = reuse_capped_tier_ratio_attainment_change(835.0, 1.404)
    cells = out["reuse_capped_tier_attainment_halving_change"]["0.65"]["512"]
    assert [round(cells[str(k)]["attainment_change"], 4)
            for k in (2, 4, 10, 20)] == [0.0666, 0.1083, 0.2021, 0.0]
    for targets in out["reuse_capped_tier_attainment_halving_change"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["attainment_change"] >= 0
                assert cell["attainment_change_factor"] >= 1
    # Inverse check vs Feature 179 cap doubling from cap 1.
    assert prev["reuse_capped_tier_ratio_attainment_change"]["0.65"]["512"]["1"]["attainment_change"] < 0
