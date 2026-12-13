from benchmarks.feature182 import reuse_capped_tier_whole_tier_halving_change
from benchmarks.feature181 import reuse_capped_tier_whole_tier_change


def test_whole_tier_never_falls_on_cap_halving():
    out = reuse_capped_tier_whole_tier_halving_change(835.0, 1.404)
    prev = reuse_capped_tier_whole_tier_change(835.0, 1.404)
    cells = out["reuse_capped_tier_whole_tier_halving_change"]["0.65"]["512"]
    assert [cells[str(k)]["whole_tier"] for k in (2, 4, 10, 20)] == [7, 4, 2, 1]
    assert [cells[str(k)]["halved_whole_tier"] for k in (2, 4, 10, 20)] == [13, 7, 3, 2]
    assert [cells[str(k)]["whole_tier_change"] for k in (2, 4, 10, 20)] == [6, 3, 1, 1]
    for targets in out["reuse_capped_tier_whole_tier_halving_change"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["whole_tier_change"] >= 0
                assert cell["whole_tier_change_factor"] >= 1
                assert cell["delivered_change"] <= 0
    # Inverse check vs Feature 181 cap doubling from cap 1.
    assert prev["reuse_capped_tier_whole_tier_change"]["0.65"]["512"]["1"]["whole_tier_change"] == -6
