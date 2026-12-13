from benchmarks.feature183 import reuse_capped_tier_delivered_halving_change
from benchmarks.feature180 import reuse_capped_tier_delivered_change


def test_delivered_never_rises_on_cap_halving():
    out = reuse_capped_tier_delivered_halving_change(835.0, 1.404)
    prev = reuse_capped_tier_delivered_change(835.0, 1.404)
    cells = out["reuse_capped_tier_delivered_halving_change"]["0.65"]["512"]
    assert [cells[str(k)]["delivered_product"] for k in (2, 4, 10, 20)] == [14, 16, 20, 20]
    assert [cells[str(k)]["halved_delivered_product"] for k in (2, 4, 10, 20)] == [13, 14, 15, 20]
    assert [cells[str(k)]["delivered_change"] for k in (2, 4, 10, 20)] == [-1, -2, -5, 0]
    for targets in out["reuse_capped_tier_delivered_halving_change"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["delivered_change"] <= 0
                assert cell["delivered_change_factor"] <= 1
    # Inverse check vs Feature 180 cap doubling from cap 1.
    assert prev["reuse_capped_tier_delivered_change"]["0.65"]["512"]["1"]["delivered_change"] == 1
