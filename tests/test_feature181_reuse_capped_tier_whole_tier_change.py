from benchmarks.feature181 import reuse_capped_tier_whole_tier_change
from benchmarks.feature180 import reuse_capped_tier_delivered_change


def test_whole_tier_never_rises_on_cap_doubling():
    out = reuse_capped_tier_whole_tier_change(835.0, 1.404)
    prev = reuse_capped_tier_delivered_change(835.0, 1.404)
    cells = out["reuse_capped_tier_whole_tier_change"]["0.65"]["512"]
    assert [cells[str(k)]["whole_tier"] for k in (1, 2, 5, 10)] == [13, 7, 3, 2]
    assert [cells[str(k)]["doubled_whole_tier"] for k in (1, 2, 5, 10)] == [7, 4, 2, 1]
    assert [cells[str(k)]["whole_tier_change"] for k in (1, 2, 5, 10)] == [-6, -3, -1, -1]
    for targets in out["reuse_capped_tier_whole_tier_change"].values():
        for row in targets.values():
            for k, cell in row.items():
                assert cell["whole_tier_change"] <= 0
                assert 0 < cell["whole_tier_change_factor"] <= 1
                # Inverse check vs Feature 180 delivered change.
                assert cell["delivered_change"] >= 0
    assert prev["reuse_capped_tier_delivered_change"]["0.65"]["512"]["1"]["delivered_change"] == 1
