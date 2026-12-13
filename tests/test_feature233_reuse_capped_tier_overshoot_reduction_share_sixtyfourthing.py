from benchmarks.feature233 import (
    reuse_capped_tier_overshoot_reduction_share_sixtyfourthing)
from benchmarks.feature232 import (
    reuse_capped_tier_overshoot_remaining_share_sixtyfourthing)
from benchmarks.feature227 import (
    reuse_capped_tier_overshoot_reduction_share_thirtyseconding)


def test_overshoot_reduction_share_on_cap_sixtyfourthing():
    out = reuse_capped_tier_overshoot_reduction_share_sixtyfourthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_share_sixtyfourthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction_share"], 6)
            for k in (64, 128, 320, 640)] == [0.983205, 0.983851, 0.990674, 0.987464]
    for targets in out["reuse_capped_tier_overshoot_reduction_share_sixtyfourthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction_share"] >= -1e-12
                assert abs(cell["overshoot_reduction_share"]
                           - (1 - cell["sixtyfourthed_ratio_overshoot"]
                              / cell["ratio_overshoot"])) < 1e-12
                assert abs(cell["overshoot_reduction_share"]
                           + cell["overshoot_remaining_share"] - 1) < 1e-12
    prev = reuse_capped_tier_overshoot_remaining_share_sixtyfourthing(835.0, 1.404)
    pcells = prev["reuse_capped_tier_overshoot_remaining_share_sixtyfourthing"]["0.65"]["512"]
    for k in (64, 128, 320, 640):
        assert abs(cells[str(k)]["overshoot_reduction_share"]
                   + pcells[str(k)]["overshoot_remaining_share"] - 1) < 1e-12
    prev2 = reuse_capped_tier_overshoot_reduction_share_thirtyseconding(835.0, 1.404)
    p2 = prev2["reuse_capped_tier_overshoot_reduction_share_thirtyseconding"]["0.65"]["512"]
    for k in (64, 128, 320, 640):
        assert cells[str(k)]["overshoot_reduction_share"] >= \
            p2[str(k // 2)]["overshoot_reduction_share"] - 1e-12
