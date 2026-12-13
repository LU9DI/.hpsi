from benchmarks.feature232 import (
    reuse_capped_tier_overshoot_remaining_share_sixtyfourthing)
from benchmarks.feature231 import (
    reuse_capped_tier_overshoot_growth_share_sixtyfourthing)
from benchmarks.feature226 import (
    reuse_capped_tier_overshoot_remaining_share_thirtyseconding)


def test_overshoot_remaining_share_on_cap_sixtyfourthing():
    out = reuse_capped_tier_overshoot_remaining_share_sixtyfourthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_share_sixtyfourthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining_share"], 6)
            for k in (64, 128, 320, 640)] == [0.016795, 0.016149, 0.009326, 0.012536]
    for targets in out["reuse_capped_tier_overshoot_remaining_share_sixtyfourthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining_share"] <= 1 + 1e-12
                assert abs(cell["overshoot_remaining_share"]
                           - cell["sixtyfourthed_ratio_overshoot"]
                           / cell["ratio_overshoot"]) < 1e-12
    growth = reuse_capped_tier_overshoot_growth_share_sixtyfourthing(835.0, 1.404)
    gcells = growth["reuse_capped_tier_overshoot_growth_share_sixtyfourthing"]["0.65"]["512"]
    for k in (64, 128, 320, 640):
        assert abs(cells[str(k)]["overshoot_remaining_share"]
                   - (1 + gcells[str(k)]["overshoot_growth_share"])) < 1e-12
    prev = reuse_capped_tier_overshoot_remaining_share_thirtyseconding(835.0, 1.404)
    pcells = prev["reuse_capped_tier_overshoot_remaining_share_thirtyseconding"]["0.65"]["512"]
    for k in (64, 128, 320, 640):
        assert cells[str(k)]["overshoot_remaining_share"] <= \
            pcells[str(k // 2)]["overshoot_remaining_share"] + 1e-12
