from benchmarks.feature234 import (
    reuse_capped_tier_overshoot_growth_sixtyfourthing)
from benchmarks.feature233 import (
    reuse_capped_tier_overshoot_reduction_share_sixtyfourthing)
from benchmarks.feature228 import (
    reuse_capped_tier_overshoot_growth_thirtyseconding)


def test_overshoot_growth_on_cap_sixtyfourthing():
    out = reuse_capped_tier_overshoot_growth_sixtyfourthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_sixtyfourthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth"], 6)
            for k in (64, 128, 320, 640)] == [-43.905686, -98.142122, -262.573222, -533.755401]
    for targets in out["reuse_capped_tier_overshoot_growth_sixtyfourthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth"] <= 1e-12
                assert abs(cell["overshoot_growth"]
                           - (cell["sixtyfourthed_ratio_overshoot"]
                              - cell["ratio_overshoot"])) < 1e-12
                assert abs(cell["overshoot_growth"]
                           + cell["overshoot_reduction_share"]
                           * cell["ratio_overshoot"]) < 1e-9
    prev = reuse_capped_tier_overshoot_reduction_share_sixtyfourthing(835.0, 1.404)
    pcells = prev["reuse_capped_tier_overshoot_reduction_share_sixtyfourthing"]["0.65"]["512"]
    for k in (64, 128, 320, 640):
        assert abs(cells[str(k)]["overshoot_growth"]
                   + pcells[str(k)]["overshoot_reduction_share"]
                   * pcells[str(k)]["ratio_overshoot"]) < 1e-9
    prev2 = reuse_capped_tier_overshoot_growth_thirtyseconding(835.0, 1.404)
    p2 = prev2["reuse_capped_tier_overshoot_growth_thirtyseconding"]["0.65"]["512"]
    for k in (64, 128, 320, 640):
        assert cells[str(k)]["overshoot_growth"] <= \
            p2[str(k // 2)]["overshoot_growth"] + 1e-12
