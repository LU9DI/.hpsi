from benchmarks.feature207 import (
    reuse_capped_tier_overshoot_growth_share_octupling)
from benchmarks.feature199 import (
    reuse_capped_tier_overshoot_growth_share_quadrupling)
from benchmarks.feature193 import (
    reuse_capped_tier_overshoot_growth_share_doubling)


def test_overshoot_growth_share_on_cap_octupling():
    out = reuse_capped_tier_overshoot_growth_share_octupling(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_share_octupling"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth_share"], 6)
            for k in (1, 2, 5, 10)] == [3.443593, 1.068842, 8.707212, 7.622742]
    for targets in out["reuse_capped_tier_overshoot_growth_share_octupling"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth_share"] >= 0
                assert abs(cell["overshoot_growth_share"]
                           + cell["overshoot_reduction_share"]) < 1e-12
    # Composition of Feature 199 quadrupling then Feature 193
    # doubling, checked both ways: 1 + growth octupling from k
    # equals (1 + growth quadrupling from k) * (1 + growth
    # doubling from 4k).
    step1 = reuse_capped_tier_overshoot_growth_share_quadrupling(835.0, 1.404)
    step2 = reuse_capped_tier_overshoot_growth_share_doubling(
        835.0, 1.404, caps=(4, 8, 20, 40))
    c1 = step1["reuse_capped_tier_overshoot_growth_share_quadrupling"]["0.65"]["512"]
    c2 = step2["reuse_capped_tier_overshoot_growth_share_doubling"]["0.65"]["512"]
    for k in (1, 2, 5, 10):
        assert abs((1 + cells[str(k)]["overshoot_growth_share"])
                   - (1 + c1[str(k)]["overshoot_growth_share"])
                   * (1 + c2[str(4 * k)]["overshoot_growth_share"])) < 1e-9
