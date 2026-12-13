from benchmarks.feature210 import (
    reuse_capped_tier_overshoot_growth_octupling)
from benchmarks.feature207 import (
    reuse_capped_tier_overshoot_growth_share_octupling)


def test_overshoot_growth_on_cap_octupling():
    out = reuse_capped_tier_overshoot_growth_octupling(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_octupling"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth"], 6)
            for k in (1, 2, 5, 10)] == [2.582687, 1.721792, 21.522395, 51.653749]
    for targets in out["reuse_capped_tier_overshoot_growth_octupling"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth"] >= 0
                assert abs(cell["overshoot_growth"]
                           + cell["overshoot_reduction"]) < 1e-12
    # Absolute counterpart of Feature 207 growth share, both ways.
    share = reuse_capped_tier_overshoot_growth_share_octupling(835.0, 1.404)
    r = share["reuse_capped_tier_overshoot_growth_share_octupling"]["0.65"]["512"]
    for k in (1, 2, 5, 10):
        assert abs(cells[str(k)]["overshoot_growth"]
                   - r[str(k)]["overshoot_growth_share"]
                   * cells[str(k)]["ratio_overshoot"]) < 1e-9
