from benchmarks.feature208 import (
    reuse_capped_tier_overshoot_remaining_share_octupling)
from benchmarks.feature207 import (
    reuse_capped_tier_overshoot_growth_share_octupling)


def test_overshoot_remaining_share_on_cap_octupling():
    out = reuse_capped_tier_overshoot_remaining_share_octupling(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_share_octupling"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining_share"], 6)
            for k in (1, 2, 5, 10)] == [4.443593, 2.068842, 9.707212, 8.622742]
    for targets in out["reuse_capped_tier_overshoot_remaining_share_octupling"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining_share"] >= 1
                assert abs(cell["overshoot_remaining_share"]
                           - 1 - cell["overshoot_growth_share"]) < 1e-12
    # Complement of Feature 207 growth share, checked both ways.
    growth = reuse_capped_tier_overshoot_growth_share_octupling(835.0, 1.404)
    g = growth["reuse_capped_tier_overshoot_growth_share_octupling"]["0.65"]["512"]
    for k in (1, 2, 5, 10):
        assert abs(cells[str(k)]["overshoot_remaining_share"]
                   - 1 - g[str(k)]["overshoot_growth_share"]) < 1e-12
