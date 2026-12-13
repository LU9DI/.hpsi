from benchmarks.feature209 import (
    reuse_capped_tier_overshoot_reduction_share_octupling)
from benchmarks.feature208 import (
    reuse_capped_tier_overshoot_remaining_share_octupling)


def test_overshoot_reduction_share_on_cap_octupling():
    out = reuse_capped_tier_overshoot_reduction_share_octupling(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_share_octupling"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction_share"], 6)
            for k in (1, 2, 5, 10)] == [-3.443593, -1.068842, -8.707212, -7.622742]
    for targets in out["reuse_capped_tier_overshoot_reduction_share_octupling"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction_share"] <= 0
                assert abs(cell["overshoot_reduction_share"]
                           + cell["overshoot_growth_share"]) < 1e-12
    # Complement of Feature 208 remaining share, checked both ways.
    remaining = reuse_capped_tier_overshoot_remaining_share_octupling(835.0, 1.404)
    r = remaining["reuse_capped_tier_overshoot_remaining_share_octupling"]["0.65"]["512"]
    for k in (1, 2, 5, 10):
        assert abs(cells[str(k)]["overshoot_reduction_share"]
                   + r[str(k)]["overshoot_remaining_share"] - 1) < 1e-12
