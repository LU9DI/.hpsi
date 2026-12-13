from benchmarks.feature212 import (
    reuse_capped_tier_overshoot_reduction_octupling)
from benchmarks.feature209 import (
    reuse_capped_tier_overshoot_reduction_share_octupling)
from benchmarks.feature211 import (
    reuse_capped_tier_overshoot_remaining_octupling)


def test_overshoot_reduction_on_cap_octupling():
    out = reuse_capped_tier_overshoot_reduction_octupling(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_octupling"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction"], 6)
            for k in (1, 2, 5, 10)] == [-2.582687, -1.721792, -21.522395, -51.653749]
    for targets in out["reuse_capped_tier_overshoot_reduction_octupling"].values():
        for row in targets.values():
            for cell in row.values():
                # Octupling never reduces the overshoot.
                assert cell["overshoot_reduction"] <= 0
                assert abs(cell["overshoot_reduction"]
                           + cell["overshoot_growth"]) < 1e-12
    # Absolute counterpart of Feature 209 share and complement of
    # Feature 211 remaining, both ways.
    share = reuse_capped_tier_overshoot_reduction_share_octupling(835.0, 1.404)
    r = share["reuse_capped_tier_overshoot_reduction_share_octupling"]["0.65"]["512"]
    rem = reuse_capped_tier_overshoot_remaining_octupling(835.0, 1.404)
    m = rem["reuse_capped_tier_overshoot_remaining_octupling"]["0.65"]["512"]
    for k in (1, 2, 5, 10):
        assert abs(cells[str(k)]["overshoot_reduction"]
                   - r[str(k)]["overshoot_reduction_share"]
                   * cells[str(k)]["ratio_overshoot"]) < 1e-9
        assert abs(cells[str(k)]["overshoot_reduction"]
                   + m[str(k)]["overshoot_remaining"]
                   - cells[str(k)]["ratio_overshoot"]) < 1e-12
