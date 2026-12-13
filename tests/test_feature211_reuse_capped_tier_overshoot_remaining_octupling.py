from benchmarks.feature211 import (
    reuse_capped_tier_overshoot_remaining_octupling)
from benchmarks.feature208 import (
    reuse_capped_tier_overshoot_remaining_share_octupling)


def test_overshoot_remaining_on_cap_octupling():
    out = reuse_capped_tier_overshoot_remaining_octupling(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_octupling"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining"], 6)
            for k in (1, 2, 5, 10)] == [3.332685, 3.332685, 23.994185, 58.430017]
    for targets in out["reuse_capped_tier_overshoot_remaining_octupling"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining"] >= cell["ratio_overshoot"]
                assert abs(cell["overshoot_remaining"] - cell["ratio_overshoot"]
                           - cell["overshoot_growth"]) < 1e-12
    # Absolute counterpart of Feature 208 remaining share, both ways.
    share = reuse_capped_tier_overshoot_remaining_share_octupling(835.0, 1.404)
    r = share["reuse_capped_tier_overshoot_remaining_share_octupling"]["0.65"]["512"]
    for k in (1, 2, 5, 10):
        assert abs(cells[str(k)]["overshoot_remaining"]
                   - r[str(k)]["overshoot_remaining_share"]
                   * cells[str(k)]["ratio_overshoot"]) < 1e-9
