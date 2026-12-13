from benchmarks.feature202 import (
    reuse_capped_tier_overshoot_growth_quadrupling)
from benchmarks.feature199 import (
    reuse_capped_tier_overshoot_growth_share_quadrupling)


def test_overshoot_growth_on_cap_quadrupling():
    out = reuse_capped_tier_overshoot_growth_quadrupling(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_quadrupling"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth"], 6)
            for k in (1, 2, 5, 10)] == [2.582687, 1.721792, 4.304479, 17.217916]
    for targets in out["reuse_capped_tier_overshoot_growth_quadrupling"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth"] >= 0
                assert abs(cell["overshoot_growth"]
                           - (cell["quadrupled_ratio_overshoot"]
                              - cell["ratio_overshoot"])) < 1e-12
    # Absolute counterpart of Feature 199, checked both ways:
    # growth == overshoot * growth share.
    prev = reuse_capped_tier_overshoot_growth_share_quadrupling(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_quadrupling"]["0.65"]["512"]
    for k in (1, 2, 5, 10):
        assert abs(cells[str(k)]["overshoot_growth"]
                   - cells[str(k)]["ratio_overshoot"]
                   * prev_cells[str(k)]["overshoot_growth_share"]) < 1e-9
