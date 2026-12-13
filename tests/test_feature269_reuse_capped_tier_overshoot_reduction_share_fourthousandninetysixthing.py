from benchmarks.feature269 import (
    reuse_capped_tier_overshoot_reduction_share_fourthousandninetysixthing)
from benchmarks.feature268 import (
    reuse_capped_tier_overshoot_remaining_share_fourthousandninetysixthing)


def test_overshoot_reduction_share_on_cap_fourthousandninetysixthing():
    out = reuse_capped_tier_overshoot_reduction_share_fourthousandninetysixthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_share_fourthousandninetysixthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction_share"], 6)
            for k in (4096, 8192, 20480, 40960)] == [0.999787, 0.999771, 0.99986, 0.999808]
    for targets in out["reuse_capped_tier_overshoot_reduction_share_fourthousandninetysixthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_reduction_share"] <= 1
                assert abs(cell["overshoot_reduction_share"]
                           - (1 - cell["overshoot_remaining_share"])) < 1e-12
                assert abs(cell["overshoot_reduction_share"]
                           - (1 - cell["fourthousandninetysixhed_ratio_overshoot"]
                              / cell["ratio_overshoot"])) < 1e-12
    prev = reuse_capped_tier_overshoot_remaining_share_fourthousandninetysixthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_share_fourthousandninetysixthing"]["0.65"]["512"]
    for k in (4096, 8192, 20480, 40960):
        assert abs(cells[str(k)]["overshoot_reduction_share"]
                   - (1 - prev_cells[str(k)]["overshoot_remaining_share"])) < 1e-12
