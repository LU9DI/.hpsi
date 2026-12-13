from benchmarks.feature264 import (
    reuse_capped_tier_overshoot_growth_twothousandfortyeighthing)
from benchmarks.feature263 import (
    reuse_capped_tier_overshoot_reduction_share_twothousandfortyeighthing)


def test_overshoot_growth_on_cap_twothousandfortyeighthing():
    out = reuse_capped_tier_overshoot_growth_twothousandfortyeighthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_twothousandfortyeighthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth"], 6)
            for k in (2048, 4096, 10240, 20480)] == [-1751.92297, -3514.17669, -8802.659641, -17613.92824]
    for targets in out["reuse_capped_tier_overshoot_growth_twothousandfortyeighthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth"] <= 0
                assert abs(cell["overshoot_growth"]
                           - (cell["twothousandfortyeighthed_ratio_overshoot"]
                              - cell["ratio_overshoot"])) < 1e-12
                assert abs(cell["overshoot_growth"]
                           + cell["overshoot_reduction"]) < 1e-12
    prev = reuse_capped_tier_overshoot_reduction_share_twothousandfortyeighthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_reduction_share_twothousandfortyeighthing"]["0.65"]["512"]
    for k in (2048, 4096, 10240, 20480):
        assert abs(cells[str(k)]["overshoot_growth"]
                   + prev_cells[str(k)]["overshoot_reduction"]) < 1e-12
