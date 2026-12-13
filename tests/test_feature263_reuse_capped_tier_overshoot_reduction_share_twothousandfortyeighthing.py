from benchmarks.feature263 import (
    reuse_capped_tier_overshoot_reduction_share_twothousandfortyeighthing)
from benchmarks.feature262 import (
    reuse_capped_tier_overshoot_remaining_share_twothousandfortyeighthing)


def test_overshoot_reduction_share_on_cap_twothousandfortyeighthing():
    out = reuse_capped_tier_overshoot_reduction_share_twothousandfortyeighthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_share_twothousandfortyeighthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction_share"], 6)
            for k in (2048, 4096, 10240, 20480)] == [0.999572, 0.999542, 0.999719, 0.999615]
    for targets in out["reuse_capped_tier_overshoot_reduction_share_twothousandfortyeighthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_reduction_share"] <= 1
                assert abs(cell["overshoot_reduction_share"]
                           - (1 - cell["twothousandfortyeightthed_ratio_overshoot"]
                              / cell["ratio_overshoot"])) < 1e-12
    prev = reuse_capped_tier_overshoot_remaining_share_twothousandfortyeighthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_share_twothousandfortyeighthing"]["0.65"]["512"]
    for k in (2048, 4096, 10240, 20480):
        assert abs(cells[str(k)]["overshoot_reduction_share"]
                   - (1 - prev_cells[str(k)]["overshoot_remaining_share"])) < 1e-12
