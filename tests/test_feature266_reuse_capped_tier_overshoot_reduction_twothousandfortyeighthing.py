from benchmarks.feature266 import (
    reuse_capped_tier_overshoot_reduction_twothousandfortyeighthing)
from benchmarks.feature265 import (
    reuse_capped_tier_overshoot_remaining_twothousandfortyeighthing)


def test_overshoot_reduction_on_cap_twothousandfortyeighthing():
    out = reuse_capped_tier_overshoot_reduction_twothousandfortyeighthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_twothousandfortyeighthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction"], 6)
            for k in (2048, 4096, 10240, 20480)] == [1751.92297, 3514.17669, 8802.659641, 17613.92824]
    for targets in out["reuse_capped_tier_overshoot_reduction_twothousandfortyeighthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction"] >= 0
                assert abs(cell["overshoot_reduction"]
                           - (cell["ratio_overshoot"]
                              - cell["twothousandfortyeighthed_ratio_overshoot"])) < 1e-9
                assert abs(cell["overshoot_reduction"]
                           + cell["overshoot_remaining"]
                           - cell["ratio_overshoot"]) < 1e-9
    prev = reuse_capped_tier_overshoot_remaining_twothousandfortyeighthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_twothousandfortyeighthing"]["0.65"]["512"]
    for k in (2048, 4096, 10240, 20480):
        assert abs(cells[str(k)]["overshoot_reduction"]
                   - prev_cells[str(k)]["overshoot_reduction"]) < 1e-12
