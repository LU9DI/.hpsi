from benchmarks.feature248 import (
    reuse_capped_tier_overshoot_reduction_twohundredfiftysixthing)
from benchmarks.feature247 import (
    reuse_capped_tier_overshoot_remaining_twohundredfiftysixthing)


def test_overshoot_reduction_on_cap_twohundredfiftysixthing():
    out = reuse_capped_tier_overshoot_reduction_twohundredfiftysixthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_twohundredfiftysixthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction"], 6)
            for k in (256, 512, 1280, 2560)] == [209.197681, 428.726113, 1089.033198, 2186.675353]
    for targets in out["reuse_capped_tier_overshoot_reduction_twohundredfiftysixthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction"] >= 0
                assert abs(cell["overshoot_reduction"]
                           - (cell["ratio_overshoot"]
                              - cell["twohundredfiftysixed_ratio_overshoot"])) < 1e-9
                assert abs(cell["overshoot_reduction"]
                           + cell["overshoot_growth"]) < 1e-9
    prev = reuse_capped_tier_overshoot_remaining_twohundredfiftysixthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_twohundredfiftysixthing"]["0.65"]["512"]
    for k in (256, 512, 1280, 2560):
        assert abs(cells[str(k)]["overshoot_reduction"]
                   - (prev_cells[str(k)]["ratio_overshoot"]
                      - prev_cells[str(k)]["overshoot_remaining"])) < 1e-9
