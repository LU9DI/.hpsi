from benchmarks.feature246 import (
    reuse_capped_tier_overshoot_growth_twohundredfiftysixthing)
from benchmarks.feature245 import (
    reuse_capped_tier_overshoot_reduction_share_twohundredfiftysixthing)


def test_overshoot_growth_on_cap_twohundredfiftysixthing():
    out = reuse_capped_tier_overshoot_growth_twohundredfiftysixthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_twohundredfiftysixthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth"], 6)
            for k in (256, 512, 1280, 2560)] == [-209.197681, -428.726113, -1089.033198, -2186.675353]
    for targets in out["reuse_capped_tier_overshoot_growth_twohundredfiftysixthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth"] <= 0
                assert abs(cell["overshoot_growth"]
                           - (cell["twohundredfiftysixed_ratio_overshoot"]
                              - cell["ratio_overshoot"])) < 1e-12
                assert abs(cell["overshoot_growth"]
                           + cell["overshoot_reduction"]) < 1e-12
    prev = reuse_capped_tier_overshoot_reduction_share_twohundredfiftysixthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_reduction_share_twohundredfiftysixthing"]["0.65"]["512"]
    for k in (256, 512, 1280, 2560):
        assert abs(cells[str(k)]["overshoot_growth"]
                   + prev_cells[str(k)]["overshoot_reduction"]) < 1e-12
