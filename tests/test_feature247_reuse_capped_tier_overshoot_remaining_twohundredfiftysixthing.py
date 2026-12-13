from benchmarks.feature247 import (
    reuse_capped_tier_overshoot_remaining_twohundredfiftysixthing)
from benchmarks.feature246 import (
    reuse_capped_tier_overshoot_growth_twohundredfiftysixthing)


def test_overshoot_remaining_on_cap_twohundredfiftysixthing():
    out = reuse_capped_tier_overshoot_remaining_twohundredfiftysixthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_twohundredfiftysixthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining"], 6)
            for k in (256, 512, 1280, 2560)] == [0.749998, 1.610894, 2.47179, 6.776269]
    for targets in out["reuse_capped_tier_overshoot_remaining_twohundredfiftysixthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining"] >= 0
                assert abs(cell["overshoot_remaining"]
                           - cell["twohundredfiftysixed_ratio_overshoot"]) < 1e-12
                assert abs(cell["overshoot_remaining"]
                           - (cell["ratio_overshoot"]
                              + cell["overshoot_growth"])) < 1e-9
    prev = reuse_capped_tier_overshoot_growth_twohundredfiftysixthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_twohundredfiftysixthing"]["0.65"]["512"]
    for k in (256, 512, 1280, 2560):
        assert abs(cells[str(k)]["overshoot_remaining"]
                   - (prev_cells[str(k)]["ratio_overshoot"]
                      + prev_cells[str(k)]["overshoot_growth"])) < 1e-9
