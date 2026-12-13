from benchmarks.feature244 import (
    reuse_capped_tier_overshoot_remaining_share_twohundredfiftysixthing)
from benchmarks.feature243 import (
    reuse_capped_tier_overshoot_growth_share_twohundredfiftysixthing)


def test_overshoot_remaining_share_on_cap_twohundredfiftysixthing():
    out = reuse_capped_tier_overshoot_remaining_share_twohundredfiftysixthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_share_twohundredfiftysixthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining_share"], 6)
            for k in (256, 512, 1280, 2560)] == [0.003572, 0.003743, 0.002265, 0.003089]
    for targets in out["reuse_capped_tier_overshoot_remaining_share_twohundredfiftysixthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_remaining_share"] <= 1
                assert abs(cell["overshoot_remaining_share"]
                           - (cell["overshoot_growth_share"] + 1)) < 1e-12
                assert abs(cell["overshoot_remaining_share"]
                           - cell["twohundredfiftysixed_ratio_overshoot"]
                           / cell["ratio_overshoot"]) < 1e-12
    prev = reuse_capped_tier_overshoot_growth_share_twohundredfiftysixthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_share_twohundredfiftysixthing"]["0.65"]["512"]
    for k in (256, 512, 1280, 2560):
        assert abs(cells[str(k)]["overshoot_remaining_share"]
                   - (prev_cells[str(k)]["overshoot_growth_share"] + 1)) < 1e-12
