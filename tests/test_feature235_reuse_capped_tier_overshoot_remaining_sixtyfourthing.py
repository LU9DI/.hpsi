from benchmarks.feature235 import (
    reuse_capped_tier_overshoot_remaining_sixtyfourthing)
from benchmarks.feature234 import (
    reuse_capped_tier_overshoot_growth_sixtyfourthing)


def test_overshoot_remaining_on_cap_sixtyfourthing():
    out = reuse_capped_tier_overshoot_remaining_sixtyfourthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_sixtyfourthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining"], 6)
            for k in (64, 128, 320, 640)] == [0.749998, 1.610894, 2.47179, 6.776269]
    for targets in out["reuse_capped_tier_overshoot_remaining_sixtyfourthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining"] == cell["sixtyfourthed_ratio_overshoot"]
                assert abs(cell["overshoot_remaining"]
                           - (cell["ratio_overshoot"] + cell["overshoot_growth"])) < 1e-12
                assert abs(cell["overshoot_remaining"]
                           - cell["overshoot_remaining_share"]
                           * cell["ratio_overshoot"]) < 1e-9
    prev = reuse_capped_tier_overshoot_growth_sixtyfourthing(835.0, 1.404)
    pcells = prev["reuse_capped_tier_overshoot_growth_sixtyfourthing"]["0.65"]["512"]
    for k in (64, 128, 320, 640):
        assert abs(cells[str(k)]["overshoot_remaining"]
                   - (pcells[str(k)]["ratio_overshoot"]
                      + pcells[str(k)]["overshoot_growth"])) < 1e-12
