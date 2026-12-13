from benchmarks.feature236 import (
    reuse_capped_tier_overshoot_reduction_sixtyfourthing)
from benchmarks.feature235 import (
    reuse_capped_tier_overshoot_remaining_sixtyfourthing)


def test_overshoot_reduction_on_cap_sixtyfourthing():
    out = reuse_capped_tier_overshoot_reduction_sixtyfourthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_sixtyfourthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction"], 6)
            for k in (64, 128, 320, 640)] == [43.905686, 98.142122, 262.573222, 533.755401]
    for targets in out["reuse_capped_tier_overshoot_reduction_sixtyfourthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert abs(cell["overshoot_reduction"]
                           - (cell["ratio_overshoot"]
                              - cell["sixtyfourthed_ratio_overshoot"])) < 1e-12
                assert cell["overshoot_reduction"] >= 0
    prev = reuse_capped_tier_overshoot_remaining_sixtyfourthing(835.0, 1.404)
    pcells = prev["reuse_capped_tier_overshoot_remaining_sixtyfourthing"]["0.65"]["512"]
    for k in (64, 128, 320, 640):
        assert abs(cells[str(k)]["overshoot_reduction"]
                   - (pcells[str(k)]["ratio_overshoot"]
                      - pcells[str(k)]["overshoot_remaining"])) < 1e-12
