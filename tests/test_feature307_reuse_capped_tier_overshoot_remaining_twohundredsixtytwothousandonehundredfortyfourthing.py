from benchmarks.feature307 import (
    reuse_capped_tier_overshoot_remaining_twohundredsixtytwothousandonehundredfortyfourthing)
from benchmarks.feature306 import (
    reuse_capped_tier_overshoot_growth_twohundredsixtytwothousandonehundredfortyfourthing)


def test_overshoot_remaining_on_cap_twohundredsixtytwothousandonehundredfortyfourthing():
    out = reuse_capped_tier_overshoot_remaining_twohundredsixtytwothousandonehundredfortyfourthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_remaining_twohundredsixtytwothousandonehundredfortyfourthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_remaining"], 6)
            for k in (262144, 524288, 1310720, 2621440)] == [0.749998, 1.610894, 2.47179, 6.776269]
    for targets in out["reuse_capped_tier_overshoot_remaining_twohundredsixtytwothousandonehundredfortyfourthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_remaining"] >= 0
                assert abs(cell["overshoot_remaining"]
                           - cell["twohundredsixtytwothousandonehundredfortyfourhed_ratio_overshoot"]) < 1e-9
                assert abs(cell["overshoot_remaining"]
                           - cell["overshoot_remaining_share"]
                           * cell["ratio_overshoot"]) < 1e-6
    prev = reuse_capped_tier_overshoot_growth_twohundredsixtytwothousandonehundredfortyfourthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_growth_twohundredsixtytwothousandonehundredfortyfourthing"]["0.65"]["512"]
    for k in (262144, 524288, 1310720, 2621440):
        assert abs(cells[str(k)]["overshoot_remaining"]
                   - prev_cells[str(k)]["overshoot_growth"]
                   - cells[str(k)]["ratio_overshoot"]) < 1e-6
