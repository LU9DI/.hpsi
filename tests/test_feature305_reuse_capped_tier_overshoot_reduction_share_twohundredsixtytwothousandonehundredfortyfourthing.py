from benchmarks.feature305 import (
    reuse_capped_tier_overshoot_reduction_share_twohundredsixtytwothousandonehundredfortyfourthing)
from benchmarks.feature304 import (
    reuse_capped_tier_overshoot_remaining_share_twohundredsixtytwothousandonehundredfortyfourthing)


def test_overshoot_reduction_share_on_cap_twohundredsixtytwothousandonehundredfortyfourthing():
    out = reuse_capped_tier_overshoot_reduction_share_twohundredsixtytwothousandonehundredfortyfourthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_share_twohundredsixtytwothousandonehundredfortyfourthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction_share"], 6)
            for k in (262144, 524288, 1310720, 2621440)] == [0.999997, 0.999996, 0.999998, 0.999997]
    for targets in out["reuse_capped_tier_overshoot_reduction_share_twohundredsixtytwothousandonehundredfortyfourthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert 0 <= cell["overshoot_reduction_share"] <= 1
                assert abs(cell["overshoot_reduction_share"]
                           - (1 - cell["overshoot_remaining_share"])) < 1e-12
                assert abs(cell["overshoot_reduction_share"]
                           - (1 - cell["twohundredsixtytwothousandonehundredfortyfourhed_ratio_overshoot"]
                              / cell["ratio_overshoot"])) < 1e-12
    prev = reuse_capped_tier_overshoot_remaining_share_twohundredsixtytwothousandonehundredfortyfourthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_share_twohundredsixtytwothousandonehundredfortyfourthing"]["0.65"]["512"]
    for k in (262144, 524288, 1310720, 2621440):
        assert abs(cells[str(k)]["overshoot_reduction_share"]
                   - (1 - prev_cells[str(k)]["overshoot_remaining_share"])) < 1e-12
