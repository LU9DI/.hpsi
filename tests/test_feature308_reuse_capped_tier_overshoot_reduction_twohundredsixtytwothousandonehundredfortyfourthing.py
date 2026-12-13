from benchmarks.feature308 import (
    reuse_capped_tier_overshoot_reduction_twohundredsixtytwothousandonehundredfortyfourthing)
from benchmarks.feature307 import (
    reuse_capped_tier_overshoot_remaining_twohundredsixtytwothousandonehundredfortyfourthing)


def test_overshoot_reduction_on_cap_twohundredsixtytwothousandonehundredfortyfourthing():
    out = reuse_capped_tier_overshoot_reduction_twohundredsixtytwothousandonehundredfortyfourthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_reduction_twohundredsixtytwothousandonehundredfortyfourthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_reduction"], 6)
            for k in (262144, 524288, 1310720, 2621440)] == [225667.479147, 451345.289044, 1128380.440527, 2256769.490012]
    for targets in out["reuse_capped_tier_overshoot_reduction_twohundredsixtytwothousandonehundredfortyfourthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_reduction"] >= 0
                assert abs(cell["overshoot_reduction"]
                           - (cell["ratio_overshoot"]
                              - cell["twohundredsixtytwothousandonehundredfortyfourhed_ratio_overshoot"])) < 1e-9
                assert abs(cell["overshoot_reduction"]
                           - cell["overshoot_reduction_share"]
                           * cell["ratio_overshoot"]) < 1e-6
    prev = reuse_capped_tier_overshoot_remaining_twohundredsixtytwothousandonehundredfortyfourthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_remaining_twohundredsixtytwothousandonehundredfortyfourthing"]["0.65"]["512"]
    for k in (262144, 524288, 1310720, 2621440):
        assert abs(cells[str(k)]["overshoot_reduction"]
                   + prev_cells[str(k)]["overshoot_remaining"]
                   - cells[str(k)]["ratio_overshoot"]) < 1e-6
