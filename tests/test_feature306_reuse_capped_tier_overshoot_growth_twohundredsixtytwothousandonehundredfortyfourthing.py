from benchmarks.feature306 import (
    reuse_capped_tier_overshoot_growth_twohundredsixtytwothousandonehundredfortyfourthing)
from benchmarks.feature305 import (
    reuse_capped_tier_overshoot_reduction_share_twohundredsixtytwothousandonehundredfortyfourthing)


def test_overshoot_growth_on_cap_twohundredsixtytwothousandonehundredfortyfourthing():
    out = reuse_capped_tier_overshoot_growth_twohundredsixtytwothousandonehundredfortyfourthing(835.0, 1.404)
    cells = out["reuse_capped_tier_overshoot_growth_twohundredsixtytwothousandonehundredfortyfourthing"]["0.65"]["512"]
    assert [round(cells[str(k)]["overshoot_growth"], 6)
            for k in (262144, 524288, 1310720, 2621440)] == [-225667.479147, -451345.289044, -1128380.440527, -2256769.490012]
    for targets in out["reuse_capped_tier_overshoot_growth_twohundredsixtytwothousandonehundredfortyfourthing"].values():
        for row in targets.values():
            for cell in row.values():
                assert cell["overshoot_growth"] <= 0
                assert abs(cell["overshoot_growth"]
                           - (cell["twohundredsixtytwothousandonehundredfortyfourhed_ratio_overshoot"]
                              - cell["ratio_overshoot"])) < 1e-9
                assert abs(cell["overshoot_growth"]
                           + cell["overshoot_reduction"]) < 1e-9
    prev = reuse_capped_tier_overshoot_reduction_share_twohundredsixtytwothousandonehundredfortyfourthing(835.0, 1.404)
    prev_cells = prev["reuse_capped_tier_overshoot_reduction_share_twohundredsixtytwothousandonehundredfortyfourthing"]["0.65"]["512"]
    for k in (262144, 524288, 1310720, 2621440):
        assert abs(cells[str(k)]["overshoot_growth"]
                   + prev_cells[str(k)]["overshoot_reduction_share"]
                   * cells[str(k)]["ratio_overshoot"]) < 1e-6
