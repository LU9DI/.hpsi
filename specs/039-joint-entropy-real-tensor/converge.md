# Converge 039
- AC-001 ok: MSE 8,3317e-05 (2 stages) and 8,5352e-06 (4),
  identical to Feature 024; encode 32,4 s / 84,4 s on this VM.
- AC-002: excess over shuffle 0,0165 bpw (2 stages, 0,8% of the
  fixed rate) and 0,0349 bpw (4, 0,9%); per-pair excess MI
  0,064–0,132 bits/code. Added to 024's marginal waste,
  a credible floor ≈1,943 bpw (2) / 3,837 bpw (4) before entropy-model/
  random-access overhead — it does not pay for a format on its own,
  the same qualitative conclusion as the synthetic (026).
- Tests: 9 ok (2 new + 7 from 026) via unittest.
- Open: entropy on a dim2/scaled artifact (027+), a larger tensor,
  the real cost of an entropy coder with random access.
  G0 remains NOT approved (slow encode, heavy model not proven
  end-to-end at very low memory).
