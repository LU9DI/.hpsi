# Feature 215 — G0 reuse capped tier overshoot reduction share eighthing

Reduction share of the overshoot of the decode/encode ratio
above its floor after the cached-encode reuse cap is reduced
to an eighth (1 - eighthed overshoot / overshoot), at
128/512/2048 tokens for target rates 0.25/0.5/0.65 tok/s.
Complement of Feature 214 remaining share; inverse of
Feature 209 octupling reduction share. Eighthing never
increases the overshoot. Analytic only; does NOT approve
G0. Real artifact/perplexity/G0-09 owed.
