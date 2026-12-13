# Feature 218 — G0 reuse capped tier overshoot reduction eighthing

Absolute reduction of the decode/encode ratio overshoot
above its floor after the cached-encode reuse cap is reduced
to an eighth (original minus eighthed overshoot), at
128/512/2048 tokens for target rates 0.25/0.5/0.65 tok/s.
Absolute counterpart of Feature 215 reduction share; inverse
of Feature 212 octupling absolute reduction; complement of
Feature 217 remaining. Eighthing never increases the overshoot.
Analytic only; does NOT approve G0. Real
artifact/perplexity/G0-09 owed.
