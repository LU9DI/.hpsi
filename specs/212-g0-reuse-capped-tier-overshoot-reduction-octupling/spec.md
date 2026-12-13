# Feature 212 — G0 reuse capped tier overshoot reduction octupling

Absolute reduction of the overshoot of the decode/encode ratio
above its floor after the cached-encode reuse cap octuples
(overshoot minus octupled overshoot), at 128/512/2048 tokens
for target rates 0.25/0.5/0.65 tok/s. Absolute counterpart of
Feature 209 reduction share; negation of Feature 210 growth;
complement of Feature 211 remaining (reduction + remaining =
overshoot). Octupling never reduces the overshoot. Analytic
only; does NOT approve G0. Real artifact/perplexity/G0-09 owed.
