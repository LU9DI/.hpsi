# Feature 209 — G0 reuse capped tier overshoot reduction share octupling

Reduction share (one minus octupled over original overshoot)
of the decode/encode ratio overshoot above its floor after
the cached-encode reuse cap octuples, at 128/512/2048 tokens
for target rates 0.25/0.5/0.65 tok/s. Complement of Feature
208 remaining share, negation of Feature 207 growth share;
octupling never reduces the overshoot, so reduction is never
above zero. Analytic only; does NOT approve G0. Real
artifact/perplexity/G0-09 owed.
