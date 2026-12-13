# Feature 208 — G0 reuse capped tier overshoot remaining share octupling

Remaining share (octupled over original overshoot) of the
decode/encode ratio overshoot above its floor after the
cached-encode reuse cap octuples, at 128/512/2048 tokens
for target rates 0.25/0.5/0.65 tok/s. Complement of Feature
207 growth share (remaining = 1 + growth); octupling never
reduces the overshoot, so remaining is never below one.
Analytic only; does NOT approve G0. Real
artifact/perplexity/G0-09 owed.
