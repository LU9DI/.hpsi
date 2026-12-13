# Feature 197 — G0 reuse capped tier overshoot reduction share quartering

Reduction share (1 minus remaining) of the decode/encode
ratio overshoot above its floor after the cached-encode
reuse cap quarters, at 128/512/2048 tokens for target rates
0.25/0.5/0.65 tok/s. Complement of Feature 196 growth share,
never negative. Analytic only; does NOT approve G0. Real
artifact/perplexity/G0-09 owed.
