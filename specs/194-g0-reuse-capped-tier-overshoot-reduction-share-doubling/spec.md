# Feature 194 — G0 reuse capped tier overshoot reduction share doubling

Reduction share (1 minus remaining) of the decode/encode
ratio overshoot above its floor after the cached-encode
reuse cap doubles, at 128/512/2048 tokens for target rates
0.25/0.5/0.65 tok/s. Negation of Feature 193 growth share,
never positive. Analytic only; does NOT approve G0. Real
artifact/perplexity/G0-09 owed.
