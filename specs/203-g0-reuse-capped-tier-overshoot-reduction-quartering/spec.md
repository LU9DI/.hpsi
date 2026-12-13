# Feature 203 — G0 reuse capped tier overshoot reduction quartering

Absolute reduction (overshoot minus quartered overshoot) of the
decode/encode ratio overshoot above its floor after the
cached-encode reuse cap quarters, at 128/512/2048 tokens
for target rates 0.25/0.5/0.65 tok/s. Absolute counterpart of
Feature 197 reduction share, never negative; inverse of
Feature 202 quadrupling growth from the quartered cap.
Analytic only; does NOT approve G0. Real
artifact/perplexity/G0-09 owed.
