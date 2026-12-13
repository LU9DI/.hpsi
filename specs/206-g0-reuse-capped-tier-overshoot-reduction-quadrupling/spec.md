# Feature 206 — G0 reuse capped tier overshoot reduction quadrupling

Absolute reduction (original minus quadrupled overshoot) of
the decode/encode ratio overshoot above its floor after the
cached-encode reuse cap quadruples, at 128/512/2048 tokens
for target rates 0.25/0.5/0.65 tok/s. Absolute counterpart of
Feature 201 reduction share; reduction plus Feature 205
remaining equals the original overshoot, and quadrupling
never reduces the overshoot.
Analytic only; does NOT approve G0. Real
artifact/perplexity/G0-09 owed.
