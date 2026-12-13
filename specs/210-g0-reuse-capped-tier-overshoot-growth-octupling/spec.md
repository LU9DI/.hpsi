# Feature 210 — G0 reuse capped tier overshoot growth octupling

Absolute growth (octupled overshoot minus overshoot) of the
decode/encode ratio overshoot above its floor after the
cached-encode reuse cap octuples, at 128/512/2048 tokens for
target rates 0.25/0.5/0.65 tok/s. Absolute counterpart of
Feature 207 growth share; octupling never reduces the
overshoot, so growth is never negative. Analytic only; does
NOT approve G0. Real artifact/perplexity/G0-09 owed.
