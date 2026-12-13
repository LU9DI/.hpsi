# Feature 188 — G0 reuse capped tier overshoot remaining share halving

Share of the decode/encode ratio overshoot above its floor
that remains after the cached-encode reuse cap halves, at
128/512/2048 tokens for target rates 0.25/0.5/0.65 tok/s.
Halving refines the product grid, so the remaining share is
in [0, 1] (complement of the overshoot reduction, Feature
187). Analytic only; does NOT approve G0. Real
artifact/perplexity/G0-09 owed.
