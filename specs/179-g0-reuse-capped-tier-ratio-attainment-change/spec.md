# Feature 179 — G0 reuse capped tier ratio attainment change

Change in exact-product encode-to-decode share ratio ceiling
attainment when the cached-encode reuse cap doubles, at
128/512/2048 tokens for target rates 0.25/0.5/0.65 tok/s.
Doubling rounds delivered product to a coarser grid, so
attainment never rises. Analytic only; does NOT approve G0.
Real artifact/perplexity/G0-09 owed.
