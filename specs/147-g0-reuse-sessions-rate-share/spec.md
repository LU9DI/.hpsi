# Feature 147 — G0 reuse sessions for rate share

Whole reuse sessions needed for encode share to fall to the
Feature 144 ceiling (share ≤ 1 − target×decode) at session
lengths 128/512/2048 tokens and encode speedups 1/2/5/10, for
effective rates 0.25/0.5/0.65 tok/s: sessions ≥ ceil(p/speedup)
with p from Feature 146, at least 1. Analytic only; does NOT
approve G0. Real artifact/perplexity/G0-09 owed.
