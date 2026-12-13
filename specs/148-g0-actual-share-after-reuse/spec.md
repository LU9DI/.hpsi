# Feature 148 — G0 actual share after reuse

Actual encode share delivered after rounding reuse up to the whole
sessions of Feature 147, at session lengths 128/512/2048 tokens
and encode speedups 1/2/5/10, for effective rates 0.25/0.5/0.65
tok/s: share = (encode/(k·speedup)) / (encode/(k·speedup) +
tokens·decode), at or below the Feature 144 ceiling. Analytic
only; does NOT approve G0. Real artifact/perplexity/G0-09 owed.
