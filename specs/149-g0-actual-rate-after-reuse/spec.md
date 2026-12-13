# Feature 149 — G0 actual rate after reuse

Actual effective rate delivered after rounding reuse up to the
whole sessions of Feature 147, at session lengths 128/512/2048
tokens and encode speedups 1/2/5/10, for target rates
0.25/0.5/0.65 tok/s: rate = tokens / (encode/(k·speedup) +
tokens·decode), at or above target (inverse of Feature 148
share). Analytic only; does NOT approve G0. Real
artifact/perplexity/G0-09 owed.
