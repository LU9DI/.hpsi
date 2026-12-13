# Feature 158 — G0 reuse threshold encode

Exact threshold amortized encode seconds per session
(encode / exact product, Feature 146), independent of how
the product splits into reuse sessions and encode speedup;
equals provisioned (157) plus headroom (156) at every
speedup, at session lengths 128/512/2048 tokens and encode
speedups 1/2/5/10, for target rates 0.25/0.5/0.65 tok/s.
Analytic only; does NOT approve G0. Real
artifact/perplexity/G0-09 owed.
