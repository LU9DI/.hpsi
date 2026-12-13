# Feature 156 — G0 reuse encode headroom

Encode-time headroom bought by rounding reuse up to whole
sessions: exact-threshold amortized encode seconds
(encode / exact product, Feature 146) minus provisioned
amortized encode seconds (encode / rounded product,
Feature 147), at session lengths 128/512/2048 tokens and
encode speedups 1/2/5/10, for target rates 0.25/0.5/0.65
tok/s. Analytic only; does NOT approve G0. Real
artifact/perplexity/G0-09 owed.
