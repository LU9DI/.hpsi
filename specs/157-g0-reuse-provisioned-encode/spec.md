# Feature 157 — G0 reuse provisioned encode

Provisioned amortized encode seconds per session after
rounding reuse up to whole sessions: encode / rounded
product (Feature 147), the inverse counterpart of the
headroom in Feature 156 (provisioned + headroom = exact
threshold encode / exact product, Feature 146), at session
lengths 128/512/2048 tokens and encode speedups 1/2/5/10,
for target rates 0.25/0.5/0.65 tok/s. Analytic only; does
NOT approve G0. Real artifact/perplexity/G0-09 owed.
