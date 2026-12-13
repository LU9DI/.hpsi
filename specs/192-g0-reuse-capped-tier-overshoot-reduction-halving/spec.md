# Feature 192 — G0 reuse capped tier overshoot reduction halving

Absolute reduction of the decode/encode ratio overshoot above
its floor after the cached-encode reuse cap halves, at
128/512/2048 tokens for target rates 0.25/0.5/0.65 tok/s.
Absolute counterpart of Feature 189 reduction share, inverse
of Feature 191, never negative. Analytic only; does NOT
approve G0. Real artifact/perplexity/G0-09 owed.
