# Feature 126 — G0 reuse encode speedup

Encode speedup x = encode/((m-1)*k*n*decode) for overhead target
m=1.25/1.1/1.05, k=1/5/20 reuse sessions, n=128/512/2048 tokens
(inverse of Feature 125). Analytic only; does NOT approve G0.
Real artifact/perplexity/G0-09 owed.
