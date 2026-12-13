# Feature 230 — G0 reuse capped tier overshoot reduction thirtyseconding

Absolute reduction of the decode/encode ratio overshoot above
its floor after the cached-encode reuse cap is reduced
to a thirty-second (overshoot minus the thirty-seconded overshoot), at 128/512/2048 tokens for target rates
0.25/0.5/0.65 tok/s. Absolute counterpart of Feature 227 reduction
share; extends Feature 224 sixteenthing reduction; complement of Feature 229 remaining. Thirtyseconding never increases the overshoot.
Analytic only; does NOT approve G0. Real
artifact/perplexity/G0-09 owed.
