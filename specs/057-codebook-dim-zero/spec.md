# Feature 057 — codebook dim zero

`encode_codebook` with `dim=0` and codebook `(K, 0)` passed the
shape check and crashed with ZeroDivisionError in `n % dim`.
Now `_check_codebook` rejects `dim < 1` with ValueError, like the
other validations. G0 remains not approved.
