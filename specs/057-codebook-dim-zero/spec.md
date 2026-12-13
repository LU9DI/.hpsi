# Feature 057 — codebook dim zero

`encode_codebook` com `dim=0` e codebook `(K, 0)` passava na
checagem de shape e crashava com ZeroDivisionError em `n % dim`.
Agora `_check_codebook` rejeita `dim < 1` com ValueError, como as
demais validações. G0 segue não aprovado.
