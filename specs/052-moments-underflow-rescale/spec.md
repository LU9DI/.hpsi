# Feature 052 — diagonal_moments underflow rescale

Entradas finitas minúsculas (ex.: 1e-200) quadradas viram 0 em float64 e
eram reportadas como "all zero". Como os momentos são normalizados para
média 1 (invariantes de escala), reescala pelo pico quando
0 < pico < 1e-150; caminho normal bit-idêntico, overflow segue
fail-closed (051). G0 segue não aprovado.
