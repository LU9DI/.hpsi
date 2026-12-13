# Feature 058 — error_metrics overflow

Vetores finitos enormes (1e308) ortogonais overflowavam as normas
para inf; cosine NaN era clampado para 1.0, score perfeito falso.
`error_metrics` agora escala pelo pico antes das normas
(relative_l2/cosine são invariantes de escala; max_abs reescala).
G0 segue não aprovado.
