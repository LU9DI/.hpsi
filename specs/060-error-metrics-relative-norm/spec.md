# Feature 060 — error_metrics relative norm overflow

A norma de rel_diff elevava ao quadrado e overflowava para inf mesmo
quando relative_l2 é representável (y ~1e308 contra ref ~1 dá
~1,4e308, não inf). Agora rel_diff é escalado pelo próprio pico antes
da norma; overflow após reescalar é a magnitude verdadeira.
G0 segue não aprovado.
