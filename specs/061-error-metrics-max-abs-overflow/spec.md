# Feature 061 — error_metrics max_abs overflow

Entradas enormes de sinais opostos tornam o max_abs verdadeiro
irrepresentável (2e308); inf é a magnitude verdadeira, mas o
overflow vazava RuntimeWarning para o chamador. Agora o cálculo
roda sob errstate(over="ignore"). G0 segue não aprovado.
