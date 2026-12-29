# Otimizador de memória HPSI — contrato público

Memória efetiva persistente invalidável por hash da fonte, resumo
estruturado local (fatos tipados, não prosa), retrieval sob demanda,
dedup conteúdo+multi-turno, orçamento de tokens duro. Fato cuja fonte
mudou nunca é servido.

Gate sintético 29/12/2026: recall 100% (5/5 relevantes, 200 ruídos),
economia 97,94% vs despejar todos os fatos (81 vs 3.939 tokens),
latência 0,001s, repetidos multi-turno 0, fato velho servido: não,
5 invalidados após mudança da fonte. evidence_class=sintetico,
extrapolation_allowed=false. Não prova recall generalizado nem escala.
Receita fina no repo privado.
