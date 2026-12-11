# Feature 011 — Analyze

- Consistência com a constituição: computação direta inalterada
  (princípio 1/2 — só o encoder muda, kernels e representação são os
  mesmos); medição rotulada sintética em escala de teste, sem número
  de benchmark (princípio 3); erro declarado e guardado contra o
  caminho guloso (princípio 4); referência CPU testada antes de
  qualquer otimização (princípio 5); entrada validada com tetos
  antes de alocar (princípio 6); nenhum formato novo, logo nenhuma
  questão de compatibilidade (princípio 7).
- Não duplica trabalho mergeado: 003 codifica guloso+refinamento,
  008 refina centros+códigos conjuntamente, 009 pondera o critério.
  Beam search sobre prefixos é busca distinta das três e compõe com
  008/009 (codebooks conjuntos e/ou momentos) sem mudar contrato.
- Risco principal: custo de encoder. Beam 8 expande 8x candidatos
  por estágio e a guarda paga um encode guloso extra; em 4096 isso
  é caro e não foi medido (T005). O ganho precisa ser lido junto do
  tempo no converge, não isolado.
- Risco de leitura: ganho em pesos i.i.d. sintéticos não transfere
  automaticamente para tensor real; G0 segue bloqueando essa
  pergunta. Nada aqui é capacidade comprovada em modelo real.
- Alternativas consideradas e adiadas: lookup por linhas (atrás da
  decisão de linhagem no inventário), escalas quantizadas (só se
  tensor real justificar), Hessiana completa (spec própria, custo
  de calibração maior), integridade/descritor (D1–D5).
