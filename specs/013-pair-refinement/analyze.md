# Feature 013 — Analyze

- Consistência com a constituição: computação direta inalterada
  (princípio 1/2 — só o encoder muda, kernels e representação são os
  mesmos); medição rotulada sintética, benchmark em pasta separada
  com configuração e ressalvas (princípio 3); erro declarado e
  guardado contra a entrada (princípio 4); referência CPU testada
  antes de qualquer otimização (princípio 5); entrada validada com
  tetos antes de alocar/refinar (princípio 6); nenhum formato novo
  (princípio 7).
- Não duplica trabalho mergeado: 003 troca um código por vez, 011
  busca prefixos sobre centros congelados, 012 reajusta centros para
  códigos do beam. O 2-opt é o ótimo local mais forte sobre códigos
  com centros fixos e compõe depois de qualquer um deles, inclusive
  com momentos (009), sem mudar contrato.
- Risco principal: ganho pequeno. Protótipo em 512x512 sintético:
  -0,72% de MSE sobre o beam (4 estágios, shortlist 16) e -0,48%
  sobre o beam-joint, por ~5 s extras nesta VM — barato perto dos
  ~44 s do pipeline beam-joint, mas não é ganho de ordem de grandeza
  e pode saturar com shortlist maior (retorno decrescente medido).
- Risco de leitura: pesos i.i.d. sintéticos não são tensor real; o
  ganho pode ampliar ou apagar em pesos reais. G0 segue bloqueando
  essa pergunta. Nada aqui é capacidade comprovada em modelo real.
- Alternativas medidas e adiadas nesta rodada: beam no treino
  guloso por resíduo (pior em 512/4 estágios), multi-restart de
  treino (ganho pequeno a 4x o treino), par exato sem shortlist
  (K² por subvetor, caro nesta referência; disponível via
  `shortlist >= K` com chunk limitado, sem claim de custo aceitável).
  Seguem adiadas: lookup por linhas (linhagem), escalas quantizadas
  (só se tensor real justificar), Hessiana completa, integridade/
  descritor (D1–D5).
