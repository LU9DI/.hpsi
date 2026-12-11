# Feature 014 — Analyze

- Consistência com a constituição: computação direta inalterada
  (princípio 1/2 — só o encoder muda, kernels e representação são os
  mesmos); medição rotulada sintética, benchmark em pasta separada
  com configuração e ressalvas (princípio 3); erro declarado e
  guardado contra o pipeline baseline (princípio 4); referência CPU
  testada antes de qualquer otimização (princípio 5); entrada
  validada com tetos (`MAX_RESTARTS`) antes de treinar
  (princípio 6); nenhum formato novo (princípio 7).
- Não duplica trabalho mergeado: 003 treina um restart, 011/013
  buscam códigos sobre centros congelados de um treino, 012
  reajusta centros desse treino. Nenhum explora a variância de
  inicialização do treino; o multi-restart compõe antes de todos,
  inclusive com momentos (009), sem mudar contrato.
- Risco principal: ganho pequeno e nem sempre presente. Protótipo
  512x512 sintético, 4 restarts avaliados por completo: −0,47% de
  MSE sobre beam+par baseline em 2 estágios e 0% em 4 (o baseline
  foi o melhor dos quatro). A seleção gulosa pode ainda perder o
  melhor final entre não-finalistas; a guarda só promete nunca
  pior que o baseline, não o ótimo entre restarts.
- Risco de leitura: pesos i.i.d. sintéticos não são tensor real; a
  variância entre restarts pode ser maior ou menor em pesos reais.
  G0 segue bloqueando essa pergunta. Nada aqui é capacidade
  comprovada em modelo real.
- Alternativas consideradas: pipeline final em todos os restarts
  (ótimo entre restarts, mas `restarts`x beam+par, que domina o
  encode), seleção só gulosa sem guarda (pode entregar pior que o
  baseline, medido no protótipo), beam-joint por restart (custo
  ainda maior, fora de escopo). Seguem adiadas: lookup por linhas
  (linhagem), escalas quantizadas (só se tensor real justificar),
  3-opt/shortlist adaptativa, integridade/descritor (D1–D5).
