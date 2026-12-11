# Feature 015 — Analyze

- Constituição: computação direta inalterada (1/2 — só o encoder
  muda); medição rotulada sintética em pasta separada (3); erro
  declarado e guardado contra a entrada (4); referência CPU testada
  antes de otimização (5); entrada validada com tetos antes de
  refinar (6); nenhum formato novo (7).
- Não duplica: 003 troca um estágio, 011 busca prefixos, 012
  reajusta centros, 013 reotimiza pares, 014 explora restarts.
  Nenhum reotimiza três códigos conjuntamente; o protótipo mostra
  que o par satura e o triplo ainda ganha (−0,38% shortlist 8,
  4 estágios) onde o par extra ganha ≈0.
- Risco principal: custo cúbico no shortlist. Mitigado por default
  8, chunk adaptativo e custo divulgado; shortlist 12 ganha mais
  (−0,64%) a ~2,2x o tempo do 8 no protótipo — decisão do chamador.
- Risco de leitura: pesos i.i.d. sintéticos não são tensor real;
  G0 segue bloqueando essa pergunta. Nada aqui é capacidade
  comprovada em modelo real.
- Alternativas: shortlist adaptativa (heurística sem evidência,
  adiada), 4-opt (custo quártico, sem protótipo que justifique),
  beam-joint por restart (custo maior, fora de escopo). Seguem
  adiadas: lookup por linhas (linhagem), escalas quantizadas,
  integridade/descritor (D1–D5).
