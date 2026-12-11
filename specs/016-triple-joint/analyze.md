# Feature 016 — Analyze

- Constituição: computação direta inalterada (1/2 — só o encoder
  muda); medição rotulada sintética em pasta separada (3); erro
  declarado e guardado contra a entrada (4); referência CPU testada
  antes de otimização (5); entrada validada com tetos antes de
  refinar (6); nenhum formato novo (7).
- Não duplica: 012 alterna beam↔centros (códigos do beam), 013/015
  reotimizam códigos com centros congelados, 014 explora restarts.
  Nenhum reajusta centros para códigos refinados por par/triplo;
  protótipo 512x512/4 estágios: só-reajuste −1,79% relativo sobre
  beam-joint+par+triplo a ~0,1 s, rodada completa −1,85%.
- Alternativas prototipadas e não escolhidas: shortlist adaptativa
  (25%@12+75%@4: −0,62% sobre beam+par ≈ triplo12 fixo −0,64%, sem
  economia de tempo — o custo fixo de seleção domina); 4-opt
  shortlist 4/5 (−0,04%/−0,09% sobre beam+par, abaixo do triplo8);
  passe extra de beam-joint+par+triplo (−2,30% relativo sobre o
  mesmo ponto, ~2x o tempo da rodada — composição do chamador).
- Risco principal: leitura do ganho como capacidade real. Pesos
  i.i.d. sintéticos não são tensor real; G0 segue bloqueando essa
  pergunta. Segundo risco: centros reajustados sobreajustam os
  códigos do próprio `w` — é o critério declarado (MSE de pesos /
  distorção ponderada), guardado e medido, sem claim held-out além
  do reportado no benchmark.
- Seguem adiadas: shortlist adaptativa, 4-opt, beam-joint por
  restart, lookup por linhas (linhagem), escalas quantizadas,
  integridade/descritor (D1–D5).
