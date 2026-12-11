# Feature 018 — Analyze

- Constituição: computação direta inalterada (1/2 — só o encoder
  muda); medição rotulada sintética em pasta separada (3); erro
  declarado e guardado contra a entrada (4); referência CPU testada
  antes de otimização (5); entrada validada com tetos antes de
  refinar (6); nenhum formato novo (7).
- Não duplica: 008 reajusta mas re-codifica gulosamente (guarda
  devolve a entrada a partir de beam+par em 2 estágios, medido);
  012 alterna beam↔centros (códigos do beam); 013 reotimiza códigos
  com centros congelados; 016 alterna triplo↔centros só com ≥3
  estágios. Nenhum reajusta centros para códigos refinados pelo par
  em 1–2 estágios; protótipo 512x512/2 estágios: só-reajuste
  −0,72% e rodada completa −0,89% relativos sobre beam-joint+par.
- Alternativas no mesmo ponto: joint 008 (entrada inalterada em 2
  estágios; em 1 estágio empata a rodada, −1,58% sobre beam+par em
  512x512 — registrado no benchmark como variante); passe extra de
  beam-joint+par (composição do chamador, não duplicada).
- Risco principal: leitura do ganho como capacidade real. Pesos
  i.i.d. sintéticos não são tensor real; G0 segue bloqueando essa
  pergunta. Segundo risco: centros reajustados sobreajustam os
  códigos do próprio `w` — é o critério declarado (MSE de pesos /
  distorção ponderada), guardado e medido, sem claim held-out além
  do reportado no benchmark. Em 1 estágio o ganho sobre beam-joint
  é pequeno (−0,29% protótipo); o valor principal é 2 estágios.
- Seguem adiadas: shortlist adaptativa além da 017 mergeada,
  4-opt, beam-joint por restart, lookup por linhas (linhagem),
  escalas quantizadas, integridade/descritor (D1–D5).
