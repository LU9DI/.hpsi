# Feature 017 — Analyze

- Constituição: computação direta inalterada (só o encoder muda);
  medição rotulada sintética em pasta separada; erro declarado e
  guardado contra a entrada; entrada validada antes de refinar;
  nenhum formato novo.
- Não duplica: 013 reotimiza pares, 015 trincas com largura fixa.
  Nenhum realoca candidatos por resíduo. Protótipo 256x256
  sintético: adaptativo 8 ganha mais que fixo 8 nos dois estágios
  e adaptativo 6 ≈ fixo 8 com ~1/3 dos candidatos (converge).
- Risco principal: heurística de quartil pode não transferir para
  pesos reais estruturados; mitigado por default desligado,
  guarda FR-002 e leitura honesta sem claim real (G0 bloqueado).
- Alternativas: 4-opt (custo quártico), beam-joint por restart
  (custo maior), tiers contínuos por subvetor (quebra vetorização).
  Seguem adiadas: lookup por linhas (linhagem), integridade/
  descritor (D1–D5).
