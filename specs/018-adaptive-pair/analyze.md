# Feature 018 — Analyze

- Constituição: computação direta inalterada (só o encoder muda);
  medição rotulada sintética em pasta separada; erro declarado e
  guardado contra a entrada; entrada validada antes de refinar;
  nenhum formato novo.
- Não duplica: 013 reotimiza pares com largura fixa, 017 realoca
  candidatos só no triplo. Nenhum realoca no par. Protótipo
  256x256 sintético: adaptativo 16 ganha mais que fixo 16 em 3/4
  estágios e adaptativo 12 ≈ fixo 16 com ~57% dos candidatos
  (converge).
- Risco principal: heurística de quartil pode não transferir para
  pesos reais estruturados; mitigado por default desligado,
  guarda FR-002 e leitura honesta sem claim real (G0 bloqueado).
- Alternativas: 4-opt (custo quártico), beam-joint por restart
  (custo maior), tiers contínuos por subvetor (quebra vetorização).
  Seguem adiadas: lookup por linhas (linhagem), integridade/
  descritor (D1–D5).
