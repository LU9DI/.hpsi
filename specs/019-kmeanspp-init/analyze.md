# Feature 019 — Analyze

- Constituição: computação direta inalterada (só o encoder muda);
  medição rotulada sintética em pasta separada; erro declarado sem
  guarda prometida onde não há guarda (FR-002); entrada validada
  antes de treinar; nenhum formato novo.
- Não duplica: 014 paga restarts contra ótimo local; 018 (duas
  frentes em curso) mexe em refinamento de códigos. Nenhum mexe na
  inicialização do Lloyd. Protótipo: k-means++ ganha em 512x512
  2/4 estágios e 256x256/4, perde em 256x256/2 — evidência mista,
  tratada com default Forgy e opção explícita.
- Risco principal: ganho de inicialização pode não transferir para
  pesos reais estruturados nem sobreviver ao beam-joint/triple-joint
  (centros reajustados apagam parte da inicialização); mitigado por
  default desligado e leitura honesta sem claim real (G0 bloqueado).
- Alternativas: trocar default (evidência insuficiente), expor em
  multi-restart já (compõe custo sem medir a base), k-means++
  com oversampling/local trials (complexidade sem evidência).
  Seguem adiadas: lookup por linhas (linhagem), integridade/
  descritor (D1–D5), 4-opt, beam-joint por restart.
