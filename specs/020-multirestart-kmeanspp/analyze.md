# Feature 020 — Analyze

- Constituição: computação direta inalterada (só o encoder muda);
  medição rotulada sintética em pasta separada; guarda declarada só
  onde há guarda (mesmo init, FR-002); entrada validada antes de
  treinar; nenhum formato novo.
- Não duplica: 014 é o multi-restart, 019 é o init nos treinadores;
  nenhum compõe os dois — era o item aberto nomeado no converge da
  019. Sem PR aberto no repositório nesta rodada.
- Risco principal: os dois mecanismos atacam o mesmo ótimo local,
  então o ganho pode ser subaditivo (k-means++ pode tornar os
  restarts redundantes, ou os restarts apagarem o ganho do init);
  tratado medindo também metade dos restarts, com defaults
  inalterados.
- Alternativas: init misto por restart (ex.: restart 0 Forgy,
  demais k-means++) quebraria a leitura da guarda contra um único
  baseline e fica como trabalho futuro se houver sinal; trocar
  defaults sem evidência real, não. Seguem adiadas: lookup por
  linhas (linhagem), integridade/descritor (D1–D5), 4-opt,
  beam-joint por restart, k-means++ sob beam-joint/triple-joint.
