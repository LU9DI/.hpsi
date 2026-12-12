# Feature 024 — Tasks

- [x] T001 Origem do fixture canônico localizada nos registros
      (D-15BE + branch g0-cloud), com revisão/tamanho/SHA-256
- [x] T002 Download da origem fixada e verificação de tamanho
      exato + SHA-256 antes de qualquer uso
- [x] T003 Validação G0 do D-15BE reproduzida no que a VM
      permite (manifesto, 94 digests, suítes Python); limites
      registrados (Rust/G0-09 não executados, G0 não aprovado)
- [x] T004 Benchmark real `benchmarks/feature024.py` + relatório
      em `benchmarks/results/feature024.{json,md}`
- [x] T005 Testes offline do parser/validação/MSE em blocos
- [x] T006 Converge com números reais e leitura honesta;
      atualização do inventário de ideias
- [ ] T007 Suíte completa verde, PR aberto e mergeado se verde
