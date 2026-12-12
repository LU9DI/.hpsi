# Feature 025 — Tasks

- [x] T001 Spec/plan do item aberto do converge da 022
      (sem PR/issue aberto duplicado; nasceu 023, renumerada
      025 após 023 entropia/PR #22 e 024 fixture/PR #23)
- [x] T002 `triple_joint_passes`/`triple_shortlist` em
      `train_additive_multirestart` (plain e ponderado, validação,
      custo divulgado)
- [x] T003 Testes de compatibilidade/guarda/determinismo/validação
      (8/8 OK)
- [x] T004 Benchmark sintético 512x512 + relatório com ressalvas
      (`benchmarks/results/feature025.md`: −1,97%/−3,13% MSE
      em 3/4 estágios, mesma taxa)
- [x] T005 Converge com números reais e leitura honesta
- [ ] T006 Rate-distortion em escala 4096 e/ou tensor real —
      aberto: custo de encode; tensor real agora acessível via
      Feature 024 (G0 segue não aprovado), medir triple-joint nele
