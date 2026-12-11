# Feature 018 — Tasks

- [x] T001 Protótipos medidos 256/512 sintético: par→reajuste→par
      −0,89% relativo sobre beam-joint+par (512x512, 2 estágios);
      joint 008 devolve a entrada; 1 estágio −0,29% — números na
      spec/analyze
- [x] T002 Spec/plan a partir do item aberto do converge da 016
- [x] T003 `refine_additive_pair_joint` no codec (guarda FR-002,
      momentos 009, candidato só-reajuste avaliado, 1 estágio via
      re-codificação exata)
- [x] T004 Testes de guarda/taxa/determinismo/validação
- [x] T005 Benchmark sintético + relatório com ressalvas
- [x] T006 Converge com números reais e leitura honesta
- [x] T007a Escala 4096 sintética registrada (benchmark rodou no
      tamanho padrão 4096; ganho 2 estágios −0,31% vs beam-joint+par)
- [ ] T007b Rate-distortion em tensor real — bloqueado: fixture
      D-15 G0 indisponível
