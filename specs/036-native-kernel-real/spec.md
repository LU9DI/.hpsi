# Feature 036 — kernel nativo C (decode batch1) no artefato real
Origem: decode 1.4B 0,29 tok/s (numpy lookup); G0 NÃO aprovado.
Feature 034 (calibração) ativa em work-028-repo por agente
paralelo — esta feature roda em clone separado, sem tocar nela.
## Escopo
- Kernel C99 (ctypes, -O3 -march=native, sem custo/deps) para
  scaled-additive dim2/stages genérico: tabela T[s][g][K]=x_g·centro
  + gather por código com escala por grupo. Batch 1 (decode) e
  batch>1 (loop externo). Nunca materializa denso m×n.
- Correção vs scaled_additive_lookup_kernel (sintético + tensores
  reais do artefato 410m 033, fora do Git) e tempo mediano
  interleaved nas shapes reais 410m, batch 1/8/64.
- Sem push/PR/merge/release/visibilidade/force-push; nada
  deletado; modelos fora do Git; commit local curto.
## AC
- AC-001 erro rel. <1e-5 vs numpy em sintético e real.
- AC-002 speedup batch1 reportado honesto (VM compartilhada);
  se <1, declarar e não adotar.

Nota de publicação: trabalho local nasceu como Feature 035 (commit 848ec00), mas a main já tinha outra Feature 035 mergeada (PR #34, kernel sintético); renumerado para 036 sem sobrescrever nada. Kernel aqui: artefato real 410m 033. G0 NÃO aprovado.
