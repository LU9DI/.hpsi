# Feature 022 — beam-joint no pipeline final do multi-restart

Origem: itens abertos dos converges 015–021 ("beam-joint por
restart") e 019–021 ("medir k-means++/misto sob beam-joint"). O
pipeline final do multi-restart (014) é beam (011) + par (013) sobre
baseline e finalista guloso; nenhum passo reajusta centros para os
códigos do beam nesse pipeline, embora beam-joint (012) faça isso
fora dele. Hipótese a medir, não assumida: alternar beam-joint antes
do par, só nos dois candidatos finais (não em todos os restarts, por
custo), compra distorção na mesma taxa — e o init misto (021) mantém
ou não o empate com o puro sob esse pipeline mais forte. Sem fixture
real (D-15 G0 bloqueado; nenhum fixture sintético substitui o gate),
sem mudança de formato/taxa/kernel, sem decisão D1–D5 nem de
linhagem. Default desligado, reproduzindo a 021 exatamente.

## Requisitos

- FR-001: `joint_passes: int = 0` em `train_additive_multirestart`.
  Com `joint_passes >= 1`, o pipeline final de baseline e finalista
  vira beam -> `refine_additive_beam_joint(passes=joint_passes,
  beam_width=beam_width, moments=moments)` -> par (se
  `pair_passes >= 1`). Seleção do finalista segue gulosa (014);
  restarts não-finalistas não pagam beam-joint.
- FR-002: Guarda preservada: baseline e finalista usam o mesmo
  `joint_passes`, logo o resultado nunca é pior que o pipeline de
  1 restart com a mesma configuração (incl. init: misto guarda
  contra 1 restart Forgy com joint). `joint_passes=0` reproduz a
  021 bit a bit; `restarts=1` com joint é exatamente esse pipeline
  único. Como beam-joint e par são guardados, joint nunca piora o
  pipeline final de um mesmo conjunto de codebooks vs `joint_passes=0`
  antes do par; contra o resultado final com par a comparação é
  medida, não prometida (o par parte de pontos diferentes).
- FR-003: Determinístico dadas as seeds; plain e ponderado por
  momentos (009) compõem.
- FR-004: Validação antes de treinar: `joint_passes` inteiro
  `>= 0`, senão `ValueError`/`TypeError` como os demais parâmetros.
- FR-005 (custo divulgado): encoder-only. Por candidato final,
  beam-joint custa até `joint_passes + 1` beam encodes extras +
  refits `O(stages*m*n)` (012); no máximo 2 candidatos finais.
- FR-006: Medição honesta: benchmark sintético rotulado em
  `benchmarks/feature022.py`, mesma taxa, mr4 misto joint0 vs mr4
  misto joint1 vs mr4 Forgy joint1, 2 e 4 estágios. Sem claim real.

## Clarificações

- Beam-joint em todos os restarts (seleção pós-joint) segue aberto:
  custo `restarts` x beam-joint; esta feature mede a versão barata.
- Trocar default exigiria mais seeds/escalas e tensor real (G0).
