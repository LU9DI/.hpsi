# Feature 025 — triple-joint no pipeline final do multi-restart

Origem: item aberto do converge da Feature 022 ("triple-joint no
pipeline final do multi-restart"). O pipeline final atual (014/021/
022) é beam (011) -> beam-joint opcional (012) -> par (013) sobre
baseline e finalista guloso; nenhum passo reotimiza trios de códigos
nem reajusta centros para códigos refinados nesse pipeline, embora
triple-joint (016) faça isso fora dele e tenha medido ganho sobre
beam-joint+par+triplo em pipeline único. Hipótese a medir, não
assumida: acrescentar triple-joint depois do par, só nos dois
candidatos finais (não em todos os restarts, por custo), compra
distorção na mesma taxa sobre o pipeline da 022 com `joint_passes=1`.
Benchmark sintético rotulado (nenhum fixture sintético
substitui o gate), sem mudança de formato/taxa/kernel, sem decisão
D1–D5 nem de linhagem. Default desligado, reproduzindo a 022
exatamente. Abaixo de 3 estágios não há trio: triple-joint (016)
retorna a entrada inalterada, comportamento herdado e divulgado.

## Requisitos

- FR-001: `triple_joint_passes: int = 0` e
  `triple_shortlist: int = 8` em `train_additive_multirestart`.
  Com `triple_joint_passes >= 1`, o pipeline final de baseline e
  finalista acrescenta, depois do par (se houver),
  `refine_additive_triple_joint(passes=triple_joint_passes,
  shortlist=triple_shortlist, moments=moments)`. Seleção do
  finalista segue gulosa (014); restarts não-finalistas não pagam
  triple-joint.
- FR-002: Guardas preservadas e uma a mais que a 022: baseline e
  finalista usam a mesma configuração, logo o resultado nunca é
  pior que o pipeline de 1 restart com a mesma configuração
  (incl. init/joint). Como triple-joint é guardado por passe
  (016) e é o último passo, cada candidato final nunca piora vs
  seu resultado pré-triple; logo o resultado também nunca é pior
  que o mesmo multi-restart com `triple_joint_passes=0` — aqui a
  comparação é prometida, não só medida (diferente do joint da
  022, cujo par posterior parte de outro ponto).
  `triple_joint_passes=0` reproduz a 022 bit a bit; `restarts=1`
  com triple-joint é exatamente esse pipeline único; estágios < 3
  com triple-joint reproduzem o pipeline sem ele.
- FR-003: Determinístico dadas as seeds; plain e ponderado por
  momentos (009) compõem.
- FR-004: Validação antes de treinar: `triple_joint_passes`
  inteiro `>= 0` e `triple_shortlist` inteiro em
  `1..MAX_CODEBOOK_K`, senão `ValueError`/`TypeError` como os
  demais parâmetros — inclusive com `triple_joint_passes=0`
  (shortlist inválida não passa silenciosa).
- FR-005 (custo divulgado): encoder-only. Por candidato final e
  passe, triple-joint custa 2x refinamento de trios (015) + 1
  refit `O(stages*m*n)` (016); no máximo 2 candidatos finais.
  Abaixo de 3 estágios o custo é zero (retorno imediato da 016).
- FR-006: Medição honesta: benchmark sintético rotulado em
  `benchmarks/feature025.py`, mesma taxa, mr4 misto joint1
  triple-joint0 vs triple-joint1, 3 e 4 estágios (2 estágios é
  no-op por construção, coberto por teste, não por benchmark).
  Sem claim real.

## Clarificações

- Triple-joint em todos os restarts / seleção pós-refinamento,
  4-opt e beam-joint em todos os restarts seguem abertos; esta
  feature mede a versão barata (só candidatos finais).
- Trocar default exigiria mais seeds/escalas e tensor real (G0).
