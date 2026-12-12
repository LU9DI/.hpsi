# Feature 025 — Converge

Implementado conforme spec: `train_additive_multirestart` ganha
`triple_joint_passes: int = 0` e `triple_shortlist: int = 8`
(validados antes de treinar). Com `triple_joint_passes >= 1`, o
pipeline final de baseline e finalista guloso acrescenta, depois
do par, `refine_additive_triple_joint` (016) com o mesmo
`moments`; restarts não-finalistas não pagam triple-joint e a
seleção segue gulosa (014). Default 0 reproduz a Feature 022 bit
a bit. Como triple-joint é guardado por passe (016) e é o último
passo, o resultado nunca é pior que o mesmo multi-restart com
`triple_joint_passes=0` (prometido, diferente do joint da 022) nem
que o pipeline de 1 restart com a mesma configuração. Abaixo de
3 estágios é no-op herdado da 016. Sem mudança de formato, taxa
ou kernel; D-15 G0 segue não aprovado e nenhum fixture sintético
substitui o gate. (Numerada 025: nasceu 023, mas a entropia de
uso dos códigos mergeou como 023, PR #22, e o fixture canônico
como 024, PR #23; base rebaseada sobre a main 452f309.)

Benchmark sintético registrado em
`benchmarks/results/feature025.md` (script
`benchmarks/feature025.py`, pasta separada): matriz gaussiana
i.i.d. `generate_matrix(512, 512, seed=7)`, mr4 init misto,
treino `sample_size=16384, iterations=10`, beam 8, joint1, par
1 passe shortlist 16, triple-joint 0 vs 1 passe shortlist 8,
batch held-out 64, mesma taxa nos dois lados:

| Estágios | Bits/peso | MSE triple0 | MSE triple1 | ΔMSE | Held-out rel. L2 triple0 → triple1 |
|---|---|---|---|---|---|
| 3 | 3,384 | 4,8880e-05 | 4,7916e-05 | −1,97% | 0,15866 → 0,15720 (−0,92%) |
| 4 | 4,509 | 1,4279e-05 | 1,3832e-05 | −3,13% | 0,08584 → 0,08452 (−1,54%) |

Leitura honesta: nesta seed sintética, triple-joint no pipeline
final compra distorção na mesma taxa sobre beam-joint+par, e o
held-out melhora junto — a hipótese da spec se confirma aqui,
com ganho maior em 4 estágios (mais trios disponíveis). O MSE
triple0 em 4 estágios reproduz exatamente o da Feature 022
(1,4279e-05), conferindo a compatibilidade do default. Tempos de
encode do relatório são de VM compartilhada sob contenção
(159/109 s em 3 estágios — triple1 "mais rápido" é ruído de
escalonamento, não ganho; 266/454 s em 4) e valem só como ordem
de grandeza; o custo estrutural é o divulgado na spec (2×
refinamento de trios + 1 refit por passe e candidato final).
Nada aqui mede tensor real: o relatório foi gerado antes do
merge da Feature 024, que encontrou o fixture canônico (G0
segue não aprovado); medir triple-joint no tensor real da 024 é
o próximo passo natural e segue aberto, assim como escala 4096
(T006). Trocar o default exigiria mais seeds e o tensor real.

Testes: `tests/test_triple_joint_multirestart.py` (8 testes:
default bit a bit vs pipeline 022, restarts=1 idêntico ao
pipeline único, guardas vs 1 restart e vs triple0, no-op abaixo
de 3 estágios, determinismo, ponderado com guarda, validação,
smoke do benchmark), 8/8 OK. Suíte completa OK sobre a base
452f309 (282 testes, exit 0).

Segue aberto: triple-joint em todos os restarts / seleção
pós-refinamento, 4-opt, beam-joint em todos os restarts,
triple-joint e demais pipelines no tensor real (024) e em escala
4096, integridade/descritor atrás de D1–D5 (Feature 007),
lookup por linhas atrás da decisão de linhagem.
