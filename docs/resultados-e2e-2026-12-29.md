# HPSI E2E tudo junto (29/12/2026)

Custo zero local, sem nova corrida GPU/Kaggle. Combinação determinística
de números medidos: contexto multi-turno (-83,8% vs grep+dedup, recall
AST 100%) + especulativo fixo K=5 RTT Kaggle Qwen3-8B Q4_K_M
(equivalência empírica observada, nunca garantia bit a bit).
Tempo total modelado declarado (prefill 2000 tok/s declarado).
Entrada grande = arquivo/contexto colado inteiro, por isso -99,6%
nesta régua; régua conservadora medida vs grep+dedup é -83,8%.

Gate pré-registrado no script antes de rodar. Delta isolado ao lado
do combinado, mesmo prompt/RTT (codigo+repetitivo+prosa, RTT 0/20/50).

Agregado tempo total: RTT0 baseline 18,38s, só contexto 5,68s,
só especulativo 19,54s (+6,3%, fixo perde sem RTT), combinado 6,55s.
RTT20: 23,17 / 9,27 / 21,60 / 8,10s. RTT50: 32,44 / 16,22 /
27,26 / 12,34s (combinado 2,63× vs baseline).
Entrada 21.731 → 88 tokens; saída 288 → 216 (-25%, diff código).

Veredito: PASS_E2E_COMBINADO. Commit privado: e9fe0fe01a1d555a88144e41869344aa719b9470
(LU9DI/hpsi-core-private). dirty:true declarado (harness novo).
