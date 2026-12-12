# Feature 035 — Converge

Kernel nativo C batch=1 (pesquisa em `benchmarks/`, produção
intocada), mesma representação/taxa, sem denso: mediana de 15,
VM compartilhada, códigos/centros sintéticos.

| Shape | Estágios | NumPy | Native C | Speedup |
|---|---:|---:|---:|---:|
| 512x2048 | 2 | 3,822 ms | 0,515 ms | 7,43x |
| 512x2048 | 4 | 7,492 ms | 1,076 ms | 6,96x |
| 2048x512 | 4 | 2,783 ms | 0,522 ms | 5,33x |
| 4096x4096 | 4 | 32,955 ms | 6,943 ms | 4,75x |

Erro máx vs NumPy <= 3,93e-06. Memória extra: tabela K floats
+ 1 estágio de centros fp32 (~9 KB), independente de m*n.
OpenMP (blocos de linhas) mediu mais lento nesta VM e foi
descartado. Baselines FP16/INT no relatório são os kernels de
produção como estão (FP16 converte denso p/ fp32 por chamada).

Não comprovado: qualidade de modelo, inferência completa,
encode, batch>1, portabilidade/build empacotado, G0-09 (sem
cargo nesta VM). **D-15 G0 segue NÃO aprovado.** Próximo passo
natural: validar o kernel nativo no tensor/modelo real e
especificar promoção a produção.

Testes: 5 novos OK. Suíte completa: 279 testes, 1 falha
pré-existente na main 9725ce8 e alheia a esta feature
(`test_adaptive_pair` smoke: variantes do feature018.py
divergem do esperado no teste; nenhum arquivo rastreado foi
tocado por esta feature).

Renumerada de 029 para 035 na publicação (029 ocupada pela evidência Pythia-410m; 034 em andamento local). Números medidos na rodada original sobre main 9725ce8; testes revalidados sobre main 92e7849 (5/5 OK).
