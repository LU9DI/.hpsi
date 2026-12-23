# Status ModelScope — 2026-12-23

Verificação feita em 2026-12-23 às 11:34 (America/Sao_Paulo), conta `lucasbessa99`.

## Instâncias

- **GPU:** 8 cores, 32 GB RAM, 24 GB de memória de GPU (imagem `ubuntu22.04-cuda12.8.1-py311-torch2.9.1-1.35.0`). A página não exibe o nome do modelo (A10) diretamente. Status após tentativa de início: **Failed** — "We are experiencing high GPU usage volume, please try again later." Cota restante: **26h 40m** (não consumida nesta tentativa).
- **CPU:** 8 cores, 32 GB (imagem `ubuntu22.04-py311-torch2.3.1-1.35.0`), iniciada para inspecionar o workspace compartilhado `/mnt/workspace`; status **Running**, duração restante ~3h58 no momento da inspeção.

## Checkpoint `/mnt/workspace/checkpoint_full.jsonl`

- 7.430 bytes, mtime 2026-12-23 10:54:57 +08:00 (2026-12-22 23:54:57 America/Sao_Paulo).
- SHA-256: `43f0991b052ec7592459ecefc40faced4c4dd942e3597e6b4c8346b90018f73`
- 7 linhas JSON, camadas **0–6** (uma por camada), 7 projeções por camada. Chaves: `camada`, `projecoes`, `proxy_mediano`, `tempo_s`, `tempo_acumulado_s`.
- **Alerta:** `proxy_mediano` é `NaN` em todas as camadas e `proxy_hessiano` é `NaN` em 7/7 projeções de cada camada — o proxy hessiano não produziu valores finitos nesta execução.

| camada | rel_fro (min–max) | tempo_s | tempo_acumulado_s |
|---|---|---|---|
| 0 | 0,1064–0,1074 | 1522,7 | 4762,4 |
| 1 | 0,1019–0,1214 | 830,0 | 5592,4 |
| 2 | 0,1055–0,1244 | 787,7 | 6380,1 |
| 3 | 0,1062–0,1172 | 959,1 | 7339,2 |
| 4 | 0,1064–0,1119 | 750,8 | 8090,0 |
| 5 | 0,1063–0,1094 | 735,6 | 8825,6 |
| 6 | 0,1064–0,1088 | 741,8 | 9567,5 |

## Log `/mnt/workspace/gate-owq-stop7-full.log`

- 2.578 bytes, mesmo mtime do checkpoint. SHA-256: `7e864abe4f8e76a2db8064356038d85c7889ec2f8f4c7a14bf4531fccca9929`
- `STOP_AFTER_LAYER=7`: intenção de processar camadas 0–7 de 48, com checkpoint retomável; o checkpoint gravado cobre 0–6.
- Warnings de `divide by zero` / `invalid value` durante a fase quant (consistente com os `NaN` acima).
- Linha final: `max-hours atingido: checkpoint JSONL e evidencia parcial; PPL nao medido` — execução interrompida pelo limite de horas, **PPL não medido**.

## Próximos passos sugeridos

1. Investigar a causa dos `NaN` no proxy hessiano antes de retomar (divisão por zero na calibração?).
2. Retomar a partir da camada 7 quando houver GPU disponível (cota de 26h40 intacta).
3. Medir PPL ao concluir o gate.
