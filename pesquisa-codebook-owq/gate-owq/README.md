# HPSI gate OWQ 0,5% + RVQ hier4 — pacote GPU (custo zero, sem merge)

Preparado 2026-12-22 a partir do proxy CPU (`../RELATORIO_QTIP_OWQ_CPU.md`):
OWQ 0,5% + RVQ hier4 venceu hier4 puro no cenário outlier (proxy 0,760×)
sem piorar no neutro (0,991×); QTIP aprox. descartado (1,55–1,60× pior,
não refuta o QTIP oficial). **Proxy não aprova PPL nem FINAL_GO.**
Estado externo: ModelScope GPU Failed por capacidade (quota 34h57m
intacta), Nebius US$25 em revisão, AMD US$100 aguardando OK de Lucas.
Nada aqui cadastra, assina, paga ou mergeia.

## Candidato e accounting exato

RHT bloco-256 + sinais, RVQ dim-8 4×256 (4,0 bpw), escala hier4
(RMS linha FP16 + razão log2 4 bits/bloco-32), 0,5% das colunas por
projeção salientes exatas BF16 (score diag(H)·energia da coluna;
embed por energia, lookup não tem Hessiana). Índices RVQ das salientes
**mantidos** (vetor dim-8 mistura colunas): bpw = 4,131 + 0,5%×16 +
metadados exatos (ids uint16, codebooks/RMS embed+lm_head, arredondamento
de k por projeção) = **4,2124 bpw / 3,798×** — nominal 4,211 do proxy,
delta declarado. Fecha teto 4,25 bpw e gate ≥3,50×; 1% estouraria
(4,29). Artefato real por matriz (`.npz` opcional): índices uint8,
escalas hier4 empacotadas, codebooks FP16, salientes BF16+ids; a
reconstrução medida é `decode(artefato)`, não simulação ideal.

Dois modos OWQ, mesmo bpw, comparados no smoke: `owq_override`
(fiel ao proxy: RVQ em W inteiro, salientes sobrescritas exatas) e
`owq_residual` (RVQ em W com salientes zeradas; não medido no proxy).
Regra pré-declarada: menor proxy mediano nas 14 projeções vence;
empate dentro de 2% → override. A corrida completa usa o vencedor.

## Comando único (Nebius NVIDIA = AMD ROCm = ModelScope)

```bash
cd gate-owq
bash run_gate.sh dry                                   # CPU, sem download
CONFIRM_FREE_CREDIT=1 bash run_gate.sh smoke           # 2 camadas reais
CONFIRM_FREE_CREDIT=1 bash run_gate.sh full            # smoke+48 cam.+PPL
# full fatiado R$0 em sessoes curtas (smoke vencido nao repete):
CONFIRM_FREE_CREDIT=1 STOP_AFTER_LAYER=7  bash run_gate.sh full
CONFIRM_FREE_CREDIT=1 STOP_AFTER_LAYER=15 bash run_gate.sh full  # retoma
CONFIRM_FREE_CREDIT=1 bash run_gate.sh full                      # ate PPL
```

`CONFIRM_FREE_CREDIT=1` só depois de confirmar crédito gratuito
visível e **sem cartão** (Nebius aprovado / AMD aprovado por Lucas /
ModelScope GPU liberada). Pediu pagamento ou cartão: parar e reportar.
O script confere disco ≥40 GB e GPU visível (torch CUDA ou ROCm via
`torch.cuda`), roda testes+accounting, gera tokens WikiText2
train 8192 (calibração) e test 16384 (eval, disjunto), smoke com
aborto cedo, e só gasta a corrida completa se o smoke vencer
(OWQ < hier4 e < LDLQ na mediana, bpw ≤4,25). Variáveis:
`METHOD=`, `MAX_HOURS=` (teto desta sessão, para após checkpoint),
`RESUME_DIR=checkpoint_owq` (default), `STOP_AFTER_LAYER=K`,
`CHECKPOINT_EVERY=N` (default 1), `SAVE_ARTIFACT=0` (desliga
checkpoint/resume), `ALLOW_CPU=1` (não usar no real sem decisão
consciente).

**Checkpoint/resume (decisão R$0 de Lucas, 2026-12-22):** o smoke real
venceu (2 camadas, 7.647 s, `owq_override`) mas o full de 48 não cabe
numa sessão gratuita (~17 h estimadas só nas camadas). Após cada
camada o full grava em `RESUME_DIR`, atomicamente e com o manifesto
como commit point: artefatos `.npz` das matrizes prontas, hidden de
calibração+eval float32 exato (~500 MB, só o mais recente), estado do
RNG, PPL baseline BF16 e fingerprint (método/seed/config/hash dos ids
calib+eval). Repetir o mesmo comando valida o fingerprint — config
diferente recusa o resume — e continua da próxima camada sem repetir
baseline, embed nem camadas prontas; crash no meio de uma camada só
refaz aquela camada. `lm_head` também checkpointa antes do PPL, que
pode rodar em sessão separada. Parada por `STOP_AFTER_LAYER`/
`MAX_HOURS` devolve `status: INCOMPLETO_CHECKPOINT`, `gate: null`,
`final_go: false`. Pré-requisito: `RESUME_DIR` e
`resultado_gate_smoke.json` precisam sobreviver entre sessões (no
ModelScope, manter sob `/mnt/workspace/`; se a instância nova não
enxergar o disco anterior, baixar/subir a pasta `checkpoint_owq`).
Equivalência resume=contínuo provada em teste sintético (PPL, bytes e
proxy idênticos).

**Import de checkpoint legado (STOP7, camadas 0–6 sem manifesto):** a
corrida anterior ao resume salvou só `checkpoint_full.jsonl` +
`artefato/*.npz` (sem manifesto/hidden), então repetir o comando
recomeçaria do zero. Agora o full detecta esse legado e **recusa sem
sobrescrever** até o operador declarar a mesma config com
`IMPORT_LEGACY=1` (aponte `RESUME_DIR`/`CHECKPOINT_JSONL`/
`SAVE_ARTIFACT_DIR` p/ onde o checkpoint mora, ex. sob
`/mnt/workspace/` no ModelScope). O import preserva os `.npz` prontos
byte a byte, reconstrói o hidden decodificando embed+camadas prontas
(sem requantizar), refaz só o PPL baseline, replaya os sorteios de
subamostra do RNG, deduplica linhas idênticas do jsonl, ignora
artefato parcial não-commitado da camada seguinte e grava manifesto
v2 com hash-chain — daí continua da camada 7. Manifesto presente mas
hidden ausente também reconstrói o hidden dos artefatos. Provado em
teste sintético CPU: import=contínuo (PPL/bytes/proxy idênticos,
`calib_rows` < tokens p/ exercitar o replay do RNG), legado sem flag
recusa sem tocar nos arquivos, fingerprint divergente após o import
recusa. Próxima sessão GPU (custo zero confirmado, sem cartão):

```bash
cd .hpsi/pesquisa-codebook-owq/gate-owq   # branch do PR #194
CONFIRM_FREE_CREDIT=1 IMPORT_LEGACY=1 \
  RESUME_DIR=/mnt/workspace/checkpoint_owq \
  CHECKPOINT_JSONL=/mnt/workspace/checkpoint_full.jsonl \
  SAVE_ARTIFACT_DIR=/mnt/workspace/checkpoint_owq/artefato \
  STOP_AFTER_LAYER=15 bash run_gate.sh full   # importa 0-6, roda 7-15
CONFIRM_FREE_CREDIT=1 RESUME_DIR=/mnt/workspace/checkpoint_owq \
  CHECKPOINT_JSONL=/mnt/workspace/checkpoint_full.jsonl \
  bash run_gate.sh full                       # sessões seguintes
```

(ajustar os caminhos ao layout real salvo; `SAVE_ARTIFACT_DIR` só é
necessário se os `.npz` legados morarem fora de `RESUME_DIR/artefato`.)

## O que cada corrida mede

- **Smoke (camadas 0,1):** proxy Hessiano por projeção de hier4 /
  OWQ override / OWQ residual / LDLQ INT4 (4,125 bpw, comparação
  declarada), erro de hidden por camada vs BF16, veredito e modo
  vencedor pela regra acima. Aborto cedo se o melhor OWQ perder do
  hier4 por >5% já na camada 0.
- **Full (48 camadas + embed + lm_head, streaming, 1 camada densa
  por vez):** calibração sequencial pelas camadas quantizadas,
  checkpoint/resume por camada (acima), PPL WikiText2 test quantizado
  vs baseline BF16 no mesmo eval. **Gate: compressão ≥3,50× (3,798×)
  e bpw ≤4,25 e ΔPPL ≤ +5%** → `GATE_PASS`/`GATE_FAIL` no JSON.
  Mesmo `GATE_PASS` **não liga FINAL_GO** (`final_go: false` sempre;
  decisão separada com esta evidência).

## Arquivos

- `gate_owq.py` — accounting, encode/decode artefato, smoke, full+PPL
  (`--dry-run/--smoke/--full/--accounting-only`).
- `test_gate_owq.py` — testes CPU (accounting exato, salientes exatas,
  roundtrip artefato, pack hier4 = RVQ, OWQ>hier4 em outlier, PPL,
  schema dry-run).
- `run_gate.sh` — comando único com gates de custo zero.
- `kernel_direto.py` / `kernel_direto.c` / `test_kernel_direto.py` /
  `bench_kernel.py` / `resultado_kernel_cpu.json` — kernel direto
  CPU dense=0 e medição proxy tok/s simulado (seção acima).
- `resultado_gate_dryrun.json` — evidência dry-run sintético CPU
  (**não é evidência sobre o 14B**; prova pipeline/artefato/gate).
  Medido 2026-12-22: testes 9/9 (inclui resume=fingerprint), dry-run 84 s, proxy mediano
  vs hier4: OWQ override 0,991×, OWQ residual 0,961× (vencedor pela
  regra), LDLQ 3,531×; hidden camada 1: hier4 0,123, residual 0,117.
  O `GATE_PASS` do full-mini sintético é só prova de pipeline (PPL de
  modelo aleatório), não evidência de gate.

## Kernel direto CPU (dense=0) + tok/s simulado honesto

`kernel_direto.py` + `kernel_direto.c`: matvec de decode direto do
artefato, sem reconstruir W denso (`decode_owq` é só p/ proxy/PPL).
Truque exato: `y = Wr_q @ RHT(x com salientes zeradas) + sal_bf16 @
x[sal_ids]` — a base RVQ contribui só com colunas não-salientes e as
salientes entram exatas (vale override/residual/hier4). `Wr_q @ x_rot`
via LUT por token construída em C vetorizado + gather escalar,
escalas hier4 lidas dos nibbles empacotados, salientes em BF16.
Variante sem LUT (`matvec_c_cb`, codebook-dot) e referência numpy
incluídas; equivalência com `decode_owq(art) @ x` testada
(`test_kernel_direto.py`, 6/6). Runtime além do artefato: índices
reempacotados mesmos bytes, codebooks FP32+transpostos 64 KB/matriz,
LUT transitória ≤7,1 MB; nenhum array rows×cols.

`bench_kernel.py` mede 1 camada sintética shapes-14B residente nesta
VM (artefato aleatório; tempo depende de shape/bytes) e extrapola
48 camadas + lm_head (subconjunto medido e escalado) →
`resultado_kernel_cpu.json`. **Simulado honesto, não é o 14B nem o PC
de Lucas**: sem atenção/norms/KV/amostragem/embed (teto das
projeções), mesma camada repetida quente em cache/RAM (real faz
streaming de ~7,37 GB/token), VM compartilhada com quota de CPU
(multithread pode não escalar; todas as configs reportadas com
mediana e mínimo). Não aprova PPL/gate/FINAL_GO.

```bash
python3 test_kernel_direto.py   # equivalência + dense=0
python3 bench_kernel.py         # compila libkernel_direto.so e mede
```

## Depois da corrida

Baixar `resultado_gate_smoke.json`, `resultado_gate_full.json` e
`checkpoint_full.jsonl` antes de desligar; conferir que o gasto foi
só do crédito gratuito; desligar/apagar a instância. Reportar:
proxy mediano OWQ vs hier4/LDLQ, modo vencedor, erro de hidden,
PPL BF16 vs quantizado (Δ%), bpw/compressão, tempo e crédito.
Ressalvas: calibração 8192 tokens é pequena (proxy/PPL podem mover
com mais calibração); kmeans 120k vetores/20 iters por matriz é o
custo dominante — estimar pelo tempo do smoke antes do full
(`MAX_HOURS` protege o crédito).
