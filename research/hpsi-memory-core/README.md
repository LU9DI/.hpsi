# HPSI Memory Core — pressão, streaming concorrente, Execution Core

> **Integração (sem experimento novo):** os módulos canônicos vivem no
> pacote `hpsi/memory/` (`memory_core`, `weights_stream`,
> `universal_format`, `layer_stream`, `pressure_stream`,
> `execution_core`, `attention_core`), com configuração única em
> `hpsi/memory/config.py` (valores históricos, sem retuning) e registro
> em `pyproject.toml` (`hpsi.memory` + extra `memory` p/ NumPy). Os
> testes vivem em `tests/test_*_core.py`/`test_p1_fixes.py` etc. e rodam
> no CI (`unittest discover -s tests`); antes ficavam neste diretório e
> o CI nunca os executava. Este diretório guarda benchmarks/resultados
> de pesquisa; os `*.py` homônimos aqui são shims de compatibilidade
> que aliasam `hpsi.memory.*` para os benchmarks antigos.

Alinhamento HPSI universal (PR #195, `research/hpsi-visao-universal/`):
frente 4 (execução por blocos sob demanda + Memory Manager), fases P3/P4,
módulos futuros `hpsi-memory`/`hpsi-runtime`. Representar ≠ carregar ≠
executar: este slice prova só carregar/executar blocos opacos em CPU/arquivo.
Não duplica formato (manifest local de pesquisa, não formato novo), não
declara gate/G0/G1, sem GPU/MoE/KV/distribuído.

Implementado, nesta ordem:
1. Pressão real: orçamento em bytes, admission fail-closed, LRU, pinning,
   bypass oversized só opt-in, guarda RSS, recuperação pós-eviction e
   integridade CRC32+SHA256 fail-closed; `RLIMIT_AS` em subprocesso.
2. Streaming concorrente: prefetch double-buffer com fila limitada e
   workers, ordem preservada, overlap produtor×compute medido.
3. Execution Core determinístico inteiro: checksum, soma de quadrados i8,
   matvec i8 exato sobre tiles, sem float e sem materializar denso.

Telemetria: RSS máximo, page faults minor/major, bytes lidos, latência
p50/p95, tempo bloqueado em I/O, compute, overlap, hits/misses/evictions.

Rodar (da raiz do repo): `python3 -m unittest tests.test_memory_core -v`
e, neste diretório, `python3 benchmark.py`.

## Pesos reais (slice seguinte)
`weights_stream.py`: safetensors real como blocos MemoryCore (sem formato
novo), chunk ≤ orçamento, integridade sha256 pinada na 1ª leitura e
conferida pós-eviction, matvec fp16 determinístico por tiles de linha sem
materializar denso. Benchmark Pythia-410m (364 tensores, 911.331.760 B,
1.112 blocos) com orçamento 8MiB: residente pico = orçamento, 1.103
evictions, matvec 1024×1024 executado sob pressão. Bug real achado e
corrigido: submissão eager de todos os loads materializava o stream em
futures (RSS 928MiB); janela de submissão limitada → RSS máx ~34MiB.
Rodar: `python3 benchmark_real.py <model.safetensors>`.

## Universal: manifest persistente + Execution Core quantizado
Ordem GPT: tensor quantizado real primeiro, manifest depois — ambos neste
slice. `universal_format.py`: converte safetensors → diretório universal
(`payload.bin` INT8 simétrico por linha/grupo de 128 + `manifest.json`
persistente auto-hashado, magic/versão, CRC32+SHA256 por bloco, payload
hashado, escrita atômica, fail-closed em adulteração/versão). Reabrir usa
só o manifest. `matvec_q8_stream` executa dequantizando grupo a grupo sob
MemoryCore, sem desquantizar/materializar o tensor integral, determinístico,
falha explícita em shape/dtype incompatível. Benchmark sintético
determinístico 1024×1024 fp16, orçamento 256KiB: residente pico =
orçamento, ratio 1,92× vs fonte (payload+manifest), erro rel. máx 8,5%
vs matvec fp16. Pesos reais: teste opt-in `HPSI_REAL_SAFETENSORS`.
Rodar: `python3 benchmark_universal.py <model.safetensors> <out_dir>`.

**Budget ≠ RSS total:** o orçamento (ex. 8MiB) limita só os blocos de
payload residentes no MemoryCore (`peak_resident_bytes ≤ budget`).
`rss_max_bytes` é o RSS do processo inteiro (interpretador, manifest,
buffers, código) e não é limitado pelo orçamento — por isso RSS ~34MiB
com budget 8MiB nos pesos reais. Limite duro de processo é `RLIMIT_AS`.

## Universal v2 — erro quantizado real (27/12/2026)
INT8 assimétrico grupo-64 com clip MSE, zero incluído no intervalo, payload/hash em streaming no writer e leitor, compatível leitura v1. Tensor real Pythia-410m `gpt_neox.layers.0.attention.dense.weight` extraído por HTTP range, budget 256 KiB: RMS relativo **0,551%** (tolerância pré-definida ≤1%), max_rel 0,492%, cosseno 0,999985, ratio 1,81×, peak residente = budget, 3 evictions, RSS máx ~21,5 MB. Detalhe em `resultado_real_universal.json`. Sem gate/G1.

## Camada completa Pythia-410m (27/12/2026)
`layer_stream.py`: camada GPT-NeoX completa (LN, atenção causal 16 heads,
rotary 16, MLP GELU, residual paralelo) streaming quantizado universal vs
FP16, seq=4 determinística, budget 256KiB, sem carga integral dos pesos.
Critério pré-definido GPT: RMS relativo ≤1%, peak residente ≤ budget,
hashes manifest/payload verificados e reproduzíveis. Resultado real camada 0
(13 tensores, extraídos por HTTP range com `fetch_layer.py`, pesos fora do
repo): RMS **0,383%**, cosseno 0,999993, ratio 1,81×, peak residente =
262.144 B, 200 evictions, hashes idênticos em reescrita. Detalhe em
`resultado_camada.json`. Sem gate/G1; próximo: bloco Transformer/múltiplas
camadas. Rodar: `python3 fetch_layer.py /tmp/layer0.safetensors 0` e
`python3 benchmark_layer.py /tmp/layer0.safetensors /tmp/universal`.

## Pressão real + double buffering sintético (27/12/2026)
`pressure_stream.py` + `benchmark_pressure.py`: 8 camadas × 16 blocos ×
512 KiB = 64 MiB, orçamento residente 1 MiB (2 buffers), orçamento RSS
32 MiB, RLIMIT_AS 160 MiB, subprocesso novo/run, 3 reps/modo. PASS local
(steady-state page cache): espera I/O −80,6% (0,345→0,067 s), throughput
195,6→225,0 MiB/s, p95 camada 41,2→37,8 ms, RSS pico 18,4 MiB, hash
idêntico 6/6, 100 ciclos crescimento 24 KiB. Cold-cache informativo
também favorável. Detalhe em `resumo_pressao.md`/`resultado_pressao.json`.
Sem gate/G1. Rodar: `python3 benchmark_pressure.py`.

## Execution Core multicamada quantizado + streaming (sintético)
`execution_core.py`: 12 camadas MLP residuais (LN→W1→GELU→W2), hidden 512,
seq 16, INT8 grupo 16 (grupo 64 mediu RMS rel. 1,102% >1%; grupo 16 = 0,853%
com +25% de scales no payload de 7,50 MiB/96 blocos). Produtor double-buffer
(preadv+SHA256 fail-closed+dequant) sobreposto ao compute; baseline sem
streaming = pesos quantizados residentes com dequant+compute seriais;
referência FP32 integral em memória. PASS local: throughput 207,4 vs
197,7 tok/s (×1,049, mediana 3 reps ordem alternada), RSS pico 36,2 MiB
(orçamento 64 MiB; residente 0,66 MiB), hash idêntico 3 reps e igual ao
baseline, corrupção/truncamento/reordenação fail-closed, 100 ciclos
crescimento 24 KiB. Sem gate/G1. Detalhe em
`resumo_execution.md`/`resultado_execution.json`.
Rodar: `python3 benchmark_execution.py`.
