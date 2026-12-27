# HPSI Memory Core — pressão, streaming concorrente, Execution Core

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

Rodar: `python3 -m unittest test_memory_core -v` e `python3 benchmark.py`.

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
