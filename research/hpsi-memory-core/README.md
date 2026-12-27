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
