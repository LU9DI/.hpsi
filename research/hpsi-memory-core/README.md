# HPSI Memory Core — pressure, concurrent streaming, Execution Core

> **Integration (no new experiment):** the canonical modules live in the
> `hpsi/memory/` package (`memory_core`, `weights_stream`,
> `universal_format`, `layer_stream`, `pressure_stream`,
> `execution_core`, `attention_core`), with a single configuration in
> `hpsi/memory/config.py` (historical values, no retuning) and registration
> in `pyproject.toml` (`hpsi.memory` + the `memory` extra for NumPy). The
> tests live in `tests/test_*_core.py`/`test_p1_fixes.py` etc. and run
> in CI (`unittest discover -s tests`); before, they lived in this directory and
> CI never ran them. This directory holds research benchmarks/results;
> the same-named `*.py` files here are compatibility shims
> that alias `hpsi.memory.*` for the old benchmarks.

Universal HPSI alignment (PR #195, `research/hpsi-visao-universal/`):
front 4 (on-demand block execution + Memory Manager), phases P3/P4,
future modules `hpsi-memory`/`hpsi-runtime`. Represent ≠ load ≠
execute: this slice only proves loading/executing opaque blocks on CPU/file.
It does not duplicate a format (a local research manifest, not a new format), does not
declare a gate/G0/G1, no GPU/MoE/KV/distributed.

Implemented, in this order:
1. Real pressure: byte budget, fail-closed admission, LRU, pinning,
   oversized bypass only opt-in, RSS guard, post-eviction recovery and
   CRC32+SHA256 fail-closed integrity; `RLIMIT_AS` in a subprocess.
2. Concurrent streaming: double-buffer prefetch with a bounded queue and
   workers, order preserved, producer×compute overlap measured.
3. Deterministic integer Execution Core: checksum, i8 sum of squares,
   exact i8 matvec over tiles, no float and no materializing dense.

Telemetry: maximum RSS, minor/major page faults, bytes read, p50/p95
latency, time blocked on I/O, compute, overlap, hits/misses/evictions.

Run (from the repo root): `python3 -m unittest tests.test_memory_core -v`
and, in this directory, `python3 benchmark.py`.

## Real weights (next slice)
`weights_stream.py`: real safetensors as MemoryCore blocks (no new
format), chunk ≤ budget, sha256 integrity pinned on the 1st read and
checked post-eviction, deterministic fp16 matvec by row tiles without
materializing dense. Pythia-410m benchmark (364 tensors, 911.331.760 B,
1.112 blocks) with an 8MiB budget: peak resident = budget, 1.103
evictions, 1024×1024 matvec executed under pressure. Real bug found and
fixed: eager submission of all loads materialized the stream in
futures (RSS 928MiB); bounded submission window → max RSS ~34MiB.
Run: `python3 benchmark_real.py <model.safetensors>`.

## Universal: persistent manifest + quantized Execution Core
GPT order: real quantized tensor first, manifest afterwards — both in this
slice. `universal_format.py`: converts safetensors → universal directory
(`payload.bin` symmetric INT8 per row/group of 128 + persistent
self-hashed `manifest.json`, magic/version, CRC32+SHA256 per block, hashed
payload, atomic write, fail-closed on tampering/version). Reopening uses
only the manifest. `matvec_q8_stream` executes by dequantizing group by group under
MemoryCore, without dequantizing/materializing the whole tensor, deterministic,
explicit failure on incompatible shape/dtype. Deterministic synthetic
benchmark 1024×1024 fp16, 256KiB budget: peak resident =
budget, ratio 1,92× vs source (payload+manifest), max rel. error 8,5%
vs fp16 matvec. Real weights: opt-in test `HPSI_REAL_SAFETENSORS`.
Run: `python3 benchmark_universal.py <model.safetensors> <out_dir>`.

**Budget ≠ total RSS:** the budget (e.g. 8MiB) limits only the payload
blocks resident in MemoryCore (`peak_resident_bytes ≤ budget`).
`rss_max_bytes` is the RSS of the whole process (interpreter, manifest,
buffers, code) and is not limited by the budget — hence RSS ~34MiB
with an 8MiB budget on real weights. The hard process limit is `RLIMIT_AS`.

## Universal v2 — real quantized error (27/12/2026)
Asymmetric INT8 group-64 with MSE clip, zero included in the interval, streaming payload/hash in writer and reader, v1 read-compatible. Real Pythia-410m tensor `gpt_neox.layers.0.attention.dense.weight` extracted by HTTP range, 256 KiB budget: relative RMS **0,551%** (predefined tolerance ≤1%), max_rel 0,492%, cosine 0,999985, ratio 1,81×, peak resident = budget, 3 evictions, max RSS ~21,5 MB. Detail in `resultado_real_universal.json`. No gate/G1.

## Full Pythia-410m layer (27/12/2026)
`layer_stream.py`: full GPT-NeoX layer (LN, causal attention 16 heads,
rotary 16, GELU MLP, parallel residual) streaming universal quantized vs
FP16, deterministic seq=4, 256KiB budget, without fully loading the weights.
Predefined GPT criterion: relative RMS ≤1%, peak resident ≤ budget,
manifest/payload hashes verified and reproducible. Real layer 0 result
(13 tensors, extracted by HTTP range with `fetch_layer.py`, weights outside the
repo): RMS **0,383%**, cosine 0,999993, ratio 1,81×, peak resident =
262.144 B, 200 evictions, identical hashes on rewrite. Detail in
`resultado_camada.json`. No gate/G1; next: Transformer block/multiple
layers. Run: `python3 fetch_layer.py /tmp/layer0.safetensors 0` and
`python3 benchmark_layer.py /tmp/layer0.safetensors /tmp/universal`.

## Real pressure + synthetic double buffering (27/12/2026)
`pressure_stream.py` + `benchmark_pressure.py`: 8 layers × 16 blocks ×
512 KiB = 64 MiB, resident budget 1 MiB (2 buffers), RSS budget
32 MiB, RLIMIT_AS 160 MiB, fresh subprocess/run, 3 reps/mode. Local
PASS (steady-state page cache): I/O wait −80,6% (0,345→0,067 s), throughput
195,6→225,0 MiB/s, layer p95 41,2→37,8 ms, peak RSS 18,4 MiB, identical
hash 6/6, 100 cycles growth 24 KiB. Informative cold-cache
also favorable. Detail in `resumo_pressao.md`/`resultado_pressao.json`.
No gate/G1. Run: `python3 benchmark_pressure.py`.

## Quantized multilayer Execution Core + streaming (synthetic)
`execution_core.py`: 12 residual MLP layers (LN→W1→GELU→W2), hidden 512,
seq 16, INT8 group 16 (group 64 measured rel. RMS 1,102% >1%; group 16 = 0,853%
with +25% scales in the 7,50 MiB/96-block payload). Double-buffer producer
(preadv+SHA256 fail-closed+dequant) overlapped with compute; baseline without
streaming = resident quantized weights with serial dequant+compute;
full FP32 reference in memory. Local PASS: throughput 207,4 vs
197,7 tok/s (×1,049, median of 3 reps in alternating order), peak RSS 36,2 MiB
(budget 64 MiB; resident 0,66 MiB), identical hash across 3 reps and equal to the
baseline, corruption/truncation/reordering fail-closed, 100 cycles
growth 24 KiB. No gate/G1. Detail in
`resumo_execution.md`/`resultado_execution.json`.
Run: `python3 benchmark_execution.py`.
