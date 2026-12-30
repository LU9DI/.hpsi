# HPSI — adopted vision (maintainer decision, 25/12/2026)

Universal infrastructure for representation, compression, storage and
efficient execution of models, dense and MoE, from 14B to 1,2T scale,
prepared from the architecture onward. Original idea preserved: compacted
structures, selective access, custom operations, verifiable validation.

## Claim rule (inviolable)
Three separate achievements, never confused:
1. **Represent** — store/describe the model in the format.
2. **Load** — make components available with limited resources.
3. **Execute** — correct inference with measured useful performance.
Support for a scale/family is only declared after the corresponding measured
gate. Converting a 1,2T file is not supporting 1,2T. Today, real
evidence: Qwen2.5-7B approved at the measured gate (3,878×, PPL +1,04%);
Qwen2.5-14B current method failed (+33,55%, 2,91×). Everything else is
architecture/hypothesis.

## Objectives
Representation independence; scalability; efficiency (storage,
memory, latency, transfer, energy); adaptability;
verifiability; portability (CPU without mandatory GPU).

## Five initial fronts (concentrated implementation)
1. Adaptive precision (global error budget) — `hpsi-adaptive-precision/`
2. Compact residual correction — `hpsi-seis-mecanismos/`
3. Hierarchical format (blocks, metadata, index, hash/Merkle)
4. On-demand block execution (+ Memory Manager/KV)
5. Independent verification (integrity, numerics, reproducibility, fail-closed)

## Long-term vision (20 capabilities)
Adaptive precision; global error budget; compact residual; isolated
outliers; intelligent calibration; hierarchical format; per-block
indexes/integrity; on-demand execution; hierarchical memory; intelligent
cache; adaptive KV; hybrid CPU/GPU; tensor/pipeline/expert parallelism; MoE;
weight streaming; autotuning; multi-objective optimization (Pareto
quality/speed/memory/energy); independent verification;
incremental recompression; generalization across architectures. Multimodal:
later phase, architecture prepared, nothing implemented before a proven LLM.

## Modules (explicit contracts, one central representation)
hpsi-format, hpsi-quant, hpsi-calibration, hpsi-optimizer, hpsi-runtime,
hpsi-memory, hpsi-scale-engine, hpsi-moe, hpsi-verifier, hpsi-benchmark,
hpsi-adapters, hpsi-cli (inspect/analyze/compress/optimize/convert/verify/
benchmark/run/profile/recover). Without duplicating the format or a competing mechanism.

## What not to do
Train an LLM inside HPSI; format per family; mandatory GPU; raise the
precision of the whole model because of one layer; irreversible compression without origin;
optimize only PPL ignoring speed; declare 1,2T by conversion;
speculative mechanism before the basics are proven.
