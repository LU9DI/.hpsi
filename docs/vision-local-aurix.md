# HPSI — Vision: a revolution for running locally; integration with Aurix

Direction recorded by the project owner on 2026-12-11: **HPSI will be
a revolution for anyone who wants to run locally; if Aurix works out,
we put HPSI in it.** This document records that direction and assesses
the technical path **without implementing premature integration** and
respecting the D-15 G0 block. No number here is a new claim:
cited measurements are those of the artifacts in `benchmarks/results/`.

## Consolidated north star of the four projects

The owner's consolidated vision (2026-12-11): **HPSI = data, Zion = network,
AEGIS = privacy, Aurix = intelligence.** HPSI is the verifiable
runtime that executes operations directly on compressed, structured
data, with hierarchical block localization, a Safetensors importer,
and built-in validation; possible applications include
tensors, AI models, inference with selective access, and less
memory. HPSI's declared challenge is to **demonstrate practical advantage
and correctness** — not to assume either.

Common principles of the four projects, which serve as the north star here:

1. Verification instead of blind trust.
2. Integrity and provenance.
3. Independence between execution and validation.
4. Resistance to failures and incorrect behavior.

And the mandatory maturity distinction: **a conceived idea,
a documented architecture, an implemented prototype, and a proven
capability are different levels**; a hypothesis is not ready technology.
The conceptual similarity between the projects **must not** become
a prematurely unified architecture: each project proves its
own hypotheses, with specific tests and criteria. For HPSI
today, honestly:

| Component | Current level |
|---|---|
| Container with addressable blocks and integrity (main, Feature 001) | Implemented and tested prototype |
| Direct-compute/lookup kernels without dense reconstruction (Features 002–006) | Implemented prototype, measured on synthetic data |
| Competitive rate–distortion at ≈2 bits/weight | Proven capability **only** on synthetic Gaussian weights vs INT2 |
| Hierarchical block localization, Safetensors importer, broad built-in validation | Architecture/prototype in the Rust lineage of the branches, not merged into main |
| Practical advantage in a real local model (quality, ms/token, memory) | Idea/hypothesis — not demonstrated |
| Integration with Aurix | Conditional idea ("if Aurix works out") — no integration implemented

## What a CPU-only local agent needs from a weight format

A local agent (Aurix, if it works out) running a language model
on CPU alone has three bottlenecks, in this practical order:

1. **Memory and disk.** The model must fit in the user's machine RAM
   and load fast. This is where a compressed container with
   random block access helps directly: weights at ≈2
   bits/weight take ~1/8 of FP16, and independent blocks allow
   reading only what is needed (e.g. embedding rows, experts) without
   scanning the file — a direction already present in the Feature
   001 container and, in the Rust lineage of the branches, in B2.1 row lookup.
2. **Latency per token (batch 1).** Token-by-token generation is
   matvec, not batched matmul: each token reads practically all
   active weights once. What matters is bytes read per token and
   gather/decode cost per weight, not large-batch throughput.
   Our batch-1 measurements (single 4096×4096 matrix, NumPy, VM):
   VQ dim 4 lookup 29,21 ms (Feature 004), additive-2 lookup
   26,63 ms and additive-4 60,94 ms (Feature 005). A real model has
   dozens of matrices of that size per layer and dozens of layers
   per token — in other words, the Python/NumPy reference kernel is
   orders of magnitude away from real-time agent use; it proves the
   math and the format, not the final speed.
3. **Quality.** Compression that destroys perplexity is useless,
   however small. Today we only have output error on synthetic
   Gaussian weights (rel L2 0,31 at ≈2 bits/weight in VQ dim 4);
   that does **not** predict perplexity in a real model, in either
   direction.

## What already exists in favor of this path

- Versioned container with addressable blocks and integrity
  (Feature 001) — the basis for "read only the needed block".
- Direct-compute kernels without reconstructing the dense tensor, with
  exact lookup faster than the slab in every measured variant
  (Features 004/005) and per-group scales at small kernel cost
  (Feature 006).
- Competitive rate–distortion at ≈2 bits/weight against INT2 on
  synthetic data (Feature 003), with an artifact measured byte by byte.
- In the Rust lineage of the branches (not merged): format/ops in
  Rust, Safetensors importer, activation calibration, and row
  lookup — evidence that the native path has already been explored,
  pending the owner's decision on the lineages (see
  `docs/ideas-inventory-2026-12-11.md`).

## What still needs measuring before any integration

1. **Quality on a real tensor/model** — perplexity and per-layer error
   in a small real model, against strong baselines
   (GGUF/llama.cpp, INT4). Blocked in practice by D-15 G0 and by the
   lack of a tensor/model specification; this is the milestone that decides whether
   the representation is any good, before any optimization.
2. **Native CPU batch-1 kernel** — Rust/C with SIMD, codes in
   final layout (no transpose per call), measuring ms/token and
   bytes read/token in a whole model, not one matrix. GPU is
   secondary for the "run locally on any machine" case;
   CPU-only is the common denominator; GPU comes later if Aurix
   needs it.
3. **Peak memory and I/O** — RSS during inference, cold-load time,
   behavior with mmap/paging when the model does not
   fit comfortably in RAM.
4. **Encode/conversion** — time and memory to convert a real
   model (today synthetic additive encode already costs 85–93 s per
   4096×4096 matrix); conversion must be feasible on the user's
   machine or distributed ready-made.
5. **Integration interface** — how Aurix would consume HPSI:
   a library with a per-layer matvec/lookup API, or a local server
   process. A premature decision now; it depends on 1–3.

## Milestones that unlock integration (in order)

1. **G0 resolved or an explicit specification** from the owner for the
   first real evaluation tensor/model.
2. **Real rate–distortion** measured and not disastrous vs INT4/GGUF in
   a small model (perplexity recorded).
3. **Lineage decision**: Python reference main × Rust lineage of the
   branches — where the native runtime will live.
4. **Native batch-1 kernel** with ms/token and memory measured in a
   whole small model, on ordinary user hardware.
5. **Agent proof**: Aurix (if it works out) running a model
   via HPSI locally, with latency/memory/quality recorded
   end to end. Only then does integration become a product, not a bet.

Until milestone 2, the correct work is what has been done: format,
kernels, and rate–distortion measured honestly on synthetic data, with no
revolution claim — vision sets the direction, measurement sets the
pace.
