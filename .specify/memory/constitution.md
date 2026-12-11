# HPSI Constitution

Version: 1.0.0 — Ratified: 2026-12-08

## Core principles

1. **Direct computation is the product.** Supported operators must consume
   compact representations directly. A decompress-then-compute fallback does
   not satisfy the HPSI objective.
2. **No hidden dense reconstruction.** The primary inference path must never
   materialize a complete original FP16/FP32 weight tensor.
3. **Measured, never claimed.** Compression, quality, latency and memory
   numbers are reported only from reproducible benchmark artifacts that include
   all metadata, codebook, index and residual overhead. Theoretical numbers
   are labelled as such.
4. **Every lossy codec declares its error.** Codec parameters, accumulation
   precision, rounding/saturation and measured error distributions are part
   of the format contract.
5. **Correctness before optimization.** CPU reference implementations and
   tests precede GPU kernels and performance work.
6. **Untrusted input.** Model files are hostile until proven otherwise:
   bounds-checked parsing, checked arithmetic, allocation caps, checksum
   validation before payloads reach kernels, deterministic errors, fuzzing.
7. **Versioned compatibility.** Format changes follow major/minor rules;
   unknown mandatory features are rejected, never guessed.
8. **No implicit destructive operations.** Merges, deployments, force pushes
   and data deletion require explicit approval; implementation tasks do not
   imply them.

## Governance

Features follow Spec Kit: constitution → specify → clarify → plan →
checklist → tasks → analyze → implement → converge. A milestone is complete
only when its tests, acceptance criteria and benchmark evidence are recorded.
Amendments to this constitution require a version bump and a note in the
affected feature's converge report.
