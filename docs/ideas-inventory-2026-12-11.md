# HPSI — Inventory of mined ideas and evaluation (2026-12-11)

Record of the mining requested by the project owner: all
repositories have ideas on GitHub, not just Aurix. Sources consulted
on 2026-12-11 for `LU9DI/.hpsi`: issues, PRs (open, draft, and
closed), remote branches, and research/spec documents on the
branches and on `main`. Evaluation against the README, the Spec Kit
constitution (`.specify/memory/constitution.md`), and the D-15 G0 blocker (external
canonical fixture of 166.029.852 bytes unavailable; no synthetic
fixture, nothing that approaches the blocker without a clear specification).

## What the mining found

- **Issues:** none (open or closed).
- **Open/draft PRs:** none. Closed/merged: #1–#4
  (Features 001–005 and folder separation).
- **Remote branches:** beyond those already merged (004, 005, layout,
  001–003, CI), there are two large lineages **not merged into
  main** and two documentary audit branches:
  - `feat/hpsi-core-container` (650 commits ahead of main,
    latest on 2026-11-10): earlier Rust implementation — crates
    `hpsi-format`/`hpsi-ops`, CLI, fuzzing, RAW container, experimental VQ,
    readiness/license/security audits.
  - `feat/hpsi-v0.2-p0-4-smollm2-t0` (771 commits ahead, latest
    on 2026-12-09): evolution of the Rust lineage — v0.2 roadmap,
    Safetensors importer (streaming), activation calibration,
    manifest v2/v3, CPU row-lookup kernel (B2.1), safe
    loader, lazy digest, SmolLM2/GPT-NeoX validation, and the long
    D-15 audit trail.
  - `audit/d15av-mobile` and `audit/d15av-mobile-g0-cloud`:
    D-15 documentary recovery with restrictions. **Out of scope for
    implementation** while G0 is unresolved; reconstructed documents
    are not a verified source.
- **Follow-ups named in the main converge reports:** additive lookup
  (done, 005), group scales in dim-4 VQ, rate–distortion on a
  real tensor, jointly trained additive quantization.

In other words: HPSI's ideas are not in issues — they are in the
Rust lineage branches and in the main converge reports (reference
Python). Any idea ported from the Rust lineage needs an
owner decision on the relationship between the two lineages (port,
replace, or keep main as the measured reference); that is not a decision
an implementation round should make on its own, and nothing from the
branches should be deleted or mass-merged without that decision.

## Evaluation of the ideas

| Idea | Origin | Feasibility now | Verdict |
|---|---|---|---|
| Group scales in dim-4 VQ | Converge 003/004/005 | High: synthetic, testable, no fixture, existing protocol | **Implemented in this round (Feature 006)** |
| Rate–distortion on a real tensor | Converge 003/004/005; Rust lineage docs (real-checkpoint-evaluation) | Low now: approaches the D-15 G0 blocker without a clear tensor/source specification | Deferred until G0 or an explicit owner specification |
| Jointly trained additive quantization | Converge 003 | Medium: synthetic and testable, but encode already costs 85–93 s and the gain over INT4 is uncertain | Next candidate after 006 |
| Activation-aware calibration (diagonal moments) | v0.2 branch (`docs/activation-calibration.md`) | Medium: on main it can be tested with correlated synthetic activations; real value requires real activations | Future candidate; requires its own spec and care not to become a real claim |
| Row lookup (embedding) reading only intersected blocks | v0.2 branch (B2.1, measured on a real table) | Medium: portable to main with synthetic data; relevant for a local agent (embedding) | Future candidate, after a decision on the lineages |
| Safetensors importer / end-to-end real model | v0.2 branch (v0.2 roadmap, SmolLM2 T0) | Low now: real tensor + lineage decision | Deferred (see `docs/vision-local-aurix.md`) |
| Format codecs (ZSTD_FRAME, HPSI_CODEBOOK_V1), manifest v3 | v0.2 branch (roadmap/format-decoder-plan) | Low: a format change requires versioning/migration and a lineage decision | Deferred |
| Safe loader, lazy digest, parser fuzzing | v0.2 branch (B2.5, B3.3, security plan) | Medium: hardening ideas portable to main's Python container | Future robustness candidate, with a spec |
| Transposed code layout in the artifact (avoid transpose per call) | Converge 004/005 (transpose cost disclosed) | High: synthetic, same artifact size | Future kernel candidate |
| Quantized scales (uint8 log) / group 512 as default | Derived from Feature 006 | High, but the measured gain from scales was small | Only if a real tensor justifies scales |
| GPU, MoE, low-rank, selective outliers/residuals | README (roadmap/direction) | Low now: later roadmap milestones | Deferred per the roadmap |

## Decision for this round

The best next idea implementable without violating G0, without duplicating
merged work, and without deciding the Rust lineage's fate alone
was **group scales in dim-4 VQ** — named in three converge
reports, testable under the existing protocol, and with an honest verdict
possible in either direction. Implemented as Feature 006
(`specs/006-group-scales-vq/`): error falls only slightly (−0,46% post-hoc,
−1,30% normalized) for +6,25% rate on i.i.d. synthetic weights —
it does not pay for its rate here; value on a real tensor remains unmeasured.

Recommended next steps, in order: (1) owner decision on the
main × Rust lineage branch relationship; (2) joint additive quantization
or transposed layout, both synthetic; (3) a real tensor only
with G0 resolved or an explicit specification.

## Update 2026-12-11 (continuation, PR #7 branch)

Implemented from this inventory, without a G0 fixture, without a
lineage decision, and without a format change:

- **Transposed code layout (in-memory half):** the representation
  holds a contiguous transposed buffer; lookup kernels with no copy per
  call, artifact bytes identical. Layout *in the artifact* remains a
  format/descriptor decision (spec 007).
- **Jointly trained additive quantization (Feature 008):**
  block descent over centers+codes with an MSE guard; synthetic
  512x512, MSE -3,03% (2 stages) / -5,15% (4 stages), same rate.
- **Activation-aware calibration (Feature 009):** diagonal
  moments, weighted VQ and additive training/encode, weighted joint.
  Synthetic with heterogeneous scales: held-out rel. L2 falls sharply at the
  same rate, weight MSE worsens (trade-off reported). Real value still
  requires real activations.
- **Parser fuzzing:** structured mutations with repaired CRC +
  all truncations as a regression net.
- **Safe loader (portable part):** the reader requires a regular file without
  blocking (FIFO/device rejected), atomic `follow_symlinks=False`,
  `STRICT_LIMITS` profile, opt-in kernel caps
  (`KernelLimits`, Feature 010), writer with directory fsync,
  sane modes, and streaming writes. Lazy digest remains behind
  D1-D5 (spec 007).

Still blocked/deferred, unchanged: main x Rust lineage decision
(row lookup, Safetensors, format codecs/manifest),
real tensor/real rate-distortion (G0), integrity/descriptor
(D1-D5), CI/Workflows (permission), quantized scales (only if a
real tensor justifies them), GPU/MoE/low-rank/outliers (roadmap).

## Update 2026-12-11 (Feature 011)

- **Beam search in additive encoding (Feature 011):** an out-of-scope
  follow-up from specs 003/008, implemented without a G0 fixture, without a
  lineage decision, and without a format/rate change. Synthetic
  512x512, same rate: MSE -8,95% (2 stages, beam 8) and -28,74%
  (4 stages) vs greedy+refinement, at 6,6x/8,3x the encode time
  on this VM; composes with joint (008) and moments (009). Details and
  caveats in `specs/011-beam-additive-encode/converge.md`. Value
  on a real tensor and cost at 4096 remain unmeasured (G0).

## Update 2026-12-11 (Feature 012)

- **Beam in joint training (Feature 012):** an open follow-up from the
  011 converge, implemented without a G0 fixture, without a
  lineage decision, and without a format/rate change. Alternating beam ->
  centroid refit for the beam codes -> beam, with guards
  against the input and pure beam. Synthetic 512x512, same rate: MSE
  -4,96% (2 stages) and -9,33% (4 stages) vs pure beam, at ~3,0x/2,0x
  the beam pipeline's encode time on this VM; composes with moments
  (009). Benchmark in `benchmarks/feature012.py` +
  `benchmarks/results/feature012.md`; details and caveats in
  `specs/012-beam-joint-additive/converge.md`. Value on a real tensor and
  cost at 4096 remain unmeasured (G0).

## Update 2026-12-11 (Feature 013)

- **Pair refinement / 2-opt (Feature 013):** a gap in
  Features 003/008/011/012 (none re-optimized two stages at
  once with fixed centers), implemented without a G0 fixture, without a
  lineage decision, and without a format/rate change. Synthetic
  512x512, same rate: MSE -0,14%/-0,71% over beam and
  -0,18%/-0,48% over beam-joint (2/4 stages, shortlist 16),
  for the cheapest step on the encode ladder; weighted (009)
  -0,78%/-1,94%. Prototypes measured and not chosen: beam in greedy
  residual training (worse at 512/4 stages) and multi-restart
  training (gain ~0,5-1% at 4x the training, deferred). Benchmark in
  `benchmarks/feature013.py` + `benchmarks/results/feature013.md`;
  details and caveats in `specs/013-pair-refinement/converge.md`.
  Value on a real tensor and cost at 4096 remain unmeasured (G0).

## Update 2026-12-11 (Feature 014)

- **Training multi-restart (Feature 014):** an open item from the
  013 converge, implemented without a G0 fixture, without a
  lineage decision, and without a format/rate change. 4 greedy restarts, finalist chosen by
  greedy distortion, beam+pair on the baseline and on the finalist with a guard
  (never worse than 1 restart). Synthetic 512x512, same rate: MSE
  -0,47% (2 stages) and 0,00% (4 stages, baseline won; greedy-only
  selection would have worsened it) at 2,2x/3,4x the encode; weighted 256
  -1,37%/-0,57%. As a default it does not pay at these numbers; it remains a
  guarded offline-encoder option. Benchmark in
  `benchmarks/feature014.py` + `benchmarks/results/feature014.md`;
  details and caveats in
  `specs/014-multirestart-training/converge.md`. Value on a real tensor
  and cost at 4096 remain unmeasured (G0).

## Update 2026-12-11 (Feature 015)

- **Triple refinement 3-opt (Feature 015):** an open item from the
  013/014 converges, implemented without a G0 fixture, without a
  lineage decision, and without a format/rate change. Each triple of stages
  re-optimized over shortlists (default 8) + incumbent, guard per
  pass. Synthetic 512x512, same rate: MSE -0,11%/-0,38% over
  beam+pair (3/4 stages), where a second pair pass gains
  ≈0,00%/-0,01%; shortlist 12 prototyped at -0,64% (4 stages) at
  ~2,2x the step's time; weighted 256 -0,25%. Benchmark in
  `benchmarks/feature015.py` + `benchmarks/results/feature015.md`;
  details and caveats in
  `specs/015-triple-refinement/converge.md`. Value on a real tensor and
  cost at 4096 remain unmeasured (G0).

## Update 2026-12-11 (Feature 016)

- **Triple-joint (Feature 016):** the 012×015 gap — no step
  refit centers for pair/triple-refined codes.
  Alternating triple → center refit → triple, guarded,
  refit-only candidate evaluated, without a G0 fixture, without a
  lineage decision, and without a format/rate change. Synthetic 512x512, same
  rate: MSE -1,42%/-1,84% (3/4 stages) over
  beam-joint+pair+triple8, where triple12 gains -0,13%/-0,21%;
  refit-only prototyped at -1,79% (4 stages) in ~0,1 s; weighted
  256 -4,60%. Adaptive shortlist and 4-opt prototyped and not
  chosen (adaptive ≈ fixed triple12; 4-opt below triple8).
  Benchmark in `benchmarks/feature016.py` +
  `benchmarks/results/feature016.md`; details and caveats in
  `specs/016-triple-joint/converge.md`. Value on a real tensor and
  cost at 4096 remain unmeasured (G0).

## Update 2026-12-11 (Features 017 and 018)

- **Adaptive shortlist in the triple (Feature 017, PR #15):** an open
  item from the 015 converge; the highest-residual quartile gets a wide shortlist for the same average candidate budget. Synthetic
  512x512, same rate: MSE -0,19%/-0,57% over beam+pair (3/4
  stages) vs -0,11%/-0,38% for fixed triple 8; adaptive 6 ties
  fixed 8 with ~30% of the candidates. Details in
  `specs/017-adaptive-shortlist/converge.md`.
- **Adaptive shortlist in the pair (Feature 018):** an open item from
  the 017 converge, same design in pair refinement (013).
  Synthetic 512x512, same rate: adaptive 16 gives -0,03%/-0,08%
  MSE over fixed pair 16 (3/4 stages) for the same average
  budget; adaptive 12 stays within +0,02-0,04% of fixed 16 with ~57% of the
  candidates. Benchmark in `benchmarks/feature018.py` +
  `benchmarks/results/feature018.md`; details and caveats in
  `specs/018-adaptive-pair/converge.md`. Value on a real tensor and
  cost at 4096 remain unmeasured (G0).

## Update 2026-12-11 (Features 019 and 020)

- **k-means++ initialization (Feature 019, PR #17):** initial
  centers spread by D² sampling in the trainers, Forgy default
  bit for bit. Synthetic 512x512, same rate: MSE
  -0,29%/-0,46% (2/4 stages) at the same iterations; half the
  iterations does not pay; held-out worsens slightly. Details in
  `specs/019-kmeanspp-init/converge.md`.
- **k-means++ in multi-restart (Feature 020):** an open item from
  the 019 converge; `init` passed through to all 014 restarts,
  guard against the same init, default unchanged. Synthetic
  512x512, same rate: mr4 k-means++ -0,16%/-2,17% MSE over
  mr4 Forgy (2/4 stages); mr2 k-means++ ties mr4 on this seed.
  Benchmark in `benchmarks/feature020.py` +
  `benchmarks/results/feature020.md`; details and caveats in
  `specs/020-multirestart-kmeanspp/converge.md`. Value on a real tensor
  and cost at 4096 remain unmeasured (G0).

## Ideas researched 2026-12-11 (guideline: research without giving up the goal)

The governing goal: a verifiable local runtime over compressed
data, direct computation without hidden dense reconstruction,
honest measurement. The ideas below are candidates subordinate to that;
none replaces the D-15 G0 fixture or authorizes a real claim.

- **Output-aware initialization / OA-EM:** recent additive
  quantization literature points to codebook initialization as the
  dominant bottleneck at extreme rates and proposes output-aware EM with
  a Mahalanobis distance weighted by the activation Hessian
  (source: "Initialisation Determines the Basin: Efficient Codebook
  Optimisation for Extreme LLM Quantization",
  https://arxiv.org/pdf/2604.08118v1.pdf; AQLM base,
  https://arxiv.org/html/2401.06118). For HPSI: Features
  019–021 attack init with Forgy/k-means++/mixed and diagonal
  moments (009); the next step testable on synthetic data is
  full covariance (not just diagonal) in assignment/init, with
  correlated synthetic activations labeled as synthetic.
  Real value requires real activations (G0/owner scope).
- **Code-usage entropy diagnostic:** entropy-constrained VQ
  optimizes rate alongside distortion (source: RDVQ,
  https://pith.science/paper/2604.10546). For HPSI, entropy
  coding of the codes would change the format and the kernel's random
  access — a format decision, out without its own spec. The
  subordinate, safe step is measurement only: empirical entropy and dead
  centers per stage in the existing benchmarks, to know whether any
  rate is wasted before proposing any format.

## Update 2026-12-11 (Feature 021)

- **Mixed init per restart (Feature 021):** an open item from the
  020 converge; `init="mixed"` alternates Forgy/k-means++ across
  restarts, guard against 1 Forgy restart, default unchanged.
  Synthetic 512x512, same rate: mixed mr4 ties mr4
  k-means++ exactly (-0,16%/-2,17% MSE over mr4 Forgy, 2/4 stages),
  including mixed mr2 — on this seed the winner was already k-means++
  among the first 2 restarts; diversity did not beat pure
  here. Benchmark in `benchmarks/feature021.py` +
  `benchmarks/results/feature021.md`; details and caveats in
  `specs/021-mixed-init-multirestart/converge.md`. Value on a real tensor
  and cost at 4096 remain unmeasured (G0).

## Update 2026-12-11 (Feature 022)

- **Beam-joint in the multi-restart final pipeline (Feature 022):**
  open items from the 015–021 converges ("beam-joint per restart",
  "measure mixed under beam-joint"); `joint_passes` inserts beam-joint
  (012) between beam and pair only in baseline+finalist, default 0
  reproduces 021. Synthetic 512x512, same rate: mixed mr4 joint1
  -3,26%/-5,44% MSE over joint0 (2/4 stages), held-out
  improving alongside, larger encode; under joint, mixed ties Forgy
  at 2 stages and stays -1,65% ahead at 4. Benchmark in
  `benchmarks/feature022.py` + `benchmarks/results/feature022.md`;
  details and caveats in
  `specs/022-beam-joint-multirestart/converge.md`. Value on a real tensor
  and cost at 4096 remain unmeasured (G0).

## Update 2026-12-11 (Feature 023)

- **Code-usage entropy diagnostic (Feature 023):**
  the idea researched above, executed as a read-only measurement
  (`code_usage_stats`), with no format change. Synthetic
  512x512: near-uniform use (0 dead centers, perplexity
  222–253/256), waste of 0,008 bits/weight at 2 stages and
  0,046 at 4 (0,4–1,2% of the code rate), concentrated in the
  late stages; entropy coding does not pay for a format on
  this evidence. Benchmark in `benchmarks/feature023.py` +
  `benchmarks/results/feature023.md`; details and caveats in
  `specs/023-code-usage-entropy/converge.md`. Joint entropy
  across stages and value on a real tensor remain unmeasured (G0).

## Update 2026-12-11 (Feature 024)

- **D-15 G0 canonical fixture found and real tensor measured
  (Feature 024):** the origin was in D-15BE on the
  `feat/hpsi-v0.2-p0-4-smollm2-t0` branch and in the workflow on the
  `audit/d15av-mobile-g0-cloud` branch: Pythia-70m-deduped @ `e93a9faa…`,
  166.029.852 bytes, SHA-256 `3da38833…`. Download verified by
  size+hash, manifest regenerated byte-identical, and 94 digests
  checked on this VM; Rust suites and G0-09 not run here, and
  **G0 remains not approved**. On the real tensor
  `layers.3.mlp.dense_4h_to_h` (512×2048), additive beats INT at the
  same rate in MSE (−33,6% at ~2 bits/weight, −18,0% at ~4) with a
  dense-free kernel (peak ~0,35 MB), but the Python kernel is slower
  than INT/FP16 and encode takes 55–138 s. Benchmark in
  `benchmarks/feature024.py` + `benchmarks/results/feature024.md`;
  details in `specs/024-real-tensor-canonical-fixture/converge.md`.
  The earlier claim of an unavailable/originless fixture holds only
  for the `main` record up to this feature.

## Update 2026-12-11 (Feature 025)

- **Triple-joint in the multi-restart final pipeline (Feature
  025):** an open item from the 022 converge; `triple_joint_passes`
  adds triple-joint (016) after pair only in
  baseline+finalist, default 0 reproduces 022 bit for bit and, as
  the last guarded step, never worsens vs triple0 (promised).
  Synthetic 512x512, same rate: mixed mr4 joint1 triple1
  −1,97%/−3,13% MSE over triple0 (3/4 stages), held-out
  improving alongside; encode times under contention, order of
  magnitude only. Benchmark in `benchmarks/feature025.py` +
  `benchmarks/results/feature025.md`; details and caveats in
  `specs/025-triple-joint-multirestart/converge.md`. Value on the
  real tensor (024) and cost at 4096 remain unmeasured; G0 remains
  not approved.

## Update 2026-12-12 (Feature 026)

- **Joint entropy between adjacent stages (Feature 026):**
  an open item from the 023 converge; `joint_code_usage_stats`
  read-only with plug-in MI, Miller–Madow correction without clamp,
  and a shuffled baseline in the benchmark. Synthetic 1024x1024: plug-in
  MI of 0,44–0,51 bits/code is dominated by bias (shuffled
  baseline 0,37–0,41; MM undercorrects in the sparse regime);
  credible excess of 0,04–0,11 bits/code per pair, joint gain
  ~0,013/0,026 bits/weight (2/4 stages, ~0,6% of the rate) before
  overhead — it does not pay for a format on this evidence. Benchmark in
  `benchmarks/feature026.py` + `benchmarks/results/feature026.md`;
  details in `specs/026-joint-code-entropy/converge.md`.
  Triple-joint on the real tensor (024), 4096, and G0 remain open;
  G0 not approved.
