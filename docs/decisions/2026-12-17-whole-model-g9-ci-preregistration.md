# Whole-model paired G9 objective test in CI (2026-12-17, pre-registered)

No GO. G9: NOT_APPROVED. FINAL_GO: BLOCKED. Nothing deleted, no
format/codec change, no gate criterion moved. Passing this test is
evidence for an owner (Lucas) decision only; it never approves G9/GO.

## Live dedupe (2026-12-17)

Main `99f3717` (#151 merged; #149 spatial rANS, #150 relay fix merged;
#152 rANS table cache open). Existing whole-model quality evidence:
`benchmarks/experimental_pipeline.py` + recorded JSON (PPL 5.086 vs
fp16 5.050, +0.72%; linears 2.0x; dense=0; container 122,026,740 B),
but single-process, fixture outside Git, no CI run, no paired
RSS/CPU/latency, no numeric-diff record, no metrics hash. RSS evidence
(#143/#146/#148) covers the lazy loader on a real container, not
whole-model inference quality. Gap closed here: the paired test as a
reproducible CI workflow with JSON metrics + hashes, at no cost
(public fixture download in Actions; local RAM window was ~107 MiB
free, CI runner has GiBs).

## Pre-registered protocol (fixed before measurement)

- Fixture: EleutherAI/pythia-70m-deduped @
  `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`, `model.safetensors`
  166,029,852 B, SHA-256
  `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd`
  (canonical, `docs/gates/g9-go-status.json`), verified by
  `sha256sum -c` in the workflow and again by
  `feature027.load_weights`; tokenizer.json from the same revision,
  its SHA-256 recorded in the JSON. Apache-2.0.
- Candidate: `experimental_pipeline.encode_model` (QKV6 fp16 residual
  + scaled+calib5) -> `.hpsi` container -> `load_encoded` kernel
  inference. Same 512 eval tokens (`feature027.EVAL`), calibration on
  disjoint `feature027.CAL`, seed 20261217, threads pinned to 4,
  3 forward repeats per side, median latency/CPU.
- Isolation: encode, baseline and compressed each run in their own
  subprocess; compressed never loads fixture weights, baseline never
  loads the container. Peak RSS = `ru_maxrss`, plus VmRSS.
- Numeric diff: sampled logits rows (0/127/255/383/511) max/mean abs
  diff, top-1 agreement over all tokens, per-token NLL diff mean/max.
- Hashes in JSON: fixture, tokenizer, container, eval ids, sampled
  logits and top-1 per side, canonical `metrics_sha256`.

## Gates (reused, not invented)

From the published experimental_pipeline thresholds: PPL degradation
<= 5% vs fp16 baseline, linears compression >= 1.9x, dense bytes
materialized = 0; plus container < fixture bytes and each subprocess
peak RSS <= 2 GiB (CI RAM window). RSS diff, latency ratio, CPU and
numeric diffs are reported, not gated (kernel latency and widened raw
embeddings are known costs; gating them here would invent criteria).

## Verdict rule

All gates pass -> `verdict: PASSOU`, `ready_for_owner_decision: true`,
recorded as ready for Lucas's G9 decision. Any gate fails ->
`FALHOU`, evidence still uploaded. Either way G9 remains
NOT_APPROVED and FINAL_GO BLOCKED until Lucas decides. This 70M
whole-model test does not evidence trillion-parameter local execution.

## Workflow installation blocker (2026-12-17)

Pushing the whole-model-g9 workflow under .github/workflows/ via the GitHub App
returned 403 (Workflows permission missing, same blocker recorded in
`docs/gates/g9-go-status.json`). The workflow source is therefore
committed at `docs/ci/whole-model-g9.yml` (same pattern as
`docs/ci/tests.yml`) ready to install at
the whole-model-g9 workflow under .github/workflows/ once the permission is granted
or Lucas commits it; until then the paired run has not executed in CI
and no whole-model CI evidence is claimed. The bench itself is
runnable anywhere with the fixture:
`python benchmarks/whole_model_g9_bench.py --mode all --model-file
<model.safetensors> --tokenizer-file <tokenizer.json>`.
