# Pythia-1B whole-model HPSI test (2026-12-17, pre-registered)

No GO. G9: PASS_WITH_RESTRICTIONS (70m scope). FINAL_GO: BLOCKED.
Nothing deleted, no gate criterion moved after measurement. Passing
is evidence at 1B scale only; it is not a release, not a maturity
claim and not evidence for trillion-parameter local execution.

## Why / dedupe

Whole-model evidence so far is Pythia-70m-deduped only
(`docs/decisions/2026-12-17-whole-model-g9-ci-preregistration.md`,
run 50174323559: PPL +2.40%, linears 2.0x, latency 0.7487x,
dense=0). Gemini/Lucas proposed scaling the same paired test to a
1B model. Gap found before any 1B measurement: the experimental
pipeline hardcoded the 70m geometry (`HEAD_DIM=64`, `ROTARY_DIM=16`;
hidden 512, 8 heads). Pythia-1B geometry is hidden 2048, 16 layers,
8 heads (head_dim 256), rotary_pct 0.25 (rotary_dim 64), vocab
50304, intermediate 8192 -- running it through the 70m constants
would silently compute wrong attention. This slice generalizes the
geometry (defaults unchanged; non-default geometry persisted in the
container manifest; existing 70m container bytes unchanged) and
pre-registers the 1B test. No 1B number is claimed here.

## Fixture and license

- `EleutherAI/pythia-1b`, Apache-2.0 per the model card (Pythia
  suite; 1.0B row: 805,736,448 non-embedding params, 16 layers,
  model dim 2048, 8 heads).
- Weights are NEVER committed to this repo. The isolated workflow
  downloads `model.safetensors`, `tokenizer.json` and `config.json`
  into the runner temp dir only; the bench records byte size and
  SHA-256 of fixture, tokenizer, config and container in the metrics
  JSON, and fail-closed validates the config geometry and the
  embedding shape/layer count before measuring. The first full run's
  recorded fixture SHA-256/size become the pin for any rerun; a
  rerun with a different fixture hash is a new experiment, not a
  reproduction.
- This repo still has no LICENSE of its own; the fixture's
  Apache-2.0 does not license HPSI. No weights, container or
  derivative artifact is uploaded -- only the metrics JSON.

## Protocol (fixed before measurement)

- Candidate: same approved configuration as 70m
  (`experimental_pipeline.encode_model`, QKV fp16 residual +
  scaled+calib5), geometry head_dim=256 / rotary_dim=64.
- Same disjoint calibration/eval texts as the 70m test
  (`feature027.CAL` / `feature027.EVAL`), 512 eval tokens, seed
  20261217. One forward per side (1B CPU cost), latency reported.
- Isolation: encode, baseline and compressed each run in their own
  subprocess (`benchmarks/pythia_1b_bench.py --mode all`); compressed
  never loads fixture weights, baseline never loads the container.
  Peak RSS per subprocess (`ru_maxrss`) recorded.
- Smoke first: `--mode smoke` runs synthetic 1B-geometry tensors
  (hidden 2048, head 256, rotary 64, 1 layer) through
  encode -> container -> load -> kernel forward with no download;
  it proves geometry plumbing and dense=0, nothing about quality.

## Gates (reused, fixed before measurement)

From the 70m whole-model test, unchanged where they scale: PPL
degradation <= 5% vs the fp16 baseline on the same 512 tokens;
linears compression >= 1.9x (fp16 linears bytes / container linears
payload incl. fp16 QKV residual); dense bytes materialized == 0;
container bytes < fixture bytes. RSS cap is restated for scale, not
relaxed after the fact: each subprocess peak RSS <= 12 GiB (the 70m
2 GiB cap cannot hold a 1B fp32 baseline/encode; the cap is a CI
window bound, and the compressed-vs-baseline RSS diff is reported).
Latency ratio, CPU, top-1 agreement (hash-compared) and sampled
logits diff are reported, not gated -- inventing a latency gate at
1B before measuring would move criteria.

## Verdict rule

All gates pass -> `verdict: PASSOU` in the metrics JSON, evidence at
1B scale for Lucas/Gemini/GPT review. Any gate fails -> `FALHOU`,
evidence still uploaded, criteria not moved, no tuning on the eval
text. Either way G9 remains PASS_WITH_RESTRICTIONS and FINAL_GO
BLOCKED until a separate decision.

## Workflow (isolated, manual only)

Source: `docs/ci/pythia-1b.yml`, published verbatim as the
pythia-1b workflow under .github/workflows/ through the web UI (connector push
to workflows returns 403, same blocker as whole-model-g9).
`workflow_dispatch` only, owner-only guard, `permissions:
contents: read`, no secrets, concurrency group, timeout 120 min.
Input `mode`: `smoke` (default, no download) or `all` (downloads the
Apache-2.0 fixture to the runner temp dir, runs the paired bench,
uploads only the metrics JSON artifact).
