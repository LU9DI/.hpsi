# Feature 310 — Minimal real artifact, falsifiable (spec only)

Status: specification only. Does NOT approve G0. Real
artifact/perplexity/G0-09 remain owed and are Lucas's decision.

## Minimal artifact
One real (not synthetic) small model checkpoint converted to .hpsi with
the production writer, plus: source checkpoint hash, conversion command,
container hash, tensor inventory, and a conventional baseline (same
weights, standard quantization) measured on identical hardware/prompts.

## Pre-registered failure criteria (fail = G0 stays unapproved, report as-is)
- FAIL if the artifact cannot be produced from a real checkpoint, if
  round-trip/perplexity on a declared held-out text set regresses beyond
  the pre-declared tolerance vs the conventional baseline, if decode
  throughput or resident memory miss the pre-declared G0 budget on the
  declared hardware, or if any number comes from analytic/synthetic
  substitutes instead of the artifact itself.
- All thresholds, prompts, hardware and seeds are declared before the
  run; changing them after seeing results invalidates the run.

## Validator evidence (rodada 12)
Pre-registered probe: NaN/negative/bool thresholds, bool seed, string
tensor_inventory, empty prompt and unknown key (`syntetic` typo hiding
the synthetic flag) were all accepted (`validate()==[]`). Validator now
rejects each fail-closed; covered in tests/test_spec310_manifest.py.
Still spec/validator only: no real artifact, G0 NOT approved.

## Validator evidence (rodada 15)
Pre-registered probe: non-string baseline/hardware, whitespace-only
conversion_command, 64-digit-int container_hash, unknown thresholds key,
duplicate tensor_inventory/prompts/seeds, and non-bool synthetic/analytic
were all accepted (`validate()==[]`). Validator now rejects each
fail-closed; covered in tests/test_spec310_manifest.py.
Still spec/validator only: no real artifact, G0 NOT approved.

## Validator evidence (rodada 17)
Pre-registered probe: `container_hash == source_checkpoint_hash` was
accepted (`validate()==[]`) -- identical bytes to the source checkpoint
mean no .hpsi conversion happened. Validator now rejects it fail-closed;
covered in tests/test_spec310_manifest.py.
Still spec/validator only: no real artifact, G0 NOT approved.

## Validator evidence (rodada 18)
Pre-registered probe: manifest JSON `{"synthetic":true,"synthetic":false}`
parsed last-wins and was accepted (`validate()==[]`) -- a duplicate key
hid the synthetic flag (same for nested thresholds keys). Manifests are
now parsed strict (duplicate keys at any level and NaN/Infinity constants
rejected) via `loads()`/CLI, exiting non-zero on any error; covered in
tests/test_spec310_manifest.py.
Still spec/validator only: no real artifact, G0 NOT approved.
