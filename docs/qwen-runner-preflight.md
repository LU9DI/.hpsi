# Qwen2.5-7B shard-a-shard runner: dry-run / preflight gate

Status: preflight only, recorded 2026-12-18. No Qwen2.5-7B run has
happened, no weights were downloaded, and `FINAL_GO` remains
**BLOCKED**.

`hpsi/qwen_runner_preflight.py` validates a declared plan for a future
zero-cost Qwen2.5-7B shard-a-shard run, local or Kaggle. It is
fail-closed and it only ever authorizes a dry run:

- it never executes the model, downloads weights
  (`downloaded_bytes` is always 0), creates an account, or contracts
  paid compute; a plan asking for execution, download, a new account,
  a contract, or any cost above zero is `BLOCKED`;
- Kaggle mode is a plan for a pre-existing free session only — this
  runner creates no account and contracts nothing;
- no download is pre-approved: before any future download, the source
  must be verified against the official source, the revision pinned
  (40-hex commit), every shard's SHA-256 recorded, the format
  safetensors-only with pickle forbidden, and a vulnerability scan
  recorded clean with scanner and report reference. Missing or
  unverified records are `BLOCKED`, and the default template
  (`tools/qwen_runner_preflight.py --template`) invents no hashes, so
  it evaluates `BLOCKED` until the owner fills it from a verified
  source;
- shard-a-shard residency is part of the plan: unique basename
  `*.safetensors` shards, `max_open_shards = 1`, resumable checkpoint,
  and the resident upper bound (largest shard + declared workspace)
  inside the declared RSS budget;
- thresholds are pre-registered and never relaxed below policy:
  honest compression **>= 3.40x**, PPL degradation **<= +5%**, plus
  declared RSS and latency (ms/token) budgets fixed before measuring;
- the held-out protocol (id, disjoint from calibration, token count)
  must be declared before any measurement.

## Evidence gate and FINAL_GO

`evidence_manifest/v1` (PR #178) remains the hard gate between
measurement and any claim: no manifest, no claim. A ready preflight
(`READY_DRY_RUN`) is not a measurement, approves no execution, and
never approves `FINAL_GO`. Without a held-out measurement manifest,
the evidence state and `FINAL_GO` stay `BLOCKED`; a passing manifest
only makes `FINAL_GO` eligible for an explicit owner decision. See
`docs/licensing-and-final-go.md` for the dual-license scope (own code
only; Qwen2.5-7B weights stay Apache-2.0, never relicensed) and the
kill criteria.

## Usage

```sh
python3 tools/qwen_runner_preflight.py --template --mode local
python3 tools/qwen_runner_preflight.py --template --mode kaggle
python3 tools/qwen_runner_preflight.py plan.json   # exit 0 ready, 2 blocked
```
