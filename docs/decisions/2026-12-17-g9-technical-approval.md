# G9 technical approval (2026-12-17)

**G9: PASS_WITH_RESTRICTIONS (technical approval, scoped below).
FINAL_GO: BLOCKED.** Lucas stated that approval is technical, not his
discretionary decision. This record therefore applies the objective,
pre-registered criteria exactly as written; it does not invent a new
criterion and does not declare a general/final GO, release, license, or
trillion-parameter capability.

## Evidence

- Pre-registration: `docs/decisions/2026-12-17-whole-model-g9-ci-preregistration.md`
- CI run: https://github.com/LU9DI/.hpsi/actions/runs/50149225030
  (attempt 2, success; artifact `whole-model-g9-metrics`)
- Fixture: EleutherAI/pythia-70m-deduped, 166,029,852 B, SHA-256
  `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd`
  verified in the runner.
- Protocol: 512 eval tokens, seed 20261217, 4 threads, 3 repeats/side.

## Objective checks: all passed

| Check | Criterion | Measured |
|---|---:|---:|
| PPL degradation | <= 5% | 2.164% (5.05008 -> 5.15937) |
| Linears compression | >= 1.9x | 2.0x |
| Dense bytes materialized | 0 | 0 |
| Container smaller than fixture | yes | 122,026,758 B < 166,029,852 B |
| Baseline peak RSS | <= 2 GiB | 1,034,186,752 B |
| Compressed peak RSS | <= 2 GiB | 699,023,360 B |

Additional reported metrics: NLL 1.61940 -> 1.64081; whole-model
compression 1.3606x; peak-RSS reduction 335,163,392 B; top-1 agreement
0.9238; sampled-logit max/mean abs diff 20.852 / 5.092.

## Restrictions carried

- Scope is the Pythia-70m whole-model paired test only. It does not
  evidence trillion-parameter local execution or any larger model.
- Latency was reported, not gated, and regressed: median latency ratio
  1.6612x (1.9149 s -> 3.1810 s); median CPU 6.182 s -> 11.318 s.
  Kernel/latency optimization remains open work.
- Whole-model compression is 1.3606x, materially below the 2.0x
  linears figure because embeddings/raw tensors dominate the container.
- Existing open restrictions in `docs/gates/restrictions.json` are not
  silently closed by this approval.
- **FINAL_GO remains BLOCKED**: no OWNER_FINAL_GO event exists, and this
  technical G9 approval is not a release/license/final-GO decision.

## State transition

Append-only event seq 13 in `docs/gates/event-log.jsonl` records
`GATE_APPROVED` for G9 with state `PASS_WITH_RESTRICTIONS` and
`final_go: false`, superseding the earlier NOT_APPROVED projection
without rewriting dated historical records.
