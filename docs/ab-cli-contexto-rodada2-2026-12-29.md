# Real HPSI context CLI A/B — round 2 (29/12/2026, zero local cost)

## Yardstick (do not mix)

- Yardstick: `arquivo_inteiro_pacote_fixo_ab_cli_rodada2`
- `evidence_class`: `measured_local_paired_ab_cli`
- `extrapolation.allowed=false`: the magnitude depends on the size of
  the baseline package chosen (n=3 tasks, 1 repo, 1 commit); do not
  project it to other repos/tasks without a new measurement.
- This yardstick is **not** `grep_dedup_multiturno` (−83,8% HPSI / −86,4%
  Aurix, multi-turn session vs grep+dedup, recall 100% vs 88,4%/75,5%,
  `evidence_class=measured_local_multiturn_session`) nor
  `arquivo_inteiro_contexto_colado_e2e` (input 21.731 → 88 tokens,
  −99,6%, modeled E2E aggregate,
  `evidence_class=modeled_combination_of_measured_inputs`).
  Full table of the three yardsticks: `docs/resultados-e2e-2026-12-29.md`
  and `benchmarks/dnm-e2e/evidence_manifest.json` (`reguas_separadas`).

## Paired design (same 3 questions on both sides)

- Target: public local clone `LU9DI/.hpsi`, branch `main`, commit
  `fbb676e7742abc56da12aac4c730599fca0b518b`; work done in a copy without
  `.git`, nothing changed in the clone. Context CLI (private repo) run
  unmodified; only numbers/paths/signatures from the public repo here.
- Baseline (yardstick above): large fixed package, identical across the 3 tasks and
  charged in full per task — `README.md + docs/*.md` (top) +
  `hpsi/memory/*.py` (42 files) = 423.642 chars
  (~105.910 tokens chars/4). Sensitivities: docs-only 197.738 chars;
  package amortized 1× over the 3 tasks.
- CLI: 1 `query --top-k 5` per task; delivered context = query +
  stdout JSON. Pre-declared expansion (reading a named excerpt) only if
  CLI recall < 100%, with chars counted.
- T1 code/wiring/exact line; T2 conceptual (DNM remote, 6 items);
  T3 default/signature of `generate_default` (6 items).
- Recall: mechanical regex checklist over the delivered context.
  Approx. tokens: chars/4 and words+punctuation, identical on both sides;
  chars is the gate metric.
- Pre-registered gate: CLI saves > 0 chars on T1 and T3 (expansion
  counted) without post-expansion recall below the baseline.

## Result — gate PASS (yardstick `arquivo_inteiro_pacote_fixo_ab_cli_rodada2`)

| Task | Baseline chars / recall | CLI+exp. chars / recall | Saving |
|---|---|---|---|
| T1 wiring/line | 423.642 / 100% | 7.534 / 100% (no expansion) | 98,22% |
| T2 conceptual | 423.642 / 100% | 9.376 / 100% (CLI 6.595, recall 83,3%; expansion +2.781 chars) | 97,79% |
| T3 defaults | 423.642 / 100% | 5.218 / 100% (no expansion) | 98,77% |

- Total across 3 tasks: baseline 1.270.926 chars vs CLI+expansion 22.128
  chars = **98,26%** saving under this yardstick; amortizing the package 1×
  (423.642), 94,78%.
- Approx. tokens (chars/4): baseline 105.910/task; CLI+expansion
  T1 1.884, T2 2.344, T3 1.304.
- Index: 1.133 files / 7.660 symbols in 2,02 s; cache 2.111.052
  bytes. Query: 2,86–3,16 s each (time cost, not context cost).
- T2 is the real limit: the CLI indexes only `*.py` symbols; the item
  "zero-training standard prompt lookup" (Portuguese: "prompt lookup padrão zero treino", module docstring) was missing; one
  cheap expansion (header, lines 1–55) closed it to 100%.

## Limitations

- n=3 tasks, 1 repo, 1 commit; `extrapolation.allowed=false`.
- Substring checklist measures presence of evidence in the context, not
  quality of the final answer's synthesis.
