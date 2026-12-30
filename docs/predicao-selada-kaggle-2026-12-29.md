# HPSI — sealed prediction for a short Kaggle run (29/12/2026)

**Do not launch without quota reconfirmed in the Kaggle menu by the
user/browser** (divergent quota: 571 min confirmed on 28/12 vs
22:46/30h shown on 29/12). Zero Kaggle spent on this preparation.
Seal: `predicao_manifesto.json` + `SELO.txt` (SHA256 of the canonical
content + timestamp). After sealing, changing any number/gate
invalidates the seal — a new run requires a new prediction.

## Hypothesis

Combining minimal local context (structured state, not the pasted
file) with fixed K=5 Prompt Lookup verified by our own argmax beats
the baseline (K0 + large context) on total time at every injected
RTT, and speculative decoding alone only pays off at RTT ≥20 ms — at
RTT 0 it loses (registered negative prediction). Fixed×K0 id
equivalence is empirical, observed on these prompts/backend, never a
bit-for-bit guarantee.

## Yardsticks — separate, never mix them (auditor's correction)

Every number below carries its named yardstick; a number from one yardstick
never enters another's calculation:

- **Yardstick A — whole file pasted**: this run's baseline =
  large context pasted whole (synthetic proxy for a whole
  file). Input, time, deltas, and the input-reduction gate
  are computed **only** on this yardstick.
- **Yardstick B — grep+dedup**: multi-turn context measured separately on
  29/12/2026, −83,8% vs grep+dedup with 100% recall. It is a
  quality/recall anchor only; **it does not enter any time calculation**
  in this prediction and is not comparable to yardstick A's −98,5%.
- **Yardstick C — decode per burst**: anchor tok/s (1 RTT/burst).
- **Yardstick D — total time per burst**: declared prefill + decode
  from yardstick C, with input from yardstick A.

Anchors (yardstick C, Qwen3-8B Q4_K_M, T4, code+repetitive aggregate,
29/12/2026): RTT0 K0 38,33 × fixed 33,22 tok/s; RTT20 23,41 × 26,83;
RTT50 13,35 × 17,57. Prefill (yardstick D): 2.000 tok/s declared
(the run measures it). Prose: tok/s = proxy for the yardstick C aggregate,
labeled as such.

## Run design (36 generations)

4 modes × RTT 0/20/50 ms × code+repetitive+prose prompts, greedy,
96 tok/prompt output (code minimum 24 = declared surgical diff,
conservative proxy; yardstick: forced output tokens). Approximate
aggregate input (yardstick A): large 5.676 tok, minimal 81 tok =
−98,5% **on yardstick A** — do not confuse this with yardstick B's −83,8%
(grep+dedup), which does not take part in this calculation. Quality/recall not
measured in this run. RTT = sleep injected per eval: a labeled
projection, not real RTT. Two accountings always: per eval_call
(wall clock, client-side verification) and per burst (1 RTT/burst,
server-side DNM verification); the gate uses per-burst + measured prefill.

- baseline = K0 + large input
- só_contexto = K0 + minimal input (isolated delta)
- só_especulativo = fixed K=5 + large input (isolated delta)
- combinado = fixed K=5 + minimal input

## Predicted numbers — total time (yardstick D, s), 3-prompt aggregate, yardstick A input

| RTT | baseline | só_contexto | só_especulativo | combinado | combinado vs base |
|---|---|---|---|---|---|
| 0 ms | 10,352 | 5,676 (−45,2%) | 11,507 (+11,2%) | 6,543 | −36,8% (1,58×) |
| 20 ms | 15,140 | 9,267 (−38,8%) | 13,572 (−10,4%) | 8,091 | −46,6% (1,87×) |
| 50 ms | 24,411 | 16,220 (−33,6%) | 19,230 (−21,2%) | 12,334 | −49,5% (1,98×) |

Predicted fixed/K0 decode tok/s ratio (yardstick C): RTT0 0,867 (loses),
RTT20 1,146, RTT50 1,316. Predicted empirical id equivalence: yes,
all prompts/inputs/RTTs, no stop emitted.

## Pre-registered PASS/KILL gate

`PASS_PREDICAO_SELADA` requires all of them; any failure =
`FAIL_KILL_PREDICAO` (no lowering the gate after measuring):

1. fixed ids == K0 ids on the same input/prompt at every RTT, no
   stop emitted;
2. combinado beats baseline at RTT 0, 20, and 50;
3. combinado and baseline times at each RTT within ±35% of the
   predicted absolute values;
4. combinado RTT50 ≤ 0,60× baseline RTT50 (predicted 0,505×);
5. só_especulativo RTT50 tok/s ratio ≥1,10 (predicted 1,316);
6. só_especulativo RTT0 tok/s ratio ≤1,05 (negative prediction:
   predicted 0,867 — if it wins comfortably, the prediction was wrong);
7. só_contexto: real input (tokenizer, yardstick A) −≥90% and RTT50 time (yardstick D) <
   baseline.

`ABORT_CEDO_BUDGET`/`ERRO` with a checkpoint is neither a PASS nor a hypothesis
KILL: it is a blocker, cause recorded, do not repeat without a local fix.

## Budget

Expected ~5 min of effective GPU (yardstick: Kaggle GPU minutes; 36
generations ≈3.024 forced output tok + sleep + prefill ≈17,7k tok
from yardstick A + GGUF download ~41 s + pip/load ~40 s, per the 29/12
anchors). **Hard cap: 20 min** (`--budget-min 20`,
early abort with checkpoint before a new generation) and a 1.500 s cell
timeout in the notebook. Queue time does not count against quota; the previous GPU session
ended before Save & Run All.

## Files

- `corrida_kaggle.py` — run script (gate and prediction
  embedded; `--smoke` local fake target).
- `hpsi-predicao-selada-kaggle.ipynb` — ready notebook (cu130 wheel
  `--only-binary`, verbose source fallback with
  `CMAKE_LIBRARY_PATH`, `gpu_offload` assert, fail-closed probe in the
  script).
- `predicao_manifesto.json` / `SELO.txt` — SHA256 seal + timestamp,
  exact private/public commits, evidence_class per number,
  `extrapolation.allowed=false`.
- `preflight_resultado.txt` — local preflight run over the
  notebook (zero Kaggle).

## What it does not prove

Nothing until the run executes: this is a sealed prediction, not a measurement. It does not
prove real RTT (sleep), quality/recall of the minimal context on these
prompts, 30B/70B/1T scale, or bit-for-bit exactness on other
prompts/backends.
