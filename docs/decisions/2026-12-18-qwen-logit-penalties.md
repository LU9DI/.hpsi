# Sparse logit penalties for streamed lm_head tiles (2026-12-18)

Status: local staging only, NOT published. Opt-in (`enabled=True`
required), fail-closed, defaults unchanged, nothing imports it yet.
G9 PASS_WITH_RESTRICTIONS, FINAL_GO BLOCKED, root license = Lucas.
downloaded_bytes=0, zero cost, nothing on Lucas's PC; Qwen real
stays Kaggle/cloud (Lucas gate). No quality/latency/7B claim.

## Gap

Queued sampler covers temperature/top-k/top-p over streamed lm_head
tiles, but repetition/frequency/presence penalties and
no-repeat-ngram bans are absent (grep `repetition|ngram|penalt|
grammar|constrained` over night manifests: zero hits except night17's
own dedupe note recording the same zero). Naive penalty processors
materialize a dense `[vocab]` vector and scan O(vocab) per step,
defeating tile streaming.

## Decision

`SparseLogitPenalties` keeps sparse counts + bounded retained history
(oldest-first eviction, so penalties/bans see only the retained
window -- documented in the module) and applies penalties per tile,
bisecting a lazily rebuilt sorted penalized-id list so a tile touches
only penalized ids inside it. Semantics are exact vs the dense
reference (CTRL repetition sign rule, frequency/presence subtraction,
ngram ban = `-inf` and wins over penalties); untouched logits are
bit-identical; `observe_many`/`apply_tile` validate fully before any
mutation. Pure stdlib, extractable onto main independently.

## Synthetic evidence

`benchmarks/results/qwen_logit_penalties_20261218.json`: synthetic
vocab 151936, tile 4096, history 2048 (1951 unique): touched
1951/step vs dense scan 151936/step; dense float32 vector 607744 B
avoided; sparse resident estimate 188072 B (formula, not RSS).
Timing in the JSON is local synthetic only, not a latency claim.
