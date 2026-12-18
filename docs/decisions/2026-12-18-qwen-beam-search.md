# Decision: opt-in sparse-candidate beam search (2026-12-18, night19)

Status: local staging only, NOT pushed. G9 PASS_WITH_RESTRICTIONS,
FINAL_GO BLOCKED, root license = Lucas. No weights downloaded
(downloaded_bytes=0); Qwen real stays Kaggle/cloud (Lucas gate).
No quality/latency/7B claim.

## Gap

Queued decode offers greedy (night7) and temperature/top-k/top-p
sampling (night5); paged KV CoW (night12) was built for beam
candidates and sparse penalties (night18) can re-rank tiles, but no
module keeps/prunes beam hypotheses, applies length penalty, pools
finished EOS hypotheses, or emits the parent indices needed to
fork/reorder KV. The only `beam` in the tree is encoder-side
additive-codebook beam search in `codec.py` — a different problem.

## Decision

`hpsi/qwen_beam_search.py`, pure stdlib, opt-in (`enabled=True`
required), fail-closed/atomic step validation, nothing imports it
yet, defaults unchanged. Caller supplies sparse per-beam candidate
rows from the streamed lm_head (never a dense `[beam, vocab]`
matrix); exactness is bounded by candidate truncation + beam width,
stated in the module. GNMT length penalty, min_new_tokens EOS
suppression, deterministic tie-breaks, early stopping (exact at
alpha=0, heuristic above — documented).

## Not done / gates

Not wired into generate loop, paged KV, penalties or sampler;
wiring order is a publication-time decision after dedupe vs
then-current main. Real-model behaviour is gated cloud/Kaggle work.
