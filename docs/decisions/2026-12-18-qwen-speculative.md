# Decision: exact speculative-decoding verifier core (opt-in)

Status: local slice, not wired into generation, defaults unchanged.

A streamed heavy target pays one forward per token. Speculative
decoding (Leviathan et al. 2023; Chen et al. 2023) lets a cheap draft
propose k tokens and the target verify them in one parallel forward;
with rejection sampling the emitted distribution equals the target's
exactly, so this is a latency-path slice with no quality trade-off by
construction. `hpsi/qwen_speculative.py` implements only the verifier
and planning arithmetic (`acceptance_probability`,
`expected_tokens_per_round`); it owns no weights and downloads
nothing. Callers supply full draft rows q (k, vocab) and target rows
p (k+1, vocab); truncated/top-k rows are rejected fail-closed because
they would break exactness.

Non-claims: no latency, acceptance-rate, quality or 7B claim. Draft
cost, parallel-verify cost and real alpha for any draft/target pair
are unmeasured; Qwen real remains Kaggle/cloud-only, never Lucas's PC.
Follow-ups (separate slices): draft model wiring, generate-loop
integration with KV rollback on rejection (composes with the paged-KV
fork), adaptive k from observed alpha.
