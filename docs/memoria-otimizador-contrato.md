# HPSI memory optimizer — public contract

Persistent effective memory invalidatable by source hash, local
structured summary (typed facts, not prose), on-demand retrieval,
content+multi-turn dedup, hard token budget. A fact whose source
changed is never served.

Synthetic gate 29/12/2026: recall 100% (5/5 relevant, 200 noise items),
97,94% saving vs dumping all facts (81 vs 3.939 tokens),
latency 0,001s, multi-turn repeats 0, stale fact served: no,
5 invalidated after a source change. evidence_class=sintetico,
extrapolation_allowed=false. It does not prove generalized recall or scale.
Fine-grained recipe in the private repo.

Real-repo gate 29/12/2026 (tmp copy of this repo, base commit fbb676e,
real edits editing/removing/renaming source files): 3.602 real facts
recorded, 30 invalidated after edits, stale fact served: no,
current-fact recall sample 20/20, 99,45% saving vs dumping all
facts (383 vs 69.575 tokens, budget 400), latency 0,106s.
evidence_class=repo_real_edicoes_reais, extrapolation_allowed=false.
It does not prove generalized recall, quality at scale, or GPU/TPU performance.
