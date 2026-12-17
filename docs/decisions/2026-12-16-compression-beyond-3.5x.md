# Compression beyond 3.5x — whole model is the bottleneck (2026-12-16)

Owner direction: compress more and more, model must work the same,
heavy models locally on any PC. No GO declared; G9 not approved.

## Verified starting point

- alloc86 linears: 3.5032x, fresh pooled PPL +0.73%.
- But embeddings stayed fp16 raw: 103.0 MB of the 113.9 MB
  container. Whole-model compression vs the 166.0 MB fixture was
  only ~1.46x. The 3.5x headline is linears-only.
- Coded embeddings alone (head_moments_sqrt): whole 3.40x,
  PPL +5.0009% — FALHOU by 0.0009pp. Head is the damage.

## alloc87 — low-rank head correction: FALHOU

New mechanism: weighted low-rank residual correction of the coded
head (manifest v5, `head_lowrank_correction`, inference
`logits += (h B^T) A^T`, no dense head). Ranks {0,4,8,16}
selected by CAL_B; rank16 won by only -0.00083 NLL for +1.63 MB.
Fresh EVAL_Z1/Z2: whole 3.923x, degradations +12.31%/+7.55%,
pooled ~+9.9%, spread 4.76pp. FALHOU on whole/each/pooled/spread.
Residual spectrum is too flat for low-rank to pay.

Ablation CAL_B (fp16 NLL 1.30590): linears-only 1.32481,
+embed_in INT4 1.32599, +head coded 1.35436, both 1.36030.
Affine logit correction hurt CAL_B (beta overfits CAL token
frequencies). Embed_in/head sharing is dead: cosine ~0.00008.

## alloc88 — head Hessian refit, same bytes: FALHOU on spread only

`refine_codebooks_hessian` (proven on MLP linears, never on head)
selected by CAL_B: refine CAL shrink1.5/damping3.0, NLL
1.36030 -> 1.35259 at identical bytes, rank0.
Fresh EVAL_Z3/Z4: container 40,692,982 B, **whole 4.080x**,
degradations -0.97%/+2.80%, pooled +0.90%, dense=0.
FALHOU only on spread 3.77pp > 3pp. Criterion not moved.

Slice variance is the real enemy: fresh degradations across
Z1-Z4 ranged -0.97% to +12.31% at similar configurations.
512-token synthetic slices are noisy/domain-sensitive; quality
claims need larger, real held-out corpora before any GO talk.

## Next falsifiable slices (dedupe vs inventory/alloc history)

1. alloc89: stronger head refit (shrink/damping/passes/reassign),
   same gate, fresh slices. Running.
2. Rate trade at fixed whole bytes: head stages 5->6 (+3.2 MB)
   paid by embed_in INT4->INT3 (-3.2 MB) or entropy-coded INT4
   packed codes. Gate: whole >=4.0x, pooled/each/spread as above.
3. End-to-end KL/PV-tuning style fine-tune of codebooks+scales
   on calibration (literature: AQLM/PV-Tuning 2 bits/weight
   Pareto on Llama-2; HPSI linears are ~4.57 bits/weight at
   3.5x fp16, so headroom exists in principle). Gate: same bytes,
   CAL_B NLL improvement >=0.01, fresh pooled <=5%.
4. Lazy loader: load_encoded currently materialises reps+raw in
   RAM. Gate: RSS with budget-capped per-layer cache <= container
   bytes + 64 MiB on alloc88 container, bytes read/token logged,
   PPL identical to resident model.
5. GPU kernel consuming codes/codebooks (Milestone 4): gate
   VRAM <= container bytes + KV, tok/s vs CPU native, dense=0.
6. Vocabulary pruning changes the quality contract (tokens the
   model can no longer emit); owner decision required, not a
   silent compression trick.
7. Scale proof: 70B-class model is the honest test for "heavy
   locally"; trillion-parameter local at equal quality is not
   claimed — bandwidth/compression math does not close today.

## Format change in this slice

Manifest v5: optional low-rank head correction + explicit entropy
flags, fail-closed validation on write/load, correction bytes
counted in embeddings payload. `quantize_model_embeddings` now
preserves entropy codes/aux from v3/v4/v5 sources instead of
silently rewriting plain tensors.

## alloc89 — stronger head refit: FALHOU

Reassign variant won CAL_B (NLL 1.34390 vs alloc88 1.35259) at
identical bytes, whole 4.080x. Fresh EVAL_Z5/Z6 degradations
+7.30%/+1.89%, pooled ok, each/spread FALHOU. CAL_B selection
does not predict fresh-slice degradation; more calibration
diversity / real held-out corpus is required before tuning more.
