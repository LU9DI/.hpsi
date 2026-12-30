# HPSI Qwen2.5-14B — Mixed-bits pre-registration (25/12/2026, evening)

Written BEFORE any new GPU run. Local CPU work only;
no quota burned. Original packages (`hpsi-colab-v5/`,
`proactivity/hpsi-kaggle-v5/`) intact.

## Gate (frozen, never relax)

**Total** compression ≥ 3,50× (embed+lm_head int4 group128 included,
fp16 norms/biases, scale overhead included); ΔPPL ≤ +5% in each
of the 4 windows and in the pooled result; hashes checked;
`dense_bytes_materialized` 0 by design (one projection at a time).
Allocation design target: ≥ 3,55× (margin for overhead outside the account).

## Motivating fact (v5 Colab T4, 48 layers, A0_GPTQ_CD_BLOCOS_AVAL5)

OVERALL GATE **false**: pooled ΔPPL **+33,55%** (pooled base 3,3226);
windows +71,61% / +62,37% / +5,42% / +8,30%. Projections 4,25 bpw
(3,7647×), total 2,9147× because embed+lm_head stayed fp16 in that
run — in other words, the measured PPL damage is **only from the projections**.
Uniform A0 int4 group128 has **failed and is out**: do not repeat.

## Hypotheses (ordered, testable)

- **H1 (concentration):** the damage concentrates in a few layers/projections
  (candidates: `down_proj` — input with outliers and a rank-deficient
  Hessian, cal of 8.192 tokens < in=13.824 —, edges 0–7/40–47,
  `v/o_proj`). If the top 10% of components concentrate ≥ 50% of the total
  proxy, mixed bits within the budget can close the gate.
- **H2 (calibration):** cal of 4×2048 = 8.192 tokens is far too little
  (typical GPTQ uses ~128×2048); a noisy Hessian + 2-pass CD
  overfit the calibration. If the damage is diffuse, the fix is
  larger calibration / act-order / damp, not bits.
- **H3 (sequential compounding):** a Hessian computed over the already-quantized
  hidden state of the previous layer accumulates error layer by layer;
  per-layer hidden drift grows superlinearly.

Mixed bits alone are **not** promised as a fix for +33,55%
→ +5%: if H1 fails (diffuse damage), the arm dies in screening and the
next attack is H2. A negative result gets the same prominence.

## Arms (one variable at a time, stop when it closes)

- **B0 — sensitivity (without re-quantizing):** read proxies from the
  v5 `manifesto_quant.json` + per-layer hidden drift; generate
  `sensibilidade.json` and the damage ranking. Decides H1 vs H2.
- **B1 — mixed-bits prior:** fixed allocation from `alocador.alocacao_prior_b1()`
  (down int6 all; v int6 all; o int6 edges; q group64 extreme
  edges; gate/up int3 middle 8–39; rest int4 group128;
  embed+lm_head int4 group128). **3,5568×**, 4,4984 bpw total,
  margin of 134.762.788 bytes over the gate.
- **B2 — sensitivity-allocated:** `alocar_por_sensibilidade(dano)`
  with a 3,55× ceiling, allocation frozen in `alocacao.json` BEFORE
  quantizing. Only runs if B0 shows concentration (H1 alive).
- **B3 — 8× calibration (32×2048) + uniform int4:** isolates H2. Only if
  B1/B2 die in screening or B0 shows diffuse damage.
- Out: uniform A0 (failed), AWQ+RHT (worse in the Plan A synthetic
  test; AWQ already died in v9), methods v17–v26.

## Screening (only fails early, never approves the gate) — fixed thresholds

Order: slice → subset → full only if close.

1. **Slice (minutes):** 1 sensitive layer (the one with the highest proxy in B0;
   without B0, L0) quantized with the arm's allocation, rest fp16, PPL of
   1 window. **KILLS if ΔPPL > +2,0%.** Proceeding ≠ approved.
2. **Subset:** 12 layers (0–3, 22–25, 44–47) quantized,
   4 windows. **KILLS if pooled > +9% or worst window > +22%**
   (Plan A funnel). **Full only if pooled ≤ +5% and worst ≤ +10%.**
   Alive but far: adjust the allocation, do not spend the whole run.
3. **Full:** 48 layers, the whole frozen gate. Only it approves.

Reference: the A0 v5 (pooled +33,55%, worst +71,61%) would have died in the
subset — screening exists so as not to pay for 48 layers for that.

## What counts as FAIL

- Any window or pooled result > +5% in the full run = arm FAIL.
- Total compression < 3,50× (real file bytes) = FAIL, even
  with good PPL. An allocation that does not reach 3,55× on paper does not even run.
- Screening KILLS = arm dead, recorded; do not re-run with a relaxed
  threshold. A synthetic PASS is not gate evidence.
- Divergent hash/provenance, non-finite hidden, baseline pooled
  > 15 = invalid evaluation, abort (do not report the delta).

## Minimum instrumentation in the next run (no relevant cost)

Per (layer, proj), with W/rec/H already at hand: Hessian proxy (already exists
in the v5 manifest), `rel_mse_peso`, diag(H) max/mean and p99/mean
(channel outlier), effective rank of H, absmax/RMS of W. Per layer:
quantized hidden drift vs baseline (rel L2 + cosine, cal and ev).
No extra forward pass. Schema `hpsi-sensibilidade/v1`
(`sensibilidade.py`); the allocator consumes it via `dano_de_sensibilidade`.

## Exact command for the next run (Kaggle lu9di10, post-reset 21:00)

```bash
# 1) check the allocation without spending GPU (CPU, seconds)
HPSI_FASE=alocacao HPSI_ROOT=/kaggle/working/hpsi-v5 python3 celula_gpu.py
# 2) slice first (screening), then subset, full only if close
HPSI_FASE=triagem HPSI_MAX_LAYER=0 HPSI_EMBED_LMHEAD_INT4=1 python3 celula_gpu.py
```

One account at a time, no charge, periodic interaction against inactivity,
v5 per-projection checkpoint/resume. Do not run without confirming reset
quota and disk (bf16 shards ~29,5 GB).
