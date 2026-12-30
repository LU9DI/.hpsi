# HPSI Qwen2.5-14B — Pre-registration: attack the weak without weakening the strong (25/12/2026, evening)

Written BEFORE any new GPU run. Local CPU work only;
no quota burned, no browser, no deploy, nothing deleted or
moved. Previous packages (`hpsi-bits-mistos/`, `hpsi-colab-v5/`,
`proactivity/hpsi-kaggle-v5/`) intact; this package is new in
`workspace/hpsi-ataque-fracos/`.

## Gate (frozen, never relax)

**Total compression ≥ 3,50×** (embed+lm_head, fp16 norms/biases, scales,
act-order permutation, and patch included in the bytes) and **ΔPPL ≤ +5% in
each of the 4 windows and in the pooled result**, hashes checked,
`dense_bytes_materialized` 0 by design. Design target **≥ 3,55×**:
a scenario that does not meet the target on paper does not run. A synthetic PASS is not
gate evidence; screening only kills, never approves.

## Motivating facts

- A0 uniform int4 group128 (v5, 48 layers): **failed**, pooled ΔPPL
  **+33,55%**, windows **+71,61 / +62,37 / +5,42 / +8,30%**, total
  compression **2,91×** (embed+lm_head fp16 in that run — the measured damage is
  only from the projections). Do not repeat.
- B1 mixed bits (previous round): **3,5568×**, but pays for protecting
  down/edges with **gate/up int3 in the middle** — it weakens the presumed
  strong ones without measurement that they can take it. In this round B1 is only a
  screening reference, not a main arm.
- v5 calibration: **4×2048 = 8.192 tokens**, one domain. For
  `down_proj` (in=13.824) the Hessian is necessarily rank-deficient.
- Suspected weak ones: `down_proj` (outliers + Hessian), edges 0–7/40–47,
  `v/o_proj`, embed/lm_head int4 never measured in isolation. Presumed strong:
  `gate/up_proj` — **int4 floor in all S0–S5 arms, no exception**.

## Suggestions received, judged

**Gemini:** embed6/lm_head8 — **dead on paper** (accounting in
`contabilidade.py`): with the rest uniform int4 it reaches only **3,5017×**
(margin of 4,0 MB over the gate, −114,9 MB from the target) and zero protection for
down; adding down int5 drops it to **3,3338×** (breaks the gate); funding it
with gate/up int3 in the middle reaches 3,7536× by sacrificing the strong ones, forbidden
in this round. The affordable version becomes S3 (embed5/lm_head6). Multi-domain
calibration: **adopted** (design below). Anti-outlier: adopted as
act-order + clip search + damp selected on held-out data (AWQ/RHT out:
AWQ died in v9, AWQ+RHT was worse in the Plan A synthetic test). Patching:
adopted as S5 (64 columns/layer of down, bytes accounted for).

**GPT:** kernel parity — **adopted as a precondition** (dequant/
perm/patch/pack bit-identical to the reference before any PPL; scale/zero
rounded to fp16 before GPTQ/CD). Calibration 256–512 sequences:
**adopted** (256 primary, 512 only on a measured trigger). Act-order:
adopted with the permutation **accounted for** (4.276.224 bytes) and ablation in
the slice. Group64: adopted as S4 and selectively in S2/S3/S5.

## Scenarios (exact accounting, act-order included; detail in the REPORT)

| scenario | idea | compression | gate margin | gate/up |
|---|---|---|---|---|
| S0_CAL | method only: cal 256 + act-order + clip, uniform int4 | 3,7621× | 587,9 MB | int4 |
| S1_DOWN5 | down int5 + v int5 all, q g64 extremes | 3,5527× | 125,2 MB | int4 |
| S2_BORDAS | down int6 edges + down g64 middle + o int5 edges + v int5 | 3,5606× | 143,6 MB | int4 |
| S3_EMBED_LM | embed5/lm6 + down g64 + v int6 | 3,5534× | 126,9 MB | int4 |
| S4_GRUPO64 | group64 everywhere, incl. embed/lm | 3,5532× | 126,4 MB | int4 |
| S5_PATCH | down g64 + patch 64 col + o int6 edges + v int6 + embed5 | 3,5652× | 154,3 MB | int4 |
| REF_B1 | previous reference (gate/up int3 middle) | 3,5550× | 130,5 MB | **int3** |
| REF_GEMINI_LITERAL | embed6/lm8, rest uniform | 3,5017× | 4,0 MB | int4 — does not run |

## Hypotheses and order (one lever at a time, stop when it closes)

- **H-CAL:** the damage is mostly calibration/method (8.192 tokens,
  no act-order, no clip). Test: S0 in the slice + act-order ablation.
- **H-FRACO:** the damage concentrates in down/edges/v. Test: S1 vs S2 in the
  same slice (same Hessian, same window).
- **H-EMBED:** embed/lm int4 is a relevant part of the damage. Test: isolated
  embed/lm slice (int4 vs protected) before paying for S3.
- **H-GRUPO:** group64 fixes things where an extra bit is not needed. Test: S4.
- S5 (composite) only enters if patch/isolated protections show signal;
  composite first would confound attribution.

Spending order: paper (done) → isolated slices (L0 + embed/lm, up to 4
arms compared on the same Hessian) → 12-layer subset
(0–3, 22–25, 44–47) with 1–2 live arms → full run with **one** arm,
only if close. A failed full run does not generate a second full run in the same
session without a new pre-registration/order.

## Expanded calibration (frozen design)

256 sequences × 2048 = **524.288 tokens** (64× v5): wikitext_train 64,
en_geral 64, pt_geral 32, code 32, mathematics/science 32,
dialogue/instruction 32. Deterministic stratified split: **224 for the
Hessian + 32 held-out** to select damp/clip/act-order — never
select using the evaluation windows. Sources frozen by manifest
(source+license+sha256) before the GPU; an unavailable source is not silently
replaced. Decontamination: rejects a sequence with an exact 13-gram from the
eval windows or an exact duplicate (`calibracao.validar_manifesto`,
fail-closed). A sequence is a single document excerpt. Escalation to 512
only if the split-half trigger fires (cross proxy deviates >20% from 1) and
within the budget ceiling. Sequential Hessian over already-quantized hidden states in the full run;
in the subset, sequential within the subset
with the other layers fp16; in the L0 slice, fp16 input (isolates the layer).

## Kill criteria (fixed thresholds before measuring; `triagem.py`)

- **Paper:** scenario < 3,55× or gate/up < int4 does not run (literal Gemini and
  B1 dead here as main arms).
- **Parity:** kernel ≠ reference bit for bit ⇒ abort before PPL.
- **L0 slice** (rest fp16, window 1 — A0's worst, pre-registered):
  ΔPPL > **+2,0%** kills the arm.
- **Embed/lm slice:** int4 costing ≤ +0,5% ⇒ lever dead (do not pay for
  S3); protected still > +2,0% ⇒ arm dead.
- **Act-order:** improvement < 0,2 pp of ΔPPL and < 10% of proxy ⇒ discard
  (permutation+kernel do not pay). **Patch:** cuts < 15% of the proxy ⇒ out.
- **Subset:** pooled > +9% or worst window > +22% kills; full run only
  if pooled ≤ +5% **and** worst ≤ +10%; alive but far ⇒ next pre-registered
  scenario, without spending the full run and without inventing a new allocation.
- **Full:** any window/pooled > +5% or compression < 3,50× =
  arm FAIL, recorded with the same prominence. Baseline pooled > 15,
  divergent hash, or non-finite hidden = invalid evaluation, abort.
- **Kaggle clock/budget:** slice ≤ 60 min, subset ≤ 150 min,
  full ≤ 420 min, **package ≤ 600 min (10 h of the 30 weekly hours)**.
  Overrun ⇒ abort and preserve checkpoint; one account at a time, no
  charge, confirm reset quota and disk (~29,5 GB of shards +
  calibration hidden) before turning on the GPU.

## Minimum instrumentation (no relevant cost)

Per (layer, proj): held-out Hessian proxy, rel_mse, diag(H)
max/mean and p99/mean, effective rank, Cholesky jitter, CD changes.
Per layer: quantized hidden drift vs baseline (rel L2 + cosine).
Per-projection manifest with real file bytes + sha256; real bytes
checked against the accounting before any claim.
