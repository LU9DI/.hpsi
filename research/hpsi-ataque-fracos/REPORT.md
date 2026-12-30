# HPSI Qwen2.5-14B — attack the weak without weakening the strong (25/12/2026, night)

**Local CPU work only**: no GPU, no browser, no Colab/Kaggle/
ModelScope, no burning quota, no deleting/moving, no deploy, zero cost.
New package in `workspace/hpsi-ataque-fracos/`; originals intact.
Pre-registration in `PREREG.md`, written before any new run.

## Honest verdict (summary)

down/edges can be protected **without** paying with gate/up int3 — but only
because this round's biggest lever is not bits, it is method: 64× larger
multi-domain calibration, act-order, and clip search cost almost zero
bytes (the permutation, 4,3 MB, is now accounted for). If the damage is
mostly calibration — a strong hypothesis, given that v5 calibrated with
8.192 tokens for a 13.824-input Hessian — S0 (uniform int4,
3,7621×) closes with huge headroom. If the damage concentrates in the weak
parts, S1/S2 protect down/edges/v while keeping gate/up at int4 and closing at 3,55×+. What
does **not** close is the literal Gemini: embed6/lm_head8 alone consumes
almost the entire gate margin (3,5017×, 4,0 MB of headroom) and leaves down
unprotected; with down int5 it breaks the gate (3,3338×). Nothing here is gate
evidence: it is a design closed on paper + screening that kills early + a package
ready for the next quota to be spent measuring, not repeating A0
(+33,55% pooled, windows +71/+62/+5/+8%) or B1 without knowing whether gate/up
can withstand int3.

## 1. Exact scenario accounting

Base: 14.770.033.664 params, fp16 = 29.540.067.328 bytes. Format:
bitstream codes + fp16 scale/zero per group (bpw = bits + 32/group),
fp16 norms/biases, **uint16 act-order permutation = 4.276.224 bytes**, and
patch accounted for. Uniform int4 group128 without permutation reproduces the
known v5 number: 7.847.815.168 bytes = 3,7641×; B1 without
permutation reproduces 8.305.256.448 = 3,5568×. Protection budget:
473,3 MB to the design target (3,55×), 592,2 MB to the gate (3,50×).

Exact cost of each lever (over uniform int4 group128):

| lever | extra bytes |
|---|---|
| down int4→int5, 48 layers | +424.673.280 |
| down group128→64, 48 layers | +106.168.320 |
| group64 on all projections | +412.876.800 |
| o int4→int6 at the edges (16) | +104.857.600 |
| v int4→int6, 48 layers | +62.914.560 |
| embed or lm_head +1 bit | +97.320.960 each |
| embed6+lm_head8 (literal Gemini) | +583.925.760 |
| patch 64 columns/layer on down | +31.463.424 |
| act-order permutation (all) | +4.276.224 |
| gate/up int4→int3 in the middle (B1) | −566.231.040 (what we avoid) |

Pre-registered scenarios (all with act-order+clip+256 calibration;
S0–S5 with gate/up ≥ int4 in every layer, checked in code):

| scenario | design | bytes | compression | gate margin | target margin |
|---|---|---|---|---|---|
| S0_CAL | uniform int4, method only | 7.852.091.392 | **3,7621×** | 587.927.844 | 469.054.334 |
| S1_DOWN5 | down5+v5 all, q g64 extremes | 8.314.775.552 | **3,5527×** | 125.243.684 | 6.370.174 |
| S2_BORDAS | down6 edges, down g64 middle, o5 edges, v5, q g64 extr. | 8.296.425.472 | **3,5606×** | 143.593.764 | 24.720.254 |
| S3_EMBED_LM | embed5/lm6, down g64, v6 | 8.313.137.152 | **3,5534×** | 126.882.084 | 8.008.574 |
| S4_GRUPO64 | group64 on everything incl. embed/lm | 8.313.628.672 | **3,5532×** | 126.390.564 | 7.517.054 |
| S5_PATCH | down g64+patch64, o6 edges, v6, embed5, lm g64 | 8.285.700.096 | **3,5652×** | 154.319.140 | 35.445.630 |
| REF_B1 | B1 with permutation (gate/up int3 middle) | 8.309.532.672 | 3,5550× | 130.486.564 | 11.613.054 |
| REF_GEMINI_LITERAL | embed6/lm8, rest uniform | 8.436.017.152 | 3,5017× | 4.002.084 | **−114.871.426** |
| REF_GEMINI_DOWN5 | literal + down5 | 8.860.690.432 | **3,3338×** | −420.671.196 | −539.544.706 |
| REF_GEMINI_FUNDED | literal paid for with gate/up int3 middle | 7.869.786.112 | 3,7536× | 570.233.124 | 451.359.614 |

Reading: S1/S3/S4 close the target with a thin margin (6–8 MB) — any
unaccounted extra tensor breaks the target (not the gate, whose margin is
125 MB+); that is why the permutation and patch entered the accounting and the pre-registration
forbids extra tensors outside the manifest. S2 and S5 have more headroom over the
target. The literal Gemini is unviable as an arm: either it does not protect down, or it
breaks the gate, or it sacrifices gate/up — all three ways out are forbidden or
failed in this round. The payable version (embed5/lm6) is S3, and even
it only runs if the isolated slice proves embed/lm int4 is part of the damage.

## 2. Expanded calibration (design)

256 sequences × 2048 = 524.288 tokens (64× v5's 8.192), fixed
multi-domain quotas (wikitext_train 64, en_geral 64, pt_geral 32, code
32, math/science 32, dialogue/instruction 32), stratified split
224 Hessian + 32 held-out to select damp/clip/act-order without touching
the eval. Manifest with source+license+sha256 frozen before the GPU,
exact 13-gram decontamination against the eval windows and exact dedup,
fail-closed (`calibracao.py`). Escalation to 512 only on a measured
split-half trigger in the slice (cross proxy deviates >20%), within the budget
cap — it is GPT's cap (256–512) without spending 512 by default.

Declared estimates (not measurement; assumed T4 efficiency of
25 effective TFLOPS, refutable by the slice clock): calibration
forward 15,49 PFLOP (~10 min), full Hessian 17,54 PFLOP
(~12 min), subset Hessian 4,38 PFLOP (~3 min), eval of the
4 windows 484 TFLOP. Python GPTQ/CD loops and shard I/O dominate the
real clock — that is why the kill is by clock cap, not by the
estimate: slice ≤60 min, subset ≤150 min, full ≤420 min,
**package ≤600 min (10 h of Kaggle's 30 weekly hours)**.

## 3. Anti-outlier method and kernel parity

Act-order (columns in decreasing diag(H) order, groups in permuted
order, codes stored permuted + uint16 perm), per-group clip search (grid includes 1,0: never worse than min/max on the declared MSE, zero
extra bytes), damp selected on held-out, patch of the 64 columns with the
largest proxy contribution in S5. AWQ/RHT/SmoothQuant out (recorded
prior negatives). Kernel parity as a precondition: scale/zero
rounded to fp16 before GPTQ/CD, reference dequant bit-equal to the
kernel-sim with perm+patch, exact pack/unpack — no parity, no PPL.

## 4. Fast screening and kill criteria

Paper → isolated slices → subset → full only if it comes close.
L0 slice (rest fp16, window 1, A0's worst): ΔPPL > +2,0% kills.
Isolated embed/lm slice decides the Gemini lever before paying for it
(int4 ≤ +0,5% ⇒ lever dead; protected > +2,0% ⇒ arm dead).
Act-order ablation on the slice (improvement <0,2 pp and <10% proxy ⇒ out).
12-layer subset (0–3, 22–25, 44–47): pooled > +9% or worst > +22%
kills (the real A0, +33,55/+71,61, would die here); full only with pooled
≤ +5% and worst ≤ +10%, a single arm. Alive but far ⇒ next pre-registered
scenario, without inventing a post-hoc allocation and without loosening thresholds.
Kill by clock and by the budget above; an invalid evaluation (pooled baseline
>15, divergent hash, non-finite) aborts without reporting a delta.

## 5. Synthetic CPU: PASS

`test_sintetico.py` in 3,5 s, `resultado_sintetico.json`:
accounting reproduces uniform (7.847.815.168 B, 3,7641×) and B1
(8.305.256.448 B, 3,5568×); S0–S5 close at ≥3,55× with the permutation in the accounting
and gate/up ≥ int4; literal Gemini outside the target, with down5 outside the gate,
funded only with gate/up int3; calibration manifest accepts the valid
and rejects contaminated/duplicate, stratified 224/32 split, 512 trigger
and held-out selection correct; chunked Hessian equal to the direct one;
act-order+clip cut the synthetic proxy to 0,903× of the no-method one
(clip alone: RTN MSE 0,891×); a 16-column patch cuts 48,3% of the
synthetic proxy; bit-equal kernel parity with perm+patch; exact int3/4/5/6/8
pack/unpack; screening kills the real A0 and never approves; budget
aborts above the caps. `py_compile` ok everywhere; CPU phases of the cell
executed locally (frozen allocation + parity OK); GPU phase without
quota confirmation refuses (fail-closed checked); notebook parse ok.
**GPU not executed.** Honest limit: the GPU layer loop reuses the
streaming from Kaggle's v5 package with a new quantizer/allocation;
integration is checked in the slice before spending subset/full —
it is not a "press and pass" notebook.

Recorded risks: thin target margin in S1/S3/S4 (6–8 MB); the L0 slice
may not represent the middle (subset covers it); the synthetic patch is a
favorable regime (8× outlier, 16/512 columns) and does not promise 48% on the
real model; multi-domain calibration may dilute the eval domain
(mitigation: 64/256 wikitext_train + stratified held-out); act-order
increases kernel complexity (mitigation: parity + ablation with kill).

## 6. Next steps + exact command

1. Freeze the calibration manifest (sources/licenses/sha256) and validate
   with `calibracao.validar_manifesto` — CPU, before any GPU.
2. In the next Kaggle window (quota confirmed, one account, no charge,
   disk checked): isolated slices → subset → full only if it comes close,
   PREREG clock caps.

```bash
# CPU, seconds, without spending GPU
HPSI_FASE=alocacao HPSI_ROOT=/kaggle/working/hpsi-ataque-fracos python3 celula_kaggle.py
HPSI_FASE=paridade python3 celula_kaggle.py
# slice (60 min cap), then subset/full only per the verdicts
HPSI_FASE=fatia HPSI_CENARIO=S0_CAL HPSI_CONFIRMA_COTA=1 HPSI_CONFIRMA_DISCO=1 python3 celula_kaggle.py
```

Gate intact: ≥3,50× total, ΔPPL ≤ +5% each window and pooled, hashes,
`dense_bytes_materialized` 0. Artifacts: `PREREG.md`, `REPORT.md`,
`README.md`, `contabilidade.py`, `quant_ataque.py`, `calibracao.py`,
`triagem.py`, `celula_kaggle.py`, `build_notebook.py`,
`hpsi_ataque_fracos.ipynb`, `test_sintetico.py`,
`resultado_sintetico.json`, `alocacoes_congeladas.json` — all in
`workspace/hpsi-ataque-fracos/`.
