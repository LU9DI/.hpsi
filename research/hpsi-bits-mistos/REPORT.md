# HPSI Qwen2.5-14B — v5 autopsy + mixed-bits design (25/12/2026, night)

**Local CPU only** work: no GPU, no Colab/Kaggle/ModelScope,
no burning quota, no deleting/moving, no deploy, zero cost. New package
in `workspace/hpsi-bits-mistos/`; originals intact.

## Honest verdict (summary)

The uniform int4 group128 A0 fails by a wide margin (+33,55% pooled
against a +5% ceiling) and **mixed bits within the same budget are not a
guaranteed fix**: they only close if the damage is concentrated in a
few layers/projections — and today **there is no local per-layer data
to know**. What did close tonight: exact accounting with
margin (prior B1 = **3,5568×**), a tested sensitivity allocator,
minimal instrumentation ready, preregistered screening that would have killed
the A0 before the 48 layers, and a cell/notebook ready for the next
GPU. The real bottleneck is measuring where the damage concentrates (B0) before
spending another full run.

## 1. Autopsy with what exists locally

**Searched for and NOT found locally:** `resultado_gate_v5.json`,
`manifesto_quant.json` (per-layer/projection proxies), per-layer
metrics, checkpoint — they are in the user's Drive, inaccessible from here.
Locally there are only the synthetics (`resultado_sintetico.json` from both
packages, PASS) and the code. Therefore **no per-layer claim is
made from data**; below is what the aggregate numbers and the
code allow concluding, and what is missing is declared.

**What the v5 numbers say:**

| window | quant PPL | base PPL | Δ | ΔNLL/token |
|---|---|---|---|---|
| 1 | 3,9149 | 2,2813 | +71,61% | 0,540 |
| 2 | 6,0408 | 3,7204 | +62,37% | 0,485 |
| 3 | 4,4296 | 4,2019 | +5,42% | 0,053 |
| 4 | 3,7012 | 3,4175 | +8,30% | 0,080 |
| pooled | — | 3,3226 | +33,55% | 0,289 |

- The damage is **from the projections only**: embed+lm_head were fp16 in that
  run (total 2,9147×). Quantizing embed/lm_head int4 (the Kaggle
  arm) can only worsen PPL from here — the PPL gate already
  fails before it.
- **Brutal heterogeneity across windows** (+71/+62% vs +5/+8%):
  it is not uniform quantization degradation; the first two
  windows (start of the test) explode and the last ones nearly touch the
  gate. Compatible with (a) specific channels/layers that certain
  activations trigger, or (b) a calibration Hessian that does not cover the
  regime of the first windows. Cannot separate without per-layer
  data — that is exactly what B0 measures.
- **Tiny calibration:** `N_CAL=4`, seq 2048 → **8.192 tokens**.
  For `down_proj` (in=13.824), the Hessian is necessarily
  rank-deficient (rank ≤ 8.192 < 13.824) and the 1% damp + jitter
  hold the inversion together. Reference GPTQ uses ~128 sequences
  (262 thousand tokens, 32× more). This is suspect no. 1 along with
  concentration, and the 2-pass CD on that Hessian can
  overfit the calibration (proxy drops, test PPL rises).
- **Sequential compounding:** each layer's Hessian is computed
  over the previous layer's already-quantized hidden (correct design for
  measuring the final model, but it accumulates error); without per-layer drift there is
  no knowing whether the error grows linearly or explodes in some layer.
- No act-order, static scales from the original W, fp16 hidden between
  layers, bf16 forward — minor deviations, recorded, they are not the
  explanation for +33%.
- Context: the 7B passed with 3,878×/+1,04%. A 14B degrading 30× more
  than the 7B under the same method is anomalous (larger is usually more
  robust) and reinforces a specific cause (layer/channel/calibration),
  not "int4 doesn't work".

**Exactly what is missing (for the next run to collect, ~zero cost):**
proxies per (layer, proj) — already recorded in the v5 manifest, just read them;
`rel_mse_peso`; diag(H) max/mean and p99/mean (channel outlier);
effective rank of H; quantized vs baseline hidden drift per layer
(rel L2 + cosine, cal and ev). Implemented in `sensibilidade.py`
(schema `hpsi-sensibilidade/v1`), using W/rec/H already at hand — no
extra forward.

## 2. Mixed-bits design — exact accounting

Format: codes in a bitstream of `ceil(params×bits/8)` bytes + fp16 scale
+ fp16 zero per group (4 B/group) ⇒ bpw = bits + 32/group, exact in the
14B shapes. Total params 14.770.033.664; fp16 = 29.540.067.328 B.
Uniform int4 group128 (with embed+lm_head int4) = 7.847.815.168 B =
**3,7641×** — leaving **592,2 MB** to the gate ceiling (3,50×) and
473,3 MB to the design target (3,55×). That space is what finances the
protection; int3 in the middle frees the rest.

**Prior B1** (no per-layer data; hypothesis H1 of the PREREG):

| component | bits/group | layers | params | bytes | bpw |
|---|---|---|---|---|---|
| down_proj | int6/128 | 48 | 3.397.386.240 | 2.654.208.000 | 6,25 |
| gate_proj | int3/128 | 32 (middle 8–39) | 2.264.924.160 | 920.125.440 | 3,25 |
| gate_proj | int4/128 | 16 (edges) | 1.132.462.080 | 601.620.480 | 4,25 |
| up_proj | int3/128 | 32 (middle) | 2.264.924.160 | 920.125.440 | 3,25 |
| up_proj | int4/128 | 16 (edges) | 1.132.462.080 | 601.620.480 | 4,25 |
| o_proj | int6/128 | 16 (edges 0–7, 40–47) | 419.430.400 | 327.680.000 | 6,25 |
| o_proj | int4/128 | 32 | 838.860.800 | 445.644.800 | 4,25 |
| v_proj | int6/128 | 48 | 251.658.240 | 196.608.000 | 6,25 |
| q_proj | int4/64 | 8 (0–3, 44–47) | 209.715.200 | 117.964.800 | 4,50 |
| q_proj | int4/128 | 40 | 1.048.576.000 | 557.056.000 | 4,25 |
| k_proj | int4/128 | 48 | 251.658.240 | 133.693.440 | 4,25 |
| embed+lm_head | int4/128 | — | 1.557.135.360 | 827.228.160 | 4,25 |
| norms/biases | fp16 | — | 840.704 | 1.681.408 | 16,00 |
| **total** | | | **14.770.033.664** | **8.305.256.448** | **4,4984** |

**Total compression = 3,5568×** (gate 3,50×; margin **+0,0568× =
134.762.788 bytes**; total bpw 4,4984 < 4,5185 of Plan A). Scale
overhead included in each row. Rationale: `down_proj` int6 in
all (outliers + rank-deficient Hessian), `v_proj` int6 in all
(cheap), edges protected, middle gate/up int3 paying the bill.

**Sensitivity allocator (B2):** greedy damage/byte over options
(3,128)…(8,128) with a declared error model (bit ≈ ÷4 in MSE,
half group ≈ ×0,7), ceiling 3,55×, deterministic, fail-closed without
measured damage. In the synthetic with damage concentrated in down, it protects
down L0 with int8 and keeps middle gate at int4, closing at 3,5502×.

## 3. Preregistered screening (only kills, never approves)

Thresholds fixed before measuring (detail in `PREREG.md`):
**slice** 1 sensitive layer, rest fp16, 1 window — kills if
ΔPPL > +2,0%; **subset** 12 layers (0–3, 22–25, 44–47),
4 windows — kills if pooled > +9% or worst > +22%; **full** only if
pooled ≤ +5% and worst ≤ +10%. The A0 v5 (+33,55%/+71,61%) would have died
at the subset, saving the 48-layer run.

## 4. Local implementation + synthetic

`workspace/hpsi-bits-mistos/`: `alocador.py` (accounting/allocation/
screening), `sensibilidade.py` (instrumentation), `quant_misto.py`
(RTN + GPTQ+CD generalized to bits 3–8 + bitstream), `celula_gpu.py`
(phases alocacao/sensibilidade/triagem/completo + generalized torch
`gptq_cd_gpu_misto`), `hpsi_bits_mistos.ipynb` (single cell, embedded
modules), `build_notebook.py`, `test_sintetico.py`, `PREREG.md`,
this `REPORT.md`.

**CPU synthetic: PASS** (13,2 s, `resultado_sintetico.json`):
accounting reproduces the exact v5 totals (7.847.815.168 B,
3,7641135×); B1 3,5568× with margin > 100 MB; allocator respects the ceiling
and protects the hot component; pack/unpack roundtrip int3/4/6/8 with
exact bytes; GPTQ+CD beats RTN on the proxy in all formats
(ratio ~0,89 in the synthetic with outliers — **not** the 0,133× of Plan
A, a different regime: here n=4.096, outlier 8×; recorded as a
partial negative for the optimizer in this regime); monotonicity int6 < int4
< int3; instrumentation detects the outlier (diag max/mean 33,3) and drift;
screening kills the real A0 and never approves. `py_compile` ok on everything;
notebook parse ok; `HPSI_FASE=alocacao` run locally printing the
frozen B1 table. **GPU not executed.**

Honest limit of the cell: the GPU layer loop reuses the v5 streaming
with a documented pinpoint swap (`gptq_cd_gpu` → `gptq_cd_gpu_misto`,
save via bitstream); the final integration is checked at the **slice**,
before spending subset/full. It is not a "press and
pass" notebook — it is the package ready for the slice→subset→full order.

## 5. Negatives and risks

- Without local per-layer data, B1 is a grounded prior, not a measurement.
  If the damage is diffuse (H1 false), B1/B2 die in screening and the
  attack becomes 8× calibration (B3) — preregistered, without loosening.
- gate/up int3 in the middle is the bet that pays for the protection; if gate/up
  are sensitive, screening kills it and the B2 allocator redistributes.
- embed+lm_head int4 RTN never had its PPL cost measured; it stacks on
  top of a PPL that already fails. Measure it in isolation at the slice if possible.
- A 134,8 MB margin is not slack for invented overhead: real file
  bytes checked before any claim (Plan A rule).

## 6. Next steps + exact command

1. **B0 first** (cheap): read the v5 manifest proxies in Drive/
   Kaggle + drift → damage ranking → decides H1 (mixed bits) vs H2
   (calibration). If the manifest is accessible in the GPU session,
   that is minutes, not a run.
2. Slice → subset → full only if it gets close (thresholds in the PREREG).
3. One account at a time, no charge, confirm quota/disk first.

```bash
# check allocation without spending GPU (CPU, seconds)
HPSI_FASE=alocacao HPSI_ROOT=/kaggle/working/hpsi-v5 python3 celula_gpu.py
# screening slice on the next GPU (Kaggle lu9di10 post-reset 21:00 / Colab)
HPSI_FASE=triagem HPSI_MAX_LAYER=0 HPSI_EMBED_LMHEAD_INT4=1 python3 celula_gpu.py
```

Gate intact: ≥3,50× total, ΔPPL ≤ +5% each window and pooled, hashes,
`dense_bytes_materialized` 0. Nothing approved tonight beyond the
synthetic — the advance is a closed design + instrumentation + screening
ready for the next quota to be spent measuring, not repeating the A0.
