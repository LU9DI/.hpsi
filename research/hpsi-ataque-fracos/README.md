# HPSI — attack the weak without weakening the strong (Kaggle package)

Pre-registration in `PREREG.md`, report in `REPORT.md`. Frozen gate:
≥3.50× total and ΔPPL ≤ +5% in each window and in the pooled. No GPU was
executed in generating this package.

## Files

- `contabilidade.py` — scenarios S0–S5 + references, exact bytes
  (independent embed/lm, act-order permutation, patch).
- `quant_ataque.py` — GPTQ+CD with act-order, clip search, patch,
  reference dequant and kernel-sim (parity).
- `calibracao.py` — multi-domain quotas 256/512, manifest,
  decontamination, Hessian/held-out split, escalation trigger.
- `triagem.py` — kill criteria, clock ceilings, FLOPs estimates.
- `celula_kaggle.py` — alocacao/paridade phases (CPU) and
  fatia/subconjunto/completo (GPU fail-closed).
- `hpsi_ataque_fracos.ipynb` — single cell, embedded modules, CPU
  default (alocacao+paridade). Regenerate with `build_notebook.py`.
- `test_sintetico.py` / `resultado_sintetico.json` — synthetic CPU PASS.
- `alocacoes_congeladas.json` — frozen allocations + accounting.

## Order on the next GPU (Kaggle, 30 h quota preserved)

```bash
# 0) CPU, seconds: check allocation and parity without spending GPU
HPSI_FASE=alocacao HPSI_ROOT=/kaggle/working/hpsi-ataque-fracos python3 celula_kaggle.py
HPSI_FASE=paridade python3 celula_kaggle.py

# 1) slice first (60 min ceiling), scenario S0; repeat S1/S2/S4 on the
#    same Hessian if the slice calls for comparison
HPSI_FASE=fatia HPSI_CENARIO=S0_CAL HPSI_CONFIRMA_COTA=1 HPSI_CONFIRMA_DISCO=1 python3 celula_kaggle.py

# 2) 12-layer subset only with a live arm in the slice (150 min ceiling)
HPSI_FASE=subconjunto HPSI_CENARIO=S1_DOWN5 HPSI_CONFIRMA_COTA=1 HPSI_CONFIRMA_DISCO=1 python3 celula_kaggle.py

# 3) full only when close (pooled <= +5% and worst <= +10%), one arm
HPSI_FASE=completo HPSI_CENARIO=S1_DOWN5 HPSI_CONFIRMA_COTA=1 HPSI_CONFIRMA_DISCO=1 python3 celula_kaggle.py
```

The GPU phases refuse without `HPSI_CONFIRMA_COTA=1` and
`HPSI_CONFIRMA_DISCO=1` (confirmed reset quota, one account at a time,
no charge; disk for bf16 shards ~29.5 GB + calibration hidden +
checkpoints). The layer loop reuses the streaming from the Kaggle v5
package with this package's quantizer and allocation — integration
checked in the slice, before spending subset/full. Package ceiling:
10 h of the 30 weekly h.
