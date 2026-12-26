# HPSI — ataque aos fracos sem enfraquecer os fortes (pacote Kaggle)

Pré-registro em `PREREG.md`, relatório em `REPORT.md`. Gate congelado:
≥3,50× total e ΔPPL ≤ +5% em cada janela e no pooled. Nenhuma GPU foi
executada na geração deste pacote.

## Arquivos

- `contabilidade.py` — cenários S0–S5 + referências, bytes exatos
  (embed/lm independentes, permutação act-order, patch).
- `quant_ataque.py` — GPTQ+CD com act-order, clip search, patch,
  dequant de referência e kernel-sim (paridade).
- `calibracao.py` — cotas multi-domínio 256/512, manifesto,
  descontaminação, split Hessiano/held-out, gatilho de escalação.
- `triagem.py` — kill criteria, tetos de relógio, estimativas de FLOPs.
- `celula_kaggle.py` — fases alocacao/paridade (CPU) e
  fatia/subconjunto/completo (GPU fail-closed).
- `hpsi_ataque_fracos.ipynb` — célula única, módulos embutidos, padrão
  CPU (alocacao+paridade). Regenerar com `build_notebook.py`.
- `test_sintetico.py` / `resultado_sintetico.json` — sintético CPU PASS.
- `alocacoes_congeladas.json` — alocações + contabilidade congeladas.

## Ordem na próxima GPU (Kaggle, cota de 30 h preservada)

```bash
# 0) CPU, segundos: conferir alocação e paridade sem gastar GPU
HPSI_FASE=alocacao HPSI_ROOT=/kaggle/working/hpsi-ataque-fracos python3 celula_kaggle.py
HPSI_FASE=paridade python3 celula_kaggle.py

# 1) fatia primeiro (teto 60 min), cenário S0; repetir S1/S2/S4 no
#    mesmo Hessiano se a fatia pedir comparação
HPSI_FASE=fatia HPSI_CENARIO=S0_CAL HPSI_CONFIRMA_COTA=1 HPSI_CONFIRMA_DISCO=1 python3 celula_kaggle.py

# 2) subconjunto 12 camadas só com braço vivo na fatia (teto 150 min)
HPSI_FASE=subconjunto HPSI_CENARIO=S1_DOWN5 HPSI_CONFIRMA_COTA=1 HPSI_CONFIRMA_DISCO=1 python3 celula_kaggle.py

# 3) completo só encostando (pooled <= +5% e pior <= +10%), um braço
HPSI_FASE=completo HPSI_CENARIO=S1_DOWN5 HPSI_CONFIRMA_COTA=1 HPSI_CONFIRMA_DISCO=1 python3 celula_kaggle.py
```

As fases GPU recusam sem `HPSI_CONFIRMA_COTA=1` e `HPSI_CONFIRMA_DISCO=1`
(cota resetada confirmada, uma conta por vez, sem cobrança; disco para
shards bf16 ~29,5 GB + hidden de calibração + checkpoints). O loop de
camadas reusa o streaming do pacote v5 do Kaggle com o quantizador e a
alocação deste pacote — integração conferida na fatia, antes de gastar
subconjunto/completo. Teto do pacote: 10 h das 30 h semanais.
