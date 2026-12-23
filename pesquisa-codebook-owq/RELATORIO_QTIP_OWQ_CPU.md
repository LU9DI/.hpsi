# HPSI QTIP/OWQ vs QuIP# — proxy CPU (2026-12-22)

Script: `qtip_owq_cpu.py` → `resultado_qtip_owq_cpu.json`.
Sintético 128×512, 2 seeds/cenário, proxy Hessiano mediano.
**Proxy não aprova PPL nem FINAL_GO.**

| método | bpw | proxy neutro vs hier4 | proxy outlier vs hier4 |
|---|---:|---:|---:|
| QuIP# RVQ base fp16 s32 | 4,504 | 1,019 | 0,988 |
| QuIP# RVQ hier4 | 4,131 | 1,000 | 1,000 |
| QTIP-TCQ hier4 (aprox.) | 4,131 | 1,549 | 1,603 |
| LDLQ INT4 | 4,125 | 3,919 | 3,289 |
| OWQ 1% + escalar LDLQ | 4,244 | 3,623 | 4,261 |
| **OWQ 0,5% + RVQ hier4** | **4,211** | **0,991** | **0,760** |
| OWQ 1% + RVQ hier4 | 4,291 (>teto) | 0,988 | 0,604 |

## Leitura

- **OWQ sobre RVQ é a alavanca real**: guardar 0,5% das colunas
  salientes exatas corta 24% do proxy no cenário outlier e não
  piora no neutro, fechando 4,211 bpw ≤ teto 4,25. Accounting
  honesto: índices RVQ da coluna saliente são mantidos (vetor
  dim-8 mistura colunas), bpw = 4,131 + frac×16. 1% estoura o teto.
- OWQ sobre escalar não salva o escalar (3,6–4,3× pior que RVQ):
  outlier não era o único problema do INT4.
- **QTIP aqui é aproximação do mecanismo** (TCQ escalar, 16 estados,
  Viterbi ponderado por diag(H_rot), níveis gaussianos computados,
  sem feedback LDLQ integrado): perdeu 1,55–1,60× para o RVQ
  aprendido no mesmo bpw. Isso **não refuta o QTIP oficial** — o
  ganho dele vem da treliça de dimensão efetiva alta + LDLQ, que
  esta aproximação não tem. Implementar QTIP fiel é trabalho de
  kernel/treliça maior; pelo proxy, não é o próximo passo barato.
- Próximo smoke GPU (quando liberar), ordem: 1) RVQ hier4 +
  OWQ 0,5% salientes; 2) RVQ hier4 puro; 3) s128. Saliente =
  top 0,5% por diag(H)·energia da coluna, por projeção.
