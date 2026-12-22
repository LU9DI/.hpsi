# Ideias Gemini — 2026-12-22 (registro, sem promoção)

Fonte: propostas do Gemini trazidas por Lucas em 2026-12-22. Gate 14B inalterado: ≥3,50×, PPL ≤+5%, FINAL_GO não aprovado. Proxy CPU não prova PPL.

## P1 — QTIP treliça computada + OWQ (prioridade 1)
- QTIP (Trellis-Coded Quantization, códigos computados): mesmo RHT+BlockLDLQ, troca codebook vetorial 8D E8 (QuIP#) por treliça bitshift dimensão efetiva >100, códigos computados ≤4 instruções/peso, sem LUT gigante/L1. Sem fine-tuning supera QuIP#/AQLM 4-bit (literatura); casa Direct Compute.
- OWQ/mixed-precision: ~0,5–1% colunas salientes/outliers precisão alta, resto 4-bit, ~4,1–4,5 bpw (Qwen2.5-14B outliers fortes; escalar +14,96%).
- NestQuant alternativa: reticulado Gosset 8D aninhado, escalas β programação dinâmica, QA-LDLQ.
- Teste mata/prova: 2 camadas reais 14B vs QuIP# 4,509 bpw Hessian+hidden, ≥3,50×, dense_bytes_materialized==0. CPU p/ escolher método (1.5B, 1–2 camadas 14B); GPU p/ gate PPL 48 camadas WikiText-2 e velocidade kernel.

## P2 — Alocação bits assimétrica por sensibilidade
Fisher/Hessian por camada: ~3,5 bpw tolerantes, ~5,5–6 bpw sensíveis, ≥3,50× global menos perda PPL. Teste sensibilidade single-layer primeiro.

## P4 — sketch32 + H2O (com AURIX)
Memória sessão: sketch32 recall 0,995 8,2× + recentes/H2O ΔNLL +0,019, quente exato/frio indexado. Replay tarefa longa.

## Ordem
Triagem CPU P1 → P2 → vencedor sobe GPU (ModelScope A10 quota 34h57m / Kaggle reset / Nebius / AMD) só gate final. Não esperar GPU p/ implementar/comparar.

## Atualização 2026-12-22 — superados/mortos e falsificação
- **Superados/mortos:** Plano A escalar; 4,1258 bpw uniforme (V6 +25,68% PPL; RHT+BlockLDLQ +14,96% PPL); E8 LUT-bound como caminho único.
- **Contrato:** `evidence_manifest/v1` com `metrics.dense_bytes_materialized == 0`.
- **Falsificação 2026-12-22:** OWQ 0,5% + RVQ venceu no proxy em 4,211 bpw (~3,80×, dentro do gate ≥3,50× e mais enxuto que QuIP# 4,509 bpw); QTIP aproximado perdeu no proxy e foi descartado.
- **Próximo gate:** PPL real do 14B em GPU (≤+5%). Único candidato: OWQ 0,5% + RVQ.
