# Qwen2.5-7B Kaggle run 2026-12-18 — diagnóstico NaN

Resultado: compressão 3,878x, hashes 4/4, PPL NaN (baseline e encodado),
rel_mse NaN em lm_head/layer27. Gate NÃO aprovado, G0 NÃO aprovado,
nenhum PPL válido.

Causa raiz: modelo nativo BF16 carregado em FP16. Ativações Qwen2.5
ultrapassam 65504 (teto FP16) nas camadas finais -> Inf/NaN em logits,
PPL baseline NaN, momentos de calibração NaN (layer27/lm_head) e
rel_mse NaN no encode dependente desses momentos. Compressão/hashes
não dependem disso e permanecem válidos como medição de bytes.

Correção (benchmarks/qwen25_7b_kaggle.py): BF16 quando suportado;
T4 (SM75, sem BF16) usa FP32 + offload CPU parcial. Guardas
fail-closed: PPL/momentos/rel_mse não-finitos abortam antes de
qualquer veredito. HPSI_REUSE_ENCODED=1 pula re-encode só se o
encodado existente tiver rel_mse finito em todos os tensores — o
artefato da run NaN foi descartado e estava contaminado, então o
rerun precisa re-encodar. Gate inalterado: >=3,5x e delta PPL <=+5%.
