# HPSI codebook — tensão bpw atacada no CPU (2026-12-22)

**Pergunta:** a base 4,504 bpw / 3,553× estoura o teto de gate de
4,25 bpw. Alguma variante fecha ≤4,25 sem colapsar o proxy?
**Resposta (proxy sintético, não é PPL): sim — o desperdício é a
escala (0,5 bpw), não os índices (4,0 bpw).** Cortar escala fecha o
teto com proxy ≈ base; cortar índices colapsa.

Critério pré-declarado: bpw ≤4,25 **e** proxy mediano ≤1,25× base
**e** vantagem ≥1,5× vs RTN INT4 (sweep). Dois experimentos CPU,
custo zero, sem baixar modelo:

1. `sweep_bpw.py` → `resultado_sweep_bpw.json`: 18 variantes no
   sintético do dry-run (2 camadas × 7 projeções, mesmo seed/projeção).
2. `confirm_bpw.py` → `resultado_confirm_bpw.json`: 10 variantes em
   matrizes 1024×1024 e 1024×2048 (4–8 blocos RHT, energia variando
   por linha/coluna/bloco-256, codebook treinado em amostra de 25k
   vetores, 2 seeds) — anti-artefato do sintético pequeno.

## Tabela (bpw/compressão = conta exata do artefato 14B)

| variante | bpw | comp. | proxy sweep vs base | proxy confirm vs base | fecha? |
|---|---:|---:|---:|---:|---|
| base d8 4×256 s32 FP16 | 4,504 | 3,553× | 1,000 | 1,000 | não (teto) |
| **hier4 s32** (linha FP16 + razão 4bit/bloco32) | **4,131** | **3,873×** | **0,961** | **0,994** | **sim** |
| s64 FP8 e4m3 | 4,129 | 3,875× | 1,000 | 1,045 | sim |
| s128 FP16 | 4,129 | 3,875× | 1,050 | 1,095 | sim |
| s256 FP16 (= bloco RHT) | 4,066 | 3,935× | 1,035 | 1,085 | sim |
| s64 FP16 / s32 FP8 | 4,254 | 3,761× | 1,052 / 0,973 | — | não (overhead empurra +0,004) |
| row_only (só escala de linha) | 4,006 | 3,994× | 1,035 | **1,735** | não — artefato do sintético |
| d16 7×256 s32 | 4,011 | 3,989× | 0,887 | **1,748** | não — artefato (codebook memoriza) |
| d16 8×256 s128 | 4,138 | 3,867× | 0,477 | 1,105 | sem ganho real, +compute |
| mix 256,256,256,64 s64 | 4,003 | 3,997× | 1,554 | 1,413 | colapsa |
| d8 4×128 s32 | 4,002 | 3,998× | 2,228 | 1,778 | colapsa |
| d8 3×256 s32 | 3,503 | 4,567× | 3,401 | — | colapsa |

Hidden camada 1 no sweep: base 0,1080; hier4 0,0995; s64fp8 0,1075;
s128 0,1081. Entropia medida dos índices: 7,85–7,95 bits/índice —
ANS renderia no máximo ~0,05 bpw e complica acesso aleatório;
não contado.

## Leitura

- Após o RHT, a RMS por bloco varia pouco: escala fina é quase
  redundante. Hier4 mantém granularidade de bloco-32 por 0,125 bpw
  (razão log2 em 4 bits, passo 0,2, faixa ±1,4) e foi a melhor nos
  dois experimentos — proxy igual/melhor que a base gastando
  0,37 bpw a menos.
- s128 FP16 (4,129 bpw / 3,875×) é praticamente o orçamento do
  escalar que reprovou (4,125 bpw / 3,878×, PPL +14,96%): comparação
  justa no mesmo orçamento quando a GPU liberar.
- Cortar índice (estágio menor/menos estágios/K menor) degrada
  1,4–3,4× o proxy: os 4,0 bpw de índice estão bem gastos.
- **Conflito aritmético que resta (decisão de orçamento, não
  técnica):** ≤4,25 bpw ⇒ ≥3,76× de compressão; alvo 3,50–3,60×
  ⇒ 4,44–4,57 bpw. Não existe variante nos dois ao mesmo tempo.
  Fechar o teto significa mirar ~3,87×, não 3,55×.

## Pronto para a GPU (Nebius/AMD), já no smoke_codebook.py

`--scale-mode {fp16,fp8,hier4}` implementado (RVQ + accounting +
testes). Ordem sugerida do smoke real de 2 camadas:

```bash
# 1) hier4 — melhor proxy nos dois experimentos CPU
python3 smoke_codebook.py --hf-model Qwen/Qwen2.5-14B --layers 0,1 \
  --seq-len 8192 --calib-file tokens_wikitext2.npy --early-abort \
  --scale-mode hier4 --scale-block 32 --out resultado_smoke_hier4.json
# 2) s128 FP16 — formato conservador, orçamento do escalar reprovado
python3 smoke_codebook.py --hf-model Qwen/Qwen2.5-14B --layers 0,1 \
  --seq-len 8192 --calib-file tokens_wikitext2.npy --early-abort \
  --scale-block 128 --out resultado_smoke_s128.json
```

Ressalvas: sintético ≠ 14B (distribuição real de energia por bloco e
clipping do hier4 em ±1,4 log2 só o smoke real revela); proxy não
aprova PPL nem FINAL_GO; `--ldlq-feedback` segue só com fp16.
