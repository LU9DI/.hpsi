# Feature 032 — converge

Encode rápido sem perder PPL, medido no Pythia-410m-deduped
(modelo/artefatos fora do Git: `pythia-410m-artifacts-032/`),
protocolo inalterado (cal/eval 512 disjuntos, dim2/1 estágio
momentos^0,5 sample 32768 iter 10 grupo 128; 1 estágio ⇒ sem
refinamento). VM compartilhada, loadavg ~1,5–2 (pico 12,6 no
início); razões na mesma rodada são o sinal.

## Perfil (camada 12, momentos reais; s por linear)

Rótulos eram o gargalo: matmul "skinny" antigo 0,80–3,90 s vs
treino k-means++/Lloyd 0,54–0,68 s, normalize ≤0,008 s, fit de
escalas 0,01–0,09 s. BLAS de referência roda os matmuls
(N,2)×(2,256) e os densos a 1–2,5 GFLOPS nesta VM.

## Otimizações (encoder-side; representação/taxa/formato iguais)

- `_weighted_labels_fast`: shortlist espacial dim=2 (grade
  96×96 sobre o plano escalado pela razão de pesos, buckets por
  log2 da razão, top-12 candidatos) + rescore exato com pesos
  verdadeiros. Aproximação declarada: concordância com o exato
  ≥0,999999 nas 4 shapes da camada 12, distorção ponderada
  idêntica na precisão impressa; fallbacks exatos (dim≠2, K<32,
  N pequeno, peso zero). Rótulos: 3,6–4,2× vs matmul antigo na
  mesma rodada (ex.: 3,90→0,94 s).
- Rótulos exatos dim=2 por broadcasting com buffer reusado
  (1,2–1,4× vs matmul); sem tiles de pesos do tamanho da
  matriz; normalize de grupos em fp32 (mudança de arredondamento
  ~1e-6 declarada).
- Momentos: forward com lineares pré-transpostas e sem LM head
  (logits nunca foram necessários): cal128 57,9→47,1 s na mesma
  rodada (1,23×), momentos idênticos (diff rel. máx. 0,0);
  cal512 rápido = 182,1 s. Momentos viram o maior custo
  restante (59% do pipeline momentos+encode).

## Resultado 410m

| Métrica | Antes | Agora |
|---|---:|---:|
| encode dim2 (c/ decode+MSE) | 332,1 s (030) | 124,2 s (2,67×) |
| PPL-512 kernel | 3,842 (029; INT4 4,285) | 3,847 (+0,005) |
| PPL-128 kernel | 28,021 (030) | 28,057 |
| bpw / artefato | 4,128 / 155,8 MB | 4,128 / 155,8 MB |
| MSE de peso | 1,016e-5 (029) | 1,016e-5 |

Kernel: `dense_weight_bytes_materialized == 0`. Encode dim2
(124 s) aproxima do INT4 histórico (97,0 s, 030, não remedido)
mantendo a vantagem de PPL. Extrapolação declarada p/ 1,4b
(031): encode 874 s → ~330 s pela mesma razão; momentos
789 s → ~640 s; não medido no 1,4b nesta rodada.

## Amostragem declarada — negativo

cal256 (metade dos tokens de calibração): momentos 91,4 s,
mas PPL-512 4,233 vs 3,847 — redução de calibração reprova;
mantido cal512. Sample/iter do k-means também não reduzidos:
16384/6 custou +2,4% de distorção ponderada numa linear real
(momentos sintéticos declarados) por ganho pequeno após o
shortlist. `feature032-cal256.json` registra a rodada.

## Veredito

- AC-001: cumprido (encode ≥2×, PPL dentro de +0,02).
- D-15 G0: segue NÃO aprovado. Encode deixou de ser o gargalo
  dominante no 410m, mas momentos (forward denso de calibração
  em CPU/numpy) dominam agora; eval segue 512 tokens de um
  texto e nada fora de CPU/numpy foi provado. Próximos
  gargalos: momentos mais baratos sem perder PPL (ex.: forward
  de calibração quantizado/streaming medido, não amostragem),
  eval maior, e confirmar o encode rápido no 1,4b.
- Suíte: 308 testes, 307 verdes; 1 falha pré-existente
  (`test_adaptive_pair.Feature018BenchmarkSmokeTests`, mesma da
  031). Testes novos da 032 (8) verdes.
- Sem push/PR/merge/release; commit local. Nada deletado, sem
  custo, modelo/artefato fora do Git.
