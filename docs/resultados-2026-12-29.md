# Resultados 29/12/2026 — DNM verificação própria + RTT + contexto local

Manifesto agregado público. Receita fina, calibração e logs brutos
ficam no repositório privado, conforme a regra de exposição.

## Verificação própria (Qwen3-8B Q4_K_M, 1× T4 Kaggle, sem RTT real)

- Fixo K=5: equivalência empírica observada vs K0 nos prompts
  código e repetitivo (ids idênticos, nenhum stop emitido).
  Não é garantia bit a bit: histórico numérico do KV em lote pode
  flipar argmax em empate próximo.
- Adaptativo e adaptativo_solo: divergiram em código@53
  (margens 0,0269 / 0,106), descartados como modos exatos.
  Adaptativo fica só como teto de velocidade rotulado não-exato.

## RTT injetado 0/20/50 ms (sleep, projeção rotulada)

Agregado tok/s por rajada, código+repetitivo ×96:

| RTT | K0 | Fixo K=5 | Adaptativo (não-exato) |
|---|---:|---:|---:|
| 0 ms | 38,33 | 33,22 | 47,12 |
| 20 ms | 23,41 | 26,83 | 31,43 |
| 50 ms | 13,35 | 17,57 | 18,75 |

Veredito: `PASS_RTT50_FIXO_SE_PAGA_POR_RAJADA`. Em RTT 0 o fixo
perde para o K0; acima de RTT 0 a amortização da ida e volta paga.

Runner reproduzível em um comando: `benchmarks/dnm-runner/`.

## Camada local de contexto/tokens (congelada)

- Redução multi-turno contra grep com dedup próprio:
  83,8% (repo HPSI) / 86,4% (repo Aurix), recall exata 100%.
- Discovery lexical: HPSI 100%, Aurix 85% (meta 92% não atingida).
- PT→EN fraco (5–10%); grafo/PageRank morto por ganho zero.
- Memória efetiva persistente com invalidação por hash da fonte.
