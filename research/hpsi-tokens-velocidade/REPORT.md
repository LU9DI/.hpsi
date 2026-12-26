# Relatorio
Adotado: tokens/velocidade centrais, painel TTFT/prefill/decode, Paged KV+batching+embedding preservados.
## Medicao real CPU nesta VM (operacoes, nao inferencia de modelo)
- Matvec projecao 5120x5120: fp16 172,91ms vs int4-dequant naive 59,15ms (banda de memoria; nao e kernel fundido nem tok/s).
- Embedding lookup 2048: direto 0,173ms vs dedup 0,190ms — dedup NAO venceu aqui, negativo registrado.
- KV prefixo 2048x5120: copia 1,19ms vs bloco compartilhado ~0ms — paged/prefixo evita copia real.
- Memoria max do benchmark: 328MB.
## Honesto
Nenhum numero acima e tokens/s do Qwen14B. Gate real exige painel completo na triagem Kaggle com modelo, prefill/decode/TTFT separados. Sintetico anterior nao promovido a real.
