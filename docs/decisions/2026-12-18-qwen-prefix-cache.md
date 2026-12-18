# Prefix cache exato entre requisições (night20, opt-in)

## Problema
O caminho Qwen enfileirado compartilha prefixo dentro de uma requisição
(paged KV CoW, night12) e agenda muitas requisições (continuous
batching, night15), mas nada reaproveita KV já computado por uma
requisição anterior. Num PC local, o custo repetido dominante é
re-prefillar o mesmo system prompt/few-shot a cada requisição. Prefill
é a fase cara (todos os tokens por todas as camadas); pular um prefixo
cacheado é economia direta de latência/energia com qualidade idêntica —
mesmos tokens nas mesmas posições produzem o mesmo K/V em atenção
causal.

## Decisão
Índice content-addressed sobre blocos KV do chamador (ids do paged KV;
este módulo nunca guarda bytes de KV):

- blocos fixos, só blocos cheios são cacheáveis;
- chave encadeada (chave do pai + tokens do bloco): mesmos tokens sob
  outro contexto não dão hit;
- hash é só índice — hit exige igualdade exata de tokens e pai, então
  colisão degrada para miss, nunca KV errado;
- `lookup` devolve o maior prefixo alinhado e fixa (pin/refcount) os
  blocos; evicção LRU só de blocos sem pin — KV vivo nunca é liberado;
- orçamento rígido em bytes (`bytes_per_block` do chamador; geometria
  Qwen2.5-7B fp16 = 57.344 B/token, só aritmética);
- insert que não cabe inteiro registra o prefixo que cabe e reporta
  `skipped_blocks` (orçamento menor que o prompt ainda cacheia a
  cabeça, medido no benchmark).

## Limites declarados
- Reuso exato só se o KV do chamador depende apenas de (tokens,
  posições). Transforms por requisição (RoPE scaling diferente,
  quantização KV com escalas locais, janela deslizante que já descartou
  posições) exigem instâncias separadas por namespace.
- Bloco parcial final nunca é cacheado: até `block_size-1` tokens de
  prefixo compartilhado são recomputados.
- Sem claim de qualidade/latência/7B: evidência sintética,
  downloaded_bytes=0, Qwen real segue Kaggle/nuvem, FINAL_GO BLOCKED.
