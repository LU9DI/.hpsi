# HPSI DNM — Memória Neural Distribuída (Distributed Neural Memory)

> Ideia registrada em 27/12/2026. Documento didático: explica a ideia, o que ela
> resolve, o que ela **não** resolve, como otimizar e como testar sem ilusão.

## 1. A ideia em uma frase

Manter no computador do usuário só o **resumo operacional + índice + cache do que
é usado toda hora**, e guardar o restante (experts raros, conhecimento de longo
prazo, blocos comprimidos) **distribuído em nuvens**, recuperado sob demanda com
prefetch. Local fica 20–30× (ou mais) menor; o total não some, ele muda de lugar.

Analogia: uma biblioteca gigante. Você não leva a biblioteca inteira na mochila;
leva o catálogo, um resumo de cada estante e os livros que usa todo dia. Quando
precisa de um livro raro, pede e ele chega. Se o pedido demorar, você espera —
esse é o gargalo central da ideia.

## 2. O que ela resolve e o que não resolve (honestidade)

| Objetivo | DNM resolve? |
|---|---|
| Memória/VRAM **local** 20–30× menor | Sim, se o cache acertar e a rede entregar |
| Memória **total** (local + nuvem) 20–30× menor sem perda | **Não.** Dividir em nuvens espalha, não apaga informação |
| Compressão de pesos 20–30× com perda ≤5% | **Não provado por ninguém** (0,53–0,80 bpw); teto prático PTQ ~4–8× |
| Rodar modelo MoE gigante num PC comum | Sim, se tok/s fechar (latência é o juiz) |
| Funcionar 100% offline | Não; só fallback parcial com experts essenciais locais |

Regra permanente do projeto: **métricas de compressão (pesos/disco) são separadas
de métricas de VRAM ativa (MoE/streaming)**. DNM é ganho de VRAM/memória local,
não compressão milagrosa.

## 3. Arquitetura em 4 níveis

### Nível 1 — Local (baixa latência)
- Modelo draft pequeno (rascunho rápido, speculative decoding).
- RAG/índice semântico e memória de sessão.
- Cache L1 de experts populares.
- Roteador/scheduler: decide o que fica, o que busca, o que antecipa.
- Experts essenciais para fallback offline parcial.

### Nível 2 — Edge / Cloud GPU (experts quentes)
- Experts frequentes **residentes em GPU remota**, executados lá.
- Agrupamento de requisições de várias sessões que usam o mesmo expert.
- Prefetch preditivo e cache L2 compartilhado entre sessões.

### Nível 3 — Cloud storage (experts frios)
- Experts pouco usados, blocos comprimidos endereçados por conteúdo (hash).
- Checkpoints, versões, replicação e recuperação.
- Cache L3: armazenamento comprimido distribuído entre provedores.

### Nível 4 — Recuperação/resiliência
- Fallback local, failover entre provedores, verificação de integridade
  (hash-chain `prev_sha256`, checksums por bloco).

## 4. Peça central: Expert Residency Manager

Sem ele, DNM vira "download lento". Ele aprende continuamente:
- quais experts são mais usados e quais aparecem juntos;
- quais pré-carregar, quais manter em GPU, quais descarregar;
- onde cada expert deve residir para minimizar custo + latência.

## 5. Otimizações (o que fazer e o que evitar)

1. **Nunca buscar expert na nuvem a cada token.** Geração é sequencial
   (token depende do anterior); chamada remota por token/camada destrói tok/s.
   Experts quentes ficam residentes na GPU remota; executa-se sequência lá.
2. **Lote certo:** agrupar requisições de **múltiplas sessões** no mesmo expert,
   não esperar 8–16 tokens futuros de uma sequência só (eles dependem entre si).
   Speculative decoding local (draft propõe, nuvem valida em lote) é o caminho.
3. **Três caches:** L1 local, L2 GPU remota, L3 storage comprimido.
4. **Prefetch com confiança:** só antecipar quando probabilidade × benefício
   justificar o custo; erro de previsão nunca bloqueia a inferência.
   (Evidência própria: preditor linear L-2→L no OLMoE deu recall@8 73,75% na
   camada 8 e 66,09% na camada 4 — sinal real, dependente de camada.)
5. **Multi-cloud inteligente:** réplicas dos quentes, distribuição dos frios,
   roteamento por latência/custo/disponibilidade. Não fatiar cada expert entre
   provedores sem critério.
6. **Compressão orientada à execução:** INT8/INT4, low-rank, codebooks e
   resíduos onde valerem; compressão extrema na nuvem é elo fraco (lá memória é
   barata; caro é RTT e perda de qualidade). Resumo local + compressão máxima
   acumulam erro e apagam detalhe exato.
7. **Resumo hierárquico:** resumo global → resumos por domínio → blocos
   originais. Resumo é **índice**, nunca substituto do conhecimento/peso.
8. **Medir custo/token e privacidade** desde o início; sem isso o produto quebra
   mesmo se a técnica funcionar.

## 6. Dois tipos de "memória" que não se confundem

- **Conhecimento/contexto:** pode ser resumido, indexado e recuperado (RAG).
- **Pesos do modelo:** não podem ser substituídos por resumo sem mudar o
  comportamento da rede; precisam ser carregados ou executados em representação
  comprimida. Em MoE, experts raros remotos são plausíveis; em rede densa,
  buscar pesos por camada na nuvem gera latência proibitiva.

## 7. Ordem de construção no HPSI

1. Memory Runtime (integridade, cache, streaming, recuperação) — em curso.
2. Expert Residency Manager.
3. Distributed Expert Runtime (execução remota eficiente).
4. Predictive Scheduler (batching + prefetch).
5. Compression Engine (adaptativo, plugin opcional, fora do caminho crítico).
6. Multi-cloud Resilience (replicação, failover, fallback).
7. KV Memory Engine (contexto independente).

Antes de experimento: contratos de memória, modelo de distribuição, orçamento
de banda e política de recuperação.

## 8. Como testar (sem ilusão)

Teste isolado de latência/tok/s, custo zero, fora do caminho crítico:
- Simular RTT de rede (ex.: 20/50/100 ms) e banda limitada sobre experts
  servidos remotamente (loopback com atraso injetado), medindo tok/s efetivo
  com e sem prefetch, com e sem lote/speculative.
- Critério: se tok/s com RTT realista cair abaixo do uso prático, a ideia volta
  para desenho (mais cache local / mais execução remota), sem escalar.
- Qualidade (perda ≤5%) só se mede com modelo real e PPL; latência primeiro,
  porque é o gargalo que mata ou salva a arquitetura.

## 9. Consenso externo registrado (27/12/2026)

GPT e Gemini, consultados com a ideia descrita didaticamente, convergiram:
híbrido viável, gargalo é latência de rede, local rascunha/recupera/cacheia e
nuvem valida/processa experts em lote, compressão moderada (4–8 bits) na nuvem.

## 10. Componentes que fazem sentido (e como se encaixam)

### 10.1 DNM Fabric — tecido de transporte/endereçamento
Camada única que esconde *onde* cada bloco/expert está (L1 local, L2 GPU remota,
L3 storage multi-cloud). Contrato mínimo:
- Endereço por conteúdo: `block_id = sha256(conteúdo)`, manifesto com
  `prev_sha256` (hash-chain) e metadados (tamanho, codec, réplicas, custo).
- Operações: `resolve(block_id) -> réplicas ordenadas por latência/custo`,
  `fetch(block_id, deadline)`, `pin/unpin`, `prefetch(block_ids, confiança)`.
- Fail-closed: hash divergente = bloco recusado, tenta próxima réplica;
  nenhuma réplica válida = erro explícito, nunca dado inventado.
- Transporte agnóstico (HTTP/2, QUIC, objeto S3-compatível): Fabric decide
  rota, não amarra a um provedor.

### 10.2 Scheduler preditivo
- Entradas: roteamento MoE atual, hidden state L-2, histórico de acesso,
  orçamento de banda/latência restante no token.
- Saídas: lista de prefetch com probabilidade, decisão de lote entre sessões
  e escolha de onde executar (local, GPU remota, draft+validação).
- Regra: prefetch só se `P(uso) × latência_evitada > custo_banda + custo_cache`;
  previsão errada nunca bloqueia inferência.
- Evidência própria: preditor linear L-2→L recall@8 73,75% (camada 8) /
  66,09% (camada 4) no OLMoE — scheduler nasce com sinal real, não chute.

### 10.3 Cache em três níveis com política aprendida
- L1 local (RAM/VRAM): experts quentes + KV da sessão; orçamento rígido em
  bytes, eviction LRU ponderada por custo de refetch.
- L2 GPU remota: experts frequentes residentes, compartilhados entre sessões.
- L3 storage comprimido: experts frios, réplicas e recuperação.
- Expert Residency Manager promove/rebaixa entre níveis por frequência,
  co-ocorrência e custo medido — não por regra fixa.

### 10.4 Prefetch especulativo
- Antecipar experts da camada L a partir de L-2 enquanto L-1 computa
  (sobreposição I/O × compute).
- Janela limitada e cancelável: prefetch que perde o deadline é descartado,
  não vira fila que atrasa o caminho crítico.
- Métrica de aceite: recall@k do preditor e fração de stalls evitados;
  sem ganho medido, prefetch desliga (fail-safe).

### 10.5 Orçamento (budget) explícito por token/sessão
- Orçamentos separados e somáveis: bytes locais residentes, bytes buscados
  por token, RTT máximo tolerado, custo monetário por token.
- Admission control: se o orçamento estoura, degrada de forma declarada
  (draft local, expert substituto, fila) — nunca estoura memória em silêncio.
- É o orçamento que transforma "20–30× menos memória local" em número
  auditável: residente local medido ÷ modelo total.

### 10.6 Telemetria obrigatória
- Latência p50/p95/p99 por token e por fetch; tok/s efetivo.
- Bytes/token buscados, hit-rate L1/L2/L3, recall do prefetch, stalls de rede.
- Custo/token e privacidade: o que saiu da máquina, para onde, quanto custou.
- Sem telemetria, nenhuma afirmação de ganho é aceita (regra do projeto:
  CI verde e número medido antes de merge/claim).

### 10.7 O que fica fora (não faz sentido agora)
- Fatiar cada expert entre provedores sem critério (latência/custo explodem).
- Compressão extrema na nuvem como meta (memória lá é barata; RTT é caro).
- Chamada remota por token/camada em rede densa (latência proibitiva).
- Resumo substituindo peso/conhecimento original (resumo é índice).

## 11. Mapa de execução P0–P4 (ordem, sem pular etapa)

| Fase | Entrega | Critério de saída medido |
|---|---|---|
| **P0 — Contratos** | Fabric (endereço por hash, manifesto `prev_sha256`, `resolve/fetch/pin/prefetch`), orçamento por token, telemetria mínima | Contrato testado fail-closed; nenhum claim de ganho |
| **P1 — Residency local** | Expert Residency Manager + cache L1 sob orçamento rígido, eviction por custo de refetch | Residente ≤ orçamento sempre; hit-rate e bytes/token medidos |
| **P2 — Scheduler/prefetch** | Preditor L-2→L, prefetch cancelável com deadline, lote entre sessões | recall@k e stalls evitados medidos; sem ganho, desliga |
| **P3 — Remoto em lote** | Experts quentes residentes em GPU remota, draft local + validação em lote (speculative), L2 compartilhado | tok/s com RTT realista ≥ uso prático; custo/token medido |
| **P4 — Multi-cloud/KV** | L3 frio distribuído, failover, KV Memory Engine independente, fallback offline parcial | Failover sem corrupção (hash-chain), KV sob orçamento próprio |

Regra: fase só avança com critério da anterior medido. KILL em qualquer fase
volta para desenho, não escala.

## 12. Segurança, custo e KV (não são opcionais)

- **Segurança/privacidade:** blocos endereçados por hash e verificados antes do
  uso; criptografia em trânsito e em repouso; réplica adulterada é recusada
  (fail-closed). Declarar o que sai da máquina: prompts/embeddings que vão à
  nuvem são dado do usuário — minimização, retenção zero quando possível e
  modo local-only para conteúdo sensível.
- **Custo:** custo/token = banda + GPU remota + storage, medido por sessão e
  limitado por orçamento; prefetch errado custa banda e entra na conta.
  Sem custo/token conhecido, não há produto, só demonstração.
- **KV cache:** memória de contexto é separada dos pesos: orçamento próprio,
  quantização KV 3–4 bits (linha KIVI/TurboQuant) e prefix caching só com
  medição de qualidade; KV resumido perde detalhe exato — declarar a perda.
- **Fabric como fronteira:** todo acesso remoto passa pelo Fabric (rota,
  deadline, verificação, telemetria); nenhum componente busca bloco por fora.
