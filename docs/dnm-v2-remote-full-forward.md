# DNM v2 — Remote Full-Forward + Speculative Decoding Exato (2026-12-27)

Hipótese central estreita do HPSI após DNM v1 (PR #208/#209) e teste de transporte real:
**transportar propostas de tokens para inteligência residente, não transportar pesos por token.**

## Evidência que motivou a poda
- Remoto em lote: PASS_TRIAGEM (transporte real 2 processos, loopback).
- Fetch de pesos por token: KILL definitivo no caminho crítico (~4,19 MB/token vs ~8,2 KB/token executando remoto).
- Speculative: sinal promissor, mas o número anterior (99,8 tok/s, RTT 50 ms) assumia aceitação sem a matemática completa de E[N]; ver correção abaixo.

## Arquitetura congelada conceitualmente (3 planos + controlador)
1. **Local — Thin Draft & Fallback:** tokenização, draft compacto, RAG local, estado/rollback, fallback offline degradado.
2. **Remoto — Resident MoE Verify:** modelo-alvo residente em GPU, forward integral por rajada, verificação especulativa, 1 RTT por rodada, sem fetch de pesos.
3. **Frio — Cold Shards:** armazenamento imutável, hash/manifests, provisionamento, migração/recuperação, replicação assíncrona. Fora do caminho crítico.
- **Controlador:** RTT/jitter, taxa de aceitação, fila, K adaptativo, custo por milhão de tokens aceitos.
- Data plane ≠ control plane. Prefetch WAN e multi-cloud por token: descartados no caminho crítico; multi-cloud fica para distribuição/redundância assíncrona. Compressão: otimização de densidade de VRAM remota e do draft, não pré-requisito.

## Speculative exato (não aproximado)
Aceitar proposta x~q com prob. min(1, p(x)/q(x)); na rejeição amostrar da residual r(x) ∝ max(0, p(x)−q(x)).
Enviar só token IDs + probabilidades escalares NÃO reproduz a distribuição em geral: é preciso informação suficiente de p e q (ou draft reproduzido no servidor). Truncamento top-k sem correção = aproximação enviesada, não pode ser vendido como exato.

## Matemática
E[N] = Σ_{i=0..K} α^i = (1−α^{K+1})/(1−α), α = Σ min(p,q). R = E[N]/T_ciclo.
Com RTT 50 ms e 1 token/ciclo: teto 20 tok/s. 99,8 tok/s exigiriam ~5 tokens/RTT sem compute — não se sustenta com α≈0,72 (E[N]≈3,3 em K=8).

## Teste isolado 2026-12-27 (simulação declarada, sem modelo real/GPU/nuvem)
Vocab 512, draft = target perturbado, compute remoto declarado 15 ms + 1,5 ms/token, draft local 2 ms/token. 7 controles:
1. **Latência:** ciclo K=8 RTT50 p50 93 ms; jitter 40–120 ms p50 123 ms, p95 159 ms.
2. **Throughput concorrência:** GPU satura ~4 sessões nas premissas (ρ=0,88); agregado teto ~124 tok/s por GPU simulada, fila explode além disso.
3. **Aceitação:** α teórico 0,7154, medido 0,7146 (60 mil amostras).
4. **Equivalência estatística:** TV(exato, p)=0,027 (ruído amostral); TV(truncado top-10, p)=0,236 — truncamento enviesa de verdade. PASS do mecanismo exato, KILL da aproximação truncada como "exata".
5. **Custo:** GPU US$1,50/h declarada → US$3,37/1M tokens no agregado saturado; US$11,77/1M em sessão única K=8 RTT50. Premissa, não preço real.
6. **Sessão vs agregado:** sessão única K=8 RTT50 = 35,4 tok/s (não 99,8); K=4 = 36,0; K=16 = 29,1 (K maior não paga com α=0,72). Agregado só sobe com concorrência até saturar.
7. **Jitter/perda:** jitter 40–120 ms → 27,1 tok/s (K=8); +perda 2% com retransmissão → 27,0 tok/s, p95 ciclo ~160 ms. Degrada, não colapsa.

## Veredito
- PASS_TRIAGEM: speculative exato preserva distribuição; arquitetura de 1 RTT/rodada é coerente.
- CORREÇÃO: tok/s por sessão realista nas premissas é ~27–36, não ~100. Ganho vs 1 token/RTT (20 tok/s teto) existe, mas é ~1,4–1,8×, não 5×.
- KILL: fetch de pesos por token; truncamento vendido como exato; K=16 com α baixo.
- Próximo gate real (não simulado): draft+target reais pequenos, α medido em prompts reais, forward remoto integral, p95 sob jitter, custo real. Sem isso, nenhum claim comercial.

## Atualizacao 28/12/2026 — vereditos finais e produto

- Alpha real medido (Pythia 410m -> 1.4b): **0,722**; draft destilado
  adapter: **0,684** (KILL); Kaggle GPU: EAGLE **0,350** e Full-FT
  **0,678** contra baseline **0,746** (ambos KILL, treino curto por
  deadline). Meta de 99 tok/s segue morta ate medicao contraria.
- Perfil operacional realista: **35-49 tok/s** a RTT ~50 ms.
- Produto implementado em `hpsi/memory/dnm_remote.py`: servidor com
  modelo-alvo residente, forward inteiro por rajada, cliente com
  draft local e speculative **exato** via Gumbel com seed
  compartilhada (distribuicao emitida = alvo, sem truncar e sem
  enviar distribuicoes pelo fio; aceitacao ~96% do otimo teorico).
  Telemetria: alpha empirico, RTT p50/p95, tok/s, bytes.
  Fail-closed: handshake protocolo/model_id; erro remoto nunca
  vira token.
