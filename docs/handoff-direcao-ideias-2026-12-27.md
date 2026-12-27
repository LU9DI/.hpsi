# Handoff HPSI — Direção Consolidada, Ideias Filtradas e Caminho de Execução (27/12/2026)

> Documento de direção registrado a pedido do usuário em 27/12/2026.
> Estado na data do registro: PR #202 (integração pacote/CI), PR #203
> (telemetria p50/p95/p99), PR #204 (MoE streaming/prefetch), PR #205
> (MoE safetensors/KV/GPU/adaptadores) e PR #206 (hash-chain
> `prev_sha256`, codec plugin opcional, manifesto MoE) mergeadas com CI
> verde. Itens do Degrau 1 abaixo já foram em parte executados nessas PRs;
> GPU stall e Windows nativo seguem fora. Nenhum gate de compressão foi
> declarado aprovado por essas merges.

## 1. Direção e prioridade travadas (não misturar frentes)

- **Módulo 1 (prioridade máxima): Memory Runtime** — fazer modelos caberem
  sob pressão de memória com integridade (hash-chain `prev_sha256` real /
  `evidence_manifest/v1`) e latência previsível (pico VRAM/RAM,
  bytes/token, p50/p95/p99, GPU stall, recuperação sem corrupção).
- **Módulo 2 (segunda prioridade): Execution Optimizer** — prefetch,
  transferência assíncrona, sobreposição I/O+compute, kernels diretos
  (`dense_bytes_materialized == 0`), KV cache e decodificação especulativa.
- **Módulo 3 (congelado como subsistema opcional independente):
  Compression Engine** — não acoplar codec no caminho crítico do runtime.
  Resultados separados sem cherry-picking: 7B PASS reportado (3,878x,
  +1,04% PPL; artefato ainda a confirmar), Pythia AQLM FAIL (3,93x,
  +9,36% PPL), Qwen2.5-14B v5 FAIL (2,915x total, +33,55%
  `dppl_pooled_pct`, absmax saltou 45 -> 10.368 na L4, embed/lm_head
  FP16 = 30,7% dos bytes).

## 2. Filtro de todas as ideias discutidas (o que testar vs o que descartar)

### A) Testar agora (em triagem única isolada, sem tocar na PR #202)

- Decomposição MoE: `W_i = W_base + U_i V_i^T + S_i` (Shared Basis +
  Low-Rank Deltas + Sparse Residuals) e Base + Delta ternário 1:4
  (-1, 0, +1, 75% zeros) — sempre comparando contra baseline INT4
  escalar no mesmo total de bytes.
- Rotação de Walsh-Hadamard (WHT) antes da quantização (ataca direto
  outliers tipo 45 -> 10.368).
- Canal esparso de outliers (1% das colunas/canais extremos em FP16,
  somado sem materializar denso).
- Prefetch especulativo de especialistas MoE (preditor linear leve
  L-2 -> top-k de L para matar GPU stall).
- Dynamic Expert Skipping (reduzir top-k em tokens fáceis, com gate de
  erro/PPL).

### B) Radar futuro (após Memory Runtime + triagem MoE)

- Bit-Plane Packing (planos progressivos 2/3/4 bits para Precisão
  Elástica — estilo Any-Precision LLM).
- KV cache assimétrico 3–4 bits (KIVI/TurboQuant) + PagedAttention +
  RadixAttention (Prefix Caching) + SnapKV.
- Speculative Decoding (modelo draft 1B–3B) e MTP (só em modelos que
  já nascem com cabeças treinadas).
- Fatoração moderada (2x–4x) / quantização de embed e lm_head (para
  quebrar teto de 2,915x no 14B).
- Kernels fundidos na SRAM (Triton/CUDA, zero expansão densa na VRAM).
- Compressão funcional (otimizar logits/ativações, não só erro RMS dos
  pesos) e QAT/destilação (somente quando houver orçamento/hipótese
  clara de custo-benefício).

### C) Descartar / não gastar tempo (limite matemático ou exigência de treino inviável agora)

- Pesos gerados por semente/PRNG ou autômato celular para pesos
  treinados (limite de entropia/informação).
- Computação estocástica/unária (8 bits unário = só 9 níveis, ~3,17
  bits úteis — piora compressão).
- Cross-Layer KV Sharing em PTQ (exige modelo treinado assim).
- Poda agressiva de 25%–35% dos experts por frequência sem perda
  (apaga conhecimento de cauda longa).
- Promessa de 20x–30x em pesos (0,53–0,80 bpw) com ~99% de qualidade
  via PTQ sem retreino (meta realista: 4x–8x em pesos com qualidade
  preservada + 20x–30x menos VRAM ativa via MoE/streaming).

## 3. Caminho exato de execução (4 degraus, sem pular etapas)

- **Degrau 1:** Fechar a PR #202 com CI verde real na main (sem repetir
  CI: n/a dos PRs #195–#201). Instrumentar p50/p95/p99, bytes/token,
  GPU stall e hash-chain `prev_sha256` real no Memory Runtime.
- **Degrau 2 (triagem rápida, custo zero, isolada da PR #202):** UMA
  única carga do modelo aberto `allenai/OLMoE-1B-7B-0924` (64 experts,
  top-8) em 300–500 tokens reais (reaproveitando os mesmos hidden
  states) gerando UM único JSON sem nulls (com SHA-256 dos inputs,
  tempo, pico RAM/VRAM e veredito individual PASS_TRIAGEM /
  INCONCLUSIVO / KILL):
  1. `W_base + U_i V_i^T + S_i` e (Base + Delta ternário 1:4) vs
     baseline INT4 escalar (mesmo total de bytes): erro
     `||Y - Y_hat|| / ||Y||`. Se perder para INT4 -> KILL.
  2. Hadamard (WHT) com vs sem (mesmo orçamento de bytes). Sem ganho
     >= 10% no erro -> KILL.
  3. Canal esparso de outliers (1% colunas FP16 vs sem canal esparso,
     mesmo total de bytes). Sem ganho >= 10% -> KILL.
  4. Prefetch especulativo (preditor linear L-2 -> top-8 de L, split
     80/20): recall@8 >= 70% PASS_TRIAGEM; < 60% KILL; 60–70%
     INCONCLUSIVO.
  5. Dynamic Expert Skipping (top-4 vs top-8 em tokens fáceis/alta
     confiança): erro relativo > 10% -> KILL.
- **Degrau 3 (atalho para escala 1T sem baixar 2 TB):** SOMENTE para
  ideias que passarem no Degrau 2, baixar 1 único shard `.safetensors`
  (1 camada MoE real) de um modelo aberto gigante (ex.: DeepSeek-V3
  671B ou Kimi K2 1T) e repetir as medições de similaridade,
  compressão e outliers nessa camada real.
- **Degrau 4 (fim-a-fim):** só investir compute pesado em modelo
  100B+ -> 1T depois dos Degraus 1, 2 e 3 fecharem PASS com manifesto
  limpo.

## Regras permanentes

- Manter `LU9DI/.hpsi/LICENSE` intacto.
- Não anunciar 7B publicamente antes de tok/s em kernel direto +
  veredito em modelo maior.
- Sempre manter métricas de compressão (pesos/RAM) separadas de
  métricas de VRAM ativa (MoE/streaming).
