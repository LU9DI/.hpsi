# Feature 030 — inferência inteira pelo kernel comprimido (Pythia-410m)

Origem: Feature 029 mediu PPL (via decode denso das lineares) e
kernel isolado batch-1; D-15 G0 segue NÃO aprovado. Gargalo
decisivo viável sem custo: inferência do modelo inteiro pelo
kernel comprimido, sem decode denso, com tokens/s e pico de RSS
vs INT4 e denso.

## Escopo

- Mesmo modelo/protocolo da 029 (pythia-410m-deduped fora do Git,
  calibração 512, lineares de todas as camadas, dim2/1 estágio
  momentos^0,5 vs INT4 grupo 128; embeddings/norms/bias/head
  intactos em FP32 convertido do FP16, igual nas 3 variantes).
- Encode uma vez para artefato fora do Git (códigos+codebooks+
  escalas; packed+escalas no INT4); processo de inferência nunca
  materializa linear densa comprimida (loader por mmap só copia
  tensores não-lineares; variante densa carrega tudo em FP32).
- Inferência por variante em subprocesso separado (RSS limpo):
  decode autoregressivo greedy batch-1 com KV cache (prompt de
  16 tokens do texto de avaliação, 32 tokens gerados, warmup
  fora da medição) e prefill de 128 tokens (forward único,
  PPL-128 registrada). Tokens/s, ms/token, pico RSS
  (`ru_maxrss`), bytes residentes contabilizados.
- Correção: logits do forward pelo kernel vs forward com decode
  denso das mesmas reps (smoke sintético + PPL-128 real
  comparável entre variantes); KV-cache vs forward completo no
  smoke; tokens greedy registrados por variante.
- Se o kernel batch-1 for o gargalo, otimizar o caminho lookup
  (vetorização com chunk limitado, sem materializar m×n) com
  testes de equivalência, medindo antes/depois no modelo inteiro.
- Sem custo, nada deletado, modelos/artefatos fora do Git, sem
  push/PR/merge/release nesta rodada. Resultado local.

## Requisitos

- FR-001: nenhuma linear comprimida é decodificada densa no
  processo de inferência (dispatch só via kernel; stats do
  kernel dim2 com `dense_weight_bytes_materialized == 0`).
- FR-002: tokens/s de decode e prefill + pico RSS por variante,
  subprocesso isolado, método e limites declarados (CPU/numpy,
  head denso FP32 nas 3 variantes — não é FP16 puro).
- FR-003: smoke sintético sem modelo real (CI/testes) cobrindo
  kernel-forward vs decode-forward e KV-cache vs completo.
- FR-004: otimização de kernel, se feita, preserva equivalência
  numérica (tolerância fp32) e bound de memória por chunk
  registrado em stats; testes existentes seguem verdes.

## Critério de aceitação

- AC-001: números reais do modelo inteiro registrados mesmo se
  dim2 perder em velocidade; veredito honesto sobre G0 (410M em
  CPU/numpy não prova modelo pesado; velocidade/RSS aqui são
  evidência do caminho, não aprovação).
