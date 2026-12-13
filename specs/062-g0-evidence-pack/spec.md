# Feature 062 — pacote de evidência G0 (whole-model sintético)

Origem: D-15 G0 não aprovado; faltam (1) G0-09 T10/T15/T17/T18
(definições fora desta linhagem — decisão do dono), (2) velocidade
kernel nativo, (3) perplexidade modelo completo, (4) encode prático.
Artefato real 410m/70m ausente neste ambiente e fora do Git.

Esta fatia mede o que é mensurável sem artefato: stack sintética nas
formas do Pythia-410m (24 camadas × 6 lineares = 144, dim2/group128),
seletor híbrido 044 (batch1 native 036, batch>1 dense 041):
latência de decode batch1 (soma das lineares), prefill batch16,
bytes do artefato codificado vs FP16, pico de RSS do processo e
erro relativo vs kernel NumPy. Sintético NÃO aprova G0 nem substitui
perplexidade/artefato real; é a linha de base reproduzível para
comparar quando o artefato voltar.

## AC
- AC-001 rel err native/dense vs NumPy < 1e-4 nas formas medidas.
- AC-002 decode/prefill/bytes/RSS reportados same-run em
  benchmarks/results/feature062.{json,md}, com G0 NÃO aprovado explícito.
