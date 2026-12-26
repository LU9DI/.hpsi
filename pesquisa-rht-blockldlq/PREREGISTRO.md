# Pré-registro — HPSI nova família (21/12/2026)

Fixado antes de qualquer corrida. Não afrouxar depois de medir.

## Contexto

Plano A escalar morreu no Qwen2.5-14B: compressão 3,5203×, PPL pooled
+25,68%, pior janela +44,35% (V6 corrigida, Colab, 20/12/2026), faixa 3
pela segunda vez. Usuário aprovou trocar a família do método, consultar
o Gemini e começar os testes. Esta é a família nova; não é Plano C do
Plano A nem reabertura dele.

## Método (idêntico nos 3 modelos, sem ajuste por modelo)

- RHT bloco-256 (sinais determinísticos por tensor) na dimensão de
  entrada de toda matriz quantizada.
- Compensação Hessiana BlockLDLQ/GPTQ (bloco 128, damp 1% da diag
  média, escalada ×10 só em falha de fatoração, registrada).
- INT4 simétrico pós-rotação, grupo 128, escala fp16 por linha×grupo
  com clip MSE (α ∈ {1,0; 0,95; 0,90; 0,85; 0,80}) pré-fixada antes
  do feedback. Códigos do artefato = códigos avaliados.
- Sem AWQ, sem descida de coordenadas, sem act-order, sem bordas de
  precisão mista.
- Embed INT4 RTN pós-RHT; lm_head INT4 BlockLDLQ pós-RHT com Hessiana
  do hidden final normado de calibração. Normas/biases BF16 crus.
- Hessiana sequencial: hidden de calibração avança pelas camadas já
  quantizadas (no Plano A avançava em BF16).
- Calibração 128 seqs×512 (32/domínio: wikitext-2 train offset 128,
  codeparrot-clean, gsm8k train, wikipedia PT), disjunta do eval.

## Orçamento e gate (inalterado)

- Teto de projeto: **4,25 bpw** medidos no artefato. Previsto exato:
  Qwen2.5-14B 4,1258 bpw; Llama-3.1-8B 4,1256; Llama-2-13B 4,1255
  (contabilidade em `quant_core.model_accounting`, conferida em
  `test_quant_core.py`).
- Gate por modelo, mesma corrida: compressão **≥3,50×** (artefato vs
  shards BF16 oficiais) **e** PPL **≤+5,0% em cada janela e pooled**
  (wikitext-2 test 0–7/8–15/16–23 + validation 0–7, seq 512, PPL
  sobre a reconstrução exata do artefato).
- Passar num modelo não generaliza para os outros; passar nos três
  não aprova FINAL_GO/G0 nem licença.

## Teste decisivo

Uma corrida por modelo, nesta ordem: Qwen2.5-14B (público),
Llama-3.1-8B e Llama-2-13B (gated: licença aceita + HF_TOKEN).
Colab T4 gratuito, um modelo por sessão.

- **Passa a família** só se os três passarem no gate.
- **Morre a família** se qualquer modelo cair em faixa 3 (pooled
  >+12% ou pior janela >+30%) com a implementação íntegra
  (preflight/dummy ok, sem fallback, artefato == previsto).
- Faixa intermediária (reprova sem faixa 3): sem segunda rodada
  automática; decisão nova do usuário com o Gemini, sem afrouxar gate.
- Falha de infraestrutura (quota, desconexão, gated sem token, disco)
  não é veredito: registra a trava e repete a mesma corrida.
- Sem fallback RTN silencioso: LDLQ falhou ⇒ aborta sem veredito.

## Validação local já feita (sem GPU nesta VM)

`test_quant_core.py` (numpy, mesmo código do núcleo torch):
inversa RHT exata (erro máx. 9,3e-9), objetivo Hessiano invariante à
rotação (erro rel. 7,0e-8), proxy sintético com outliers LDLQ+RHT
0,00126 vs RTN+RHT 0,01062 (8,4×) e vs RTN sem rotação 0,01012,
grade idempotente, pack/unpack exato, bpw/compressão previstos dos
três modelos dentro do teto/gate, determinismo. Não prova PPL.
