# HPSI nova família — RHT + BlockLDLQ INT4

Implementação e corrida gratuita preparadas em 21/12/2026.
Protocolo e critérios de morte em `PREREGISTRO.md`.

## Arquivos

- `quant_core.py` — núcleo duck-typed numpy/torch (mesmo código no
  teste local e na GPU): RHT bloco-256, Hessiana rotacionada, escalas
  clip-MSE, BlockLDLQ, packing, contabilidade.
- `test_quant_core.py` + `results_local.json` — validação local.
- `test_streaming_local.py` — leitor raw sem mmap, packing/logsumexp
  em chunks e regressões do OOM de RAM do Colab.
- `corrida_nova_familia.py` — corrida sequencial Colab T4 única,
  generalizada Qwen2/Llama, um modelo por sessão. Streaming de
  memória: checkpoint por seek+read em chunks (sem mmap), embed e
  lm_head nunca inteiros em RAM, PPL com logsumexp online,
  Hessianas na GPU; RSS do passe BF16 logado por camada.
- `corrida_nova_familia.ipynb` — notebook gerado por
  `build_notebook.py` (notebook == fontes, conferido).

## Como rodar (grátis, Colab)

1. Abrir `corrida_nova_familia.ipynb` no Colab, Runtime → T4 GPU.
2. Célula 2: escolher `MODEL` (default Qwen2.5-14B, público).
   Llama-3.1-8B / Llama-2-13B são gated: aceitar a licença na conta
   Hugging Face e salvar `HF_TOKEN` nos secrets do Colab antes.
3. Executar tudo, manter a aba ativa. Estimativa por modelo:
   Qwen 14B ~1,5–2,5 h, Llama-2-13B ~1,5–2 h, Llama-3.1-8B ~1–1,5 h
   (não medido nesta família; projeção interna aborta >3 h).
4. Ao fim, baixar `results.json` (célula final) sem editar, com o log
   completo. Não baixar o `.packed` (~4–8 GB).

## Travas honestas

- Kaggle sem cota de GPU até ~25/12/2026; Colab gratuito não garante
  T4 nem sessão (preflight aborta sem veredito se GPU/disco faltarem).
- Llama gated sem token/licença = trava externa, não veredito.
- Nenhuma PPL foi medida nesta família ainda: só sintético local.
