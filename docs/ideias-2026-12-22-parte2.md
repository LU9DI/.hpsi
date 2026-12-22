# Ideias e rota de escala — 2026-12-22 (parte 2)

Registro sem promoção. Proxy CPU não prova PPL; FINAL_GO segue falso.

## Candidato único ao gate 14B
- OWQ 0,5% + RVQ hier4: 4,2124 bpw / 3,798x, dentro de >=3,50x e teto 4,25 bpw.
- Gate pré-declarado: PPL <= +5% (janelas e pooled), dense_bytes_materialized == 0, manifesto limpo, kernel direto com tok/s medido em GPU.
- QTIP aproximado perdeu no proxy e foi descartado; não refuta QTIP oficial.
- ModelScope A10: Failed por capacidade repetido, quota 34h57m intacta. Kaggle reset ~25/12. Nenhum gasto/cartão sem ordem de Lucas (Vast <US$1 só como opção citada, não autorizada).

## Rota 30B-500B (ordem obrigatória)
1. Prova pequena irrefutável: 14B + kernel real tok/s.
2. Escalar por grant, não captcha: Google TPU Research Cloud (TRC) 30B-70B+ pesquisa aberta; NVIDIA Inception / AWS Activate créditos A100/H100 70B-100B+.
3. Receita agnóstica de escala: RHT + outliers + RVQ/codebook + alocação Hessian/Fisher; modelos maiores tendem tolerar ~4,2 bpw melhor.
4. Compressão layer-by-layer em streaming de disco, sem carregar modelo inteiro; medir PPL/tok/s ainda exige VRAM (~55 GB p/ 100B a 4,2 bpw, ~265 GB p/ 500B).
- TPU mede PPL com pesos próprios (port XLA/JAX); não substitui tok/s CUDA. APIs de completion não rodam quantização própria.
- Rascunho TRC preparado localmente, não submetido; envio exige confirmação de Lucas (compartilhar pesquisa, custos VM/storage).
- Interplay Zion: shards menores = menos banda/RAM por nó; ordem: gate 14B e soak Zion antes de inferência em malha.
