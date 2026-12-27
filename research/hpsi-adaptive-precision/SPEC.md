# HPSI Adaptive Precision — especificação (proposta de o mantenedor adotada, 25/12/2026)
Evolução incremental, sem reescrever: analisador de sensibilidade →
Precision Controller (orçamento de erro+bytes) → runtime sobre compactado
→ verificador PPL/integridade/memória/velocidade. Armazenamento ≠ execução:
codes+metadados de precisão+escalas persistentes; buffer/acumulador fp16/bf16.
Princípios preservados: acesso compactado, runtime próprio, verificabilidade,
eficiência (não resolver virando BF16).
Correções de precisão ao texto: (1) gate 3,50× é COMPRESSÃO total; velocidade
mede-se separada (prefill/decode), não presumida da compressão. (2) BF16 só
norms/biases/patch pequeno — região grande em BF16/INT8 fura o orçamento
(embed6+lm8 já consome a margem: 3,5017× sem proteger down). Escada real:
int4 g128→int4 g64→int5→int6→int8, só onde sensibilidade MEDIDA justificar.
(3) Controlador só protege, nunca rebaixa: gate/up piso int4 sempre (fortes).
Perfis: Compact=S0 método puro 3,7621×; Balanced=controlador alvo 3,55×;
Accuracy=controlador alvo 3,50× (não candidato se <3,55× desenho).
5 etapas e kill criteria em experimentos.py; triagem Kaggle ≤600min das 30h,
fatia→subconjunto→completo só encostando, uma conta, sem cobrança.
