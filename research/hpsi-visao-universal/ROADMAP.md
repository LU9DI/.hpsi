# Roadmap P0–P10 e gates G0–G4

Diagnóstico do 14B primeiro; nenhuma fase pula a anterior sem critério.

| Fase | Entrega | Critério para avançar |
|---|---|---|
| P0 | Diagnóstico Qwen 14B | causa do +33,55% identificada (paridade, ΔNLL/token, patching, sensibilidade) |
| P1 | Quantização adaptativa | PPL ≤+5% e compressão total ≥3,50× no mesmo protocolo |
| P2 | Correção residual | ganho comprovado sobre int4 no mesmo custo de bytes |
| P3 | Formato hierárquico | integridade por bloco + leitura seletiva medidas |
| P4 | Large Model Engine | execução com memória limitada medida |
| P5 | KV cache e kernels | melhoria mensurável de inferência |
| P6 | Sharding/distribuição | modelo maior que a memória de um dispositivo executando |
| P7 | MoE Engine | especialistas corretos, custo de transferência medido |
| P8 | Model Compression Intelligence | otimização reproduzível, validada por família |
| P9 | Generalização | outra família aprovada no gate dela |
| P10 | Multimodal | execução validada |

| Gate | Modelo | Objetivo |
|---|---|---|
| G0 | Qwen 14B | PPL ≤+5%, compressão ≥3,50×, velocidade medida separada |
| G1 | Qwen 32B | escalabilidade demonstrada |
| G2 | Qwen 70B | memória hierárquica validada |
| G3 | MoE | execução seletiva validada |
| G4 | Outra família | generalização demonstrada |

120B/1,2T: meta posterior, só após G0–G2 (e G3 para MoE). Gates de
velocidade/qualidade definidos por ambiente, mesma referência e hardware.
Triagem rápida mata cedo, nunca aprova; corrida completa só encostando.
