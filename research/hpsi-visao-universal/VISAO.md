# HPSI — visão adotada (decisão de o mantenedor, 25/12/2026)

Infraestrutura universal de representação, compressão, armazenamento e
execução eficiente de modelos, densos e MoE, de 14B à escala de 1,2T,
preparada desde a arquitetura. Ideia original preservada: estruturas
compactadas, acesso seletivo, operações próprias, validação verificável.

## Regra de claim (inviolável)
Três conquistas separadas, nunca confundidas:
1. **Representar** — armazenar/descrever o modelo no formato.
2. **Carregar** — disponibilizar componentes com recursos limitados.
3. **Executar** — inferência correta com desempenho útil medido.
Suporte a uma escala/família só é declarado após o gate correspondente
medido. Converter arquivo de 1,2T não é suportar 1,2T. Hoje, evidência
real: Qwen2.5-7B aprovado no gate medido (3,878×, PPL +1,04%);
Qwen2.5-14B método atual reprovado (+33,55%, 2,91×). Todo o resto é
arquitetura/hipótese.

## Objetivos
Independência de representação; escalabilidade; eficiência (armazenamento,
memória, latência, transferência, energia); adaptabilidade;
verificabilidade; portabilidade (CPU sem GPU obrigatória).

## Cinco frentes iniciais (implementação concentrada)
1. Precisão adaptativa (orçamento global de erro) — `hpsi-adaptive-precision/`
2. Correção residual compacta — `hpsi-seis-mecanismos/`
3. Formato hierárquico (blocos, metadados, índice, hash/Merkle)
4. Execução por blocos sob demanda (+ Memory Manager/KV)
5. Verificação independente (integridade, numérica, reprodutibilidade, fail-closed)

## Visão de longo prazo (20 capacidades)
Precisão adaptativa; orçamento global de erro; residual compacto; outliers
isolados; calibração inteligente; formato hierárquico; índices/integridade
por bloco; execução sob demanda; memória hierárquica; cache inteligente;
KV adaptativo; CPU/GPU híbrido; tensor/pipeline/expert parallelism; MoE;
streaming de pesos; autotuning; otimização multiobjetivo (Pareto
qualidade/velocidade/memória/energia); verificação independente;
recompressão incremental; generalização entre arquiteturas. Multimodal:
fase posterior, arquitetura preparada, nada implementado antes de LLM provado.

## Módulos (contratos explícitos, uma representação central)
hpsi-format, hpsi-quant, hpsi-calibration, hpsi-optimizer, hpsi-runtime,
hpsi-memory, hpsi-scale-engine, hpsi-moe, hpsi-verifier, hpsi-benchmark,
hpsi-adapters, hpsi-cli (inspect/analyze/compress/optimize/convert/verify/
benchmark/run/profile/recover). Sem duplicar formato nem mecanismo concorrente.

## O que não fazer
Treinar LLM dentro do HPSI; formato por família; GPU obrigatória; subir
precisão do modelo todo por uma camada; compressão irreversível sem origem;
otimizar só PPL ignorando velocidade; declarar 1,2T por conversão;
mecanismo especulativo antes do básico provado.
