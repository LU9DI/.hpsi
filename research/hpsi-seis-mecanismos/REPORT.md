# HPSI seis mecanismos — adotados por prioridade, sintético CPU PASS
Pacote mecanismos.py implementa os seis com bytes contados e fortes intactos
(gate/up piso int4, desenho 3,5501x no sintético).
1 Orçamento global: dano estimado sintético 239,9 -> 116,5 sob teto exato.
2 Contexto: perfis estáticos curto/longo, sem troca por token, ambos >=3.55x.
3 Residual rank16 no down: 38,2MB vs int8 73,0MB, mas erro sintético caiu
  só 7,40->7,18 (3%): promessa NÃO provada, depende de estrutura real.
4 Formato hierárquico: header 64B/bloco, 21.504B nos 336 blocos, contado.
5 Cache: hit_rate 0,0 no padrão cíclico denso sintético — negativo honesto,
  cache provavelmente não vale em modelo denso; só com medição contrária.
6 Autotuning: detectou AVX512/AVX2, 4 núcleos, GPU não obrigatória.
Próximo real: diagnóstico (etapa 0) na triagem Kaggle otimizada; mecanismos
entram um por vez na ordem do PREREG, cada um com kill criterion.
