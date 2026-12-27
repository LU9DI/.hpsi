# Pré-registro seis mecanismos — um por vez, diagnóstico primeiro
Ordem fixa: 0 diagnóstico por camada (origem +33%) -> 1 orçamento global
-> 2 contexto perfis estáticos -> 3 residual -> 6 autotuning -> 4 formato
-> 5 cache. Cada mecanismo: 1 variável, kill se ganho <1pp PPL ou quebrar
>=3.55x desenho / gate/up piso int4. Triagem Kaggle <=600min/30h:
fatia mata >+2%, subconjunto mata pooled>+9% ou pior>+22%, completo só
pooled<=+5% e pior<=+10%. Nenhum mecanismo entra no núcleo sem ganho
medido Qwen14B. MCI (aprender a comprimir) é futuro, fora desta rodada.
