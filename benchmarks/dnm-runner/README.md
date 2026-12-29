# HPSI runner — um comando só

K0 (sequencial) vs Prompt Lookup fixo K=5 com verificação argmax
nossa, RTT injetado 0/20/50 ms, prompts código + repetitivo +
prosa, 96 tokens greedy cada.

```bash
python3 run_hpsi.py            # baixa o GGUF se faltar, roda, encerra
python3 run_hpsi.py --smoke    # alvo falso, sem GPU/download
```

Saída em `hpsi-resultados/`: `resultado.json` (detalhe por
RTT/prompt/modo, duas contabilidades: por eval_call e por rajada)
e `evidence_manifest.json` (`evidence_manifest/v1`, inputs_sha256,
dirty, license_spdx).

Modelo padrão: `Qwen/Qwen3-8B-GGUF` / `Qwen3-8B-Q4_K_M.gguf`
(5.027.783.488 bytes, sha256 conferido no download, aborta se
divergir). Requer `llama-cpp-python` + `numpy` na corrida real.

Gate pré-registrado: equivalência empírica observada exige ids
idênticos ao K0 nos 3 prompts em todo RTT e nenhum stop emitido;
o fixo só se paga vencendo o K0 agregado em RTT 50 ms por rajada.
Equivalência empírica não é garantia bit a bit: o histórico
numérico do KV em lote pode flipar argmax em empate próximo
(medido em 29/12/2026). RTT é sleep injetado: projeção rotulada,
não RTT real.

Resultado de referência (29/12/2026, Kaggle T4, Qwen3-8B Q4_K_M,
prompts código+repetitivo): RTT 0 fixo 33,22 vs K0 38,33 tok/s;
RTT 20 fixo 26,83 vs 23,41; RTT 50 fixo 17,57 vs 13,35 —
`PASS_RTT50_FIXO_SE_PAGA_POR_RAJADA`.
