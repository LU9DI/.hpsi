# HPSI nova família — ModelScope A10 24GB (21/12/2026)

Adaptação de infraestrutura da variante sessão-curta para a
instância GPU gratuita do ModelScope (A10 24GB, 8 cores, 32GB
RAM, quota 36h, 100GB persistentes em `/mnt/workspace`).
**Método, gate, calibração e janelas inalterados**: RHT bloco-256
+ BlockLDLQ/GPTQ INT4 simétrico g128, Qwen/Qwen2.5-14B, gate
≥3,50× em arquivo e PPL ≤+5% em cada janela e pooled, teto
4,25 bpw, batch 4 (numerics preservados). `quant_core.py`,
`retomada.py`, `lazy_shards.py` byte-idênticos à sessão-curta.

## Otimizações (só infra)

1. **Persistência total em `/mnt/workspace`**: estado
   (`hpsi_nova_familia_modelscope/`, artefato ~7,6GB + hidden
   base 160MiB), cache de shards lazy e `HF_HOME` em
   `hpsi_nf_out/`. Parada por capacidade/desconexão não perde
   segmento nem rebaixa shard já baixado; evicção após último
   uso segue liberando disco. Total cabe nos 100GB com folga.
2. **Sem parada suave** (`HPSI_SESSION_BUDGET_S=0`): quota de
   36h é única; rodar contínuo e **desligar a instância ao
   terminar** (ociosa consome quota). Checkpoint por camada
   protege contra queda.
3. **A10 24GB**: assert ≥22GiB (não rodar em CPU/GPU menor por
   engano); chunks maiores (`VOCAB_CHUNK` 16384,
   `MAX_CHUNK_ELEMS` 2^23), 4 threads CPU (8 cores).
4. **Download HF acelerado**: `hf_transfer` +
   `HF_HUB_ENABLE_HF_TRANSFER=1` na célula de pacotes.
5. Sem Drive/Colab: código em `/mnt/workspace/hpsi_code/`,
   resultados lidos da árvore de arquivos do JupyterLab.

## Como executar

1. ModelScope > My Notebook > GPU environment > Start
   (captcha; se der "high GPU usage volume", tentar depois —
   quota não é consumida na falha).
2. Abrir `corrida_modelscope.ipynb`, executar tudo.
3. Acompanhar segmentos/PPL no log; ao terminar, baixar
   `results.json` (não o `.packed`) e **desligar a instância**.
4. Caiu/parou: Start de novo, executar tudo — retoma do último
   segmento válido sem rebaixar shards de camadas gravadas.

## Não provado

Corrida na A10, tempos reais e PPL/gate — nada aqui afirma
passar. FINAL_GO/G0 seguem não aprovados. Llama gated segue
exigindo licença + HF_TOKEN.
