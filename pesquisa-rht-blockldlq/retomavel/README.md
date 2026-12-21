# HPSI nova família — versão retomável (21/12/2026)

Motivo: o runtime T4 gratuito do Colab morreu 3× sem traceback
(325–829 s, download do snapshot de 29,6 GB e transição
calibração→embed), sem PPL nem artefato. Esta versão sobrevive a
desconexão. **Método, gate, janelas e calibração idênticos** à
corrida original: RHT bloco-256 + BlockLDLQ/GPTQ INT4 simétrico
g128, Qwen/Qwen2.5-14B, gate ≥3,50× em arquivo e PPL ≤+5% em cada
janela e pooled, teto 4,25 bpw. `quant_core.py` é byte-idêntico
ao original (com o fix de clamp).

## O que persiste no Google Drive (cabe no gratuito de 15 GB)

**O snapshot de 29,6 GB NÃO vai para o Drive.** Ele baixa
**local** a cada sessão (disco da sessão do Colab, download HF
retomável, tamanho conferido arquivo a arquivo contra os
metadados do HF e o `total_size` do índice safetensors). Sessão
nova baixa de novo — é o preço de caber no Drive gratuito; o
progresso da quantização não se perde porque o artefato
segmentado persiste.

No Drive, em `MyDrive/hpsi_nova_familia/`, ficam só
**~7,6 GB** — são necessários **~8 GB livres** no Drive
(gratuito de 15 GB serve, desde que haja esse espaço livre; o
preflight confere o espaço livre do Drive contra o artefato
restante e aborta cedo se não couber). Sem Drive o código roda
só local e volta a perder tudo na desconexão, avisando no log.

- `Qwen_Qwen2.5-14B/hpsi_nova_familia.packed` — artefato
  segmentado ~7,6 GB (magic, embed, layer0…layer47, lm_head).
- `Qwen_Qwen2.5-14B/manifest.json` — segmentos com offset,
  tamanho e SHA-256, PPL base, diag, tempos por camada, nº de
  sessões. Escrita atômica (tmp + fsync + rename).
- `Qwen_Qwen2.5-14B/results_partial.json` — a cada fase.
- `Qwen_Qwen2.5-14B/textos_cal_eval.json` — ids de calibração e
  janelas com SHA-256 (retomada não depende de streaming).
- `Qwen_Qwen2.5-14B/results.json` — veredito final.

## Retomada

Ao reexecutar: revalida SHA-256 de todos os segmentos em ordem,
trunca cauda parcial/corrompida, pula PPL base e segmentos
concluídos e **replaya o hidden** cal/eval decodificando os
códigos já gravados (reconstrução exata codes × escalas fp16,
inversa RHT com sinais do arquivo — igualdade com o `rec`
original provada em teste local). Nenhum hidden de ~838 MB é
gravado por camada. Ressalva numérica honesta: replay em GPU
diferente pode diferir em últimos bits de BF16, como qualquer
reexecução; método e gate não mudam. Fingerprint no manifest
impede misturar corridas/configurações: divergiu, aborta pedindo
apagar a pasta manualmente.

## Como executar

1. Abrir `corrida_retomavel.ipynb` no Colab, runtime T4 GPU.
2. Executar tudo. **Clique necessário do usuário:** na célula
   "Montar o Google Drive", o Colab abre popup de autorização —
   clicar em conectar/permitir o acesso ao Drive (só na primeira
   vez por conta/sessão nova pode repetir).
3. Se desconectar (runtime morreu, cota, aba fechada): reabrir o
   mesmo notebook na mesma conta, executar tudo de novo. O
   snapshot baixa local de novo (29,6 GB, fora do Drive) e ele
   retoma do último segmento válido do artefato no Drive; o log
   mostra `sessao N: segmentos validos [...]`.
4. No fim, `results.json` no Drive + célula final baixa
   `results*.json`. Não baixar o `.packed` (7,6 GB).

## Testes locais (sem GPU)

- `python3 test_retomada_local.py` — interrupção após segmento e
  no meio de segmento, cauda corrompida, retomada com bytes
  finais idênticos à corrida sem interrupção, replay decode ==
  rec original, sync de arquivos retomável, JSON atômico.
- Notebook == fontes conferido por script (células writefile
  idênticas a `quant_core.py`/`retomada.py`, célula principal
  idêntica a `corrida_retomavel.py`).
- Sem torch/GPU nesta VM: corrida no Colab e PPL não provadas
  localmente.
