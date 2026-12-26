# HPSI nova família — variante sessão-curta (21/12/2026)

Motivo: Colab gratuito caiu em 5–15 min nas duas contas (cota
esgotada) e a versão retomável baixava o snapshot inteiro de
29,6 GB e rodava o passe BF16 base inteiro **antes** do primeiro
segmento quantizado — cada desconexão rendia zero progresso.
**Método, gate, janelas e calibração inalterados**: RHT bloco-256
+ BlockLDLQ/GPTQ INT4 simétrico g128, Qwen/Qwen2.5-14B, gate
≥3,50× em arquivo e PPL ≤+5% em cada janela e pooled, teto
4,25 bpw. `quant_core.py` e `retomada.py` byte-idênticos aos da
retomável. Estado em pasta separada
(`MyDrive/hpsi_nova_familia_sessao_curta/`): não mistura com a
retomável (se o Drive estiver apertado, apagar a pasta antiga é
decisão manual do usuário; nada é apagado pelo código).

## Adendo de infraestrutura (não de método)

1. **Download sob demanda por shard** (`lazy_shards.py`): início
   baixa só `config.json` + `model.safetensors.index.json` +
   metadados HF. Cada tensor baixa apenas o shard que o contém
   (`hf_hub_download`, cache local da sessão, tamanho conferido,
   header conferido contra shape derivada da config), com remoção
   após o último uso conhecido no plano de segmentos (shard com
   `lm_head`/norm tem último uso "final", PPL base). `shape(key)`
   responde da config, sem baixar.
2. **Passe único entrelaçado por camada**: embed e cada camada
   avançam hidden base BF16 (eval) e hidden quantizado (cal+eval)
   com os pesos originais já carregados; segmento + manifest
   gravados imediatamente. Sem passe base separado. Não muda o
   resultado porque os hiddens são independentes (Hessiana depende
   só do quantizado; PPL base só do base + lm_head BF16) e a ordem
   de operações dentro de cada passe é a mesma (mesmos
   sinais/seeds/calibração/batches). Igualdade bit a bit assume
   kernels determinísticos na mesma GPU, como já valia p/ replay.
3. **Hidden base persistido**: não é reconstruível do artefato
   (depende dos pesos BF16) e reconstruí-lo exigiria rebaixar
   shards de todas as camadas gravadas a cada sessão. Persiste
   `base_hidden.bin` = 32×512×5120×2 = **167.772.160 B (160 MiB)**,
   um arquivo sobrescrito atomicamente por segmento, tag +
   SHA-256 no manifest. Ordem: segmento → manifest → hidden →
   manifest. Morreu entre segmento e hidden: retomada faz
   catch-up de 1 segmento com o shard BF16 da camada. Hidden
   perdido/corrompido/tag fora dos segmentos válidos: reconstrói
   via catch-up baixando os shards necessários (lento, correto).
   Hidden quantizado cal/eval continua **replay do artefato**
   (normas/biases dos registros crus gravados): retomada **não**
   rebaixa shard de camada já gravada, exceto catch-up acima e
   norm/lm_head no fim.
4. **Parada suave de sessão** (`HPSI_SESSION_BUDGET_S`, notebook
   480 s; 0 desliga): não começa camada que provavelmente não
   termina (estimativa = média das camadas já medidas), garantindo
   ≥1 segmento por sessão. Checkpoint salvo, sem veredito.

## Correção de implementação (separada do entrelaçamento)

Na retomável e na corrida original, a captura de Hessiana avançava
o `cal_hidden` **in-place pela camada BF16** e depois o passe
quantizado avançava de novo pela camada reconstruída (duplo avanço
por camada), enquanto o replay da retomada avançava só pela
reconstruída: corrida fresca ≠ retomada, e ambas ≠ pré-registro
("hidden de calibração avança pelas camadas já quantizadas").
Aqui a captura preserva a entrada (`preserve_input`: forward e
hooks idênticos, batch restaurado exato), que é a semântica do
pré-registro e do replay. Consequência honesta: códigos a partir
da camada 1 diferem dos que a retomável fresca produziria;
nenhuma corrida decisiva completou, nenhum resultado medido é
invalidado. Gate/método/calibração não mudam.

## O que persiste no Google Drive (~8 GB livres)

- `Qwen_Qwen2.5-14B/hpsi_nova_familia.packed` — artefato
  segmentado ~7,6 GB (magic, embed, layer0…layer47, lm_head).
- `Qwen_Qwen2.5-14B/base_hidden.bin` — 160 MiB (acima).
- `Qwen_Qwen2.5-14B/manifest.json` — segmentos offset/tamanho/
  SHA-256, tag+hash do hidden base, diag, tempos, nº de sessões.
- `results_partial.json` a cada fase (inclui downloads da sessão),
  `textos_cal_eval.json` (ids + SHA-256), `results.json` final.
- Shards BF16 **nunca** vão p/ o Drive: cache local da sessão,
  só os necessários, removidos após o último uso.

## Como executar / retomar

1. Abrir `corrida_sessao_curta.ipynb` no Colab, runtime T4 GPU,
   executar tudo. Clique do usuário: autorizar montar o Drive.
2. Desconectou/parada suave: reabrir o mesmo notebook na mesma
   conta e executar tudo de novo. Log mostra segmentos válidos,
   replay, catch-up (se houver) e downloads da sessão.
3. Ajustar `HPSI_SESSION_BUDGET_S` na célula do modelo conforme a
   sessão real (morrendo em ~5 min → 240; estável → 0).

## Estimativas honestas (faixas, premissas explícitas)

Sem medição de camada completa ainda (nenhuma sessão chegou lá) e
sem inventar precisão: download observado hoje = snapshot de
29,6 GB dentro de sessões que caíram em 5–15 min ⇒ taxa de
planejamento **30–100 MB/s** (se o download completou; o preflight
imprime tamanho exato de cada shard e do primeiro segmento antes
de baixar qualquer shard).

- **Primeiro segmento (embed)**: shard(s) do embed (esperado
  ~4–5 GB ⇒ 50–170 s de download) + RTN do embed + escrita de
  ~401 MB de segmento e 168 MB de hidden base no Drive +
  startup (pacotes/Drive/preflight; textos na 1ª vez via
  streaming, sem medição). Faixa total 1ª sessão: **~3–9 min**
  até o embed gravado; sessões seguintes têm textos cacheados.
- **Por camada**: premissa de compute+escrita **1–4 min/camada**
  (forwards cal 128 + eval 32 + base 32, LDLQ de 7 projeções,
  segmento ~142 MB + hidden base 168 MB no Drive a 20–100 MB/s
  presumidos). Download amortizado ~0,55 GB/camada (6–18 s), mas
  em rajada: shard novo de ~5 GB a cada ~9 camadas soma 50–170 s
  naquela camada.
- **Sessão de 10 min**: startup + replay quantizado (premissa
  3–6 s/camada gravada; na camada 24, ~1,2–2,4 min; na 47,
  ~2,4–4,7 min) consome ~1–4 min; sobram 6–9 min ⇒ **2–6 camadas
  por sessão** no caso típico (1 se rajada de shard + camada
  lenta; até ~8 se tudo rápido). Primeira sessão: embed + 0–3
  camadas. Total p/ 48 camadas: ordem de **8–24 sessões** de
  10 min. A parada suave evita começar camada condenada.

## Testes locais (sem GPU)

`python3 test_sessao_curta_local.py` (~30 s, numpy): modelo
sintético em shards falsos usando as mesmas primitivas de
produção. Prova (a) primeiros segmentos baixam só o shard
necessário + evicção após último uso; (b) interrupção após
segmento, no meio de segmento e entre segmento e hidden base +
retomada (cache local novo por sessão) produz bytes finais
idênticos à corrida sem interrupção, sem rebaixar shard de camada
gravada (catch-up de 1 camada baixa só o shard dela); (c)
entrelacado == dois passes (bytes e NLL sintéticos exatos);
captura preservada ≠ duplo avanço; notebook == fontes;
`quant_core`/`retomada` byte-idênticos à retomável.

## Não provado sem GPU real

Corrida no Colab/T4, tempos reais de camada/download/escrita no
Drive, PPL base/quantizada e gate. Nada aqui afirma PPL nem gate;
FINAL_GO/G0 seguem não aprovados.
