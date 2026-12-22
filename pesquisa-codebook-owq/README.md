# HPSI codebook QuIP#/VQ smoke — executável

`smoke_codebook.py` fecha o stub: smoke de 2 camadas do Qwen2.5-14B com
RHT bloco-256 + sinais, residual VQ dim-8 (4 índices de 8 bits = 4,0 bpw)
+ escala FP16/bloco-32 (0,5 bpw) + codebooks por projeção + sinais
268.544 B + não-quantizados = **4,504 bpw / 3,553×** (conta itemizada no
JSON, `orcamento_14b`). **Tensão declarada:** estoura o teto de gate de
4,25 bpw; o smoke mede se o ganho de proxy justifica gastar até
3,50–3,60× (o escalar rodou 3,878× desperdiçando ~0,38 bpw). Não aprova
PPL nem FINAL_GO — só reprova cedo.

Gate do smoke: proxy Hessiano `trace(EHEᵀ)/trace(WHWᵀ)` por projeção +
erro de hidden da camada vs BF16 (forward Qwen2 completo: RoPE, GQA,
SwiGLU, float32). `rel_fro` é diagnóstico. Baselines no mesmo RHT:
RTN INT4 g128 e BlockLDLQ/GPTQ INT4 g128 (4,125 bpw, menos bits que o
VQ — comparação declarada no JSON). `--ldlq-feedback` liga feedback de
erro block-GPTQ sobre o VQ (opt-in: no sintético mal-condicionado
piorou; com Hessiana moderada melhorou o proxy 1,04× — testar na GPU).

## Dry-run local (sem download, ~30 s CPU)

```bash
python3 smoke_codebook.py --dry-run --out resultado_dryrun.json
python3 test_smoke_codebook.py   # 7/7
```

Resultado sintético 2026-12-22 (`resultado_dryrun.json`, modelo
miniatura estruturado, **não é evidência sobre o 14B**): vantagem
mediana de proxy VQ vs LDLQ escalar 4,04×, vs RTN 2,03×; erro de
hidden camada 0 = 0,071 (cosseno 0,9975), camada 1 = 0,104 (0,9945).

## Rodar real — Nebius (NVIDIA) ou AMD ROCm (reserva)

Sem CUDA hardcoded: o núcleo é numpy; se houver torch com device, ele
acelera matmuls/Cholesky/forward. Build ROCm do PyTorch expõe AMD pela
mesma API `torch.cuda`, então o comando é idêntico nos dois. Sem torch,
cai para CPU (lento no `down_proj`, mas roda).

```bash
pip install numpy torch            # Nebius: wheel CUDA; AMD: wheel ROCm
pip install huggingface_hub        # só se usar --hf-model
# calibração WikiText2 train -> token ids (16x512 = 8192 ids):
python3 - <<'EOF'
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-14B")
ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
ids = tok("\n\n".join(ds["text"][:2000]))["input_ids"][:8192]
np.save("tokens_wikitext2.npy", np.array(ids))
EOF
python3 smoke_codebook.py --hf-model Qwen/Qwen2.5-14B \
  --layers 0,1 --seq-len 8192 --calib-file tokens_wikitext2.npy \
  --early-abort --out resultado_smoke.json
# variante com feedback VQ (comparar os dois JSONs):
python3 smoke_codebook.py --hf-model Qwen/Qwen2.5-14B --layers 0,1 \
  --seq-len 8192 --calib-file tokens_wikitext2.npy \
  --ldlq-feedback --out resultado_smoke_feedback.json
```

Notas: `--seq-len 8192` é fatiado em chunks de `--chunk-len 512`
(16×512) no forward, sem materializar atenção 8192². Só embed + camadas pedidas são lidos dos shards
(leitor safetensors próprio, sem materializar o modelo denso:
`dense_bytes_materialized_modelo_inteiro: 0` no JSON). Sem
`--calib-file`, usa ids aleatórios e avisa no stderr (proxy fraco).
Nebius US$25 em revisão (2 dias úteis) e AMD de reserva: nenhum custo
incorrido aqui, nada mergeado/pushado.

## Tensão bpw resolvida no proxy CPU (2026-12-22)

`sweep_bpw.py` (18 variantes, sintético do dry-run) +
`confirm_bpw.py` (matrizes 1024×1024/2048, anti-artefato):
o desperdício é a escala, não os índices. **hier4** (RMS de linha
FP16 + razão log2 4bit/bloco-32) = **4,131 bpw / 3,873×** com proxy
0,961× (sweep) / 0,994× (confirm) da base 4,504 bpw — fecha o teto
de 4,25 sem colapsar. s128 FP16 (4,129 bpw) idem com proxy
1,050×/1,095×, no orçamento do escalar reprovado. Cortar índices
colapsa (1,4–3,4×); row_only e dim16 eram artefatos do sintético
pequeno (confirm: 1,735× e 1,748×). Detalhe e comandos GPU:
`RELATORIO_BPW_2026-12-22.md`. Nota: ≤4,25 bpw ⇒ ~3,87×, fora do
alvo 3,50–3,60× — conflito aritmético, decisão de orçamento.
