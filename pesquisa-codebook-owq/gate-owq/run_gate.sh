#!/usr/bin/env bash
# HPSI gate OWQ 0,5% + RVQ hier4 — comando unico Nebius / AMD ROCm / ModelScope.
# Mesmo comando nos tres: PyTorch ROCm expoe AMD via torch.cuda; sem CUDA
# hardcoded no script. CUSTO ZERO: so roda o real com CONFIRM_FREE_CREDIT=1
# (credito gratuito confirmado, sem cartao). Pediu pagamento/cartao: PARAR.
#
# Uso:
#   bash run_gate.sh dry                      # CPU local, sem download
#   CONFIRM_FREE_CREDIT=1 bash run_gate.sh smoke   # 2 camadas reais
#   CONFIRM_FREE_CREDIT=1 bash run_gate.sh full    # smoke + 48 camadas + PPL
# Variaveis: METHOD=owq_override|owq_residual (default: vencedor do smoke
#   se smoke ja rodou nesta pasta; senao owq_override, o medido no proxy)
#   MAX_HOURS=6  ALLOW_CPU=1 (nao recomendado no real)  SAVE_ARTIFACT=0
#   RESUME_DIR=checkpoint_owq (default; manifesto+hidden+artefato, repetir
#   o mesmo comando retoma da proxima camada)  STOP_AFTER_LAYER=K (para
#   limpo apos checkpoint da camada K: fatiar em sessoes curtas R$0)
#   CHECKPOINT_EVERY=N (default 1)
#   IMPORT_LEGACY=1: importa checkpoint pre-resume (checkpoint_full.jsonl
#   + artefato/*.npz sem manifesto/hidden, ex. camadas 0-6 do STOP7)
#   preservando os pesos prontos; declara mesma config/metodo/seed/ids.
#   Sem isso, legado detectado recusa (nunca recomeca do zero calado).
#   CHECKPOINT_JSONL=checkpoint_full.jsonl (aponte p/ onde o legado mora)
#   SAVE_ARTIFACT_DIR=artefato (pasta dos .npz legados, se fora do RESUME_DIR)
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-dry}"
# smoke_codebook.py e dependencia obrigatoria (gate_owq importa): fica na
# pasta pai (pesquisa-codebook-owq/) ou ao lado. Sem ele, parar claro.
if [ ! -f ../smoke_codebook.py ] && [ ! -f ./smoke_codebook.py ]; then
  echo "PARADO: smoke_codebook.py ausente (esperado em ../ ou ./)."
  echo "Clone a branch inteira: git clone -b pesquisa/hpsi-codebook-owq-gate https://github.com/LU9DI/.hpsi.git"
  echo "depois: cd .hpsi/pesquisa-codebook-owq/gate-owq"
  exit 5
fi

if [ "$MODE" = "dry" ]; then
  python3 test_gate_owq.py
  python3 gate_owq.py --dry-run --early-abort --out resultado_gate_dryrun.json
  exit 0
fi
[ "$MODE" = "smoke" ] || [ "$MODE" = "full" ] || { echo "modo: dry|smoke|full"; exit 2; }

# --- gates custo zero / ambiente (antes de baixar qualquer coisa) ---
if [ "${CONFIRM_FREE_CREDIT:-0}" != "1" ]; then
  echo "PARADO: confirme credito gratuito visivel e sem cartao, depois:"
  echo "  CONFIRM_FREE_CREDIT=1 bash run_gate.sh $MODE"
  echo "Nebius: aprovacao+US\$25 visiveis. AMD: pacote aprovado por Lucas."
  echo "ModelScope: GPU liberada (quota 34h57m; Failed=capacidade, tentar depois)."
  exit 3
fi
python3 - <<'EOF'
import shutil, sys
free_gb = shutil.disk_usage(".").free / 1e9
print(f"disco livre: {free_gb:.0f} GB")
if free_gb < 40:
    sys.exit("PARADO: <40GB livres (shards BF16 ~29,5GB + artefato ~7,8GB)")
try:
    import torch
    ok = torch.cuda.is_available()
    print("torch", torch.__version__, "cuda/rocm disponivel:", ok,
          torch.cuda.get_device_name(0) if ok else "-",
          "hip:", getattr(torch.version, "hip", None))
    if not ok and __import__("os").environ.get("ALLOW_CPU") != "1":
        sys.exit("PARADO: sem GPU visivel; nao queimar horas em CPU "
                 "(ALLOW_CPU=1 forca, decisao consciente)")
except ImportError:
    sys.exit("PARADO: torch ausente. Nao reinstalar por cima de build "
             "CUDA/ROCm da imagem; instalar o wheel da plataforma e repetir.")
EOF
pip install -q numpy huggingface_hub transformers datasets

# --- preflight CPU na nuvem (pipeline identico ao local) ---
python3 test_gate_owq.py
python3 gate_owq.py --accounting-only

# --- calibracao train / eval test disjuntos (WikiText2) ---
if [ ! -f tokens_wikitext2_train.npy ] || [ ! -f tokens_wikitext2_test.npy ]; then
python3 - <<'EOF'
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-14B")
for split, n, fn in [("train", 8192, "tokens_wikitext2_train.npy"),
                     ("test", 16384, "tokens_wikitext2_test.npy")]:
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    ids = tok("\n\n".join(ds["text"]))["input_ids"][:n]
    assert len(ids) == n, (split, len(ids))
    np.save(fn, np.array(ids)); print(fn, len(ids))
EOF
fi

# --- smoke 2 camadas: hier4 vs OWQ override/residual vs LDLQ ---
# full fatiado: smoke ja vencido nesta pasta nao repete (custou ~2h)
if [ "$MODE" = "full" ] && [ -f resultado_gate_smoke.json ] && \
   [ "$(python3 -c "import json;print(json.load(open('resultado_gate_smoke.json'))['veredito_smoke'])" 2>/dev/null)" = "OWQ_VENCE_SMOKE_SEGUIR_PARA_FULL" ]; then
  echo "smoke ja vencido (resultado_gate_smoke.json): pulando p/ full/resume"
else
python3 gate_owq.py --smoke --hf-model Qwen/Qwen2.5-14B --layers 0,1 \
  --seq-len 8192 --calib-file tokens_wikitext2_train.npy --early-abort \
  --out resultado_gate_smoke.json
fi
VEREDITO=$(python3 -c "import json;print(json.load(open('resultado_gate_smoke.json'))['veredito_smoke'])")
echo "smoke: $VEREDITO"
[ "$MODE" = "smoke" ] && exit 0
if [ "$VEREDITO" != "OWQ_VENCE_SMOKE_SEGUIR_PARA_FULL" ]; then
  echo "PARADO: smoke nao venceu; nao gastar credito na corrida completa."
  echo "Baixar resultado_gate_smoke.json e desligar a instancia."
  exit 4
fi

# --- corrida completa 48 camadas + embed/lm_head + PPL gate ---
METHOD="${METHOD:-$(python3 -c "import json;print(json.load(open('resultado_gate_smoke.json'))['modo_owq_vencedor_regra_predeclarada'])")}"
echo "metodo full: $METHOD"
EXTRA=()
RESUME_DIR="${RESUME_DIR:-checkpoint_owq}"
if [ "${SAVE_ARTIFACT:-1}" = "1" ]; then
  EXTRA+=(--resume-dir "$RESUME_DIR"
          --checkpoint-every "${CHECKPOINT_EVERY:-1}")
  [ -n "${STOP_AFTER_LAYER:-}" ] && EXTRA+=(--stop-after-layer "$STOP_AFTER_LAYER")
  [ "${IMPORT_LEGACY:-0}" = "1" ] && EXTRA+=(--import-legacy-checkpoint)
  [ -n "${SAVE_ARTIFACT_DIR:-}" ] && EXTRA+=(--save-artifact "$SAVE_ARTIFACT_DIR")
else
  echo "AVISO: SAVE_ARTIFACT=0 = sem checkpoint/resume; interrompeu, recomeca."
fi
python3 gate_owq.py --full --method "$METHOD" \
  --hf-model Qwen/Qwen2.5-14B --seq-len 8192 --eval-len 16384 \
  --calib-file tokens_wikitext2_train.npy \
  --eval-file tokens_wikitext2_test.npy \
  --checkpoint "${CHECKPOINT_JSONL:-checkpoint_full.jsonl}" \
  --max-hours "${MAX_HOURS:-0}" \
  "${EXTRA[@]}" --out resultado_gate_full.json
STATUS=$(python3 -c "import json;print(json.load(open('resultado_gate_full.json')).get('status',''))")
if [ "$STATUS" = "INCOMPLETO_CHECKPOINT" ]; then
  echo "PARCIAL salvo em $RESUME_DIR (manifesto+hidden+artefato)."
  echo "Proxima sessao: MESMO comando retoma da proxima camada:"
  echo "  CONFIRM_FREE_CREDIT=1 STOP_AFTER_LAYER=<K> bash run_gate.sh full"
  echo "Nao apagar $RESUME_DIR nem resultado_gate_smoke.json entre sessoes."
else
  echo "FIM. Baixar resultado_gate_smoke.json + resultado_gate_full.json"
  echo "+ checkpoint_full.jsonl ANTES de desligar; conferir credito gasto"
  echo "(so gratuito) e desligar/apagar a instancia. FINAL_GO segue false."
fi
