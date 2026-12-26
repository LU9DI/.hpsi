# Gera corrida_nova_familia.ipynb a partir de quant_core.py +
# corrida_nova_familia.py (fonte unica; notebook == .py).
import json
from pathlib import Path

HERE = Path(__file__).parent
core = (HERE / "quant_core.py").read_text()
corrida = (HERE / "corrida_nova_familia.py").read_text()


def md(src):
    return {"cell_type": "markdown", "metadata": {},
            "source": src.splitlines(keepends=True)}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


nb = {
    "cells": [
        md("# HPSI nova família — RHT + BlockLDLQ INT4 (Colab T4)\n\n"
           "Gate inalterado: **≥3,50× em arquivo e PPL ≤+5% em cada "
           "janela e pooled**, teto 4,25 bpw. Um modelo por sessão: "
           "edite `MODEL` na célula 2. Llama exige licença aceita + "
           "`HF_TOKEN` nos secrets do Colab. Manter a aba ativa; "
           "desconectou, recomeça do zero."),
        code("import importlib.util, subprocess, sys\n"
             "faltando = [m for m in ('datasets', 'safetensors', "
             "'transformers', 'huggingface_hub')\n"
             "            if importlib.util.find_spec(m) is None]\n"
             "if faltando:\n"
             "    subprocess.check_call([sys.executable, '-m', 'pip', "
             "'install', '-q', *faltando])\n"
             "print('pacotes ok')\n"),
        code("# Modelo desta sessao (um por corrida decisiva)\n"
             "import os\n"
             "MODEL = 'Qwen/Qwen2.5-14B'\n"
             "# MODEL = 'meta-llama/Llama-3.1-8B'   # gated: HF_TOKEN\n"
             "# MODEL = 'meta-llama/Llama-2-13b-hf' # gated: HF_TOKEN\n"
             "os.environ['HPSI_MODEL'] = MODEL\n"
             "print(MODEL)\n"),
        code("%%writefile /content/quant_core.py\n" + core),
        code(corrida),
        code("# Baixar o veredito. Nao baixar o .packed.\n"
             "from google.colab import files\n"
             "import os\n"
             "for nome in ('results.json', 'results_partial.json'):\n"
             "    caminho = f'/content/hpsi_nf_out/{nome}'\n"
             "    if os.path.exists(caminho):\n"
             "        files.download(caminho)\n"),
    ],
    "metadata": {"accelerator": "GPU",
                 "colab": {"provenance": [], "gpuType": "T4"},
                 "kernelspec": {"display_name": "Python 3",
                                "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 0,
}
out = HERE / "corrida_nova_familia.ipynb"
out.write_text(json.dumps(nb, indent=1))
print(out, out.stat().st_size, "bytes")
