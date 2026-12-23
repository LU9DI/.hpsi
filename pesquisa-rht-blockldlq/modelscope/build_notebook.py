# Gera corrida_modelscope.ipynb (fonte unica; notebook == .py).
import json
from pathlib import Path
HERE = Path(__file__).parent
core = (HERE/"quant_core.py").read_text()
ret = (HERE/"retomada.py").read_text()
lazy = (HERE/"lazy_shards.py").read_text()
corrida = (HERE/"corrida_modelscope.py").read_text()
def md(s): return {"cell_type":"markdown","metadata":{},"source":s.splitlines(keepends=True)}
def code(s): return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":s.splitlines(keepends=True)}
nb={"cells":[
 md("# HPSI nova família — ModelScope A10 24GB\n\nGate inalterado: **≥3,50× em arquivo e PPL ≤+5% em cada janela e pooled**, teto 4,25 bpw, Qwen/Qwen2.5-14B, RHT+BlockLDLQ INT4 g128. Estado e cache de shards persistentes em `/mnt/workspace/hpsi_nova_familia_modelscope/` + `/mnt/workspace/hpsi_nf_out/` (100GB): parar/desconectar não rebaixa shard nem perde segmento. Sem parada suave (quota 36h): executar tudo, acompanhar, e **desligar a instância ao terminar** para não consumir quota ociosa. Se cair, reabrir e executar tudo de novo: retoma do último segmento válido."),
 code("import importlib.util, os, subprocess, sys\n"
      "os.makedirs('/mnt/workspace/hpsi_code', exist_ok=True)\n"
      "faltando=[m for m in ('datasets','safetensors','transformers','huggingface_hub','hf_transfer') if importlib.util.find_spec(m) is None]\n"
      "if faltando: subprocess.check_call([sys.executable,'-m','pip','install','-q',*faltando])\n"
      "os.environ['HF_HUB_ENABLE_HF_TRANSFER']='1'  # download HF acelerado\n"
      "import torch; print(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/2**30,1),'GiB')\n"),
 code("import os\nos.environ['HPSI_MODEL']='Qwen/Qwen2.5-14B'\nos.environ['HPSI_SESSION_BUDGET_S']='0'  # continuo; desligar instancia no fim\nos.environ['HPSI_WORKSPACE']='/mnt/workspace'\nprint('ok')\n"),
 code("%%writefile /mnt/workspace/hpsi_code/quant_core.py\n"+core),
 code("%%writefile /mnt/workspace/hpsi_code/retomada.py\n"+ret),
 code("%%writefile /mnt/workspace/hpsi_code/lazy_shards.py\n"+lazy),
 code(corrida),
 code("# Veredito: baixar results.json (nao o .packed) pela arvore de arquivos\nimport glob\nprint(glob.glob('/mnt/workspace/hpsi_nova_familia_modelscope/*/results*.json'))\n"),
],"metadata":{"kernelspec":{"display_name":"Python 3","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":0}
out=HERE/"corrida_modelscope.ipynb"; out.write_text(json.dumps(nb,indent=1)); print(out,out.stat().st_size)
