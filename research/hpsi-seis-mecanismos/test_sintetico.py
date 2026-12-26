import json,random
import numpy as np
from mecanismos import *
random.seed(7); np.random.seed(7)
# sensibilidade sintética concentrada (down/bordas) - hipótese, não medição
sens={(l,p):(10.0 if p=="down_proj" and (l<4 or l>=44) else random.random())
      for l in range(48) for p in SHAPES}
r=orcamento_global(sens)
assert r["conta"]["compressao_total"]>=3.55 and r["conta"]["gate_up_min_bits"]>=4
assert r["dano_estimado"]<r["dano_uniforme_int4"]
ctx=perfis_contexto({"curto":sens,"longo":{k:v*2 for k,v in sens.items()}})
assert all(v["conta"]["compressao_total"]>=3.55 for v in ctx.values())
# residual: matriz com estrutura de baixa classificação + ruído
U=np.random.randn(512,8); V=np.random.randn(8,512); W=U@V+0.01*np.random.randn(512,512)
Wq=np.round(W/0.05)*0.05
res=aplicar_residual(W,Wq,8); assert res["erro_com_residual"]<res["erro_int4"]
rv=residual_vs_int8(5120,13824,16)
assert rv["residual_mais_barato_que_int8"]
fmt=bytes_formato(48*7); assert fmt==48*7*64
cache=simular_cache([i%50 for i in range(1000)],1024*1024,10*1024*1024)
assert 0<=cache["hit_rate"]<=1
auto=autotuning(); assert auto["gpu_obrigatoria"] is False
out={"pass":True,"orcamento_global":{"compressao":r["conta"]["compressao_total"],
 "dano_uniforme":r["dano_uniforme_int4"],"dano_controlado":r["dano_estimado"]},
 "residual":res,"residual_bytes_down_rank16":rv,"formato_bytes_336_blocos":fmt,
 "cache":cache,"autotuning":auto,
 "nota":"sintético CPU; nenhum mecanismo aprovado sem ganho medido Qwen14B"}
json.dump(out,open("resultado_sintetico.json","w"),indent=1)
print(json.dumps(out,indent=1))
