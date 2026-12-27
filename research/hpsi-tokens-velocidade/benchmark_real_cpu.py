"""Benchmark REAL nesta VM CPU (nao inferencia de modelo): operacoes que o runtime
executa por token - dequant int4+matvec, lookup embedding dedup, copia KV paginado
vs prefixo compartilhado. Numeros valem p/ esta VM; gate exige GPU/modelo real."""
import numpy as np, json, platform
from painel import Painel, cronometra, rss_mb
rng=np.random.default_rng(7)
D=5120  # hidden Qwen14B
# 1) decode: matvec fp16 vs int4 dequantizado por grupo128 (uma projecao)
W=rng.standard_normal((D,D),dtype=np.float32).astype(np.float16)
x=rng.standard_normal(D,dtype=np.float32).astype(np.float16)
_,t_fp16=cronometra(lambda: W@x,3)
q=np.clip(np.round(W.astype(np.float32)/0.01),-8,7).astype(np.int8)
def deq_matvec():
    return (q.astype(np.float32)*0.01)@x.astype(np.float32)
_,t_int4=cronometra(deq_matvec,3)
# 2) embedding: lookup 2048 tokens com repeticao, dedup vs direto
emb=rng.standard_normal((152064,256),dtype=np.float32).astype(np.float16)
ids=rng.integers(0,152064,2048); ids[::2]=ids[0]
_,t_dir=cronometra(lambda: emb[ids],5)
def dedup():
    u,inv=np.unique(ids,return_inverse=True); return emb[u][inv]
_,t_ded=cronometra(dedup,5)
# 3) KV: copiar prefixo 2048x5120 fp16 por sequencia vs compartilhar bloco (view)
kv=rng.standard_normal((2048,5120),dtype=np.float32).astype(np.float16)
_,t_copy=cronometra(lambda: kv.copy(),5)
_,t_view=cronometra(lambda: kv[:],20)
res={"hardware":platform.machine()+" CPU VM 4 cores","memoria_max_mb":round(rss_mb(),1),
 "decode_matvec_fp16_ms":round(t_fp16*1e3,2),"decode_matvec_int4_dequant_ms":round(t_int4*1e3,2),
 "embedding_direto_ms":round(t_dir*1e3,3),"embedding_dedup_ms":round(t_ded*1e3,3),
 "kv_copia_prefixo_ms":round(t_copy*1e3,2),"kv_compartilhado_view_ms":round(t_view*1e3,4),
 "nota":"operacoes reais CPU; NAO e tokens/s de modelo; int4 naive dequant nao e kernel fundido"}
print(json.dumps(res,indent=1))
json.dump(res,open("resultado_real_cpu.json","w"),indent=1)
