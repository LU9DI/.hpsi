"""HPSI seis mecanismos (proposta o mantenedor 25/12), um por vez, diagnóstico 1º.
Ordem: 0 diagnóstico -> 1 orçamento global -> 2 contexto (perfis estáticos)
-> 3 residual baixa classificação -> 6 autotuning -> 4 formato hierárquico
-> 5 cache. Nenhum entra no núcleo sem ganho medido no Qwen14B.
Fortes intactos: gate/up piso int4; desenho >=3.55x; todo byte contado."""
import sys, pathlib, math, hashlib, json, platform, os
sys.path.insert(0,str(pathlib.Path.home()/"workspace/hpsi-ataque-fracos"))
sys.path.insert(0,str(pathlib.Path.home()/"workspace/hpsi-adaptive-precision"))
from contabilidade import SHAPES,LAYERS,BYTES_FP16,bytes_componente,contabilidade
from controlador import controlar,base,ESCADA

# 1) Orçamento global: min custo s.t. dano estimado <= teto.
# dano(bits) modelado a partir de sensibilidade MEDIDA: dano_i * 2^(-2*(bits-4))
def dano_estimado(sens,aloc):
    return sum(d*(2**(-2*(aloc[k][0]-4))) for k,d in sens.items())
def orcamento_global(sens,alvo=3.55):
    aloc,conta=controlar(sens,alvo=alvo)
    return {"aloc":aloc,"conta":conta,"dano_estimado":dano_estimado(sens,aloc),
            "dano_uniforme_int4":dano_estimado(sens,base())}

# 2) Contexto: perfis ESTÁTICOS por bucket (seq/domínio), sem troca por token
def perfis_contexto(sens_por_contexto,alvo=3.55):
    return {ctx:orcamento_global(s,alvo) for ctx,s in sens_por_contexto.items()}

# 3) Residual baixa classificação R~=U@V, bytes contados (fp16 fatores)
def bytes_residual(out,inn,rank): return rank*(out+inn)*2
def residual_vs_int8(out,inn,rank):
    b4=bytes_componente(out,inn,4,128); b8=bytes_componente(out,inn,8,128)
    br=b4+bytes_residual(out,inn,rank)
    return {"int4":b4,"int4+residual":br,"int8":b8,"residual_mais_barato_que_int8":br<b8}
def aplicar_residual(W,Wq,rank):
    import numpy as np
    R=(W-Wq).astype("float64"); U,S,Vt=np.linalg.svd(R,full_matrices=False)
    approx=(U[:,:rank]*S[:rank])@Vt[:rank]
    return {"erro_int4":float(np.linalg.norm(R)),"erro_com_residual":float(np.linalg.norm(R-approx))}

# 4) Formato hierárquico: header por bloco contado no orçamento
HEADER_BLOCO=64  # magic+precisão+escalas ptr+sensibilidade+hash sha256 trunc+flags
def bytes_formato(n_blocos): return n_blocos*HEADER_BLOCO
def bloco_hash(dados:bytes): return hashlib.sha256(dados).hexdigest()

# 5) Cache desquantização LRU sob orçamento de memória (simulação honesta)
def simular_cache(acessos,tamanho_bloco,orcamento):
    cap=max(1,orcamento//tamanho_bloco); cache=[]; hits=0
    for a in acessos:
        if a in cache: hits+=1; cache.remove(a); cache.append(a)
        else:
            cache.append(a)
            if len(cache)>cap: cache.pop(0)
    return {"capacidade_blocos":cap,"hit_rate":hits/max(1,len(acessos)),
            "aviso":"modelo denso reutiliza quase tudo: cache só vale se hit_rate alto sem duplicar memória"}

# 6) Autotuning hardware: detecta e escolhe estratégia, sem presumir GPU
def autotuning():
    cpu=platform.processor() or platform.machine()
    flags=""
    try: flags=open("/proc/cpuinfo").read().lower()
    except Exception: pass
    simd=[f for f in ("avx512","avx2","avx","neon","sve") if f in flags]
    ram_gb=round(os.sysconf("SC_PAGE_SIZE")*os.sysconf("SC_PHYS_PAGES")/1e9,1)
    return {"cpu":cpu,"simd":simd,"ram_gb":ram_gb,"nucleos":os.cpu_count(),
            "estrategia":"kernel CPU SIMD + dequant em blocos" if simd else "kernel CPU escalar, blocos menores",
            "gpu_obrigatoria":False}
