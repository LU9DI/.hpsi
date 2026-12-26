
"""HPSI Adaptive Precision: analisador de sensibilidade + controlador.
Orçamento de erro e de bytes; gate/up piso int4 (fortes intactos);
nenhuma alocação abaixo de 3.55x de desenho é aprovada para rodar."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home()/"workspace/hpsi-ataque-fracos"))
from contabilidade import contabilidade, cenarios, LAYERS, SHAPES, bytes_componente, BYTES_FP16

PROJS=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
# escada de precisão por componente (bits,grupo); BF16 só norms/patch
ESCADA=[(4,128),(4,64),(5,128),(6,128),(8,128)]
def base(): return {(l,p):(4,128) for l in range(LAYERS) for p in PROJS}
def ranking(sens):
    """sens: {(camada,proj): dano_medido} -> ordenado desc, só medido."""
    return sorted(sens.items(), key=lambda kv:-kv[1])
def orcamento_erro(sens, total=1.0):
    """Distribui orçamento de erro proporcional ao inverso da sensibilidade:
    região sensível recebe tolerância menor."""
    inv={k:1.0/max(v,1e-12) for k,v in sens.items()}; s=sum(inv.values())
    return {k:total*v/s for k,v in inv.items()}
def controlar(sens, alvo=3.55, embed=(4,128), lm_head=(4,128)):
    aloc=base(); atual={k:0 for k in aloc}
    teto=int(BYTES_FP16/alvo); total=contabilidade(aloc,embed=embed,lm_head=lm_head,act_order=True)["bytes_quant_total"]
    while True:
        melhor=None
        for (l,proj),dano in sens.items():
            i=atual[(l,proj)]
            if i>=len(ESCADA)-1: continue
            out,inn=SHAPES[proj]
            custo=bytes_componente(out,inn,*ESCADA[i+1])-bytes_componente(out,inn,*ESCADA[i])
            if total+custo>teto: continue
            score=dano/max(custo,1)
            if melhor is None or score>melhor[0]: melhor=(score,l,proj,custo)
        if melhor is None: break
        _,l,proj,custo=melhor; atual[(l,proj)]+=1; aloc[(l,proj)]=ESCADA[atual[(l,proj)]]; total+=custo
    conta=contabilidade(aloc,embed=embed,lm_head=lm_head,act_order=True)
    assert conta["gate_up_min_bits"]>=4 and conta["compressao_total"]>=alvo
    return aloc,conta
PERFIS={
  "compact":  {"descricao":"máxima compressão, método puro","cenario":"S0_CAL","gate_candidato":True},
  "balanced": {"descricao":"controlador por sensibilidade medida","cenario":"CONTROLADOR","gate_candidato":True},
  "accuracy": {"descricao":"proteção máxima dentro do alvo 3.55x; fora dele não é candidato ao gate","cenario":"CONTROLADOR_ALVO_3.50","gate_candidato":False},
}
def perfil(nome,sens=None):
    p=dict(PERFIS[nome])
    if nome=="compact":
        c=cenarios()["S0_CAL"]; p["conta"]=contabilidade(c["aloc"],embed=c["embed"],lm_head=c["lm_head"],act_order=True)
    elif sens:
        alvo=3.55 if nome=="balanced" else 3.50
        _,p["conta"]=controlar(sens,alvo=alvo)
    return p
