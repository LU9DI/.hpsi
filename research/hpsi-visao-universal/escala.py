"""Estimador de escala HPSI: armazenamento e memória prevista.
Só aritmética de planejamento — não é evidência de suporte."""
def storage_gb(params_b, bpw): return params_b*1e9*bpw/8/1e9
def kv_gb(layers, kv_heads, head_dim, ctx, bytes_per=2):
    return 2*layers*kv_heads*head_dim*ctx*bytes_per/1e9
def previsao(params_b, bpw, ram_gb, kv=0.0, buffers_gb=1.0):
    pesos=storage_gb(params_b,bpw); total=pesos+kv+buffers_gb
    return {"pesos_gb":round(pesos,2),"kv_gb":round(kv,2),
            "total_residente_gb":round(total,2),
            "cabe_ram": total<=ram_gb,
            "modo": "residente" if total<=ram_gb else "blocos_sob_demanda/streaming (velocidade a medir)"}
if __name__=="__main__":
    import json
    out={}
    for p in (14,32,70,120,1200):
        out[f"{p}B"]={f"bpw{b}":round(storage_gb(p,b),1) for b in (16,8,4.57,4.25,4.0)}
    out["kv_qwen14b_ctx8192_gb"]=round(kv_gb(48,8,128,8192),2)
    out["previsao_70b_ram32"]=previsao(70,4.57,32,kv=2.0)
    out["previsao_1200b_ram64"]=previsao(1200,4.57,64,kv=8.0)
    print(json.dumps(out,indent=1)); open("resultado_escala.json","w").write(json.dumps(out,indent=1))
