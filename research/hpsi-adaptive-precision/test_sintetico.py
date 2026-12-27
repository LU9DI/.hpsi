
import json, controlador as C, experimentos as E
# sensibilidade sintética: down bordas muito sensível, gate/up forte
sens={(l,p):(10.0 if p=="down_proj" and (l<8 or l>=40) else 3.0 if p in("v_proj","o_proj") else 1.0)
      for l in range(48) for p in C.PROJS}
aloc,conta=C.controlar(sens)
assert conta["compressao_total"]>=3.55 and conta["gate_up_min_bits"]>=4
assert all(aloc[(l,"gate_proj")][0]>=4 and aloc[(l,"up_proj")][0]>=4 for l in range(48))
protegidos=sum(1 for v in aloc.values() if v!=(4,128))
orc=C.orcamento_erro({(0,"down_proj"):10.0,(0,"gate_proj"):1.0})
assert orc[(0,"down_proj")]<orc[(0,"gate_proj")]  # sensível = tolerância menor
assert E.veredito_fatia(33.55)=="MORTO" and E.veredito_subconjunto(33.55,71.61)=="MORTO"
perfis={n:C.perfil(n,sens)["conta"]["compressao_total"] for n in C.PERFIS}
assert perfis["compact"]>=3.55 and perfis["balanced"]>=3.55
print(json.dumps({"PASS":True,"balanced_x":round(conta["compressao_total"],4),
  "protegidos":protegidos,"perfis_x":{k:round(v,4) for k,v in perfis.items()}},indent=1))
