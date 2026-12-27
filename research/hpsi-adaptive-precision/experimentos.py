
"""5 etapas o mantenedor, com kill criteria pré-registrados. Triagem só mata."""
ETAPAS=[
 {"n":1,"nome":"verificar_medicao","acao":"paridade kernel/logits, tokenizer/BOS/janelas/stride/NLL","kill":"divergência não explicada aborta antes de PPL"},
 {"n":2,"nome":"sensibilidade","acao":"patching fp16 por grupo + proxy por camada/projeção, ranking","kill":"sem ranking medido, controlador não aloca"},
 {"n":3,"nome":"quantizacao_controlada","acao":"cal 128/256/512, grupo 128/64/32, desc_act, sym, damp .01/.05/.10, 1 variável","kill":"fatia L0 ΔPPL>+2% mata braço"},
 {"n":4,"nome":"precisao_hibrida","acao":"controlador sobe só sensível medido, gate/up>=int4","kill":"<3.55x desenho não roda"},
 {"n":5,"nome":"gate_completo","acao":"4 janelas+pooled, compressão total, velocidade separada","kill":"qualquer janela/pooled>+5% ou <3.50x = FAIL"},
]
ORCAMENTO_KAGGLE_MIN={"fatia":60,"subconjunto":150,"completo":420,"pacote":600}
def veredito_fatia(dppl): return "MORTO" if dppl>2.0 else "VIVO_TRIAGEM"
def veredito_subconjunto(pooled,pior):
    if pooled>9 or pior>22: return "MORTO"
    return "COMPLETO_LIBERADO" if pooled<=5 and pior<=10 else "VIVO_LONGE_PROXIMO_CENARIO"
