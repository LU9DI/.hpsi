"""ESTIMATIVA (nao medido) de economia por alavanca.

Base conhecida (relato): run completo 4000-8100s, encode 2300-5500s.
Divisao do resto e PRESSUPOSTO rotulado, nao medicao:
  resto = download/load + calibracao + baseline + decode + eval + gen/index
Cenarios: baixo (4000/2300), medio (6000/4000), alto (8100/5500).
Pressupostos do resto (fracao do resto): eval_encodado_4j=0.15,
baseline_4j=0.15, calibracao=0.10, demais fixo=0.60.
Checkpoint parcial custa 2 seqs pior janela + apply parcial,
pressuposto 60s por checkpoint.
"""
SCEN = {"baixo": (4000, 2300), "medio": (6000, 4000), "alto": (8100, 5500)}
F_EVAL, F_BASE, F_CAL = 0.15, 0.15, 0.10
CKPT_COST = 60


def table():
    print(f"{'cenario':8} {'run':>6} {'enc':>6} | economias estimadas (s)")
    for name, (run, enc) in SCEN.items():
        rest = run - enc
        eval4, base4, cal = F_EVAL * rest, F_BASE * rest, F_CAL * rest
        # A: pior janela primeiro, reprova -> nao mede 3/4 do eval encodado
        a = 0.75 * eval4
        # A2: + parada dentro da janela apos 3/8 seqs (candidato tipo v17)
        a2 = eval4 * (1 - 3/32)
        # B: cache baseline+calibracao+tokens (nao economiza download/load)
        b = base4 + cal
        # C: abort no checkpoint 50% sensibilidade (candidato claro fora)
        c = 0.5 * enc + a2 + b - CKPT_COST  # inclui A2+B, evita dupla conta
        # D: sweep bits c/ encode incremental, reusa 70% tensores (pos-1a run)
        d = 0.70 * enc
        # Candidato perto do gate: nada aborta; custo = checkpoints - cache
        perto = run + 2 * CKPT_COST - b
        print(f"{name:8} {run:6} {enc:6} | A pior-1a={a:.0f} "
              f"A2 +intra-janela={a2:.0f} B cache={b:.0f} "
              f"C abort@50% total={c:.0f} ({c/run:.0%} do run) "
              f"D reuso70%={d:.0f} | perto-do-gate run~{perto:.0f} "
              f"({perto/run-1:+.0%})")


if __name__ == "__main__":
    table()
