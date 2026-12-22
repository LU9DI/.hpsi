#!/usr/bin/env python3
"""Medição CPU proxy do kernel direto OWQ0,5+RVQ hier4 (dense=0).

O QUE É: artefato SINTÉTICO (índices/codebooks/escalas aleatórios,
shapes reais de 1 camada Qwen2.5-14B) residente em RAM nesta máquina;
tempo de matvec decode (batch=1) das 7 projeções via kernel C/OpenMP
(+ referência numpy 1 rep), extrapolado p/ 48 camadas + lm_head
(medido em subconjunto de linhas e escalado). Tempo inclui RHT da
ativação, construção da LUT e termo saliente exato; exclui geração do
artefato e prepare().

O QUE NÃO É (honesto): não é o 14B real, não é o PC de Lucas, não
mede atenção/RoPE/norms/KV-cache/amostragem nem lookup do embed
(1 linha/token, desprezível) — tok/s simulado é TETO das projeções
nesta CPU, com a mesma camada repetida (cache/RAM quentes; o modelo
real faz streaming de ~7,37 GB/token de RAM, banda pode ser menor).
Não aprova PPL, gate nem FINAL_GO. Sem GPU, sem custo, sem merge.

Uso: python3 bench_kernel.py [--reps 7] [--out resultado_kernel_cpu.json]
"""
import argparse, json, os, platform, subprocess, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import smoke_codebook as sc
import gate_owq as g
import kernel_direto as kd


def synthetic_artifact(rows, cols, seed, frac=0.005):
    """Artefato aleatório no formato exato do gate (tempo do kernel só
    depende de shape/bytes, não dos valores)."""
    rng = np.random.default_rng(seed)
    vpr, blocks = cols // 8, cols // 32
    k = max(1, int(round(frac * cols)))
    nib = rng.integers(0, 15, (rows, blocks), dtype=np.uint8)
    return {
        "indices": np.frombuffer(
            rng.bytes(4 * rows * vpr), np.uint8).reshape(4, rows * vpr).copy(),
        "row_rms_fp16": (np.abs(rng.standard_normal(rows)) * 0.02
                         ).astype(np.float16),
        "razao_hier4_nibbles": (nib[:, 0::2] | (nib[:, 1::2] << 4)
                                ).astype(np.uint8),
        "codebooks_fp16": (rng.standard_normal((4, 256, 8)) * 0.5
                           ).astype(np.float16),
        "sal_ids": np.sort(rng.choice(cols, k, replace=False)
                           ).astype(np.uint16),
        "sal_vals_bf16": g._bf16_bytes(
            (rng.standard_normal((rows, k)) * 0.02).astype(np.float32)),
        "shape": np.array([rows, cols], np.int64), "mode": "residual",
    }


def artifact_bytes_shape(rows, cols, frac=0.005):
    k = max(1, int(round(frac * cols)))
    return int(4 * rows * cols // 8 + rows * 2 + rows * (cols // 32) // 2
               + 4 * 256 * 8 * 2 + k * 2 + rows * k * 2 + 16)


def cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "desconhecido"


def time_layer(preps, xs, backend, threads, reps):
    """reps da camada inteira; devolve (mediana_s, {proj: mediana_s})."""
    def run_once():
        per = {}
        t0 = time.perf_counter()
        for name, prep in preps.items():
            tp = time.perf_counter()
            if backend == "c":
                kd.matvec_c(prep, xs[name], threads=threads)
            elif backend == "c_cb":
                kd.matvec_c_cb(prep, xs[name], threads=threads)
            else:
                kd.matvec_numpy(prep, xs[name])
            per[name] = time.perf_counter() - tp
        return time.perf_counter() - t0, per
    run_once()  # warmup (cache, threads, LUT)
    totals, pers = [], {n: [] for n in preps}
    for _ in range(reps):
        tot, per = run_once()
        totals.append(tot)
        for n, v in per.items():
            pers[n].append(v)
    return (float(np.median(totals)),
            {n: float(np.median(v)) for n, v in pers.items()},
            float(min(totals)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--lm-head-rows", type=int, default=16384,
                    help="linhas medidas do lm_head (escala p/ 151936)")
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "resultado_kernel_cpu.json"))
    args = ap.parse_args(argv)
    t_start = time.time()
    kd.build_c()  # compila 1x; fora da medição

    preps, xs = {}, {}
    for i, (name, (rows, cols)) in enumerate(g.SHAPES_14B.items()):
        art = synthetic_artifact(rows, cols, seed=100 + i)
        preps[name] = kd.prepare(art, sc.signs_for(f"bench.{name}", cols))
        del art  # só o runtime do kernel fica residente
        xs[name] = np.random.default_rng(i).standard_normal(cols
                                                            ).astype(np.float32)
    layer_bytes = sum(p["artifact_bytes"] for p in preps.values())
    layer_runtime = sum(p["runtime_bytes"] for p in preps.values())

    # VM compartilhada: cpu_count pode exceder a quota de CPU e
    # multithread pode não escalar — mede configurações e reporta todas
    configs, configs_min = {}, {}
    per_proj_by_threads = {}
    for th in sorted({1, 2, args.threads}):
        t, per, tmin = time_layer(preps, xs, "c", th, args.reps)
        configs[f"c_lut_{th}thread"] = t
        configs_min[f"c_lut_{th}thread"] = tmin
        per_proj_by_threads[th] = per
    best_threads = min(per_proj_by_threads,
                       key=lambda th: configs[f"c_lut_{th}thread"])
    t_layer = configs[f"c_lut_{best_threads}thread"]
    per_proj = per_proj_by_threads[best_threads]
    t_layer_1t = configs["c_lut_1thread"]
    configs["c_codebook_dot_1thread"], _, \
        configs_min["c_codebook_dot_1thread"] = time_layer(
            preps, xs, "c_cb", 1, max(3, args.reps // 2))
    t_layer_np, _, configs_min["numpy_referencia"] = time_layer(
        preps, xs, "numpy", 0, 1)
    configs["numpy_referencia"] = t_layer_np

    # lm_head: subconjunto de linhas medido, escalado linearmente
    lm_rows, lm_cols = g.EMBED_SHAPE
    sub = min(args.lm_head_rows, lm_rows)
    art = synthetic_artifact(sub, lm_cols, seed=999)
    prep_lm = kd.prepare(art, sc.signs_for("bench.lm_head", lm_cols))
    del art
    x_lm = np.random.default_rng(0).standard_normal(lm_cols).astype(np.float32)
    kd.matvec_c(prep_lm, x_lm, threads=best_threads)
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        kd.matvec_c(prep_lm, x_lm, threads=best_threads)
        ts.append(time.perf_counter() - t0)
    t_lm_sub = float(np.median(ts))
    t_lm = t_lm_sub * lm_rows / sub
    del prep_lm

    acc = g.accounting_owq()
    bytes_read_token = (g.LAYERS_14B * layer_bytes
                        + artifact_bytes_shape(lm_rows, lm_cols))
    proj_rows = {}
    for name, (rows, cols) in g.SHAPES_14B.items():
        proj_rows[name] = {
            "shape": [rows, cols],
            "artefato_bytes": preps[name]["artifact_bytes"],
            "runtime_bytes": preps[name]["runtime_bytes"],
            "lut_bytes_transitoria": preps[name]["lut_bytes"],
            "ms_por_token_mediana": round(per_proj[name] * 1e3, 3),
            "gb_s_efetivo": round(preps[name]["artifact_bytes"]
                                  / per_proj[name] / 1e9, 2),
        }

    def extrapolate(t_lay, t_head):
        t_tok = g.LAYERS_14B * t_lay + t_head
        return {"s_por_token_simulado": round(t_tok, 4),
                "tok_s_simulado": round(1.0 / t_tok, 4)}

    result = {
        "scope": "KERNEL_DIRETO_OWQ05_RVQ_HIER4_CPU_PROXY_SIMULADO_"
                 "NAO_APROVA_PPL_GATE_NEM_FINAL_GO",
        "final_go": False, "dense_weight_bytes": 0,
        "metodo": "matvec direto do artefato (LUT RVQ + escalas hier4 "
                  "empacotadas + salientes BF16 exatas), batch=1 decode",
        "maquina": {"cpu": cpu_model(), "cpu_count": os.cpu_count(),
                    "threads_melhor_config": best_threads,
                    "numpy": np.__version__,
                    "python": platform.python_version(),
                    "nota": "VM compartilhada desta sessão (cpu_count pode "
                            "exceder a quota de CPU), NÃO o PC de Lucas"},
        "accounting_14b": {"bpw": acc["bpw"],
                           "compressao_vs_bf16": acc["compressao_vs_bf16"],
                           "artifact_bytes_total": acc["artifact_bytes"],
                           "bytes_lidos_por_token_aprox": bytes_read_token,
                           "nota_bytes": "48 camadas + lm_head; embed é "
                                         "lookup de 1 linha (fora); "
                                         "norms/signs desprezíveis fora"},
        "camada_sintetica_residente": {
            "artefato_bytes": layer_bytes, "runtime_bytes": layer_runtime,
            "projecoes_melhor_config": proj_rows,
            "ms_camada_por_config_mediana": {
                k: round(v * 1e3, 2) for k, v in configs.items()},
            "ms_camada_por_config_minimo": {
                k: round(v * 1e3, 2) for k, v in configs_min.items()},
            "nota_variancia": "VM compartilhada c/ quota de CPU: "
                              "medianas variam entre corridas e soma "
                              "das medianas por projeção pode diferir "
                              "da mediana da camada; extrapolação usa "
                              "a mediana da camada inteira",
            "melhor_config": f"c_lut_{best_threads}thread",
            "gb_s_efetivo_camada_melhor": round(layer_bytes / t_layer
                                                / 1e9, 2),
            "reps": args.reps},
        "lm_head": {"shape": [lm_rows, lm_cols], "linhas_medidas": sub,
                    "ms_subconjunto_mediana": round(t_lm_sub * 1e3, 2),
                    "ms_escalado_estimado": round(t_lm * 1e3, 2),
                    "nota": "escala linear por linhas; LUT amortiza "
                            "melhor no lm_head inteiro (estimativa "
                            "conservadora)"},
        "extrapolacao_14b_projecoes_apenas": {
            "formula": "48 x camada + lm_head escalado; sem atenção/"
                       "norms/KV/amostragem/embed",
            "c_lut_melhor_config": extrapolate(t_layer, t_lm),
            "c_1thread": {**extrapolate(t_layer_1t,
                                        t_lm * t_layer_1t / t_layer),
                          "nota": "lm_head 1-thread estimado pela razão "
                                  "da camada, não medido"},
            "numpy_referencia": extrapolate(t_layer_np,
                                            t_lm * t_layer_np / t_layer),
        },
        "ressalvas": [
            "artefato sintético shapes reais: tempo depende de shape/"
            "bytes, não dos valores; nenhum peso real foi lido",
            "mesma camada repetida residente: cache/RAM quentes; modelo "
            "real faz streaming de ~7,37 GB/token — banda real pode "
            "ser menor e tok/s real menor",
            "tok/s simulado = teto das projeções nesta CPU/VM; atenção, "
            "norms, KV-cache e amostragem ficam fora e só reduzem",
            "kernel C escalar gather + OpenMP, sem SIMD de gather/"
            "prefetch manual: kernel otimizado pode ser mais rápido; "
            "numpy é referência, não o kernel alvo",
            "batch=1 (decode); prefill/batch maior não medido nem "
            "inferível daqui (loop de tokens)",
            "não mede PPL/qualidade: gate continua dependendo da "
            "corrida real (GPU gratuita) do pacote gate-owq",
        ],
        "tempo_total_bench_s": round(time.time() - t_start, 1),
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print(json.dumps({
        "ms_camada_por_config": result["camada_sintetica_residente"]
        ["ms_camada_por_config_mediana"],
        "melhor_config": result["camada_sintetica_residente"]
        ["melhor_config"],
        "gb_s_camada_melhor": result["camada_sintetica_residente"]
        ["gb_s_efetivo_camada_melhor"],
        "tok_s_simulado_c": result["extrapolacao_14b_projecoes_apenas"]
        ["c_lut_melhor_config"]["tok_s_simulado"],
        "tok_s_simulado_1t": result["extrapolacao_14b_projecoes_apenas"]
        ["c_1thread"]["tok_s_simulado"],
        "dense_weight_bytes": 0, "final_go": False, "out": args.out},
        indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
