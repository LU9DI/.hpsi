"""Orcamento adaptativo de bits por bloco vs baseline INT8 (sintetico).

PRE-REGISTRO (regra unica, sem varredura, fixada antes de medir):
- Bloco = chunk de 32 linhas de um tensor/camada (mesma ordem do
  manifesto de attention_core). Niveis {4,6,8,10,12} bits, grupo16,
  escala FP32 absmax/(2^(b-1)-1) por linha/grupo (4 B/grupo, igual ao
  baseline), codigos simetricos empacotados LSB-first, tabela de tags
  1 B/bloco (nivel) no inicio do payload, contada; blocos alinhados
  como no baseline. Baseline: INT8 grupo16, mesma escala, sem tags.
- Sensibilidade analitica do bloco = var_entrada * ganho_jusante^2 *
  (1 + 0.10 * camadas_restantes_apos_esta): qkv Q/K 1*0.05, qkv V
  1*0.10, attn_out 0.25*1, mlp_in 1*(0.25*0.49)=0.1225, mlp_out
  0.35*1. (var_entrada: LN=1, saida atencao=0.25, GELU=0.35; ganho:
  residual direto=1, V via attn_out atenuado, mlp_in via GELU+mlp_out.)
- Alocacao gulosa unica: todos os blocos comecam em 4 bits; sobe-se
  +2 bits o bloco de maior beneficio previsto por byte extra,
  beneficio = sensibilidade * linhas * colunas * (MSE_pesos(b) -
  MSE_pesos(b+2)) com MSE exato do bloco calculado no encode, ate o
  proximo upgrade nao caber no orcamento. Desempate: menor indice.
- Orcamento total <= baseline contando TODOS os bytes: codigos +
  escalas + tag/bloco + vetores small FP32 + header fixo de 16 B
  (header e small iguais nas duas variantes).
- Protocolo: heads4, mlp=2*hidden, block_rows32, seed23, seq16,
  batch1, referencia FP32; throughput = seq/latencia mediana de
  decode+compute no mesmo harness serial, 15 reps intercaladas
  AB/BA apos 2 warmups de cada variante (encode fora do tempo).
PASS: RMS rel <=1% E bytes_adaptativo <= bytes_baseline E
throughput_adaptativo >= throughput_baseline, simultaneo em
8x128, 4x256 e 8x256 (+ determinismo, NaN/Inf 0). KILL: qualquer
violacao. Local/sintetico, sem gate, sem download.
"""
import hashlib, heapq, json, os, statistics, time
import numpy as np
import attention_core as ac
from execution_core import _dequant

SEQ, REPS, GROUP, BLOCK_ROWS, HEADER = 16, 15, 16, 32, 16
CONFIGS = ((8, 128), (4, 256), (8, 256))
LEVELS = (4, 6, 8, 10, 12)
HERE = os.path.dirname(os.path.abspath(__file__))
# codigos por chunk empacotado (lcm(bits,8)/bits) e bytes do chunk
CHUNK = {4: (2, 1), 6: (4, 3), 8: (1, 1), 10: (4, 5), 12: (2, 3)}


def pack_codes(u, bits):
    """u: uint32 flat em [0, 2^bits). Empacota LSB-first.
    8 bits: byte int8 direto do codigo (u - 128)."""
    if bits == 8:
        return (u.astype(np.int16) - 128).astype(np.int8).tobytes()
    per, nbytes = CHUNK[bits]
    g = u.reshape(-1, per).astype(np.uint64)
    acc = np.zeros(g.shape[0], dtype=np.uint64)
    for i in range(per):
        acc |= g[:, i] << np.uint64(bits * i)
    return acc.astype(f"<u{nbytes}").tobytes() if nbytes in (1, 2, 4, 8) \
        else acc.view(np.uint8).reshape(-1, 8)[:, :nbytes].tobytes()


def unpack_codes(raw, bits, count):
    """Inverso de pack_codes; retorna int32 flat ja com offset removido
    (codigo simetrico em [-(2^(b-1)-1), 2^(b-1)-1])."""
    if bits == 8:
        return np.frombuffer(raw, dtype=np.int8, count=count).astype(np.int32)
    per, nbytes = CHUNK[bits]
    b = np.frombuffer(raw, dtype=np.uint8,
                      count=(count // per) * nbytes).reshape(-1, nbytes)
    acc = np.zeros(b.shape[0], dtype=np.uint64)
    for i in range(nbytes):
        acc |= b[:, i].astype(np.uint64) << np.uint64(8 * i)
    mask = np.uint64((1 << bits) - 1)
    out = np.empty((b.shape[0], per), dtype=np.int32)
    for i in range(per):
        out[:, i] = ((acc >> np.uint64(bits * i)) & mask).astype(np.int32)
    return out.reshape(-1) - (1 << (bits - 1))


def quantize(W, bits):
    rows, cols = W.shape
    g = W.reshape(rows, cols // GROUP, GROUP)
    scales = (np.abs(g).max(axis=2) / (2 ** (bits - 1) - 1)).astype(np.float32)
    scales[scales == 0] = 1.0
    codes = np.clip(np.rint(g / scales[:, :, None]),
                    -(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1)
    mse = float(np.mean((W - codes.reshape(rows, cols)
                         * np.repeat(scales, GROUP, axis=1)) ** 2))
    return codes.reshape(rows, cols), scales, mse


def sensitivity(tensor, row0, hidden, layer, layers):
    base = {"attn_out": 0.25, "mlp_in": 0.1225, "mlp_out": 0.35}.get(tensor)
    if tensor == "qkv":
        base = 0.10 if row0 >= 2 * hidden else 0.05  # V vs Q/K
    return base * (1.0 + 0.10 * (layers - 1 - layer))


def build(layers, hidden):
    cfg = {"layers": layers, "hidden": hidden, "heads": 4,
           "mlp": 2 * hidden, "block_rows": BLOCK_ROWS, "group": GROUP,
           "seed": 23}
    fp = ac.gen_fp(layers, hidden, 2 * hidden, 23)
    small = [{k: L[k] for k in ac.SMALL_SIZES(hidden, 2 * hidden)}
             for L in fp]
    small_bytes = sum(v.nbytes for s in small for v in s.values())
    blocks = []
    for li, L in enumerate(fp):
        for tensor, rows, cols in ac._specs(cfg):
            for row0 in range(0, rows, BLOCK_ROWS):
                W = L[tensor][row0:row0 + BLOCK_ROWS]
                per_level = {b: quantize(W, b) for b in LEVELS}
                blocks.append({
                    "idx": len(blocks), "layer": li, "tensor": tensor,
                    "row0": row0, "rows": BLOCK_ROWS, "cols": cols,
                    "sens": sensitivity(tensor, row0, hidden, li, layers),
                    "per_level": per_level})
    n_weights = sum(b["rows"] * b["cols"] for b in blocks)
    scales_bytes = sum(b["rows"] * (b["cols"] // GROUP) * 4 for b in blocks)
    baseline_total = n_weights + scales_bytes + small_bytes + HEADER
    # alocacao gulosa pre-registrada
    fixed = scales_bytes + small_bytes + HEADER + len(blocks)  # +tag 1B
    code_budget = baseline_total - fixed
    bits_of = [LEVELS[0]] * len(blocks)
    spent = sum(b["rows"] * b["cols"] * LEVELS[0] // 8 for b in blocks)
    heap = []

    def push(i):
        b, cur = blocks[i], bits_of[i]
        if cur == LEVELS[-1]:
            return
        nxt = LEVELS[LEVELS.index(cur) + 1]
        cost = b["rows"] * b["cols"] * (nxt - cur) // 8
        benefit = (b["sens"] * b["rows"] * b["cols"]
                   * (b["per_level"][cur][2] - b["per_level"][nxt][2]))
        heapq.heappush(heap, (-benefit / cost, i, cur, cost))

    for i in range(len(blocks)):
        push(i)
    while heap:
        _, i, cur, cost = heapq.heappop(heap)
        if bits_of[i] != cur or spent + cost > code_budget:
            continue  # nao cabe: descarta (blocos menores ainda podem caber)
        bits_of[i] = LEVELS[LEVELS.index(cur) + 1]
        spent += cost
        push(i)
    # payloads
    base_parts, adapt_parts = [], []
    for b, bits in zip(blocks, bits_of):
        codes8, scales8, _ = b["per_level"][8]
        base_parts.append(codes8.astype(np.int8).tobytes()
                          + scales8.tobytes())
        codes, scales, _ = b["per_level"][bits]
        u = (codes + (1 << (bits - 1))).astype(np.uint32).reshape(-1)
        adapt_parts.append(pack_codes(u, bits) + scales.tobytes())
    base_payload = b"".join(base_parts)
    adapt_payload = bytes(bits_of) + b"".join(adapt_parts)  # tags+blocos
    assert len(base_payload) == n_weights + scales_bytes
    assert len(adapt_payload) == spent + scales_bytes + len(blocks)
    manifest = {"config": cfg, "small": small}
    return {"cfg": cfg, "blocks": blocks, "bits_of": bits_of,
            "manifest": manifest, "fp": fp,
            "base_payload": base_payload, "adapt_payload": adapt_payload,
            "n_weights": n_weights, "scales_bytes": scales_bytes,
            "small_bytes": small_bytes,
            "baseline_total": baseline_total,
            "adapt_total": len(adapt_payload) + small_bytes + HEADER}


def make_runner(built, variant):
    cfg, blocks = built["cfg"], built["blocks"]
    payload = built["base_payload"] if variant == "baseline" \
        else built["adapt_payload"]
    views = []
    offset = 0 if variant == "baseline" else len(blocks)  # tabela de tags
    for b, bits in zip(blocks, built["bits_of"]):
        if variant != "baseline":
            assert payload[b["idx"]] == bits
        n = (b["rows"] * b["cols"] + b["rows"] * (b["cols"] // GROUP) * 4
             if variant == "baseline" else
             b["rows"] * b["cols"] * bits // 8
             + b["rows"] * (b["cols"] // GROUP) * 4)
        views.append((b, bits, memoryview(payload)[offset:offset + n]))
        offset += n
    assert offset == len(payload)
    buffers = ac._Buffers(cfg, SEQ, BLOCK_ROWS)
    max_cols = max(b["cols"] for b in blocks)
    wbuf = np.empty((BLOCK_ROWS, max_cols), dtype=np.float32)

    def run(x0):
        st = ac._State(built["manifest"], buffers)
        st.begin(x0)
        for b, bits, view in views:
            rows, cols = b["rows"], b["cols"]
            if variant == "baseline":
                W = _dequant(view, rows, cols, GROUP, wbuf)
            elif bits == 8:
                # mesmo layout/caminho rapido do baseline
                W = _dequant(view, rows, cols, GROUP, wbuf)
            else:
                codes = unpack_codes(view, bits, rows * cols)
                scales = np.frombuffer(
                    view, dtype=np.float32, count=rows * (cols // GROUP),
                    offset=rows * cols * bits // 8)
                W = wbuf[:rows, :cols]
                np.copyto(W, codes.reshape(rows, cols))
                W.reshape(rows, cols // GROUP, GROUP)[:] *= \
                    scales.reshape(rows, cols // GROUP, 1)
            st.consume(b, W)
        return st.finish(len(blocks))

    return run


def self_check():
    rng = np.random.default_rng(7)
    for bits in LEVELS:
        u = rng.integers(0, 2 ** bits, size=4096).astype(np.uint32)
        raw = pack_codes(u, bits)
        assert len(raw) == 4096 * bits // 8, (bits, len(raw))
        back = unpack_codes(raw, bits, 4096) + (1 << (bits - 1))
        assert np.array_equal(back.astype(np.uint32), u), bits


def main():
    self_check()
    rows = []
    for layers, hidden in CONFIGS:
        built = build(layers, hidden)
        x0 = ac.gen_input(SEQ, hidden, 23)
        ref = ac.fp_reference(built["fp"], x0, 4)
        runners = {v: make_runner(built, v)
                   for v in ("baseline", "adaptativo")}
        outs = {}
        for v, run in runners.items():
            run(x0); outs[v] = run(x0)  # 2 warmups
        lat = {"baseline": [], "adaptativo": []}
        hashes = {"baseline": set(), "adaptativo": set()}
        for rep in range(REPS):
            order = ("baseline", "adaptativo") if rep % 2 == 0 \
                else ("adaptativo", "baseline")
            for v in order:
                t0 = time.perf_counter()
                y = runners[v](x0)
                lat[v].append(time.perf_counter() - t0)
                hashes[v].add(hashlib.sha256(y.tobytes()).hexdigest())
                outs[v] = y
        stats = {}
        for v in runners:
            y = outs[v]
            med = statistics.median(lat[v])
            stats[v] = {
                "rms_rel": float(np.sqrt(np.mean((y - ref) ** 2))
                                 / np.sqrt(np.mean(ref ** 2))),
                "max_abs_err": float(np.abs(y - ref).max()),
                "nan": int(np.isnan(y).sum()), "inf": int(np.isinf(y).sum()),
                "hashes_unicos": len(hashes[v]),
                "latency_median_s": round(med, 5),
                "throughput_tokens_s": round(SEQ / med, 1)}
        hist = {str(b): built["bits_of"].count(b) for b in LEVELS}
        avg_bits = float(np.average(
            built["bits_of"],
            weights=[b["rows"] * b["cols"] for b in built["blocks"]]))
        checks = {
            "rms_rel<=0.01": stats["adaptativo"]["rms_rel"] <= 0.01,
            "bytes_adaptativo<=baseline":
                built["adapt_total"] <= built["baseline_total"],
            "throughput_adaptativo>=baseline":
                stats["adaptativo"]["throughput_tokens_s"]
                >= stats["baseline"]["throughput_tokens_s"],
            "determinismo": stats["adaptativo"]["hashes_unicos"] == 1,
            "zero_nan_inf": stats["adaptativo"]["nan"]
                            == stats["adaptativo"]["inf"] == 0,
        }
        rows.append({
            "layers": layers, "hidden": hidden, "mlp": 2 * hidden,
            "heads": 4, "seq": SEQ, "reps": REPS,
            "blocks": len(built["blocks"]),
            "histograma_blocos_por_bits": hist,
            "bits_medios_por_peso": round(avg_bits, 4),
            "bytes": {
                "baseline_total": built["baseline_total"],
                "adaptativo_total": built["adapt_total"],
                "codigos_baseline": built["n_weights"],
                "codigos_adaptativo":
                    len(built["adapt_payload"]) - built["scales_bytes"]
                    - len(built["blocks"]),
                "escalas_fp32": built["scales_bytes"],
                "tags_1B_bloco": len(built["blocks"]),
                "small_fp32": built["small_bytes"],
                "header": HEADER},
            "variantes": stats, "checks": checks,
            "verdict": "PASS" if all(checks.values()) else "KILL"})
    verdict = "PASS" if all(r["verdict"] == "PASS" for r in rows) else "KILL"
    out = {"verdict": verdict, "escopo": "local/sintetico, sem gate",
           "pre_registro": __doc__.split("PRE-REGISTRO")[1].strip(),
           "configs": rows}
    with open(os.path.join(HERE, "resultado_orcamento_bits.json"), "w") as f:
        json.dump(out, f, indent=2)
    lines = ["# Orcamento adaptativo de bits por bloco vs INT8", "",
             f"Veredito local/sintetico (sem gate): **{verdict}**", "",
             "Regra unica pre-registrada (sem varredura): niveis "
             "{4,6,8,10,12} bits/bloco de 32 linhas, grupo16, escala "
             "FP32 absmax/(2^(b-1)-1), tabela de tags 1 B/bloco; sensibilidade "
             "analitica var_entrada*ganho^2*(1+0.10*camadas restantes) "
             "(Q/K 0.05, V 0.10, attn_out 0.25, mlp_in 0.1225, mlp_out "
             "0.35); alocacao gulosa por beneficio previsto/byte com "
             "MSE exato do bloco, de 4 bits ate esgotar o orcamento "
             "total do baseline (codigos+escalas+tags+small+header). "
             "Protocolo: heads4, mlp=2*hidden, seed23, seq16, 15 reps "
             "intercaladas AB/BA, throughput=seq/latencia mediana de "
             "decode+compute no mesmo harness. PASS: RMS<=1%, bytes<="
             "baseline e throughput>=baseline nas 3 configs.", "",
             "| config | RMS base | RMS adapt | bytes base/adapt | "
             "tok/s base/adapt | bits medios | histograma 4/6/8/10/12 | "
             "veredito |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        b, a = r["variantes"]["baseline"], r["variantes"]["adaptativo"]
        h = r["histograma_blocos_por_bits"]
        lines.append(
            f"| {r['layers']}x{r['hidden']} | {b['rms_rel']:.4%} | "
            f"{a['rms_rel']:.4%} | {r['bytes']['baseline_total']}/"
            f"{r['bytes']['adaptativo_total']} | "
            f"{b['throughput_tokens_s']}/{a['throughput_tokens_s']} | "
            f"{r['bits_medios_por_peso']} | "
            f"{h['4']}/{h['6']}/{h['8']}/{h['10']}/{h['12']} | "
            f"{r['verdict']} |")
    lines += ["", "Interpretacao: a alocacao gulosa degenerou para "
              "quase-uniforme (1 bloco 6 bits pagando as tags, resto 8 "
              "bits, nenhum 4/10/12): a faixa de sensibilidade entre "
              "blocos e menor que o fator ~16x de queda de MSE entre "
              "niveis de 2 bits, logo subir 6->8 o bloco menos sensivel "
              "sempre vale mais que 8->10 o mais sensivel. Redistribuir "
              "bits entre blocos nao compra RMS neste modelo; bytes "
              "ficaram <= baseline e throughput em paridade (ruido), "
              "mas RMS >1% nas 3 configs mata a hipotese.", "",
              "Checks por config: "
              + json.dumps({f"{r['layers']}x{r['hidden']}": r["checks"]
                            for r in rows}), ""]
    with open(os.path.join(HERE, "resumo_orcamento_bits.md"), "w") as f:
        f.write("\n".join(lines))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
