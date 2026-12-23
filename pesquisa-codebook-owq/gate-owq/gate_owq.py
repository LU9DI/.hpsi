#!/usr/bin/env python3
"""HPSI gate OWQ 0,5% + RVQ hier4 (~4,211 bpw) — smoke 2 camadas e
corrida completa 14B (48 camadas + embed + lm_head) com PPL.

Candidato pre-declarado (proxy CPU 2026-12-22, resultado_qtip_owq_cpu.json):
OWQ 0,5% colunas salientes exatas BF16 sobre RVQ hier4 venceu hier4 puro
no cenario outlier (proxy 0,760x) sem piorar no neutro (0,991x), a
4,211 bpw <= teto 4,25. QTIP aprox. descartado (1,55-1,60x pior).
Proxy NAO aprova PPL nem FINAL_GO: este script mede o gate real
(compressao >= 3,50x E PPL <= +5% vs BF16, mesmo eval) e mesmo um
PASS aqui NAO liga FINAL_GO (decisao separada, fora deste script).

Dois modos OWQ comparados no smoke (mesmo bpw, mesmos indices mantidos):
- override: fiel ao proxy CPU — RVQ treinado em W inteiro, depois as
  colunas salientes sao sobrescritas exatas apos a RHT inversa.
- residual: RVQ treinado em W com colunas salientes zeradas, salientes
  somadas exatas por cima. Erro nas nao-salientes e so o erro de
  quantizar o residuo (salientes grandes nao inflam escala/codebook).
  NAO foi medido no proxy CPU; o smoke decide entre os dois por regra
  pre-declarada (menor proxy mediano nas 14 projecoes vence; empate
  dentro de 2% -> override, o medido no proxy).

Artefato real, nao simulacao ideal: cada matriz vira indices uint8
(4 estagios x dim-8), escalas hier4 empacotadas (RMS linha FP16 +
razao log2 4 bits/bloco-32), codebooks FP16, colunas salientes BF16 +
ids uint16. A reconstrucao usada em proxy/hidden/PPL e decode(artefato).
Sinais RHT sao derivados de seed+tag (contados no accounting mesmo
assim, conservador). --save-artifact grava 1 .npz por camada/matriz
(~7,8 GB no total) e permite conferir bytes em disco vs accounting.

Corrida completa: streaming camada a camada (nunca materializa o
modelo denso inteiro), calibracao sequencial (ativacoes propagam pelas
camadas ja quantizadas), PPL WikiText2 test vs baseline BF16 no mesmo
eval. Checkpoint/resume real (--resume-dir): apos cada camada (ou
bloco, --checkpoint-every) grava atomicamente artefatos .npz das
matrizes, hidden de calibracao+eval (float32 exato, ~500 MB no 14B),
estado do RNG, PPL baseline e manifesto com fingerprint da config e
hash dos ids; a sessao seguinte valida o fingerprint e continua da
proxima camada sem requantizar as prontas. --stop-after-layer K para
limpo apos o checkpoint da camada K (fatiar em sessoes curtas de GPU
gratuita); --max-hours idem. Resultado parcial tem
status=INCOMPLETO_CHECKPOINT e final_go=false; PPL so na sessao final.

Uso:
  python3 gate_owq.py --dry-run --out resultado_gate_dryrun.json
  python3 gate_owq.py --accounting-only
  python3 gate_owq.py --smoke --hf-model Qwen/Qwen2.5-14B \
      --calib-file tokens_wikitext2_train.npy --out resultado_gate_smoke.json
  python3 gate_owq.py --full --hf-model Qwen/Qwen2.5-14B \
      --calib-file tokens_wikitext2_train.npy \
      --eval-file tokens_wikitext2_test.npy --save-artifact artefato \
      --out resultado_gate_full.json
"""
import argparse, hashlib, json, math, os, sys, time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
import smoke_codebook as sc  # noqa: E402  (pai: pesquisa-codebook-owq/)

OWQ_FRAC = 0.005
TETO_BPW = 4.25
GATE_COMPRESSAO_MIN = 3.50
GATE_PPL_DELTA_MAX_PCT = 5.0
# shapes 14B: (rows, cols) por projecao; embed/lm_head (151936, 5120)
SHAPES_14B = {"q_proj": (5120, 5120), "k_proj": (1024, 5120),
              "v_proj": (1024, 5120), "o_proj": (5120, 5120),
              "gate_proj": (13824, 5120), "up_proj": (13824, 5120),
              "down_proj": (5120, 13824)}
EMBED_SHAPE = (151936, 5120)
LAYERS_14B = 48


# ------------------------------------------------------------- accounting
def accounting_owq(frac=OWQ_FRAC):
    """Conta exata itemizada do artefato 14B OWQ+RVQ hier4.
    Indices RVQ das colunas salientes sao MANTIDOS (vetor dim-8 mistura
    colunas no espaco rotacionado): bpw = hier4 + frac*16 + metadados.
    Inclui o que accounting_14b omitia: codebooks e RMS de linha do
    embed/lm_head e ids uint16 das colunas salientes."""
    base = sc.accounting_14b(scale_mode="hier4")
    mats = list(SHAPES_14B.values()) * LAYERS_14B + [EMBED_SHAPE] * 2
    sal_params = sum(r * int(round(frac * c)) for r, c in mats)
    sal_ids = sum(int(round(frac * c)) for _, c in mats)
    extra = {
        "salientes_bf16_bytes": sal_params * 2,
        "salientes_ids_uint16_bytes": sal_ids * 2,
        "codebooks_embed_lmhead_bytes": 2 * 4 * 256 * 8 * 2,
        "rms_linha_embed_lmhead_bytes": 2 * EMBED_SHAPE[0] * 2,
    }
    art = base["artifact_bytes"] + sum(extra.values())
    bpw = art * 8 / base["params"]
    return {"params": base["params"], "frac_saliente": frac,
            "indices_bytes": base["indices_bytes"],
            "escalas_hier4_bytes": base["escalas_bytes"],
            "sinais_rht_bytes": base["sinais_rht_bytes"],
            "codebooks_bytes": base["codebooks_bytes"],
            "nao_quantizados_bytes": base["nao_quantizados_bytes"],
            **extra, "salientes_params": sal_params,
            "artifact_bytes": art, "bpw": bpw,
            "compressao_vs_bf16": 16.0 / bpw,
            "teto_gate_bpw": TETO_BPW, "fecha_teto": bpw <= TETO_BPW,
            "gate_compressao_min_x": GATE_COMPRESSAO_MIN,
            "fecha_compressao": 16.0 / bpw >= GATE_COMPRESSAO_MIN,
            "nota": "indices das salientes mantidos; bpw=hier4(4,131)+"
                    "0,5%*16+metadados exatos; sinais contados mesmo "
                    "sendo derivados de seed"}


# ------------------------------------------------------------------- OWQ
def salient_cols(w, x, frac=OWQ_FRAC):
    """Top frac colunas por diag(H)*energia da coluna (OWQ). x=None
    (embed): so energia da coluna, declarado no JSON."""
    score = (w.astype(np.float64) ** 2).mean(0)
    if x is not None:
        score = score * (x.astype(np.float64) ** 2).mean(0)
    k = max(1, int(round(frac * w.shape[1])))
    return np.sort(np.argsort(score)[-k:]).astype(np.int64)


def _pack_hier4(wr, scale_block=32):
    """Escalas hier4 empacotadas: (row_rms fp16, nibbles razao 4bit).
    Reproduz RVQ._scales hier4 exatamente (passo 0,2, clip +-1,4)."""
    rows, cols = wr.shape
    b = wr.reshape(rows, cols // scale_block, scale_block)
    s = np.maximum(np.sqrt((b ** 2).mean(2)), 1e-12).astype(np.float32)
    row = np.maximum(np.sqrt((wr ** 2).mean(1)), 1e-12)
    row16 = row.astype(np.float16)
    q = np.clip(np.round(np.log2(s / row16.astype(np.float32)[:, None])
                         / 0.2), -7, 7).astype(np.int8)
    nib = (q + 7).astype(np.uint8)              # 0..14
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8) \
        if nib.shape[1] % 2 == 0 else None
    if packed is None:
        raise ValueError("blocos de escala por linha impar: nao empacota")
    return row16, packed


def _unpack_hier4(row16, packed, cols, scale_block=32):
    nib = np.empty((packed.shape[0], packed.shape[1] * 2), np.uint8)
    nib[:, 0::2] = packed & 0x0F
    nib[:, 1::2] = packed >> 4
    q = nib[:, :cols // scale_block].astype(np.float32) - 7.0
    return (row16.astype(np.float32)[:, None] * 2.0 ** (q * 0.2)
            ).astype(np.float32)


def _bf16_bytes(a):
    return (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _from_bf16(u):
    return (u.astype(np.uint32) << 16).view(np.float32)



def _kmeans_fast(x, k, iters, rng, backend):
    """Mesmo algoritmo de smoke_codebook.kmeans (init aleatorio, cluster
    vazio reinicia no pior ponto), update de centroides vetorizado com
    add.at: o loop python por cluster dominaria a corrida completa
    (336 matrizes x 4 estagios x 20 iters x 256 clusters)."""
    if len(x) < k:
        raise ValueError(f"amostra {len(x)} < codebook {k}")
    centers = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(iters):
        lab = sc._assign(x, centers, backend)
        counts = np.bincount(lab, minlength=k)
        sums = np.zeros((k, x.shape[1]), np.float64)
        np.add.at(sums, lab, x)
        empty = counts == 0
        centers = (sums / np.maximum(counts, 1)[:, None]).astype(np.float32)
        if empty.any():
            d = ((x - centers[lab]) ** 2).sum(1)
            centers[empty] = x[int(d.argmax())]
    return centers.astype(np.float32)


def encode_owq(w, signs, sal, backend, rng, mode="override",
               train_vectors=120000, iters=20):
    """W -> artefato dict (arrays prontos p/ disco). mode override|residual|
    hier4 (sal vazio). Codebooks guardados FP16: decode usa FP16."""
    if mode not in ("override", "residual", "hier4"):
        raise ValueError(mode)
    w_train = w.copy()
    if mode == "residual" and len(sal):
        w_train[:, sal] = 0.0
    wr = sc.rht(w_train, signs)
    rvq = sc.RVQ(dim=8, stages=4, size=256, scale_block=32,
                 scale_mode="hier4")
    row16, packed = _pack_hier4(wr)
    scales = _unpack_hier4(row16, packed, w.shape[1])
    rows, cols = w.shape
    # treino em amostra de linhas (embed/lm_head tem 97M vetores: nao
    # materializar vecs da matriz inteira); encode em chunks de linhas
    vecs_per_row = cols // 8
    n_train_rows = min(rows, max(64, train_vectors // vecs_per_row + 1))
    tr = np.sort(rng.choice(rows, n_train_rows, replace=False)) \
        if n_train_rows < rows else np.arange(rows)
    train, _ = rvq._vectors(wr[tr], scales[tr])
    if len(train) > train_vectors:
        train = train[rng.choice(len(train), train_vectors, replace=False)]
    books, resid = [], train
    for _ in range(4):
        c = _kmeans_fast(resid, 256, iters, rng, backend)
        books.append(c)
        resid = resid - c[sc._assign(resid, c, backend)]
    codebooks16 = np.stack(books).astype(np.float16)
    centers = codebooks16.astype(np.float32)
    indices = np.empty((4, rows * vecs_per_row), np.uint8)
    for r0 in range(0, rows, 2048):
        r1 = min(r0 + 2048, rows)
        vecs, _ = rvq._vectors(wr[r0:r1], scales[r0:r1])
        resid = vecs
        for st in range(4):
            lab = sc._assign(resid, centers[st], backend)
            indices[st, r0 * vecs_per_row:r1 * vecs_per_row] = \
                lab.astype(np.uint8)
            resid = resid - centers[st][lab]
    art = {"indices": indices, "row_rms_fp16": row16,
           "razao_hier4_nibbles": packed, "codebooks_fp16": codebooks16,
           "sal_ids": sal.astype(np.uint16),
           "sal_vals_bf16": _bf16_bytes(w[:, sal]) if len(sal)
           else np.empty((w.shape[0], 0), np.uint16),
           "shape": np.array(w.shape, np.int64), "mode": mode}
    return art


def decode_owq(art, signs):
    rows, cols = (int(v) for v in art["shape"])
    scales = _unpack_hier4(art["row_rms_fp16"], art["razao_hier4_nibbles"],
                           cols)
    centers = art["codebooks_fp16"].astype(np.float32)
    wr = np.empty((rows, cols), np.float32)
    vpr = cols // 8
    for r0 in range(0, rows, 2048):
        r1 = min(r0 + 2048, rows)
        recon = np.zeros(((r1 - r0) * vpr, 8), np.float32)
        for st in range(4):
            recon += centers[st][art["indices"][st]
                                 [r0 * vpr:r1 * vpr].astype(np.int64)]
        s_vec = np.repeat(scales[r0:r1], 32 // 8, axis=1)
        wr[r0:r1] = (recon.reshape(r1 - r0, vpr, 8)
                     * s_vec[:, :, None]).reshape(r1 - r0, cols)
    rec = sc.rht_inv(wr, signs)
    sal = art["sal_ids"].astype(np.int64)
    if len(sal):
        rec[:, sal] = _from_bf16(art["sal_vals_bf16"])
    return rec


def artifact_bytes(art):
    return int(sum(v.nbytes for v in art.values()
                   if isinstance(v, np.ndarray)))


def quantize_method(w, x, signs, backend, rng, method, args):
    """method: hier4 | owq_override | owq_residual -> (rec, art, sal)"""
    if method == "hier4":
        sal = np.empty(0, np.int64)
        art = encode_owq(w, signs, sal, backend, rng, "hier4",
                         args.train_vectors, args.kmeans_iters)
    else:
        sal = salient_cols(w, x, args.owq_frac)
        art = encode_owq(w, signs, sal, backend, rng,
                         method.split("_")[1],
                         args.train_vectors, args.kmeans_iters)
    return decode_owq(art, signs), art, sal


# ------------------------------------------------------------------ smoke
def run_smoke(layers_wts, embed, token_ids, cfg, backend, args):
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    chunks = [token_ids[i:i + args.chunk_len]
              for i in range(0, len(token_ids), args.chunk_len)]
    h_refs = [embed[c].astype(np.float32) for c in chunks]
    capture = {li: {} for li in range(len(layers_wts))}
    hidden_ref, hs = [], h_refs
    for li, wts in enumerate(layers_wts):
        hs = [sc.layer_forward(h, wts, cfg, backend, capture[li])
              for h in hs]
        hidden_ref.append(hs)
    methods = ["hier4", "owq_override", "owq_residual"]
    rows, quant = [], {m: [] for m in methods}
    for li, wts in enumerate(layers_wts):
        qw = {m: dict(wts) for m in methods}
        for proj in sc.PROJS:
            tp = time.time()
            w = wts[proj]
            x = np.concatenate(capture[li][proj], axis=0)
            if len(x) > args.calib_rows:
                x = x[rng.choice(len(x), args.calib_rows, replace=False)]
            x = x.astype(np.float32)
            signs = sc.signs_for(f"{args.layer_ids[li]}.{proj}",
                                 w.shape[1], args.seed)
            row = {"camada": args.layer_ids[li], "proj": proj,
                   "shape": list(w.shape), "metodos": {}}
            for m in methods:
                rec, art, sal = quantize_method(
                    w, x, signs, backend,
                    np.random.default_rng(args.seed), m, args)
                row["metodos"][m] = {
                    **sc.metrics(w, rec, x, backend),
                    "n_salientes": int(len(sal)),
                    "artefato_bytes_matriz": artifact_bytes(art)}
                qw[m][proj] = rec
            hess = backend.matmul(x.T, x) / len(x)
            h_rot = sc.rotate_hessian(hess, signs, args.rht_block)
            row["metodos"]["ldlq_int4"] = sc.metrics(
                w, sc.ldlq_int4(w, signs, h_rot, backend,
                                damp_frac=args.damp_frac), x, backend)
            base = row["metodos"]["hier4"]["proxy_hessiano"]
            for m in methods + ["ldlq_int4"]:
                row["metodos"][m]["proxy_vs_hier4"] = \
                    row["metodos"][m]["proxy_hessiano"] / max(base, 1e-30)
            row["tempo_s"] = round(time.time() - tp, 2)
            rows.append(row)
            print(json.dumps({"camada": row["camada"], "proj": proj,
                              **{m: round(row["metodos"][m]
                                          ["proxy_vs_hier4"], 4)
                                 for m in methods + ["ldlq_int4"]}}),
                  flush=True)
        for m in methods:
            quant[m].append(qw[m])
        # aborto cedo pre-declarado: apos camada 0, se o melhor OWQ ja
        # perde do hier4 por >5% na mediana, nao gastar a camada 1
        if args.early_abort and li == 0 and len(layers_wts) > 1:
            med = {m: float(np.median([r["metodos"][m]["proxy_vs_hier4"]
                                       for r in rows])) for m in methods}
            if min(med["owq_override"], med["owq_residual"]) > 1.05:
                rows.append({"aborto_cedo": "melhor OWQ >1,05x hier4 na "
                             "camada 0; smoke encerrado", "medianas": med})
                break
    hidden_err = {}
    if all(len(quant[m]) == len(layers_wts) for m in methods) and \
            not (rows and "aborto_cedo" in rows[-1]):
        for m in methods:
            hs, errs = h_refs, []
            for li, qw in enumerate(quant[m]):
                hs = [sc.layer_forward(h, qw, cfg, backend) for h in hs]
                err2 = sum(float(((h - r) ** 2).sum())
                           for h, r in zip(hs, hidden_ref[li]))
                ref2 = sum(float((r ** 2).sum()) for r in hidden_ref[li])
                errs.append({"camada": args.layer_ids[li],
                             "erro_hidden_rel_fro":
                                 float(np.sqrt(err2 / ref2))})
            hidden_err[m] = errs
    med = {}
    proj_rows = [r for r in rows if "metodos" in r]
    for m in methods + ["ldlq_int4"]:
        med[m] = float(np.median([r["metodos"][m]["proxy_vs_hier4"]
                                  for r in proj_rows])) if proj_rows else None
    # regra pre-declarada de escolha do modo OWQ p/ a corrida completa
    vencedor = "owq_override"
    if med["owq_residual"] is not None and \
            med["owq_residual"] < 0.98 * med["owq_override"]:
        vencedor = "owq_residual"
    acc = accounting_owq(args.owq_frac)
    smoke_pass = bool(med[vencedor] is not None and med[vencedor] < 1.0
                      and med[vencedor] < med["ldlq_int4"]
                      and acc["fecha_teto"])
    return {"scope": "SMOKE_OWQ_HIER4_PROXY_E_HIDDEN_NAO_APROVA_PPL_NEM_FINAL_GO",
            "backend": backend.name, "seed": args.seed,
            "camadas": args.layer_ids, "owq_frac": args.owq_frac,
            "accounting_14b": acc, "projecoes": rows,
            "proxy_mediano_vs_hier4": med,
            "erro_hidden_por_camada": hidden_err,
            "modo_owq_vencedor_regra_predeclarada": vencedor,
            "veredito_smoke": "OWQ_VENCE_SMOKE_SEGUIR_PARA_FULL"
            if smoke_pass else "OWQ_NAO_VENCE_SMOKE_NAO_GASTAR_FULL",
            "final_go": False,
            "tempo_total_s": round(time.time() - t0, 1)}


# ------------------------------------------------------------------- full
def _ppl_from_hidden(hidden_chunks, eval_chunks, final_norm, lm_head,
                     backend, eps):
    """PPL por chunk (shift dentro do chunk). Devolve (ppl, n_tokens)."""
    nll, ntok = 0.0, 0
    for h, ids in zip(hidden_chunks, eval_chunks):
        hn = sc.rmsnorm(h, final_norm, eps)
        logits = backend.matmul(hn, lm_head.T).astype(np.float64)
        logits = logits[:-1]
        tgt = ids[1:]
        logits -= logits.max(1, keepdims=True)
        lse = np.log(np.exp(logits).sum(1))
        nll += float((lse - logits[np.arange(len(tgt)), tgt]).sum())
        ntok += len(tgt)
    return float(np.exp(nll / ntok)), ntok


def _atomic_replace(tmp, path):
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)
    try:  # fsync do diretorio: rename duravel apos queda da sessao
        dfd = os.open(os.path.dirname(os.path.abspath(path)), os.O_RDONLY)
        os.fsync(dfd); os.close(dfd)
    except OSError:
        pass


def _save_art(art, path):
    """npz atomico: crash no meio nao corrompe o artefato anterior."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **{k: v for k, v in art.items()
                       if isinstance(v, np.ndarray)})
    _atomic_replace(tmp, path)


def _load_art(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def _sha256_ids(ids):
    return hashlib.sha256(np.asarray(ids, np.int64).tobytes()).hexdigest()


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def _manifesto_hash(m):
    corpo = {k: v for k, v in m.items() if k != "manifesto_sha256"}
    return hashlib.sha256(json.dumps(
        corpo, sort_keys=True, default=str).encode()).hexdigest()


def _fingerprint(args, embed_shape, n_layers, calib_ids, eval_ids):
    """Identidade da corrida: resume com config/ids diferentes recusa
    (misturar camadas de corridas distintas invalidaria o gate)."""
    cfg = {"metodo": args.method, "seed": args.seed,
           "owq_frac": args.owq_frac, "chunk_len": args.chunk_len,
           "calib_rows": args.calib_rows,
           "train_vectors": args.train_vectors,
           "kmeans_iters": args.kmeans_iters,
           "n_layers": n_layers, "embed_shape": list(embed_shape),
           "modelo": getattr(args, "hf_model", None)
           or getattr(args, "model_dir", None),
           "calib_sha256": _sha256_ids(calib_ids),
           "eval_sha256": _sha256_ids(eval_ids),
           "calib_tokens": int(len(calib_ids)),
           "eval_tokens": int(len(eval_ids))}
    cfg["fingerprint"] = hashlib.sha256(
        json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    return cfg


class _Checkpoint:
    """Resume real por camada em --resume-dir:
      artefato/embed.npz, layerNN_<proj>.npz, lm_head.npz
      hidden_nextNN.npz  (calib+eval float32 concatenados + tamanhos)
      manifesto.json     (commit point: gravado por ultimo, atomico)
    Crash antes do manifesto = camada refeita; depois = camada pronta.
    Hidden antigo so e apagado apos o manifesto novo apontar p/ o novo.
    """
    def __init__(self, resume_dir, cfg):
        self.dir = resume_dir
        self.art_dir = os.path.join(resume_dir, "artefato")
        self.manifest_path = os.path.join(resume_dir, "manifesto.json")
        self.cfg = cfg
        self.manifest = None
        os.makedirs(self.art_dir, exist_ok=True)
        if os.path.exists(self.manifest_path):
            with open(self.manifest_path) as f:
                self.manifest = json.load(f)
            old = self.manifest["config"]
            if old["fingerprint"] != cfg["fingerprint"]:
                diff = {k: (old.get(k), cfg.get(k)) for k in cfg
                        if old.get(k) != cfg.get(k)}
                raise SystemExit(
                    "resume recusado: fingerprint difere da corrida "
                    f"salva {diff}; use outro --resume-dir p/ config nova")
            self._validar_artefatos()

    def _validar_artefatos(self):
        m = self.manifest
        faltam = []
        if m["stage"] != "baseline":
            if not os.path.exists(os.path.join(self.art_dir, "embed.npz")):
                faltam.append("embed.npz")
            for li in range(m["next_layer"]):
                for proj in sc.PROJS:
                    fn = f"layer{li:02d}_{proj}.npz"
                    if not os.path.exists(os.path.join(self.art_dir, fn)):
                        faltam.append(fn)
            if m["stage"] == "lm_head_done" and not os.path.exists(
                    os.path.join(self.art_dir, "lm_head.npz")):
                faltam.append("lm_head.npz")
        if faltam:
            raise SystemExit("resume recusado: manifesto aponta camada "
                             f"{m['next_layer']} mas faltam artefatos "
                             f"{faltam[:5]} em {self.art_dir}")
        hashes = m.get("arquivos_sha256")
        if hashes is None:
            return  # v1 legado (STOP7 vivo): aceito 1x, commit sobe p/ v2
        if _manifesto_hash(m) != m.get("manifesto_sha256"):
            raise SystemExit("resume recusado: manifesto adulterado "
                             "(manifesto_sha256 diverge)")
        for nome, esperado in sorted(hashes.items()):
            base = self.dir if nome.startswith("hidden_") else self.art_dir
            p = os.path.join(base, nome)
            if not os.path.exists(p) or _sha256_file(p) != esperado:
                raise SystemExit(f"resume recusado: {nome} diverge do "
                                 "hash do manifesto (trocado/corrompido)")

    def commit(self, stage, next_layer, ppl_base, ntok, bytes_disco,
               layer_rows, rng, tempo_acumulado_s, sessoes,
               hs_cal=None, hs_ev=None):
        hidden_fn = None
        if hs_cal is not None:
            hidden_fn = f"hidden_next{next_layer:02d}.npz"
            tmp = os.path.join(self.dir, hidden_fn + ".tmp")
            with open(tmp, "wb") as f:
                np.savez(f,
                         cal=np.concatenate(hs_cal, axis=0),
                         cal_lens=np.array([len(h) for h in hs_cal]),
                         ev=np.concatenate(hs_ev, axis=0),
                         ev_lens=np.array([len(h) for h in hs_ev]))
            _atomic_replace(tmp, os.path.join(self.dir, hidden_fn))
        old_hidden = (self.manifest or {}).get("hidden_file")
        self.manifest = {
            "schema": "hpsi_gate_owq_checkpoint/v2", "stage": stage,
            "config": self.cfg, "next_layer": next_layer,
            "ppl_bf16": ppl_base, "eval_tokens_ppl": ntok,
            "artefato_bytes_somados_matrizes": bytes_disco,
            "camadas": layer_rows,
            "rng_state": rng.bit_generator.state,
            "tempo_acumulado_s": round(tempo_acumulado_s, 1),
            "sessoes": sessoes, "hidden_file": hidden_fn,
            "final_go": False}
        # Hash-chain: bytes de artefato/hidden vinculados ao manifesto
        # (antes so fingerprint de config + existencia). Custo: reler os
        # arquivos a cada commit; assinatura ML-DSA (hpsi/provenance.py)
        # e fatia seguinte, ausencia explicita, nunca fingida.
        arquivos = {nome: _sha256_file(os.path.join(self.art_dir, nome))
                    for nome in sorted(os.listdir(self.art_dir))
                    if nome.endswith(".npz")}
        if hidden_fn:
            arquivos[hidden_fn] = _sha256_file(
                os.path.join(self.dir, hidden_fn))
        self.manifest["arquivos_sha256"] = arquivos
        self.manifest["integridade"] = "hash_chain_sha256"
        self.manifest["assinatura_pq"] = "nao_assinado"
        self.manifest["manifesto_sha256"] = _manifesto_hash(self.manifest)
        _atomic_json(self.manifest_path, self.manifest)
        if old_hidden and old_hidden != hidden_fn:
            try:
                os.remove(os.path.join(self.dir, old_hidden))
            except OSError:
                pass

    def load_hidden(self):
        fn = self.manifest["hidden_file"]
        with np.load(os.path.join(self.dir, fn)) as z:
            cal, cal_lens = z["cal"], z["cal_lens"]
            ev, ev_lens = z["ev"], z["ev_lens"]
        def split(a, lens):
            out, i = [], 0
            for n in lens:
                out.append(a[i:i + int(n)].astype(np.float32)); i += int(n)
            assert i == len(a), (i, len(a))
            return out
        return split(cal, cal_lens), split(ev, ev_lens)


def run_full(get_layer, embed, lm_head, final_norm, calib_ids, eval_ids,
             cfg, backend, args, n_layers):
    """Streaming: get_layer(li) -> dict de pesos originais da camada.
    Baseline BF16 e quantizado propagam hidden de calib+eval camada a
    camada; so 1 camada densa por vez na memoria. Com --resume-dir,
    retoma do manifesto (baseline/embed/camadas prontas nao repetem)."""
    t0 = time.time()
    method = args.method
    resume_dir = getattr(args, "resume_dir", None)
    stop_after = getattr(args, "stop_after_layer", -1)
    ckpt_every = max(1, getattr(args, "checkpoint_every", 1))
    if resume_dir and not args.save_artifact:
        args.save_artifact = os.path.join(resume_dir, "artefato")
    cal = [calib_ids[i:i + args.chunk_len]
           for i in range(0, len(calib_ids), args.chunk_len)]
    ev = [eval_ids[i:i + args.chunk_len]
          for i in range(0, len(eval_ids), args.chunk_len)]
    ck = _Checkpoint(resume_dir, _fingerprint(
        args, embed.shape, n_layers, calib_ids, eval_ids)) \
        if resume_dir else None
    m = ck.manifest if ck else None
    sessoes = (m["sessoes"] + 1) if m else 1
    tempo_previo = m["tempo_acumulado_s"] if m else 0.0
    retomado_de = m["next_layer"] if m else 0

    def elapsed():
        return tempo_previo + (time.time() - t0)

    rng = np.random.default_rng(args.seed)
    if m:
        rng.bit_generator.state = m["rng_state"]
        ppl_base, ntok = m["ppl_bf16"], m["eval_tokens_ppl"]
        layer_rows = m["camadas"]
        bytes_disco = m["artefato_bytes_somados_matrizes"]
        print(json.dumps({"fase": "resume", "stage": m["stage"],
                          "next_layer": m["next_layer"],
                          "sessoes": sessoes}), flush=True)
    else:
        # baseline BF16 (eval) — PPL guardado no manifesto p/ nao repetir
        hs = [embed[c].astype(np.float32) for c in ev]
        for li in range(n_layers):
            wts = get_layer(li)
            hs = [sc.layer_forward(h, wts, cfg, backend) for h in hs]
            print(json.dumps({"fase": "baseline_bf16", "camada": li}),
                  flush=True)
        ppl_base, ntok = _ppl_from_hidden(hs, ev, final_norm, lm_head,
                                          backend, cfg["eps"])
        del hs
        layer_rows, bytes_disco = [], 0
        if ck:
            ck.commit("baseline", 0, ppl_base, ntok, 0, [], rng,
                      elapsed(), sessoes)

    if m and m["stage"] in ("camadas", "lm_head_done"):
        hs_cal, hs_ev = ck.load_hidden()
        start_layer = m["next_layer"]
    else:
        # embed quantizado (salientes por energia: lookup nao tem Hessiana)
        signs_e = sc.signs_for("embed", embed.shape[1], args.seed)
        rec_embed, art_e, sal_e = quantize_method(
            embed, None, signs_e, backend,
            np.random.default_rng(args.seed), method, args)
        if args.save_artifact:
            os.makedirs(args.save_artifact, exist_ok=True)
            _save_art(art_e, os.path.join(args.save_artifact, "embed.npz"))
        hs_cal = [rec_embed[c] for c in cal]
        hs_ev = [rec_embed[c] for c in ev]
        del rec_embed
        bytes_disco += artifact_bytes(art_e)
        start_layer = 0
        if ck:
            ck.commit("camadas", 0, ppl_base, ntok, bytes_disco,
                      layer_rows, rng, elapsed(), sessoes, hs_cal, hs_ev)

    ckpt = open(args.checkpoint, "w") if args.checkpoint else None
    if ckpt:  # JSONL = espelho do manifesto (autoritativo), sem duplicar
        for row in layer_rows:
            ckpt.write(json.dumps(row) + "\n")
        ckpt.flush()

    def parcial(next_layer, motivo):
        if ckpt:
            ckpt.close()
        return {"scope": "GATE_14B_OWQ_HIER4_PPL_NAO_LIGA_FINAL_GO",
                "status": "INCOMPLETO_CHECKPOINT", "motivo_parada": motivo,
                "backend": backend.name, "seed": args.seed,
                "metodo": method, "owq_frac": args.owq_frac,
                "accounting_14b": accounting_owq(args.owq_frac),
                "ppl_bf16": ppl_base, "ppl_quantizado": None,
                "gate": None, "final_go": False,
                "checkpoint": {"resume_dir": resume_dir,
                               "next_layer": next_layer,
                               "n_layers": n_layers, "sessoes": sessoes,
                               "retomado_de_camada": retomado_de},
                "camadas": layer_rows,
                "tempo_total_s": round(elapsed(), 1)}

    for li in range(start_layer, n_layers):
        tl = time.time()
        wts = get_layer(li)
        capture = {}
        for h in hs_cal:      # captura com pesos originais, hidden quant
            sc.layer_forward(h, wts, cfg, backend, capture)
        qw = dict(wts)
        prow = {}
        for proj in sc.PROJS:
            w = wts[proj]
            x = np.concatenate(capture[proj], axis=0)
            if len(x) > args.calib_rows:
                x = x[rng.choice(len(x), args.calib_rows, replace=False)]
            x = x.astype(np.float32)
            signs = sc.signs_for(f"{li}.{proj}", w.shape[1], args.seed)
            rec, art, sal = quantize_method(
                w, x, signs, backend, np.random.default_rng(args.seed),
                method, args)
            prow[proj] = {**sc.metrics(w, rec, x, backend),
                          "n_salientes": int(len(sal)),
                          "artefato_bytes": artifact_bytes(art)}
            bytes_disco += artifact_bytes(art)
            if args.save_artifact:
                _save_art(art, os.path.join(
                    args.save_artifact, f"layer{li:02d}_{proj}.npz"))
            qw[proj] = rec
        hs_cal = [sc.layer_forward(h, qw, cfg, backend) for h in hs_cal]
        hs_ev = [sc.layer_forward(h, qw, cfg, backend) for h in hs_ev]
        row = {"camada": li, "projecoes": prow,
               "proxy_mediano": float(np.median(
                   [p["proxy_hessiano"] for p in prow.values()])),
               "tempo_s": round(time.time() - tl, 1),
               "tempo_acumulado_s": round(elapsed(), 1)}
        layer_rows.append(row)
        print(json.dumps({"fase": "quant", "camada": li,
                          "proxy_mediano": row["proxy_mediano"],
                          "tempo_acumulado_s": row["tempo_acumulado_s"]}),
              flush=True)
        if ckpt:
            ckpt.write(json.dumps(row) + "\n"); ckpt.flush()
        parar = (stop_after >= 0 and li >= stop_after) or \
            (args.max_hours and (time.time() - t0) > args.max_hours * 3600)
        if ck and ((li + 1) % ckpt_every == 0 or li == n_layers - 1
                   or parar):
            ck.commit("camadas", li + 1, ppl_base, ntok, bytes_disco,
                      layer_rows, rng, elapsed(), sessoes, hs_cal, hs_ev)
            print(json.dumps({"fase": "checkpoint", "next_layer": li + 1}),
                  flush=True)
        if parar:
            return parcial(li + 1,
                           f"stop-after-layer={stop_after}" if
                           stop_after >= 0 and li >= stop_after
                           else f"max-hours={args.max_hours} da sessao")

    # lm_head quantizado, Hessiana = hidden final de calibracao
    if m and m["stage"] == "lm_head_done":
        rec_lm = decode_owq(_load_art(os.path.join(
            args.save_artifact, "lm_head.npz")),
            sc.signs_for("lm_head", lm_head.shape[1], args.seed))
    else:
        x = np.concatenate([sc.rmsnorm(h, final_norm, cfg["eps"])
                            for h in hs_cal], axis=0).astype(np.float32)
        if len(x) > args.calib_rows:
            x = x[rng.choice(len(x), args.calib_rows, replace=False)]
        signs_l = sc.signs_for("lm_head", lm_head.shape[1], args.seed)
        rec_lm, art_l, sal_l = quantize_method(
            lm_head, x, signs_l, backend,
            np.random.default_rng(args.seed), method, args)
        bytes_disco += artifact_bytes(art_l)
        if args.save_artifact:
            _save_art(art_l, os.path.join(args.save_artifact,
                                          "lm_head.npz"))
        if ck:  # PPL vira sessao separada se esta cair aqui
            ck.commit("lm_head_done", n_layers, ppl_base, ntok,
                      bytes_disco, layer_rows, rng, elapsed(), sessoes,
                      hs_cal, hs_ev)
    if ckpt:
        ckpt.close()
    ppl_q, _ = _ppl_from_hidden(hs_ev, ev, final_norm, rec_lm, backend,
                                cfg["eps"])
    acc = accounting_owq(args.owq_frac)
    delta = (ppl_q / ppl_base - 1.0) * 100.0
    gate = bool(acc["fecha_compressao"] and acc["fecha_teto"]
                and delta <= GATE_PPL_DELTA_MAX_PCT)
    return {"scope": "GATE_14B_OWQ_HIER4_PPL_NAO_LIGA_FINAL_GO",
            "status": "COMPLETO",
            "backend": backend.name, "seed": args.seed, "metodo": method,
            "owq_frac": args.owq_frac, "accounting_14b": acc,
            "artefato_bytes_somados_matrizes": bytes_disco,
            "calib_tokens": int(len(calib_ids)),
            "eval_tokens": int(len(eval_ids)), "eval_tokens_ppl": ntok,
            "ppl_bf16": ppl_base, "ppl_quantizado": ppl_q,
            "ppl_delta_pct": delta,
            "gate": {"compressao_min_x": GATE_COMPRESSAO_MIN,
                     "compressao_x": acc["compressao_vs_bf16"],
                     "bpw": acc["bpw"], "teto_bpw": TETO_BPW,
                     "ppl_delta_max_pct": GATE_PPL_DELTA_MAX_PCT,
                     "resultado": "GATE_PASS" if gate else "GATE_FAIL"},
            "final_go": False,
            "nota_final_go": "GATE_PASS nao liga FINAL_GO; decisao "
                             "separada com esta evidencia",
            "checkpoint": {"resume_dir": resume_dir,
                           "sessoes": sessoes,
                           "retomado_de_camada": retomado_de},
            "camadas": layer_rows,
            "tempo_total_s": round(elapsed(), 1)}


# ------------------------------------------------------------------ fontes
def _load_ids(path, n):
    ids = (np.load(path) if path.endswith(".npy")
           else np.loadtxt(path, dtype=np.int64)).reshape(-1)[:n]
    if len(ids) < n:
        raise SystemExit(f"{path}: {len(ids)} ids < {n} pedidos")
    return ids.astype(np.int64)


def _real_source(args):
    """Devolve (get_layer, embed, lm_head, final_norm, cfg, n_layers)."""
    model_dir = args.model_dir
    if args.hf_model:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            raise SystemExit("--hf-model requer huggingface_hub")
        model_dir = snapshot_download(args.hf_model,
                                      allow_patterns=["*.safetensors",
                                                      "*.json"])
    if not model_dir:
        raise SystemExit("informe --dry-run, --model-dir ou --hf-model")
    cfg = {"heads": 40, "kv_heads": 8, "head_dim": 128, "eps": 1e-6,
           "rope_theta": 1000000.0}
    n_layers = LAYERS_14B
    cpath = os.path.join(model_dir, "config.json")
    if os.path.exists(cpath):
        with open(cpath) as f:
            c = json.load(f)
        cfg.update(heads=c.get("num_attention_heads", 40),
                   kv_heads=c.get("num_key_value_heads", 8),
                   head_dim=c.get("hidden_size", 5120)
                   // c.get("num_attention_heads", 40),
                   eps=c.get("rms_norm_eps", 1e-6),
                   rope_theta=c.get("rope_theta", 1000000.0))
        n_layers = c.get("num_hidden_layers", LAYERS_14B)
    st = sc.SafeTensorsDir(model_dir)

    def get_layer(li):
        p = f"model.layers.{li}."
        wts = {"input_layernorm": st.tensor(p + "input_layernorm.weight"),
               "post_attention_layernorm":
                   st.tensor(p + "post_attention_layernorm.weight")}
        for proj in sc.PROJS:
            wts[proj] = st.tensor(p + sc.PROJ_PATH[proj] + ".weight")
        for b in ("q", "k", "v"):
            try:
                wts[b + "_bias"] = st.tensor(p + f"self_attn.{b}_proj.bias")
            except KeyError:
                pass
        return wts
    return (get_layer, st.tensor("model.embed_tokens.weight"),
            st.tensor("lm_head.weight"), st.tensor("model.norm.weight"),
            cfg, n_layers)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true",
                    help="sintetico CPU: smoke 2 camadas + full mini c/ PPL")
    ap.add_argument("--accounting-only", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="smoke real 2 camadas")
    ap.add_argument("--full", action="store_true", help="corrida completa+PPL")
    ap.add_argument("--method", default="owq_override",
                    choices=["hier4", "owq_override", "owq_residual"],
                    help="metodo da corrida completa (smoke compara os 3)")
    ap.add_argument("--owq-frac", type=float, default=OWQ_FRAC)
    ap.add_argument("--model-dir"); ap.add_argument("--hf-model")
    ap.add_argument("--layers", default="0,1")
    ap.add_argument("--calib-file"); ap.add_argument("--eval-file")
    ap.add_argument("--seq-len", type=int, default=8192,
                    help="tokens de calibracao (smoke e full)")
    ap.add_argument("--eval-len", type=int, default=16384)
    ap.add_argument("--chunk-len", type=int, default=512)
    ap.add_argument("--calib-rows", type=int, default=4096)
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cpu", "cuda", "gpu"])
    ap.add_argument("--seed", type=int, default=sc.SEED_DEFAULT)
    ap.add_argument("--rht-block", type=int, default=256)
    ap.add_argument("--train-vectors", type=int, default=120000)
    ap.add_argument("--kmeans-iters", type=int, default=20)
    ap.add_argument("--damp-frac", type=float, default=0.1)
    ap.add_argument("--early-abort", action="store_true")
    ap.add_argument("--save-artifact", help="dir p/ .npz por matriz (full)")
    ap.add_argument("--checkpoint", default="checkpoint_full.jsonl")
    ap.add_argument("--resume-dir",
                    help="dir de checkpoint/resume do full (manifesto + "
                         "hidden + artefato/); repetir o mesmo comando "
                         "retoma da proxima camada")
    ap.add_argument("--stop-after-layer", type=int, default=-1,
                    help="para limpo apos checkpoint desta camada "
                         "(fatiar full em sessoes; exige --resume-dir)")
    ap.add_argument("--checkpoint-every", type=int, default=1,
                    help="checkpoint a cada N camadas (default 1)")
    ap.add_argument("--max-hours", type=float, default=0,
                    help="teto de horas DESTA sessao; para apos o "
                         "checkpoint da camada corrente")
    ap.add_argument("--out", default="resultado_gate.json")
    args = ap.parse_args(argv)
    args.layer_ids = [int(v) for v in args.layers.split(",") if v.strip()]
    if args.accounting_only:
        print(json.dumps(accounting_owq(args.owq_frac), indent=1))
        return 0
    backend = sc.Backend(args.device)
    if args.dry_run:
        args.seq_len = min(args.seq_len, 128)
        args.train_vectors = min(args.train_vectors, 8000)
        args.kmeans_iters = min(args.kmeans_iters, 6)
        args.chunk_len = 64
        args.dry_hidden, args.dry_inter = 256, 512
        args.checkpoint = None  # dry nao polui checkpoint real
        layers, embed, ids, cfg = sc.synthetic(args)
        smoke = run_smoke(layers, embed, ids, cfg, backend, args)
        rng = np.random.default_rng(args.seed)
        lm_head = (rng.standard_normal(embed.shape) * 0.02).astype(np.float32)
        full = run_full(lambda li: layers[li], embed, lm_head,
                        np.ones(embed.shape[1], np.float32), ids, ids,
                        cfg, backend, args, len(layers))
        result = {"modo": "dry_run_sintetico_cpu",
                  "nota": "sintetico NAO e evidencia sobre o 14B; prova "
                          "pipeline, artefato, accounting e gate PPL",
                  "smoke": smoke, "full_mini": full}
    elif args.smoke:
        if not args.calib_file:
            raise SystemExit("--smoke real exige --calib-file (WikiText2 "
                             "train); ids aleatorios nao decidem gate")
        get_layer, embed, _, _, cfg, _ = _real_source(args)
        layers = [get_layer(li) for li in args.layer_ids]
        ids = _load_ids(args.calib_file, args.seq_len)
        result = run_smoke(layers, embed, ids, cfg, backend, args)
        result["modo"] = "smoke_real"
    elif args.full:
        if not args.calib_file or not args.eval_file:
            raise SystemExit("--full exige --calib-file (train) e "
                             "--eval-file (test), disjuntos")
        if os.path.abspath(args.calib_file) == \
                os.path.abspath(args.eval_file):
            raise SystemExit("calib e eval no mesmo arquivo: PPL viciado")
        if args.stop_after_layer >= 0 and not args.resume_dir:
            raise SystemExit("--stop-after-layer exige --resume-dir "
                             "(sem checkpoint nao ha retomada)")
        get_layer, embed, lm_head, norm, cfg, n_layers = _real_source(args)
        result = run_full(get_layer, embed, lm_head, norm,
                          _load_ids(args.calib_file, args.seq_len),
                          _load_ids(args.eval_file, args.eval_len),
                          cfg, backend, args, n_layers)
        result["modo"] = "full_real"
    else:
        raise SystemExit("informe --dry-run, --smoke, --full ou "
                         "--accounting-only")
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({"modo": result["modo"], "out": args.out,
                      "veredito_smoke": result.get("smoke", result)
                      .get("veredito_smoke"),
                      "gate": result.get("full_mini", result).get("gate"),
                      "final_go": False}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
