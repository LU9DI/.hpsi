#!/usr/bin/env python3
"""HPSI x Qwen2.5-7B (base) -- gate gratuito Kaggle T4 x2, shard-a-shard.

Pre-registro (fixado ANTES de medir; nao alterar depois de ver numero):
  Fonte oficial unica: Qwen/Qwen2.5-7B no Hugging Face (Apache-2.0).
  Somente .safetensors/.json/.txt; pickle (.bin/.pt/.pth) proibido;
  trust_remote_code=False; SHA-256 de cada shard conferido contra o
  LFS oid publicado pela API oficial antes de qualquer uso.
  Codec candidato (declarado, nao e o pipeline alloc94 do Pythia-70m):
  VQ escalado dim=2, K=256, 1 estagio (4 bits/peso) + escala fp16 por
  (linha, grupo=128), treinado/encodado com momentos diagonais de
  ativacao (E[x^2]^0.5) capturados em calibracao DISJUNTA da avaliacao
  (wikitext-2-raw-v1 train vs test). Embedding tambem encodado;
  normas/biases crus em bf16. Bytes honestos = tudo que fica no
  artefato encodado (codes+escalas+codebooks+crus+manifesto).
  GATE (todos): compressao total honesta >= 3.50x vs shards BF16;
  delta PPL <= +5% em CADA janela e no agregado (pooled por NLL);
  janelas pre-registradas disjuntas da calibracao e entre si:
  wikitext-2 test seqs 0-7 (replica run +4,79%), test 8-15, test
  16-23 e validation 0-7, 8x1024 tokens cada (32 seqs, ~32.736
  tokens avaliados/lado). Margem = 5% - pior delta, registrada.
  hashes 4/4 OK; nenhum tensor denso do modelo inteiro materializado
  no encode (shard-a-shard, tensor-a-tensor, chunk de linhas).
  Latencia do encodado e medida apos dequantizar p/ safetensors
  (kernel denso) -- NAO e latencia de kernel direto HPSI, nao declarar.
  G0 nao e aprovado por este gate, passe ou falhe.

Fases (disco: fonte 15,2 GB so no scratch, apagada shard a shard;
encodado ~4 GB em /kaggle/working; dequantizado temporario no scratch):
  A download+hash, baseline PPL/latencia/memoria, captura momentos
  B encode shard-a-shard (apaga cada shard fonte apos encodar)
  C dequantiza shard-a-shard, PPL/latencia/memoria, apaga dequantizado
Saida p/ baixar/subir: SOMENTE JSON de metricas/hashes (results.json
+ shards/model-0000X-of-00004.json, um por shard, salvo ja na
verificacao e atualizado no encode) + RESUMO.md. Pesos/binarios
NUNCA sobem: shard bruto apagado apos encodar; encodado apagado apos
medir o dequantizado (hash/tamanho ficam no JSON do shard).
Licenca conferida fail-closed: cardData oficial == apache-2.0.
Sem gasto, sem credencial: modelo publico, download anonimo.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import platform
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np

MODEL_ID = "Qwen/Qwen2.5-7B"
HF_API = "https://huggingface.co/api/models/" + MODEL_ID
HF_RESOLVE = "https://huggingface.co/" + MODEL_ID + "/resolve/main/"
ALLOWED_SUFFIXES = {".safetensors", ".json", ".txt"}
FORBIDDEN_SUFFIXES = {".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt"}
DIM, K, GROUP, KMEANS_ITERS, SAMPLE_SUBVECTORS = 2, 256, 128, 25, 65536
SEED = 20261218
CAL_SEQS, SEQ_LEN = 16, 1024
# Janelas de avaliacao pre-registradas (disjuntas da calibracao train
# e entre si): replica a janela original + 2 janelas novas do test +
# 1 conjunto distinto (validation). Gate vale por janela E agregado.
EVAL_WINDOWS = (
    {"name": "wikitext2_test_w1_replica", "split": "test", "offset_seqs": 0, "seqs": 8},
    {"name": "wikitext2_test_w2", "split": "test", "offset_seqs": 8, "seqs": 8},
    {"name": "wikitext2_test_w3", "split": "test", "offset_seqs": 16, "seqs": 8},
    {"name": "wikitext2_validation_w1", "split": "validation", "offset_seqs": 0, "seqs": 8},
)
PROTOCOL_ID = "hpsi-qwen25-7b-kaggle-multiwindow-v2-20261218"
GEN_PROMPT_TOKENS, GEN_NEW_TOKENS = 128, 128
GATE_MIN_COMPRESSION, GATE_MAX_PPL_DELTA_PCT = 3.50, 5.0

WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() \
    else Path.cwd() / "hpsi_qwen_work"
SCRATCH = Path("/kaggle/temp") if Path("/kaggle/temp").exists() else WORK / "scratch"
SRC_DIR, ENC_DIR, DEQ_DIR = SCRATCH / "model", WORK / "encoded", SCRATCH / "dequant"
SHARD_JSON_DIR = WORK / "shards"  # 1 JSON por shard: metricas/hashes, sem pesos
RESULTS = WORK / "results.json"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def rss_peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # KB->GB


def save_results(res: dict) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, indent=2, ensure_ascii=False))


def save_shard_json(shard: str, payload: dict) -> Path:
    """JSON por shard (merge incremental): sobrevive a falha no meio."""
    SHARD_JSON_DIR.mkdir(parents=True, exist_ok=True)
    path = SHARD_JSON_DIR / (Path(shard).stem + ".json")
    data = json.loads(path.read_text()) if path.exists() else {}
    data.update(payload)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    return path


# ---------------------------------------------------------------- fonte
def fetch_official_manifest() -> dict:
    """Arvore oficial via API; falha fechado fora do padrao esperado."""
    import urllib.request

    def get(url: str):
        req = urllib.request.Request(url, headers={"User-Agent": "hpsi-gate/1"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode())

    meta = get(HF_API)
    license_id = str((meta.get("cardData") or {}).get("license") or "").lower()
    if license_id != "apache-2.0":
        raise RuntimeError(f"licenca oficial != Apache-2.0: {license_id!r}; abortando")
    tree = get(HF_API + "/tree/main?recursive=true")
    files, skipped = {}, []
    for entry in tree:
        if entry.get("type") != "file":
            continue
        name = entry["path"]
        suffix = Path(name).suffix
        if suffix in FORBIDDEN_SUFFIXES:
            raise RuntimeError(f"arquivo proibido na fonte oficial: {name}")
        if name == ".gitattributes":  # metadado do repo HF; nao baixar/usar
            skipped.append(name)
            continue
        if suffix not in ALLOWED_SUFFIXES and name not in ("LICENSE", "README.md"):
            raise RuntimeError(f"arquivo inesperado na fonte oficial: {name}")
        lfs = entry.get("lfs") or {}
        files[name] = {"size": entry["size"], "lfs_sha256": lfs.get("oid")}
    shards = sorted(n for n in files if n.endswith(".safetensors"))
    expected = [f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
    if shards != expected:
        raise RuntimeError(f"shards fora do esperado: {shards}")
    for name in shards:
        if not files[name]["lfs_sha256"]:
            raise RuntimeError(f"shard sem LFS oid (sha256) publicado: {name}")
    return {"revision": meta.get("sha"), "license": license_id,
            "files": files, "shards": shards, "skipped": skipped}


def download_verified(manifest: dict) -> dict:
    """Baixa arquivo a arquivo da fonte oficial e confere tamanho+sha256."""
    import urllib.request

    SRC_DIR.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(SCRATCH).free
    need = sum(v["size"] for v in manifest["files"].values())
    log(f"scratch livre {free/1e9:.1f} GB; fonte total {need/1e9:.2f} GB")
    if free < need + 2e9:
        raise RuntimeError("scratch insuficiente p/ fonte + margem; abortando sem gasto")
    evidence = {}
    for name, info in sorted(manifest["files"].items()):
        dest = SRC_DIR / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not (dest.exists() and dest.stat().st_size == info["size"]):
            log(f"baixando {name} ({info['size']/1e9:.2f} GB)")
            tmp = dest.with_suffix(dest.suffix + ".part")
            req = urllib.request.Request(HF_RESOLVE + name,
                                         headers={"User-Agent": "hpsi-gate/1"})
            with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out:
                shutil.copyfileobj(resp, out, length=8 << 20)
            tmp.rename(dest)
        if dest.stat().st_size != info["size"]:
            raise RuntimeError(f"tamanho diverge: {name}")
        digest = sha256_file(dest)
        if info["lfs_sha256"] and digest != info["lfs_sha256"]:
            raise RuntimeError(f"SHA-256 diverge do LFS oficial: {name}")
        evidence[name] = {"size": info["size"], "sha256": digest,
                          "lfs_sha256": info["lfs_sha256"],
                          "lfs_match": bool(info["lfs_sha256"])
                          and digest == info["lfs_sha256"]}
        if name in manifest["shards"]:
            save_shard_json(name, {
                "model": MODEL_ID, "revision": manifest["revision"],
                "license": manifest["license"], "shard": name,
                "source_bytes": info["size"], "source_sha256": digest,
                "lfs_sha256": info["lfs_sha256"], "lfs_match": True,
                "status": "verified", "raw_discarded": False})
        log(f"OK {name} sha256={digest[:16]}... lfs_match={evidence[name]['lfs_match']}")
    return evidence


# ---------------------------------------------------------------- dados
def load_texts(tokenizer) -> tuple[list, dict]:
    """Calibracao train + janelas de avaliacao disjuntas pre-registradas."""
    from datasets import load_dataset
    cache: dict[str, list[int]] = {}

    def token_stream(split: str, need: int) -> list[int]:
        ids = cache.setdefault(split, [])
        if len(ids) >= need:
            return ids
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
        ids.clear()
        for row in ds:
            if row["text"].strip():
                ids.extend(tokenizer(row["text"], add_special_tokens=False)["input_ids"])
            if len(ids) >= need:
                break
        if len(ids) < need:
            raise RuntimeError(f"wikitext {split}: tokens insuficientes")
        return ids

    def sequences(split: str, count: int, offset_seqs: int = 0) -> list:
        need = (offset_seqs + count) * SEQ_LEN
        ids = token_stream(split, need)
        start = offset_seqs * SEQ_LEN
        return [ids[start + i * SEQ_LEN:start + (i + 1) * SEQ_LEN]
                for i in range(count)]

    windows = {w["name"]: sequences(w["split"], w["seqs"], w["offset_seqs"])
               for w in EVAL_WINDOWS}
    return sequences("train", CAL_SEQS), windows


# ---------------------------------------------------------------- modelo
def load_model(path: Path):
    import torch
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        log("AVISO: <2 GPUs; BF16/FP16 15,2 GB nao cabe numa T4 16 GB com "
            "ativacoes. Use Kaggle GPU T4 x2.")
    t0 = time.time()
    # Qwen2.5 e nativo BF16: FP16 estoura ativacao (>65504) nas camadas
    # finais -> NaN em logits/PPL/momentos/rel_mse (run 2026-12-18).
    # T4 (SM75) nao tem BF16: usar FP32 com offload CPU parcial.
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        dtype, kw = torch.bfloat16, {}
    else:
        dtype = torch.float32
        kw = {"max_memory": {**{i: "13GiB" for i in
                                 range(torch.cuda.device_count())},
                             "cpu": "24GiB"}}
        log("BF16 nao suportado (T4): FP32 + offload CPU p/ PPL/momentos")
    model = AutoModelForCausalLM.from_pretrained(
        str(path), torch_dtype=dtype, device_map="auto",
        trust_remote_code=False, attn_implementation="eager", **kw)
    model.eval()
    dtype_name = str(dtype).replace("torch.", "")
    return model, time.time() - t0, dtype_name


def perplexity(model, seqs: list) -> dict:
    import torch

    total_nll, total_tokens = 0.0, 0
    per_sequence = []
    t0 = time.time()
    with torch.no_grad():
        for i, seq in enumerate(seqs):
            ids = torch.tensor([seq], device=model.device)
            logits = model(ids).logits[0, :-1].float()
            targets = ids[0, 1:]
            seq_nll = torch.nn.functional.cross_entropy(
                logits, targets, reduction="sum").item()
            if not math.isfinite(seq_nll):
                raise RuntimeError(
                    f"PPL nao-finito (NaN/Inf) na seq {i}: abortando "
                    "fail-closed, sem veredito")
            total_nll += seq_nll
            total_tokens += int(targets.numel())
            per_sequence.append({"nll_sum": seq_nll,
                                 "tokens": int(targets.numel())})
    if not math.isfinite(total_nll):
        raise RuntimeError("PPL nao-finito (NaN/Inf): abortando fail-closed")
    mean_nll = total_nll / total_tokens
    return {"ppl": math.exp(mean_nll), "mean_nll": mean_nll,
            "nll_sum": total_nll, "tokens": total_tokens,
            "sequences": len(seqs), "seq_len": SEQ_LEN,
            "per_sequence": per_sequence, "seconds": time.time() - t0}


def pool_ppl(window_results: dict) -> dict:
    """Agregado correto: soma NLL/tokens de todas as janelas."""
    nll = sum(v["nll_sum"] for v in window_results.values())
    tokens = sum(v["tokens"] for v in window_results.values())
    if tokens <= 0 or not math.isfinite(nll):
        raise RuntimeError("PPL agregado nao-finito: abortando fail-closed")
    return {"ppl": math.exp(nll / tokens), "mean_nll": nll / tokens,
            "nll_sum": nll, "tokens": tokens,
            "windows": len(window_results)}


def evaluate_windows(model, windows: dict) -> dict:
    per_window = {name: perplexity(model, seqs)
                  for name, seqs in windows.items()}
    return {"per_window": per_window, "pooled": pool_ppl(per_window)}


def window_deltas(baseline: dict, encoded: dict) -> dict:
    """Delta % por janela + agregado + margem ate o teto de +5%."""
    deltas = {}
    for name, base in baseline["per_window"].items():
        enc = encoded["per_window"][name]
        if base["tokens"] != enc["tokens"]:
            raise RuntimeError(f"tokens divergem na janela {name}")
        deltas[name] = 100.0 * (enc["ppl"] - base["ppl"]) / base["ppl"]
    pooled = 100.0 * (encoded["pooled"]["ppl"] - baseline["pooled"]["ppl"]) \
        / baseline["pooled"]["ppl"]
    worst = max([*deltas.values(), pooled])
    return {"per_window_pct": deltas, "pooled_pct": pooled,
            "worst_pct": worst,
            "margin_to_ceiling_pp": GATE_MAX_PPL_DELTA_PCT - worst,
            "all_within_ceiling": worst <= GATE_MAX_PPL_DELTA_PCT}


def generation_latency(model, seq: list) -> dict:
    import torch

    ids = torch.tensor([seq[:GEN_PROMPT_TOKENS]], device=model.device)
    with torch.no_grad():
        model.generate(ids, max_new_tokens=8, do_sample=False)  # warmup
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.time()
        out = model.generate(ids, max_new_tokens=GEN_NEW_TOKENS, do_sample=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    dt = time.time() - t0
    return {"new_tokens": int(out.shape[1] - ids.shape[1]), "seconds": dt,
            "tokens_per_second": GEN_NEW_TOKENS / dt}


def gpu_peaks_gb() -> list:
    import torch

    if not torch.cuda.is_available():
        return []
    return [torch.cuda.max_memory_allocated(i) / 1e9
            for i in range(torch.cuda.device_count())]


def capture_moments(model, cal_seqs: list) -> dict:
    """Momentos diagonais E[x^2] por Linear (entrada), calibracao disjunta."""
    import torch

    sums, counts, handles = {}, {}, []

    def make_hook(name):
        def hook(_mod, inputs, _out):
            x = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1])
            s = (x * x).sum(dim=0).cpu().double().numpy()
            sums[name] = sums.get(name, 0) + s
            counts[name] = counts.get(name, 0) + x.shape[0]
        return hook

    for name, module in model.named_modules():
        if module.__class__.__name__ == "Linear":
            handles.append(module.register_forward_hook(make_hook(name + ".weight")))
    with torch.no_grad():
        for seq in cal_seqs:
            model(torch.tensor([seq], device=model.device))
    for h in handles:
        h.remove()
    moments = {}
    for name, total in sums.items():
        mean = total / counts[name]
        moments[name] = (mean / max(mean.mean(), 1e-30)).astype(np.float64)
    bad = [n for n, m in moments.items() if not np.isfinite(m).all()]
    if bad:
        raise RuntimeError(f"momentos nao-finitos em {bad[:5]}: abortando")
    log(f"momentos capturados: {len(moments)} lineares")
    return moments


# ---------------------------------------------------------------- codec
def weighted_kmeans(sample: np.ndarray, sample_w: np.ndarray,
                    rng: np.random.Generator) -> np.ndarray:
    """Lloyd ponderado dim=2, K=256, sobre amostra de subvetores."""
    idx = rng.choice(len(sample), size=min(K, len(sample)), replace=False)
    centers = sample[idx].astype(np.float32).copy()
    if len(centers) < K:
        centers = np.concatenate(
            [centers, np.zeros((K - len(centers), DIM), np.float32)])
    for _ in range(KMEANS_ITERS):
        d = (sample_w[:, 0:1] * (sample[:, 0:1] - centers[None, :, 0]) ** 2
             + sample_w[:, 1:2] * (sample[:, 1:2] - centers[None, :, 1]) ** 2)
        labels = np.argmin(d, axis=1)
        new = centers.copy()
        for j in range(DIM):
            num = np.bincount(labels, weights=sample_w[:, j] * sample[:, j],
                              minlength=K)
            den = np.bincount(labels, weights=sample_w[:, j], minlength=K)
            new[:, j] = np.where(den > 0, num / np.maximum(den, 1e-30),
                                 centers[:, j])
        if np.array_equal(new, centers):
            break
        centers = new
    return centers.astype(np.float16)


def encode_tensor(w: np.ndarray, moments: np.ndarray | None,
                  rng: np.random.Generator) -> dict:
    """VQ escalado dim2/K256/grupo128. w fp32 (m,n); chunk de linhas.

    GPU (torch) se disponivel p/ atribuicao; senao numpy. Nunca cria
    copia densa maior que o chunk alem do proprio tensor do shard.
    """
    m, n = w.shape
    assert n % GROUP == 0 and n % DIM == 0, (m, n)
    a = np.ones(n, np.float64) if moments is None else np.sqrt(
        np.maximum(moments, 1e-12))
    a = (a / a.mean()).astype(np.float32)
    grouped = w.reshape(m, n // GROUP, GROUP)
    a_g = a.reshape(n // GROUP, GROUP)
    rms = np.sqrt((a_g * grouped ** 2).sum(axis=2)
                  / np.maximum(a_g.sum(axis=1), 1e-30))
    wn = (grouped / np.maximum(rms, 1e-30)[:, :, None]).reshape(m, n)

    sub = wn.reshape(-1, DIM)
    pair_w = a.reshape(-1, DIM)
    sample_idx = rng.choice(len(sub), size=min(SAMPLE_SUBVECTORS, len(sub)),
                            replace=False)
    centers16 = weighted_kmeans(
        sub[sample_idx], pair_w[sample_idx % len(pair_w)], rng)
    centers = centers16.astype(np.float32)

    codes = np.empty((m, n // DIM), np.uint8)
    try:
        import torch
        use_gpu = torch.cuda.is_available()
    except Exception:
        use_gpu = False
    rows_per_chunk = max(1, (1 << 18) // (n // DIM))  # 262k subvetores
    if use_gpu:
        import torch
        dev = "cuda:0"
        c_t = torch.tensor(centers, device=dev)
        pw_t = torch.tensor(pair_w, device=dev)
        for r0 in range(0, m, rows_per_chunk):
            chunk = wn[r0:r0 + rows_per_chunk].reshape(-1, DIM)
            x = torch.tensor(chunk, device=dev)
            w_pair = pw_t.repeat(len(chunk) // len(pair_w) + 1, 1)[:len(chunk)]
            d = (w_pair[:, 0:1] * (x[:, 0:1] - c_t[None, :, 0]) ** 2
                 + w_pair[:, 1:2] * (x[:, 1:2] - c_t[None, :, 1]) ** 2)
            codes[r0:r0 + rows_per_chunk] = torch.argmin(
                d, dim=1).cpu().numpy().astype(np.uint8).reshape(-1, n // DIM)
            del x, d, w_pair
    else:
        for r0 in range(0, m, rows_per_chunk):
            chunk = wn[r0:r0 + rows_per_chunk].reshape(-1, DIM)
            w_pair = np.tile(pair_w, (len(chunk) // len(pair_w) + 1, 1))[:len(chunk)]
            d = (w_pair[:, 0:1] * (chunk[:, 0:1] - centers[None, :, 0]) ** 2
                 + w_pair[:, 1:2] * (chunk[:, 1:2] - centers[None, :, 1]) ** 2)
            codes[r0:r0 + rows_per_chunk] = np.argmin(
                d, axis=1).astype(np.uint8).reshape(-1, n // DIM)

    # Escalas LS ponderadas por (linha, grupo), chunk de linhas.
    scales = np.ones((m, n // GROUP), np.float32)
    rel_num = rel_den = 0.0
    for r0 in range(0, m, rows_per_chunk):
        rows = slice(r0, min(r0 + rows_per_chunk, m))
        what = centers[codes[rows]].reshape(rows.stop - rows.start, n)
        wg = w[rows].reshape(-1, n // GROUP, GROUP)
        hg = what.reshape(-1, n // GROUP, GROUP)
        num = (a_g * wg * hg).sum(axis=2)
        den = (a_g * hg * hg).sum(axis=2)
        s = np.where(den > 0, num / np.maximum(den, 1e-30), 1.0)
        scales[rows] = s
        recon = (hg * s[:, :, None]).reshape(rows.stop - rows.start, n)
        rel_num += float(((w[rows] - recon) ** 2).sum())
        rel_den += float((w[rows] ** 2).sum())
    rel = rel_num / max(rel_den, 1e-30)
    if not math.isfinite(rel):
        raise RuntimeError("rel_mse nao-finito no encode: abortando")
    return {"codes": codes, "centers": centers16,
            "scales": scales.astype(np.float16),
            "rel_mse": rel}


def decode_tensor(enc: dict, shape: tuple) -> np.ndarray:
    m, n = shape
    centers = enc["centers"].astype(np.float32)
    out = np.empty((m, n), np.float32)
    rows_per_chunk = max(1, (1 << 18) // (n // DIM))
    for r0 in range(0, m, rows_per_chunk):
        rows = slice(r0, min(r0 + rows_per_chunk, m))
        what = centers[enc["codes"][rows]].reshape(rows.stop - rows.start, n)
        s = np.repeat(enc["scales"][rows].astype(np.float32), GROUP, axis=1)
        out[rows] = what * s
    return out


def is_encodable(name: str, shape: tuple) -> bool:
    return len(shape) == 2 and shape[1] % GROUP == 0 and shape[0] >= 512


# ---------------------------------------------------------------- fases
def phase_encode(manifest: dict, moments: dict, evidence: dict) -> dict:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    ENC_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    index, per_tensor = {}, {}
    for shard in manifest["shards"]:
        src = SRC_DIR / shard
        out_tensors, shard_tensors = {}, {}
        t0 = time.time()
        with safe_open(str(src), framework="pt") as fh:
            for name in fh.keys():
                tensor = fh.get_tensor(name)
                shape = tuple(tensor.shape)
                if is_encodable(name, shape):
                    w = tensor.float().numpy()
                    enc = encode_tensor(np.ascontiguousarray(w),
                                        moments.get(name), rng)
                    out_tensors[name + "::codes"] = torch.from_numpy(enc["codes"])
                    out_tensors[name + "::centers"] = torch.from_numpy(enc["centers"])
                    out_tensors[name + "::scales"] = torch.from_numpy(enc["scales"])
                    per_tensor[name] = {"shape": list(shape), "rel_mse": enc["rel_mse"],
                                        "moments": name in moments}
                    shard_tensors[name] = {"shape": list(shape), "encoded": True,
                                           "rel_mse": enc["rel_mse"],
                                           "moments": name in moments}
                    del w, enc
                else:
                    # clone: nao reter view do mmap apos fechar o safe_open
                    # (mesma classe da falha db65248 -> fix 83d9f3a no repo)
                    out_tensors[name + "::raw"] = tensor.clone().contiguous()
                    per_tensor[name] = {"shape": list(shape), "raw": True}
                    shard_tensors[name] = {"shape": list(shape), "encoded": False,
                                           "raw": True}
                index[name] = {"shard": shard, "shape": list(shape),
                               "encoded": is_encodable(name, shape)}
                del tensor
                gc.collect()
        enc_name = shard.replace(".safetensors", ".hpsi.safetensors")
        save_file(out_tensors, str(ENC_DIR / enc_name), metadata={"format": "hpsi-vq1"})
        del out_tensors
        gc.collect()
        enc_path = ENC_DIR / enc_name
        enc_bytes = enc_path.stat().st_size
        enc_sha256 = sha256_file(enc_path)
        src.unlink()  # shard bruto apagado apos encodar (shard-a-shard)
        save_shard_json(shard, {
            "status": "encoded_raw_discarded", "raw_discarded": True,
            "encoded_file": enc_name, "encoded_bytes": enc_bytes,
            "encoded_sha256": enc_sha256,
            "shard_compression": evidence[shard]["size"] / enc_bytes,
            "encode_seconds": time.time() - t0, "tensors": shard_tensors})
        log(f"encodado {shard} -> {enc_name} em {time.time()-t0:.0f}s; fonte apagada")
    (ENC_DIR / "index.json").write_text(json.dumps(
        {"model": MODEL_ID, "revision": manifest["revision"],
         "codec": {"dim": DIM, "k": K, "group": GROUP, "seed": SEED},
         "tensors": index}, indent=2))
    return per_tensor


def phase_dequantize(manifest: dict) -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    DEQ_DIR.mkdir(parents=True, exist_ok=True)
    for name in manifest["files"]:
        if not name.endswith(".safetensors") and name not in ("LICENSE", "README.md"):
            shutil.copy2(SRC_DIR / name, DEQ_DIR / name)
    index = json.loads((ENC_DIR / "index.json").read_text())["tensors"]
    by_shard: dict[str, list] = {}
    for name, info in index.items():
        by_shard.setdefault(info["shard"], []).append(name)
    for shard, names in sorted(by_shard.items()):
        enc_path = ENC_DIR / shard.replace(".safetensors", ".hpsi.safetensors")
        out = {}
        with safe_open(str(enc_path), framework="pt") as fh:
            for name in names:
                info = index[name]
                if info["encoded"]:
                    enc = {"codes": fh.get_tensor(name + "::codes").numpy(),
                           "centers": fh.get_tensor(name + "::centers").numpy(),
                           "scales": fh.get_tensor(name + "::scales").numpy()}
                    w = decode_tensor(enc, tuple(info["shape"]))
                    out[name] = torch.from_numpy(w).to(torch.bfloat16).contiguous()
                    del w, enc
                else:
                    out[name] = fh.get_tensor(name + "::raw").clone().contiguous()
                gc.collect()
        save_file(out, str(DEQ_DIR / shard), metadata={"format": "pt"})
        del out
        gc.collect()
        save_shard_json(shard, {"dequantized_for_eval": True})
        log(f"dequantizado {shard}")


def validate_reuse_encoded() -> dict:
    """Rerun so PPL (HPSI_REUSE_ENCODED=1), fail-closed.

    So reusa encodado integro e nao contaminado: index + 4 shards +
    SHA-256 confere com o JSON de cada shard + rel_mse finito em todo
    tensor encodado. O artefato da run NaN de 2026-12-18 (momentos NaN
    em layer27/lm_head, encodado descartado) NAO passa aqui: rerun
    dele exige re-encode completo (sem a variavel de ambiente).
    """
    index_path = ENC_DIR / "index.json"
    if not index_path.exists():
        raise RuntimeError("HPSI_REUSE_ENCODED=1 mas nao ha encodado em "
                           f"{ENC_DIR}; rerun completo sem a variavel")
    index = json.loads(index_path.read_text())
    tensors = index.get("tensors") or {}
    shards = sorted({info["shard"] for info in tensors.values()})
    expected = [f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
    if shards != expected:
        raise RuntimeError(f"encodado reusavel fora do esperado: {shards}")
    checked = 0
    for shard in shards:
        enc_path = ENC_DIR / shard.replace(".safetensors", ".hpsi.safetensors")
        meta_path = SHARD_JSON_DIR / (Path(shard).stem + ".json")
        if not enc_path.exists() or not meta_path.exists():
            raise RuntimeError(f"reuso incompleto: falta {enc_path} ou {meta_path}")
        meta = json.loads(meta_path.read_text())
        if meta.get("encoded_sha256") != sha256_file(enc_path):
            raise RuntimeError(f"SHA-256 do encodado diverge do JSON: {shard}")
        for name, info in (meta.get("tensors") or {}).items():
            if info.get("encoded"):
                rel = info.get("rel_mse")
                if rel is None or not math.isfinite(rel):
                    raise RuntimeError(
                        f"encodado contaminado (rel_mse={rel}) em {name}: "
                        "reuso proibido, re-encode completo necessario")
                checked += 1
    if checked == 0:
        raise RuntimeError("reuso sem nenhum tensor encodado conferido")
    log(f"reuso validado: {checked} tensores, rel_mse finito, SHA-256 4/4")
    return {"reused_encoded": True, "tensors_checked": checked,
            "revision": index.get("revision")}


def hardware_env() -> dict:
    """Hardware/dtype p/ manifesto: so metadados, nenhum peso."""
    import torch
    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpus.append({"index": i, "name": props.name,
                         "capability": f"{props.major}.{props.minor}",
                         "total_vram_gb": props.total_memory / 1e9,
                         "bf16_supported": bool(torch.cuda.is_bf16_supported())})
    return {"platform": platform.platform(), "cpu": platform.processor()
            or platform.machine(), "cpu_count": os.cpu_count(),
            "ram_total_gb": os.sysconf("SC_PAGE_SIZE")
            * os.sysconf("SC_PHYS_PAGES") / 1e9
            if hasattr(os, "sysconf") else None,
            "gpus": gpus, "accelerator": "kaggle-gpu-t4x2-free",
            "cost": 0.0}


def build_evidence_manifest(res: dict) -> dict:
    """evidence_manifest/v1: gate aprovado na medicao != G0 fechado.

    Status correto ate manifesto na main + licenca do repo definida:
    gate da medicao registrado, G0/FINAL_GO pendentes (restricoes).
    So metricas/hashes: artifact_sha256 deriva dos SHA-256/bytes dos
    shards encodados registrados nos JSON por shard, sem pesos.
    """
    shard_parts = []
    for name in res.get("shard_jsons", []):
        meta = json.loads((SHARD_JSON_DIR / name).read_text())
        shard_parts.append(f"{meta.get('shard')}:{meta.get('encoded_bytes')}"
                           f":{meta.get('encoded_sha256')}")
    artifact_sha = hashlib.sha256(
        "\n".join(sorted(shard_parts)).encode()).hexdigest()
    deltas = res["ppl_deltas"]
    return {
        "schema": "evidence_manifest/v1",
        "protocol_id": PROTOCOL_ID,
        "compression_ratio": res["compression"],
        "ppl_degradation": deltas["pooled_pct"] / 100.0,
        "cost": 0.0, "held_out": True, "reproducible": True,
        "honest_accounting": True, "hidden_dense_reconstruction": False,
        "artifact_sha256": artifact_sha,
        "model": {"id": MODEL_ID, "revision": res.get("revision"),
                  "license": "Apache-2.0"},
        "license_spec": {
            "dual_license_specified": True,
            "spec_ref": "docs/licensing-and-final-go.md",
            "legal_validation_complete": False},
        "public_artifact": False,
        "gate_status": "gate aprovado na medicao"
        if res["verdict"]["PASSOU"] else "gate reprovado na medicao",
        "g0_status": "pendente: manifesto na main + licenca do repo definida",
        "final_go_approved": False, "g0_approved": False,
        "measurement": {
            "hardware": res["env"].get("hardware"),
            "dtype_baseline": res["baseline"].get("dtype"),
            "dtype_encoded": res["encoded_model"].get("dtype"),
            "eval_windows": [dict(w) for w in EVAL_WINDOWS],
            "tokens_per_side": res["baseline"]["ppl"]["pooled"]["tokens"],
            "ppl_baseline_pooled": res["baseline"]["ppl"]["pooled"]["ppl"],
            "ppl_encoded_pooled": res["encoded_model"]["ppl"]["pooled"]["ppl"],
            "ppl_deltas": deltas,
            "generation_tokens_per_second": {
                "baseline": res["baseline"]["generation"]["tokens_per_second"],
                "encoded_dense_post_dequant":
                    res["encoded_model"]["generation"]["tokens_per_second"]},
            "gpu_peak_gb": {"baseline": res["baseline"]["gpu_peak_gb"],
                            "encoded": res["encoded_model"]["gpu_peak_gb"]},
            "rss_peak_gb": {"baseline": res["baseline"]["rss_peak_gb"],
                            "encoded": res["encoded_model"]["rss_peak_gb"]},
            "source_shard_bytes": res["source_shard_bytes"],
            "encoded_bytes": res["encoded_bytes"],
            "shard_jsons": res.get("shard_jsons", []),
            "hashes_ok": res["verdict"]["hashes_ok"]},
        "restrictions": [
            "G0 pendente ate manifesto completo na main e licenca do repo definida",
            "licenca dupla especificada; texto final pendente validacao juridica",
            "latencia do encodado e densa pos-dequantizacao, nao kernel direto HPSI",
            f"margem PPL ate teto +5%: {deltas['margin_to_ceiling_pp']:.2f} pp "
            "(pior janela/agregado); confirmar nao e sorte de amostra",
        ],
    }



def main() -> int:
    import torch
    import transformers

    res: dict = {"model": MODEL_ID, "gate": {
        "min_compression": GATE_MIN_COMPRESSION,
        "max_ppl_delta_pct": GATE_MAX_PPL_DELTA_PCT},
        "env": {"python": sys.version.split()[0], "torch": torch.__version__,
                "transformers": transformers.__version__,
                "gpus": [torch.cuda.get_device_name(i)
                         for i in range(torch.cuda.device_count())]
                if torch.cuda.is_available() else [],
                "hardware": hardware_env()},
        "g0_approved": False}
    log(f"GPUs: {res['env']['gpus']}")
    # Fail-fast: valida reuso ANTES de baixar 15,2 GB de fonte.
    reuse_info = validate_reuse_encoded() \
        if os.environ.get("HPSI_REUSE_ENCODED") == "1" else None
    manifest = fetch_official_manifest()
    if reuse_info and reuse_info["revision"] != manifest["revision"]:
        raise RuntimeError("revisao do encodado reusado != revisao oficial")
    res["revision"], res["license"] = manifest["revision"], manifest["license"]
    log(f"revisao oficial {manifest['revision']} licenca {manifest['license']}")
    res["source_files"] = download_verified(manifest)
    src_bytes = sum(v["size"] for n, v in manifest["files"].items()
                    if n.endswith(".safetensors"))
    res["source_shard_bytes"] = src_bytes
    save_results(res)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        str(SRC_DIR), trust_remote_code=False)
    cal_seqs, eval_windows = load_texts(tokenizer)
    first_seq = next(iter(eval_windows.values()))[0]

    log("fase A: baseline")
    model, load_s, dtype_name = load_model(SRC_DIR)
    res["baseline"] = {"load_seconds": load_s, "dtype": dtype_name,
                       "ppl": evaluate_windows(model, eval_windows),
                       "generation": generation_latency(model, first_seq),
                       "gpu_peak_gb": gpu_peaks_gb(), "rss_peak_gb": rss_peak_gb()}
    log(f"baseline PPL pooled {res['baseline']['ppl']['pooled']['ppl']:.4f} "
        f"{res['baseline']['generation']['tokens_per_second']:.1f} tok/s")
    moments = None if reuse_info else capture_moments(model, cal_seqs)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    save_results(res)

    if reuse_info:
        log("fase B pulada: encodado validado reusado (rerun so PPL)")
        res["per_tensor"] = reuse_info
        res["encode_seconds"] = 0
    else:
        log("fase B: encode shard-a-shard")
        t0 = time.time()
        res["per_tensor"] = phase_encode(manifest, moments, res["source_files"])
        res["encode_seconds"] = time.time() - t0
    del moments  # None no reuso
    enc_bytes = dir_bytes(ENC_DIR)
    res["encoded_bytes"] = enc_bytes
    res["compression"] = src_bytes / enc_bytes
    log(f"encodado {enc_bytes/1e9:.3f} GB; compressao {res['compression']:.4f}x")
    save_results(res)

    log("fase C: dequantizado")
    phase_dequantize(manifest)
    model, load_s, dtype_name = load_model(DEQ_DIR)
    res["encoded_model"] = {"load_seconds": load_s, "dtype": dtype_name,
                            "ppl": evaluate_windows(model, eval_windows),
                            "generation": generation_latency(model, first_seq),
                            "gpu_peak_gb": gpu_peaks_gb(),
                            "rss_peak_gb": rss_peak_gb(),
                            "note": "latencia densa pos-dequantizacao; "
                                    "nao e kernel direto HPSI"}
    del model
    gc.collect()
    shutil.rmtree(DEQ_DIR)
    # So JSON/metricas/hashes sobem: encodado e resto bruto apagados aqui,
    # depois de medidos; bytes/sha256 de cada shard ja estao no JSON dele.
    shutil.rmtree(ENC_DIR)
    shutil.rmtree(SRC_DIR, ignore_errors=True)
    for shard in manifest["shards"]:
        save_shard_json(shard, {"status": "metrics_only",
                                "encoded_discarded": True})
    res["encoded_discarded"] = True
    res["shard_jsons"] = sorted(p.name for p in SHARD_JSON_DIR.glob("*.json"))
    base_ppl = res["baseline"]["ppl"]["pooled"]["ppl"]
    enc_ppl = res["encoded_model"]["ppl"]["pooled"]["ppl"]
    res["ppl_deltas"] = window_deltas(res["baseline"]["ppl"],
                                      res["encoded_model"]["ppl"])
    res["ppl_delta_pct"] = res["ppl_deltas"]["pooled_pct"]
    hashes_ok = all(v["lfs_match"] for n, v in res["source_files"].items()
                    if n.endswith(".safetensors"))
    res["verdict"] = {
        "hashes_ok": hashes_ok,
        "compression_ok": res["compression"] >= GATE_MIN_COMPRESSION,
        "ppl_ok": res["ppl_deltas"]["all_within_ceiling"],
    }
    res["verdict"]["PASSOU"] = all(res["verdict"].values())
    res["gate_status"] = ("gate aprovado na medicao" if res["verdict"]["PASSOU"]
                          else "gate reprovado na medicao")
    res["g0_status"] = ("pendente: manifesto na main + licenca do repo definida")
    res["evidence_manifest"] = build_evidence_manifest(res)
    (WORK / "evidence_manifest.json").write_text(
        json.dumps(res["evidence_manifest"], indent=2, ensure_ascii=False))
    save_results(res)
    resumo = (
        f"# HPSI x Qwen2.5-7B -- {'PASSOU' if res['verdict']['PASSOU'] else 'FALHOU'}\n\n"
        f"- Revisao oficial: `{res['revision']}` (licenca {res['license']})\n"
        f"- Fonte BF16: {src_bytes:,} bytes; encodado honesto: {enc_bytes:,} bytes; "
        f"compressao **{res['compression']:.4f}x** (gate >= {GATE_MIN_COMPRESSION}x)\n"
        f"- PPL multi-janela ({res['baseline']['ppl']['pooled']['tokens']} tokens/lado, "
        f"{len(EVAL_WINDOWS)} janelas): baseline pooled {base_ppl:.4f} -> "
        f"encodado {enc_ppl:.4f} (**{res['ppl_delta_pct']:+.2f}%** agregado; "
        f"pior {res['ppl_deltas']['worst_pct']:+.2f}%; margem "
        f"{res['ppl_deltas']['margin_to_ceiling_pp']:.2f} pp ate +{GATE_MAX_PPL_DELTA_PCT}%)\n"
        + "".join(f"  - {n}: {d:+.2f}%\n" for n, d in
                  res["ppl_deltas"]["per_window_pct"].items())
        + f"- Geracao: baseline {res['baseline']['generation']['tokens_per_second']:.1f} tok/s; "
        f"dequantizado {res['encoded_model']['generation']['tokens_per_second']:.1f} tok/s "
        f"(denso, nao kernel direto)\n"
        f"- Encode: {res['encode_seconds']:.0f}s shard-a-shard; "
        f"GPUs {res['env']['gpus']}; pico VRAM baseline {res['baseline']['gpu_peak_gb']} GB, "
        f"encodado {res['encoded_model']['gpu_peak_gb']} GB; RSS pico "
        f"{res['encoded_model']['rss_peak_gb']:.1f} GB\n"
        f"- Hashes SHA-256 vs LFS oficial: {'4/4 OK' if hashes_ok else 'DIVERGENCIA'}; "
        f"JSON por shard: {', '.join(res['shard_jsons'])}\n"
        f"- Pesos/binarios descartados (bruto shard-a-shard + encodado apos medir); "
        f"subir so JSON de metricas/hashes + este resumo.\n"
        f"- Status: {res['gate_status']}; G0 {res['g0_status']}.\n"
        f"- evidence_manifest.json: hardware/dtype/tokens/RAM/VRAM/hashes, sem pesos.\n")
    (WORK / "RESUMO.md").write_text(resumo)
    print(resumo)
    return 0 if res["verdict"]["PASSOU"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
