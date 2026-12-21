# HPSI nova familia -- corrida decisiva (21/12/2026), Colab T4 unica.
# RHT bloco-256 + BlockLDLQ/GPTQ, INT4 simetrico pos-rotacao g128,
# embed RTN-RHT e lm_head LDLQ-RHT, tudo a ~4,13 bpw (teto 4,25).
# Gate INALTERADO: >=3,50x bytes medidos em arquivo vs shards BF16 e
# PPL <=+5% em cada janela e pooled, mesma corrida, PPL sobre a
# reconstrucao exata do artefato (codes x escalas, inversa RHT).
# Diferencas vs Plano A morto (+25,68% pooled no Qwen2.5-14B):
# sem AWQ, sem CD, sem act-order, sem bordas mistas; Hessiana
# sequencial (hidden de calibracao avanca pelas camadas JA
# quantizadas); calibracao 128x512 (era 64x512); clip MSE de escala.
# Um modelo por sessao: HPSI_MODEL=Qwen/Qwen2.5-14B (default),
# meta-llama/Llama-3.1-8B ou meta-llama/Llama-2-13b-hf (gated:
# exige HF_TOKEN com licenca aceita; preflight falha cedo sem ele).
# FINAL_GO/G0 NAO aprovados por esta corrida.
# Memoria (fix OOM RAM Colab no passe BF16, 21/12/2026): checkpoint
# lido por seek+read em chunks (sem mmap/safe_open, cujas paginas
# contavam como RSS e acumulavam por camada); embed e lm_head nunca
# inteiros em RAM (streaming por linhas, PPL com logsumexp online);
# camada construida tensor a tensor direto p/ GPU; hidden in-place
# por batch; Hessianas ficam na GPU; packing INT4 em chunks.
# Metodo, dados, calibracao e gate identicos.
# RETOMAVEL (21/12/2026): runtime T4 gratuito morreu 3x sem
# traceback (325-829s). Snapshot NAO vai p/ o Drive (29,6 GB nao
# cabe no gratuito de 15 GB): baixa LOCAL a cada sessao via HF
# (download retomavel no disco da sessao, tamanho conferido).
# Drive guarda so o artefato segmentado (~7,6 GB) com
# manifest+SHA-256 por segmento (magic/embed/camada/lm_head),
# results_partial.json a cada fase, PPL base e textos de
# calibracao/eval cacheados (~8 GB livres no Drive bastam).
# Retomada: revalida hashes, trunca cauda parcial, pula segmentos
# concluidos e REPLAYA o hidden (cal/eval) decodificando os
# codigos ja gravados (reconstrucao exata codes x escalas, inversa
# RHT) -- nenhum hidden de 838 MB gravado por camada. So
# infraestrutura; metodo/gate/janelas/calibracao identicos.
import ctypes, gc, json, math, os, shutil, struct, sys, time
from pathlib import Path

os.environ.setdefault("MALLOC_ARENA_MAX", "2")
import numpy as np
import torch

torch.set_num_threads(2)

sys.path.insert(0, str(Path(__file__).parent) if "__file__" in globals()
                else "/content")
import quant_core as qc
import retomada as rt

MODEL_ID = os.environ.get("HPSI_MODEL") or (
    sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-14B")
HF_TOKEN = os.environ.get("HF_TOKEN") or None
if HF_TOKEN is None:
    try:
        from google.colab import userdata
        HF_TOKEN = userdata.get("HF_TOKEN")
    except Exception:
        HF_TOKEN = None
SEED = 20261221
SEQ_LEN = 512
CAL_SEQS_PER_DOMAIN = 32          # 128 seqs x 512, 4 dominios
CAL_DOMAINS = ("geral_en_wikitext2_train", "codigo_codeparrot_clean",
               "matematica_gsm8k_train", "pt_wikipedia_20231101")
EVAL_WINDOWS = (
    {"name": "wikitext2_test_w1_replica", "split": "test",
     "offset_seqs": 0, "seqs": 8},
    {"name": "wikitext2_test_w2", "split": "test",
     "offset_seqs": 8, "seqs": 8},
    {"name": "wikitext2_test_w3", "split": "test",
     "offset_seqs": 16, "seqs": 8},
    {"name": "wikitext2_validation_w1", "split": "validation",
     "offset_seqs": 0, "seqs": 8},
)
GATE_MIN_COMPRESSION, GATE_MAX_PPL_DELTA_PCT = 3.50, 5.0
BPW_BUDGET = 4.25
TOTAL_BUDGET_S = 10800.0          # teto operacional de sessao (3h)
BATCH = 4
VOCAB_CHUNK = 8192        # linhas de embed/lm_head por leitura
MAX_CHUNK_ELEMS = 1 << 22  # teto por chunk CPU->GPU (~8 MB BF16)
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj",
               "gate_proj", "up_proj", "down_proj")
H_ALIAS = {"k_proj": "q_proj", "v_proj": "q_proj", "up_proj": "gate_proj"}
OUT = Path("/content/hpsi_nf_out") if Path("/content").exists() \
    else Path("hpsi_nf_out")
OUT.mkdir(parents=True, exist_ok=True)
# Drive: celula do notebook monta /content/drive (clique de
# autorizacao do usuario). HPSI_DRIVE_ROOT sobrescreve (testes).
_drive_env = os.environ.get("HPSI_DRIVE_ROOT")
DRIVE_ROOT = Path(_drive_env) if _drive_env else (
    Path("/content/drive/MyDrive")
    if Path("/content/drive/MyDrive").exists() else None)
_SLUG = MODEL_ID.replace("/", "_")
STATE_DIR = (DRIVE_ROOT / "hpsi_nova_familia" / _SLUG) if DRIVE_ROOT \
    else (OUT / f"state-{_SLUG}")
STATE_DIR.mkdir(parents=True, exist_ok=True)
ART_PATH = STATE_DIR / "hpsi_nova_familia.packed"
MANIFEST_PATH = STATE_DIR / "manifest.json"
# Snapshot sempre LOCAL (disco da sessao), nunca no Drive:
# 29,6 GB estouraria o Drive gratuito de 15 GB.
SNAP_LOCAL = OUT / "snapshot"
assert not (DRIVE_ROOT and SNAP_LOCAL.resolve().is_relative_to(
    DRIVE_ROOT.resolve())), "snapshot nao pode ficar no Drive"
print(f"estado retomavel em {STATE_DIR} "
      f"({'Drive' if DRIVE_ROOT else 'SEM Drive: so local'})",
      flush=True)
os.environ.setdefault("HF_HOME", str(OUT / "hf_home"))
torch.manual_seed(SEED)
np.random.seed(SEED)
assert torch.cuda.is_available(), \
    "GPU obrigatoria (Colab: Runtime > Change runtime type > T4 GPU)"
assert torch.cuda.get_device_properties(0).total_memory >= 14 * 2**30, \
    "GPU <14GiB: nao e T4 16GB"
DEV = "cuda:0"
_p = torch.cuda.get_device_properties(0)
print(f"modelo {MODEL_ID} | GPU {_p.name} "
      f"{_p.total_memory/2**30:.1f} GiB | disco livre "
      f"{shutil.disk_usage(OUT).free/1e9:.1f} GB", flush=True)


def save_partial(state):
    rt.atomic_write_json(OUT / "results_partial.json", state)
    rt.atomic_write_json(STATE_DIR / "results_partial.json", state)


def rss_gb():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 2**20
    except Exception:
        pass
    return float("nan")


def release_memory():
    """gc + devolve arenas livres ao SO (RSS do Colab nao fica
    preso em fragmentacao entre camadas) + cache CUDA."""
    gc.collect()
    torch.cuda.empty_cache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def signs_for(tag, cols):
    """Sinais RHT deterministicos por tensor (seed por tag)."""
    import hashlib
    seed = int(hashlib.sha256(f"{SEED}:{tag}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    return torch.from_numpy(
        np.where(rng.random(cols) < 0.5, -1.0, 1.0).astype(np.float32)
    ).to(DEV)


# ---------- dados: calibracao disjunta das janelas (pilha v26) ----------
def load_texts():
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        str(SNAP_LOCAL) if (SNAP_LOCAL / "tokenizer_config.json").exists()
        else MODEL_ID, token=HF_TOKEN)

    def feed(ids, text):
        if text and str(text).strip():
            ids += tok(str(text), add_special_tokens=False)["input_ids"]

    def stream(domain, need):
        ids = []
        if domain == CAL_DOMAINS[0]:
            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1",
                              split="train", streaming=True)
            skip = 128 * SEQ_LEN
            for row in ds:
                feed(ids, row["text"])
                if len(ids) >= skip + need:
                    break
            ids = ids[skip:skip + need]
        elif domain == CAL_DOMAINS[1]:
            ds = load_dataset("lvwerra/codeparrot-clean", split="train",
                              streaming=True)
            for row in ds:
                feed(ids, row.get("content"))
                if len(ids) >= need:
                    break
        elif domain == CAL_DOMAINS[2]:
            ds = load_dataset("openai/gsm8k", "main", split="train",
                              streaming=True)
            for row in ds:
                feed(ids, row.get("question", "") + "\n"
                     + row.get("answer", ""))
                if len(ids) >= need:
                    break
        else:
            ds = load_dataset("wikimedia/wikipedia", "20231101.pt",
                              split="train", streaming=True)
            for row in ds:
                feed(ids, row.get("text"))
                if len(ids) >= need:
                    break
        del ds
        return ids[:need]

    need = CAL_SEQS_PER_DOMAIN * SEQ_LEN
    per_domain = {}
    for dom in CAL_DOMAINS:
        ids = stream(dom, need)
        per_domain[dom] = [ids[i * SEQ_LEN:(i + 1) * SEQ_LEN]
                           for i in range(len(ids) // SEQ_LEN)]
    cal = [per_domain[d][i] for i in range(CAL_SEQS_PER_DOMAIN)
           for d in CAL_DOMAINS if i < len(per_domain[d])]
    counts = {d: len(v) for d, v in per_domain.items()}
    windows = {}
    for w in EVAL_WINDOWS:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1",
                          split=w["split"], streaming=True)
        ids, limit = [], (w["offset_seqs"] + w["seqs"]) * SEQ_LEN
        for row in ds:
            feed(ids, row["text"])
            if len(ids) >= limit:
                break
        s = w["offset_seqs"] * SEQ_LEN
        windows[w["name"]] = [ids[s + i * SEQ_LEN:s + (i + 1) * SEQ_LEN]
                              for i in range(w["seqs"])]
        del ds, ids
    assert counts == {d: CAL_SEQS_PER_DOMAIN for d in CAL_DOMAINS}, \
        f"calibracao incompleta {counts}: abortando antes do modelo"
    assert all(len(s) == SEQ_LEN for s in cal)
    assert all(len(v) == w["seqs"] and all(len(s) == SEQ_LEN for s in v)
               for v, w in zip(windows.values(), EVAL_WINDOWS))
    import hashlib
    cal_hashes = {hashlib.sha256(bytes(str(s), "utf8")).hexdigest()
                  for s in cal}
    ev_hashes = {hashlib.sha256(bytes(str(s), "utf8")).hexdigest()
                 for v in windows.values() for s in v}
    assert not (cal_hashes & ev_hashes), "calibracao vazou para eval"
    del tok
    release_memory()
    return cal, windows


# ---------- checkpoint streaming ----------
def proj_key(li, p):
    sub = "self_attn" if p in ("q_proj", "k_proj", "v_proj", "o_proj") \
        else "mlp"
    return f"model.layers.{li}.{sub}.{p}.weight"


class Checkpoint:
    """Checkpoint BF16 em streaming: seek+read por chunk, sem mmap.

    Nenhum tensor grande (embed/lm_head/projecao) existe inteiro em
    RAM: rows_gpu copia fatias de <=MAX_CHUNK_ELEMS direto p/ GPU.
    tensor() CPU so p/ tensores pequenos (normas/biases), com teto
    duro p/ nao reintroduzir o OOM por acidente."""

    def __init__(self, snapshot_dir):
        self.dir = Path(snapshot_dir)
        index = json.loads((self.dir / "model.safetensors.index.json")
                           .read_text())
        self.weight_map = index["weight_map"]
        self.total_size = index["metadata"]["total_size"]
        self._readers = {}

    def _reader(self, key):
        shard = self.weight_map[key]
        if shard not in self._readers:
            self._readers[shard] = qc.RawSafetensors(self.dir / shard)
        return self._readers[shard]

    def shape(self, key):
        return self._reader(key).shape(key)

    @staticmethod
    def _bytes_to_torch(raw, shape, dtype_str):
        """Bytes safetensors -> tensor CPU (copia propria, finitude
        conferida no chunk, sem temp do tamanho do tensor inteiro)."""
        if dtype_str == "BF16":
            arr = np.frombuffer(raw, dtype="<u2")
            assert not np.any((arr & 0x7F80) == 0x7F80), "BF16 nao finito"
            t = torch.from_numpy(arr.copy()).view(torch.bfloat16)
        elif dtype_str == "F16":
            arr = np.frombuffer(raw, dtype="<f2")
            assert np.isfinite(arr).all(), "F16 nao finito"
            t = torch.from_numpy(arr.copy()).view(torch.float16)
        elif dtype_str == "F32":
            arr = np.frombuffer(raw, dtype="<f4")
            assert np.isfinite(arr).all(), "F32 nao finito"
            t = torch.from_numpy(arr.copy())
        elif dtype_str == "F64":
            arr = np.frombuffer(raw, dtype="<f8")
            assert np.isfinite(arr).all(), "F64 nao finito"
            t = torch.from_numpy(arr.copy())
        else:
            raise AssertionError(f"dtype inesperado {dtype_str}")
        return t.reshape(shape)

    def tensor(self, key):
        """CPU, SOMENTE tensor pequeno (norma/bias)."""
        shape = self.shape(key)
        numel = 1
        for x in shape:
            numel *= x
        assert numel <= 2_000_000, \
            f"tensor() CPU proibido p/ {key} {shape}: use rows_gpu"
        reader = self._reader(key)
        return self._bytes_to_torch(reader.tensor_bytes(key), shape,
                                    reader.dtype(key))

    def rows(self, key, i, j):
        reader = self._reader(key)
        shape = reader.shape(key)
        cols = shape[1] if len(shape) == 2 else 1
        out_shape = (j - i, cols) if len(shape) == 2 else (j - i,)
        return self._bytes_to_torch(reader.rows_bytes(key, i, j),
                                    out_shape, reader.dtype(key))

    def rows_gpu(self, key, i, j, dtype=torch.bfloat16):
        """Linhas [i:j) direto p/ GPU em chunks; RAM = 1 chunk."""
        reader = self._reader(key)
        shape = reader.shape(key)
        assert len(shape) == 2, (key, shape)
        cols = shape[1]
        out = torch.empty(j - i, cols, device=DEV, dtype=dtype)
        step = max(1, MAX_CHUNK_ELEMS // cols)
        for a in range(i, j, step):
            b = min(a + step, j)
            chunk = self._bytes_to_torch(
                reader.rows_bytes(key, a, b), (b - a, cols),
                reader.dtype(key))
            out[a - i:b - i].copy_(chunk)
            del chunk
        return out

    def tensor_gpu(self, key, dtype=torch.bfloat16):
        shape = self.shape(key)
        if len(shape) == 2:
            return self.rows_gpu(key, 0, shape[0], dtype)
        return self.tensor(key).to(DEV, dtype=dtype)

    def float_gpu(self, key):
        return self.tensor_gpu(key, dtype=torch.float32)


def _parent_of(model, key):
    parts = key.split(".")
    parent = model
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() \
            else getattr(parent, part)
    return parent, parts[-1]


def replace_param(model, key, tensor):
    parent, attr = _parent_of(model, key)
    setattr(parent, attr, torch.nn.Parameter(tensor, requires_grad=False))


# ---------- arquitetura (Qwen2 / Llama) ----------
def arch_classes(model_type):
    if model_type == "qwen2":
        from transformers import Qwen2Config
        from transformers.models.qwen2.modeling_qwen2 import \
            Qwen2DecoderLayer
        return Qwen2Config, Qwen2DecoderLayer
    if model_type == "llama":
        from transformers import LlamaConfig
        from transformers.models.llama.modeling_llama import \
            LlamaDecoderLayer
        return LlamaConfig, LlamaDecoderLayer
    raise SystemExit(f"model_type nao suportado: {model_type}")


def make_ctx(config, seq_len=SEQ_LEN):
    """Mascara causal + position_embeddings do rotary OFICIAL da
    arquitetura (Llama-3.1 tem rope_scaling: formula manual
    distorceria a PPL base). Fallback manual so se o import falhar."""
    pos = torch.arange(seq_len, device=DEV)
    mask = torch.zeros(1, 1, seq_len, seq_len, dtype=torch.bfloat16,
                       device=DEV)
    mask.masked_fill_(torch.triu(torch.ones(
        seq_len, seq_len, dtype=torch.bool, device=DEV), diagonal=1),
        torch.finfo(torch.bfloat16).min)
    cos = sin = None
    try:
        mt = getattr(config, "model_type", "")
        if mt == "qwen2":
            from transformers.models.qwen2.modeling_qwen2 import \
                Qwen2RotaryEmbedding as Rotary
        elif mt == "llama":
            from transformers.models.llama.modeling_llama import \
                LlamaRotaryEmbedding as Rotary
        else:
            Rotary = None
        if Rotary is not None:
            rotary = Rotary(config=config, device=DEV)
            dummy = torch.zeros(1, seq_len, config.hidden_size,
                                dtype=torch.bfloat16, device=DEV)
            cos, sin = rotary(dummy, pos.unsqueeze(0))
            cos, sin = cos.to(torch.bfloat16), sin.to(torch.bfloat16)
            del dummy, rotary
    except Exception as e:
        print(f"AVISO rotary oficial falhou ({e}); formula manual",
              flush=True)
        cos = sin = None
    if cos is None:
        head_dim = getattr(config, "head_dim", None) or \
            config.hidden_size // config.num_attention_heads
        theta = getattr(config, "rope_theta", None)
        if theta is None:
            theta = (getattr(config, "rope_parameters", None) or {}).get(
                "rope_theta", 10000.0)
        inv_freq = 1.0 / (float(theta) ** (torch.arange(
            0, head_dim, 2, dtype=torch.float32, device=DEV) / head_dim))
        emb = torch.cat((torch.outer(pos.float(), inv_freq),) * 2, dim=-1)
        cos, sin = emb.cos().to(torch.bfloat16).unsqueeze(0), \
            emb.sin().to(torch.bfloat16).unsqueeze(0)
    return {"position_ids": pos.unsqueeze(0), "attention_mask": mask,
            "position_embeddings": (cos, sin)}


def build_decoder_layer(layer_cls, config, li, tensors):
    """tensors: nome -> tensor (GPU ou CPU pequeno). Usado no dummy
    e com reconstrucoes ja na GPU; nao copia o que ja esta na GPU."""
    with torch.device("meta"):
        layer = layer_cls(config, li)
    names = {n for n, _ in layer.named_parameters()}
    assert names == set(tensors), (sorted(names - set(tensors))[:5],
                                   sorted(set(tensors) - names)[:5])
    for name in names:
        replace_param(layer, name,
                      tensors[name].to(DEV, dtype=torch.bfloat16))
    assert not any(p.is_meta for p in layer.parameters())
    assert not any(b.is_meta for b in layer.buffers())
    layer.eval()
    return layer


def build_decoder_layer_streaming(layer_cls, config, li, ckpt,
                                  overrides=None):
    """Camada BF16 (ou reconstruida) sem dict CPU da camada inteira:
    cada parametro vem do checkpoint em chunks direto p/ GPU, ou de
    overrides (reconstrucoes quantizadas ja na GPU). RAM = 1 chunk."""
    overrides = overrides or {}
    with torch.device("meta"):
        layer = layer_cls(config, li)
    prefix = f"model.layers.{li}."
    for name, param in layer.named_parameters():
        if name in overrides:
            tensor = overrides[name]
            assert tuple(tensor.shape) == tuple(param.shape), name
            replace_param(layer, name,
                          tensor.to(DEV, dtype=torch.bfloat16))
        else:
            assert ckpt.shape(prefix + name) == tuple(param.shape), name
            replace_param(layer, name,
                          ckpt.tensor_gpu(prefix + name,
                                          dtype=torch.bfloat16))
    assert not any(p.is_meta for p in layer.parameters())
    assert not any(b.is_meta for b in layer.buffers())
    layer.eval()
    return layer


@torch.no_grad()
def run_layer(layer, hidden, ctx, capture=False):
    """Forward sequencial IN-PLACE por batch (sem segundo buffer de
    hidden: cal 128x512x5120 BF16 = 671 MB na GPU). Batch e
    independente, entao sobrescrever apos o forward e exato.
    capture: Hessianas acumuladas e mantidas NA GPU (down_proj
    13824^2 float32 = 764 MB; copia p/ CPU era ~1,1 GB de RAM)."""
    store, hooks = {}, []
    if capture:
        mods = {"q_proj": layer.self_attn.q_proj,
                "o_proj": layer.self_attn.o_proj,
                "gate_proj": layer.mlp.gate_proj,
                "down_proj": layer.mlp.down_proj}

        def mk(name):
            def fn(mod, inp, out):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                h = (x.t() @ x) / x.shape[0]
                if name in store:
                    store[name] += h
                else:
                    store[name] = h
                del x, h
            return fn
        hooks = [m.register_forward_hook(mk(n)) for n, m in mods.items()]
    n_batches = 0
    try:
        for b in range(0, hidden.shape[0], BATCH):
            out = layer(hidden_states=hidden[b:b + BATCH],
                        attention_mask=ctx["attention_mask"],
                        position_ids=ctx["position_ids"],
                        position_embeddings=ctx["position_embeddings"],
                        use_cache=False)
            hidden[b:b + BATCH].copy_(
                out[0] if isinstance(out, tuple) else out)
            del out
            n_batches += 1
    finally:
        for h in hooks:
            h.remove()
    if not capture:
        return hidden, None
    for name, h in store.items():
        h /= n_batches
        assert torch.isfinite(h).all(), f"Hessiana nao finita {name}"
    return hidden, store


def _accumulate_embedding_chunk(outs, ids_groups, weight_chunk, row0):
    """Soma embedding das linhas [row0, row0+chunk) nos outs (GPU).
    Exato: cada token recebe no maximo uma linha nao-zero."""
    row1 = row0 + weight_chunk.shape[0]
    for out, ids in zip(outs, ids_groups):
        for b in range(0, ids.shape[0], BATCH):
            block_ids = ids[b:b + BATCH]
            mask = (block_ids >= row0) & (block_ids < row1)
            if not bool(mask.any()):
                continue
            local = (block_ids - row0).clamp(0, weight_chunk.shape[0] - 1)
            emb = torch.nn.functional.embedding(local, weight_chunk)
            out[b:b + BATCH] += torch.where(mask.unsqueeze(-1), emb,
                                            torch.zeros((), device=DEV,
                                                        dtype=emb.dtype))
            del mask, local, emb


def embed_hidden_streaming(ckpt, seq_groups, hidden_sz):
    """Hidden inicial sem embed inteiro em RAM/VRAM: vocab em
    chunks de VOCAB_CHUNK linhas lidas do checkpoint."""
    ids_groups = [torch.tensor(seqs, device=DEV) for seqs in seq_groups]
    outs = [torch.zeros(len(seqs), SEQ_LEN, hidden_sz, device=DEV,
                        dtype=torch.bfloat16) for seqs in seq_groups]
    vocab = ckpt.shape("model.embed_tokens.weight")[0]
    for i in range(0, vocab, VOCAB_CHUNK):
        j = min(i + VOCAB_CHUNK, vocab)
        chunk = ckpt.rows_gpu("model.embed_tokens.weight", i, j,
                              dtype=torch.bfloat16)
        _accumulate_embedding_chunk(outs, ids_groups, chunk, i)
        del chunk
    del ids_groups
    torch.cuda.empty_cache()
    return outs


def rms_norm(hidden, norm_weight, eps):
    """hidden: batch (float temp so do batch, nao de tudo)."""
    x = hidden.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x.to(torch.bfloat16) * norm_weight.to(
        DEV, dtype=torch.bfloat16)


@torch.no_grad()
def final_ppl(hidden, windows, norm_weight_cpu, lm_chunk_fn, vocab,
              eps):
    """PPL sem lm_head inteiro e sem logits tokens x vocab:
    norm por batch, lm_head em chunks de vocabulario via
    lm_chunk_fn(i,j)->GPU BF16, logsumexp online por token.
    Numerica identica a referencia a menos de ordem de reducao."""
    norm_w = norm_weight_cpu.to(DEV, dtype=torch.bfloat16)
    seqs_all = [s for seqs in windows.values() for s in seqs]
    normed = torch.empty(len(seqs_all), SEQ_LEN - 1, hidden.shape[-1],
                         device=DEV, dtype=torch.bfloat16)
    for b in range(0, len(seqs_all), BATCH):
        normed[b:b + BATCH] = rms_norm(hidden[b:b + BATCH, :-1],
                                       norm_w, eps)
    del norm_w
    flat_h = normed.reshape(-1, normed.shape[-1])
    targets = torch.tensor(seqs_all, device=DEV)[:, 1:].reshape(-1)
    n_tok = targets.shape[0]
    run_max = torch.full((n_tok,), float("-inf"), device=DEV,
                         dtype=torch.float32)
    run_sum = torch.zeros(n_tok, device=DEV, dtype=torch.float32)
    target_logit = torch.empty(n_tok, device=DEV, dtype=torch.float32)
    for i in range(0, vocab, VOCAB_CHUNK):
        j = min(i + VOCAB_CHUNK, vocab)
        lm_chunk = lm_chunk_fn(i, j)
        for t in range(0, n_tok, 1024):
            logits = (flat_h[t:t + 1024] @ lm_chunk.t()).float()
            run_max[t:t + 1024], run_sum[t:t + 1024] = \
                qc.update_logsumexp(torch, run_max[t:t + 1024],
                                    run_sum[t:t + 1024], logits)
            tgt = targets[t:t + 1024]
            hit = (tgt >= i) & (tgt < j)
            if bool(hit.any()):
                gathered = logits.gather(
                    1, (tgt - i).clamp(0, j - i - 1).unsqueeze(1)
                ).squeeze(1)
                target_logit[t:t + 1024] = torch.where(
                    hit, gathered, target_logit[t:t + 1024])
                del gathered
            del logits, tgt, hit
        del lm_chunk
        torch.cuda.empty_cache()
    nll_tok = (run_max + torch.log(run_sum) - target_logit).double()
    del normed, flat_h, targets, run_max, run_sum, target_logit
    torch.cuda.empty_cache()
    out, tot_nll, tot_tok, offset = {}, 0.0, 0, 0
    for name, seqs in windows.items():
        n = len(seqs) * (SEQ_LEN - 1)
        nll = float(nll_tok[offset:offset + n].sum())
        out[name] = math.exp(nll / n)
        tot_nll += nll
        tot_tok += n
        offset += n
    del nll_tok
    out["pooled"] = math.exp(tot_nll / tot_tok)
    assert all(math.isfinite(v) for v in out.values()), out
    return out


# ---------- artefato ----------
def write_quant_header(f, name, rows, cols):
    nb = name.encode()
    f.write(struct.pack("<H", len(nb)))
    f.write(nb)
    f.write(struct.pack("<IIBB", rows, cols, qc.BITS, 1))


def write_codes_chunk(f, codes):
    """Codigos GPU -> arquivo em fatias de linhas (RAM = 1 fatia).
    cols par em todas as projecoes/embed/lm_head: fatia nao quebra
    nibble entre chunks."""
    assert codes.shape[1] % 2 == 0, codes.shape
    for i in range(0, codes.shape[0], 2048):
        f.write(qc.pack_codes(codes[i:i + 2048].cpu().numpy()))


def write_quant_record(f, name, codes, scales, signs):
    rows, cols = codes.shape
    write_quant_header(f, name, rows, cols)
    write_codes_chunk(f, codes)
    f.write(scales.cpu().half().numpy().tobytes())
    f.write(np.packbits((signs.cpu().numpy() > 0)).tobytes())


def write_raw_record(f, name, tensor_cpu):
    flat = tensor_cpu.reshape(-1).to(torch.bfloat16)
    nb = name.encode()
    f.write(struct.pack("<H", len(nb)))
    f.write(nb)
    f.write(struct.pack("<IIBB", flat.numel(), 1, 16, 2))
    f.write(flat.view(torch.uint16).numpy().tobytes())


def dummy_preflight(model_type):
    """API da sessao + nucleo torch sintetico, antes de baixar GBs."""
    config_cls, layer_cls = arch_classes(model_type)
    config = config_cls(hidden_size=256, intermediate_size=512,
                        num_hidden_layers=2, num_attention_heads=4,
                        num_key_value_heads=2, vocab_size=1000,
                        rms_norm_eps=1e-6, rope_theta=10000.0,
                        tie_word_embeddings=False)
    config._attn_implementation = "sdpa"
    config.use_cache = False
    with torch.device("meta"):
        probe = layer_cls(config, 0)
    tensors = {n: torch.randn(tuple(p.shape)) * 0.02
               for n, p in probe.named_parameters()}
    del probe
    layer = build_decoder_layer(layer_cls, config, 0, tensors)
    hidden = torch.randn(4, 16, 256, device=DEV, dtype=torch.bfloat16)
    out, hess = run_layer(layer, hidden, make_ctx(config, 16),
                          capture=True)
    assert out.shape == hidden.shape and torch.isfinite(out).all()
    assert hess["down_proj"].shape == (512, 512)
    del layer, hidden, out, tensors
    gc.collect()
    torch.cuda.empty_cache()
    g = torch.Generator(device=DEV).manual_seed(SEED)
    w = torch.randn(128, 512, generator=g, device=DEV) * 0.02
    x = torch.randn(1024, 512, generator=g, device=DEV)
    h = x.t() @ x / 1024 + 0.01 * torch.eye(512, device=DEV)
    signs = signs_for("dummy", 512)
    codes, scales, rec, info = qc.block_ldlq_int4_rht(
        torch, w.clone(), h.clone(), signs, want_proxy=True)
    assert codes is not None and math.isfinite(info["proxy"])
    assert int(codes.min()) >= -8 and int(codes.max()) <= 7
    back = qc.unpack_codes(qc.pack_codes(codes.cpu().numpy()), 128, 512)
    assert np.array_equal(back, codes.cpu().numpy())
    print(f"preflight dummy ok ({model_type}, proxy sintetico "
          f"{info['proxy']:.6f})", flush=True)
    del w, x, h, codes, scales, rec, hess
    gc.collect()
    torch.cuda.empty_cache()


def preflight(state):
    from huggingface_hub import HfApi, hf_hub_download
    try:
        cfg_path = hf_hub_download(MODEL_ID, "config.json",
                                   token=HF_TOKEN)
        idx_path = hf_hub_download(MODEL_ID,
                                   "model.safetensors.index.json",
                                   token=HF_TOKEN)
        info = HfApi().model_info(MODEL_ID, files_metadata=True,
                                  token=HF_TOKEN)
    except Exception as e:
        raise SystemExit(
            f"TRAVA acesso HF a {MODEL_ID}: {type(e).__name__}: {e}. "
            "Modelos Llama sao gated: aceite a licenca na conta HF e "
            "forneca HF_TOKEN (env ou Colab userdata). Sem veredito.")
    cfg = json.loads(Path(cfg_path).read_text())
    weight_map = json.loads(Path(idx_path).read_text())["weight_map"]
    hf_files = {s.rfilename: s.size for s in info.siblings
                if s.size and (s.rfilename.endswith(".safetensors")
                               or s.rfilename in (
                                   "config.json",
                                   "generation_config.json",
                                   "model.safetensors.index.json",
                                   "tokenizer.json",
                                   "tokenizer_config.json",
                                   "vocab.json", "merges.txt",
                                   "special_tokens_map.json"))}
    shard_bytes = sum(v for k, v in hf_files.items()
                      if k.endswith(".safetensors"))
    assert shard_bytes > 0
    assert cfg.get("tie_word_embeddings") is False, \
        "tie_word_embeddings != False: desenho nao se aplica"
    layers = cfg["num_hidden_layers"]
    qkeys = {proj_key(li, p) for li in range(layers) for p in PROJECTIONS}
    qkeys |= {"model.embed_tokens.weight", "lm_head.weight"}
    assert qkeys <= set(weight_map), sorted(qkeys - set(weight_map))[:5]
    dummy_preflight(cfg["model_type"])
    hidden, inter = cfg["hidden_size"], cfg["intermediate_size"]
    head_dim = cfg.get("head_dim") or hidden // cfg["num_attention_heads"]
    kv_dim = cfg["num_key_value_heads"] * head_dim
    qkv_bias = "model.layers.0.self_attn.q_proj.bias" in weight_map
    acc = qc.model_accounting(hidden, inter, layers, cfg["vocab_size"],
                              kv_dim, qkv_bias)
    assert acc["bpw"] <= BPW_BUDGET, acc
    assert shard_bytes / acc["artifact_bytes"] >= GATE_MIN_COMPRESSION
    free = shutil.disk_usage(OUT).free
    local_ok = SNAP_LOCAL.exists() and all(
        rt.file_ok(SNAP_LOCAL / k, v) for k, v in hf_files.items()
        if k.endswith(".safetensors"))
    # Snapshot baixa local a cada sessao (nunca no Drive).
    need = 2e9 + (0 if local_ok else shard_bytes)
    if not DRIVE_ROOT:
        need += acc["artifact_bytes"]
    assert free >= need, (f"disco local livre {free/1e9:.1f} GB < "
                          f"necessario {need/1e9:.1f} GB "
                          "(snapshot local+artefato)")
    if DRIVE_ROOT:
        # Drive so guarda artefato segmentado+manifest+resultados
        # (~7,6 GB): confere espaco p/ o que falta do artefato.
        done_bytes = ART_PATH.stat().st_size \
            if ART_PATH.exists() else 0
        remaining = max(0, acc["artifact_bytes"] - done_bytes)
        try:
            drive_free = shutil.disk_usage(DRIVE_ROOT).free
        except OSError:
            drive_free = None
        if drive_free is not None:
            print(f"Drive livre {drive_free/1e9:.1f} GB; artefato "
                  f"restante ~{remaining/1e9:.1f} GB (snapshot "
                  "fica local, fora do Drive)", flush=True)
            assert drive_free >= remaining + 2e8, (
                f"Drive livre {drive_free/1e9:.1f} GB < artefato "
                f"restante {remaining/1e9:.1f} GB + margem; "
                "libere espaco (~8 GB livres p/ a corrida)")
    state.update({"config": {k: cfg.get(k) for k in (
        "model_type", "hidden_size", "intermediate_size",
        "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "vocab_size", "rms_norm_eps",
        "rope_theta", "tie_word_embeddings")},
        "bf16_shard_bytes": shard_bytes, "hf_files": hf_files,
        "accounting": acc,
        "qkv_bias": qkv_bias, "kv_dim": kv_dim})
    print(f"preflight ok: {layers} camadas, bpw previsto "
          f"{acc['bpw']:.4f}, compressao prevista "
          f"{shard_bytes/acc['artifact_bytes']:.4f}x, disco livre "
          f"{free/1e9:.1f} GB", flush=True)
    return cfg


def download_snapshot(state):
    """Snapshot LOCAL a cada sessao (nunca no Drive: 29,6 GB nao
    cabe no gratuito de 15 GB). Download HF retomavel no disco
    da sessao: arquivo ja valido e pulado pelo snapshot_download
    e o tamanho de todos e conferido contra os metadados HF.
    Sessao nova baixa de novo; o que persiste no Drive e so o
    artefato segmentado + manifest/results/textos (~7,6 GB)."""
    from huggingface_hub import snapshot_download
    expected = state["hf_files"]
    if not all(rt.file_ok(SNAP_LOCAL / k, v)
               for k, v in expected.items()):
        print(f"baixando snapshot LOCAL p/ {SNAP_LOCAL} "
              "(retomavel; fora do Drive)", flush=True)
        snapshot_download(
            MODEL_ID, token=HF_TOKEN, local_dir=str(SNAP_LOCAL),
            allow_patterns=["config.json", "generation_config.json",
                            "model.safetensors.index.json",
                            "*.safetensors", "tokenizer*",
                            "vocab.json", "merges.txt",
                            "special_tokens_map.json"])
    bad = [k for k, v in expected.items()
           if not rt.file_ok(SNAP_LOCAL / k, v)]
    assert not bad, f"snapshot local incompleto/divergente: {bad}"
    ckpt = Checkpoint(SNAP_LOCAL)
    shard_bytes = sum((ckpt.dir / sh).stat().st_size
                      for sh in set(ckpt.weight_map.values()))
    # total_size do indice soma so tensores; disco inclui headers
    # JSON dos shards (diferenca observada: 66.592 B em 15 arquivos)
    assert ckpt.total_size <= shard_bytes \
        <= ckpt.total_size + 16 * 1024 * 1024, \
        (shard_bytes, ckpt.total_size)
    probe = ckpt.rows("model.embed_tokens.weight", 0, 2)
    assert not probe.is_meta and torch.isfinite(probe.float()).all()
    print(f"snapshot {SNAP_LOCAL} shards {shard_bytes} B "
          "(tamanhos conferidos)", flush=True)
    return ckpt, shard_bytes


# ---------- replay do artefato (retomada) ----------
def iter_records(path):
    return rt.iter_records(path, qc.BITS, qc.GROUP)
def _record_index(path):
    return {name: (rows, cols, kind, off)
            for name, rows, cols, bits, kind, off in iter_records(path)}


def _decode_rec_rows(f, rows, cols, off, i, j):
    """Reconstrucao exata das linhas [i:j) de um registro quant:
    codes x escalas fp16, inversa RHT com sinais do arquivo.
    Identica ao rec gravado na corrida original."""
    codes_len = math.ceil(rows * cols * qc.BITS / 8)
    scales_len = rows * math.ceil(cols / qc.GROUP) * 2
    f.seek(off + i * cols // 2)
    codes = qc.unpack_codes(f.read((j - i) * cols // 2), j - i, cols)
    f.seek(off + codes_len + i * (cols // qc.GROUP) * 2)
    scales = np.frombuffer(
        f.read((j - i) * (cols // qc.GROUP) * 2),
        dtype="<f2").astype(np.float32).reshape(j - i, cols // qc.GROUP)
    f.seek(off + codes_len + scales_len)
    signs_bits = np.unpackbits(
        np.frombuffer(f.read(math.ceil(cols / 8)), dtype=np.uint8)
    )[:cols]
    signs = torch.from_numpy(
        np.where(signs_bits > 0, 1.0, -1.0).astype(np.float32)).to(DEV)
    codes_t = torch.from_numpy(codes.astype(np.float32)).to(DEV)
    s_col = qc._scale_cols(torch, torch.from_numpy(scales).to(DEV), cols)
    rec = qc.rht_inverse(torch, codes_t * s_col, signs)
    del codes_t, s_col, signs
    return rec


def decode_record_rec(path, index, name):
    rows, cols, kind, off = index[name]
    assert kind == 1, name
    with open(path, "rb") as f:
        return _decode_rec_rows(f, rows, cols, off, 0, rows)


def replay_embed_hidden(path, index, cal, eval_seqs, hidden_sz):
    """Hidden inicial (cal/eval) a partir do embed ja gravado."""
    rows, cols, kind, off = index["embed"]
    ids_groups = [torch.tensor(seqs, device=DEV)
                  for seqs in (cal, eval_seqs)]
    cal_hidden = torch.zeros(len(cal), SEQ_LEN, hidden_sz,
                             device=DEV, dtype=torch.bfloat16)
    eval_hidden = torch.zeros(len(eval_seqs), SEQ_LEN, hidden_sz,
                              device=DEV, dtype=torch.bfloat16)
    with open(path, "rb") as f:
        for i in range(0, rows, VOCAB_CHUNK):
            j = min(i + VOCAB_CHUNK, rows)
            rec = _decode_rec_rows(f, rows, cols, off, i, j)
            _accumulate_embedding_chunk(
                [cal_hidden, eval_hidden], ids_groups,
                rec.to(torch.bfloat16), i)
            del rec
    del ids_groups
    torch.cuda.empty_cache()
    return cal_hidden, eval_hidden


def load_texts_cached(state):
    """Calibracao/janelas cacheadas no Drive (ids + SHA-256):
    sessao retomada nao depende de streaming de datasets."""
    import hashlib
    cache = STATE_DIR / "textos_cal_eval.json"
    finger = hashlib.sha256(json.dumps(
        [MODEL_ID, SEED, CAL_DOMAINS, CAL_SEQS_PER_DOMAIN,
         EVAL_WINDOWS], default=str).encode()).hexdigest()
    data = rt.load_json(cache)
    if data and data.get("fingerprint") == finger:
        payload = json.dumps([data["cal"], data["windows"]]).encode()
        assert hashlib.sha256(payload).hexdigest() == data["sha256"], \
            "cache de textos divergiu do hash"
        print("textos cal/eval do cache (hash conferido)", flush=True)
        return data["cal"], data["windows"]
    cal, windows = load_texts()
    payload = json.dumps([cal, windows]).encode()
    rt.atomic_write_json(cache, {
        "fingerprint": finger,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "cal": cal, "windows": windows})
    return cal, windows


def main():
    t0 = time.time()
    state = {"model": MODEL_ID, "family": "rht256_blockldlq_int4_sym_g128",
             "gate": {"min_compression": GATE_MIN_COMPRESSION,
                      "max_ppl_delta_pct": GATE_MAX_PPL_DELTA_PCT,
                      "bpw_budget": BPW_BUDGET},
             "cal_seqs": CAL_SEQS_PER_DOMAIN * len(CAL_DOMAINS),
             "hessian_mode": "sequencial_quantizado",
             "final_go_g0_approved": False,
             "resumable_state_dir": str(STATE_DIR)}
    cfg = preflight(state)
    save_partial(state)
    # manifest de retomada: fingerprint amarra modelo/metodo/gate/
    # calibracao/janelas/config; divergiu = nao mistura corridas.
    import hashlib
    finger = hashlib.sha256(json.dumps(
        [MODEL_ID, SEED, state["family"], state["gate"], CAL_DOMAINS,
         CAL_SEQS_PER_DOMAIN, EVAL_WINDOWS, state["config"],
         state["bf16_shard_bytes"]], default=str).encode()).hexdigest()
    manifest = rt.load_json(MANIFEST_PATH)
    if manifest is None:
        manifest = {"model": MODEL_ID, "fingerprint": finger,
                    "segments": [], "ppl_base": None,
                    "base_pass_s": None, "base_rss_peak_gb": None,
                    "diag": [], "layer_times_s": [], "phase": "inicio",
                    "sessions": 0}
    assert manifest["fingerprint"] == finger, (
        "manifest existente e de outra corrida/configuracao; "
        f"apague {STATE_DIR} manualmente p/ recomecar do zero")
    manifest["sessions"] = int(manifest.get("sessions", 0)) + 1
    valid, valid_len = rt.validate_segments(ART_PATH,
                                            manifest["segments"])
    if len(valid) < len(manifest["segments"]):
        print(f"retomada: {len(manifest['segments']) - len(valid)} "
              "segmento(s) invalido(s) descartado(s)", flush=True)
    manifest["segments"] = valid
    rt.truncate_file(ART_PATH, valid_len)
    done = {seg["name"] for seg in valid}
    rt.atomic_write_json(MANIFEST_PATH, manifest)
    print(f"sessao {manifest['sessions']}: segmentos validos "
          f"{sorted(done)} ({valid_len} B)", flush=True)
    ckpt, shard_bytes = download_snapshot(state)
    assert shard_bytes == state["bf16_shard_bytes"], \
        (shard_bytes, state["bf16_shard_bytes"])
    layers = cfg["num_hidden_layers"]
    hidden_sz, inter = cfg["hidden_size"], cfg["intermediate_size"]
    shapes = qc.proj_shapes(hidden_sz, inter, state["kv_dim"])
    for li in (0, layers - 1):
        for p in PROJECTIONS:
            assert ckpt.shape(proj_key(li, p)) == shapes[p], (li, p)
    assert ckpt.shape("model.embed_tokens.weight") == \
        (cfg["vocab_size"], hidden_sz)
    assert ckpt.shape("lm_head.weight") == (cfg["vocab_size"], hidden_sz)
    cal, windows = load_texts_cached(state)
    eval_seqs = [s for seqs in windows.values() for s in seqs]
    print(f"calibracao {len(cal)} seqs x {SEQ_LEN}; janelas "
          f"{[w['name'] for w in EVAL_WINDOWS]}", flush=True)
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(str(ckpt.dir), token=HF_TOKEN)
    config._attn_implementation = "sdpa"
    config.use_cache = False
    try:
        config.torch_dtype = torch.bfloat16
    except Exception:
        pass
    _, layer_cls = arch_classes(cfg["model_type"])
    ctx = make_ctx(config)
    eps = float(cfg["rms_norm_eps"])

    def checkpoint(phase):
        manifest["phase"] = phase
        rt.atomic_write_json(MANIFEST_PATH, manifest)
        state["segments_done"] = [s["name"]
                                  for s in manifest["segments"]]
        state["phase"] = phase
        save_partial(state)

    # ---- passe base BF16 (so eval, streaming total; cacheado) ----
    if manifest.get("ppl_base"):
        base = manifest["ppl_base"]
        state["ppl_base"] = base
        state["base_pass_s"] = manifest.get("base_pass_s")
        state["base_rss_peak_gb"] = manifest.get("base_rss_peak_gb")
        print("PPL base do manifest (passe pulado):",
              json.dumps(base), flush=True)
    else:
        t_base = time.time()
        rss_peak = rss_gb()
        eval_hidden, = embed_hidden_streaming(ckpt, [eval_seqs],
                                              hidden_sz)
        rss_peak = max(rss_peak, rss_gb())
        print(f"BF16 embed ok RSS {rss_gb():.2f} GB", flush=True)
        for li in range(layers):
            layer = build_decoder_layer_streaming(layer_cls, config,
                                                  li, ckpt)
            eval_hidden, _ = run_layer(layer, eval_hidden, ctx)
            del layer
            release_memory()
            rss_peak = max(rss_peak, rss_gb())
            if li % 8 == 7 or li == layers - 1:
                print(f"BF16 camada {li} elapsed {time.time()-t0:.0f}s "
                      f"RSS {rss_gb():.2f} GB pico {rss_peak:.2f} GB",
                      flush=True)
        base = final_ppl(
            eval_hidden, windows, ckpt.tensor("model.norm.weight"),
            lambda i, j: ckpt.rows_gpu("lm_head.weight", i, j,
                                       dtype=torch.bfloat16),
            cfg["vocab_size"], eps)
        del eval_hidden
        release_memory()
        rss_peak = max(rss_peak, rss_gb())
        manifest["ppl_base"] = base
        manifest["base_pass_s"] = time.time() - t_base
        manifest["base_rss_peak_gb"] = rss_peak
        state["ppl_base"] = base
        state["base_pass_s"] = manifest["base_pass_s"]
        state["base_rss_peak_gb"] = rss_peak
        checkpoint("ppl_base_ok")
        print("PPL base BF16:", json.dumps(base, indent=1), flush=True)

    # ---- passe quant sequencial + artefato segmentado ----
    diag = list(manifest.get("diag", []))
    layer_times = list(manifest.get("layer_times_s", []))
    t_quant = time.time()
    vocab = cfg["vocab_size"]
    art_f = open(ART_PATH, "r+b" if ART_PATH.exists() else "w+b")
    art_f.seek(valid_len)
    writer = rt.SegmentWriter(art_f, valid_len)
    try:
        if "magic" not in done:
            writer.begin("magic")
            writer.write(b"HPSINF01")
            manifest["segments"].append(writer.end())
            done.add("magic")
            checkpoint("magic")
        # embed RTN-RHT streaming (ou replay do gravado)
        if "embed" in done:
            index = _record_index(ART_PATH)
            cal_hidden, eval_hidden = replay_embed_hidden(
                ART_PATH, index, cal, eval_seqs, hidden_sz)
            print(f"embed replay ok elapsed {time.time()-t0:.0f}s",
                  flush=True)
        else:
            writer.begin("embed")
            signs_e = signs_for("embed", hidden_sz)
            write_quant_header(writer, "embed", vocab, hidden_sz)
            ids_groups = [torch.tensor(seqs, device=DEV)
                          for seqs in (cal, eval_seqs)]
            cal_hidden = torch.zeros(len(cal), SEQ_LEN, hidden_sz,
                                     device=DEV, dtype=torch.bfloat16)
            eval_hidden = torch.zeros(len(eval_seqs), SEQ_LEN,
                                      hidden_sz, device=DEV,
                                      dtype=torch.bfloat16)
            scales_all = []
            for i in range(0, vocab, VOCAB_CHUNK):
                j = min(i + VOCAB_CHUNK, vocab)
                W = ckpt.rows_gpu("model.embed_tokens.weight", i, j,
                                  dtype=torch.float32)
                codes, scales, rec = qc.rtn_int4_rht(torch, W, signs_e)
                write_codes_chunk(writer, codes)
                scales_all.append(scales.cpu())
                _accumulate_embedding_chunk(
                    [cal_hidden, eval_hidden], ids_groups,
                    rec.to(torch.bfloat16), i)
                del W, codes, scales, rec
            writer.write(torch.cat(scales_all).half().numpy().tobytes())
            writer.write(np.packbits(
                (signs_e.cpu().numpy() > 0)).tobytes())
            del scales_all, ids_groups, signs_e
            manifest["segments"].append(writer.end())
            done.add("embed")
            checkpoint("embed_ok")
            release_memory()
            print(f"embed quantizado elapsed {time.time()-t0:.0f}s "
                  f"RSS {rss_gb():.2f} GB", flush=True)
        for li in range(layers):
            seg_name = f"layer{li}"
            if seg_name in done:
                # replay: reconstrucoes do artefato, hidden avanca
                index = _record_index(ART_PATH)
                recs = {}
                for proj in PROJECTIONS:
                    sub = "self_attn" if proj in (
                        "q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
                    rec = decode_record_rec(ART_PATH, index,
                                            f"{li}.{proj}")
                    recs[f"{sub}.{proj}.weight"] = rec.to(torch.bfloat16)
                    del rec
                layer = build_decoder_layer_streaming(
                    layer_cls, config, li, ckpt, overrides=recs)
                del recs
                cal_hidden, _ = run_layer(layer, cal_hidden, ctx)
                eval_hidden, _ = run_layer(layer, eval_hidden, ctx)
                del layer
                release_memory()
                print(f"camada {li} replay ok elapsed "
                      f"{time.time()-t0:.0f}s", flush=True)
                continue
            tl = time.time()
            writer.begin(seg_name)
            layer = build_decoder_layer_streaming(layer_cls, config,
                                                  li, ckpt)
            _, hess = run_layer(layer, cal_hidden, ctx, capture=True)
            del layer
            release_memory()
            recs = {}
            for proj in PROJECTIONS:
                W = ckpt.float_gpu(proj_key(li, proj))
                H = hess[H_ALIAS.get(proj, proj)]  # ja na GPU
                signs = signs_for(f"{li}.{proj}", W.shape[1])
                codes, scales, rec, info = qc.block_ldlq_int4_rht(
                    torch, W, H, signs)
                if codes is None:
                    checkpoint(f"abort_ldlq_{li}_{proj}")
                    raise SystemExit(
                        f"ABORT LDLQ falhou {li}.{proj} (damp esgotado), "
                        "sem fallback, sem veredito")
                write_quant_record(writer, f"{li}.{proj}", codes,
                                   scales, signs)
                sub = "self_attn" if proj in ("q_proj", "k_proj",
                                              "v_proj", "o_proj") \
                    else "mlp"
                recs[f"{sub}.{proj}.weight"] = rec.to(torch.bfloat16)
                diag.append({"layer": li, "proj": proj,
                             "rel_fro": info["rel_fro"],
                             "damp_used": info["damp_used"]})
                del W, codes, scales, rec, signs
                if proj in ("v_proj", "o_proj", "up_proj", "down_proj"):
                    del hess[H_ALIAS.get(proj, proj)], H
            del hess
            release_memory()
            prefix = f"model.layers.{li}."
            write_raw_record(writer, f"{li}.input_layernorm",
                             ckpt.tensor(prefix
                                         + "input_layernorm.weight"))
            write_raw_record(
                writer, f"{li}.post_attention_layernorm",
                ckpt.tensor(prefix + "post_attention_layernorm.weight"))
            if state["qkv_bias"]:
                for nm, key in (("q_bias", "self_attn.q_proj.bias"),
                                ("k_bias", "self_attn.k_proj.bias"),
                                ("v_bias", "self_attn.v_proj.bias")):
                    write_raw_record(writer, f"{li}.{nm}",
                                     ckpt.tensor(prefix + key))
            layer = build_decoder_layer_streaming(
                layer_cls, config, li, ckpt, overrides=recs)
            del recs
            cal_hidden, _ = run_layer(layer, cal_hidden, ctx)
            eval_hidden, _ = run_layer(layer, eval_hidden, ctx)
            del layer
            release_memory()
            manifest["segments"].append(writer.end())
            done.add(seg_name)
            layer_times.append(time.time() - tl)
            manifest["diag"] = diag
            manifest["layer_times_s"] = layer_times
            state.update({"layer_times_s": layer_times,
                          "diag_tail": diag[-7:], "rss_gb": rss_gb()})
            checkpoint(f"camada_{li}_ok")
            print(f"camada {li} {layer_times[-1]:.1f}s elapsed "
                  f"{time.time()-t0:.0f}s RSS {rss_gb():.1f} GB",
                  flush=True)
            remaining = layers - li - 1
            if remaining and layer_times:
                projected = (time.time() - t0) + float(
                    np.mean(layer_times)) * remaining + 600
                if projected > TOTAL_BUDGET_S:
                    checkpoint(f"orcamento_camada_{li}")
                    raise SystemExit(
                        f"ABORT orcamento camada {li}: projetado "
                        f"{projected:.0f}s > {TOTAL_BUDGET_S:.0f}s, "
                        "checkpoint salvo no Drive, sem veredito; "
                        "reexecute o notebook p/ retomar")
        # lm_head LDLQ-RHT (ou decode do gravado)
        if "lm_head" in done:
            index = _record_index(ART_PATH)
            lm_rec = decode_record_rec(
                ART_PATH, index, "lm_head").to(torch.bfloat16)
            del cal_hidden
            release_memory()
            print("lm_head do artefato (segmento validado)",
                  flush=True)
        else:
            writer.begin("lm_head")
            write_raw_record(writer, "final_norm",
                             ckpt.tensor("model.norm.weight"))
            norm_w = ckpt.tensor("model.norm.weight").to(
                DEV, dtype=torch.bfloat16)
            H_lm = torch.zeros(hidden_sz, hidden_sz, device=DEV,
                               dtype=torch.float32)
            n_tok_cal = cal_hidden.shape[0] * SEQ_LEN
            for b in range(0, cal_hidden.shape[0], BATCH):
                x = rms_norm(cal_hidden[b:b + BATCH], norm_w, eps)
                x = x.reshape(-1, hidden_sz).float()
                H_lm += (x.t() @ x) / n_tok_cal
                del x
            del cal_hidden, norm_w
            release_memory()
            W = ckpt.float_gpu("lm_head.weight")
            signs_lm = signs_for("lm_head", hidden_sz)
            codes, scales, rec, info = qc.block_ldlq_int4_rht(
                torch, W, H_lm, signs_lm)
            if codes is None:
                checkpoint("abort_ldlq_lm_head")
                raise SystemExit("ABORT LDLQ falhou lm_head, "
                                 "sem veredito")
            write_quant_record(writer, "lm_head", codes, scales,
                               signs_lm)
            diag.append({"layer": -1, "proj": "lm_head",
                         "rel_fro": info["rel_fro"],
                         "damp_used": info["damp_used"]})
            del W, H_lm, codes, scales, signs_lm
            release_memory()
            lm_rec = rec.to(torch.bfloat16)
            del rec
            manifest["segments"].append(writer.end())
            done.add("lm_head")
            manifest["diag"] = diag
            checkpoint("lm_head_ok")
            release_memory()
    finally:
        art_f.close()
    quant_s = time.time() - t_quant
    art_bytes = ART_PATH.stat().st_size
    predicted = state["accounting"]["artifact_bytes"]
    assert art_bytes == predicted, (art_bytes, predicted)
    compression = shard_bytes / art_bytes
    bpw = art_bytes * 8 / state["accounting"]["params"]
    quant = final_ppl(eval_hidden, windows,
                      ckpt.tensor("model.norm.weight"),
                      lambda i, j: lm_rec[i:j], cfg["vocab_size"], eps)
    del eval_hidden, lm_rec
    deltas = {k: (quant[k] / base[k] - 1) * 100 for k in base}
    gate = compression >= GATE_MIN_COMPRESSION and bpw <= BPW_BUDGET \
        and all(deltas[k] <= GATE_MAX_PPL_DELTA_PCT for k in deltas)
    rels = [d["rel_fro"] for d in diag]
    res = {"model": MODEL_ID, "family": state["family"],
           "cal_seqs": len(cal), "bf16_shard_bytes": shard_bytes,
           "artifact_bytes": art_bytes, "predicted_bytes": predicted,
           "compression_x": compression, "bpw": bpw,
           "params": state["accounting"]["params"],
           "ppl_base": base, "ppl_quant": quant, "delta_pct": deltas,
           "gate_pass": bool(gate), "final_go_g0_approved": False,
           "diag_rel_fro_mean": float(np.mean(rels)),
           "diag_rel_fro_max": float(np.max(rels)),
           "damp_escalations": sum(1 for d in diag
                                   if d["damp_used"] != qc.DAMP),
           "diag": diag, "layer_times_s": layer_times,
           "base_pass_s": state["base_pass_s"], "quant_pass_s": quant_s,
           "base_rss_peak_gb": state.get("base_rss_peak_gb"),
           "sessions": manifest["sessions"],
           "segments": manifest["segments"],
           "elapsed_s": time.time() - t0}
    rt.atomic_write_json(OUT / "results.json", res)
    rt.atomic_write_json(STATE_DIR / "results.json", res)
    checkpoint("concluido")
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("diag", "segments")}, indent=1),
          flush=True)
    print("GATE", "PASSOU" if gate else "NAO PASSOU",
          "(FINAL_GO/G0 seguem nao aprovados)", flush=True)
    print("RESULTS_JSON", STATE_DIR / "results.json", flush=True)
if __name__ == "__main__":
    main()
