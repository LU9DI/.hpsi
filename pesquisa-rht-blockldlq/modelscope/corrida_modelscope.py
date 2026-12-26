# HPSI nova familia -- variante MODELSCOPE A10 24GB (21/12/2026).
# Base: sessao-curta (metodo/gate/calibracao/janelas identicos).
# Otimizacao de infra: estado+cache de shards+HF_HOME persistentes
# em /mnt/workspace (100GB): desconexao/capacidade nao rebaixa
# shard ja baixado; artefato 7,6GB+hidden 0,16GB+shards restantes
# cabem com folga. Sem parada suave (quota 36h): rodar continuo e
# DESLIGAR a instancia ao terminar p/ nao consumir quota ociosa.
# RHT bloco-256 + BlockLDLQ/GPTQ, INT4 simetrico pos-rotacao g128,
# embed RTN-RHT e lm_head LDLQ-RHT, tudo a ~4,13 bpw (teto 4,25).
# Gate INALTERADO: >=3,50x bytes medidos em arquivo vs shards BF16 e
# PPL <=+5% em cada janela e pooled, mesma corrida, PPL sobre a
# reconstrucao exata do artefato (codes x escalas, inversa RHT).
# Metodo/calibracao/janelas/gate identicos a retomavel e ao
# pre-registro. FINAL_GO/G0 NAO aprovados por esta corrida.
# Um modelo por sessao: HPSI_MODEL=Qwen/Qwen2.5-14B (default),
# meta-llama/Llama-3.1-8B ou meta-llama/Llama-2-13b-hf (gated:
# exige HF_TOKEN com licenca aceita; preflight falha cedo sem ele).
# Memoria (fix OOM RAM Colab): seek+read em chunks sem mmap,
# embed/lm_head nunca inteiros em RAM, Hessianas na GPU.
#
# ADENDO DE INFRAESTRUTURA (sessao curta, nao de metodo): o Colab
# gratuito caiu em 5-15 min nas duas contas (cota esgotada) e a
# retomavel baixava o snapshot inteiro de 29,6 GB e rodava o passe
# BF16 base inteiro ANTES do primeiro segmento: desconexao = zero
# progresso. Aqui: (1) download sob demanda por shard (so config +
# indice no inicio; cada tensor baixa so o shard que o contem, com
# cache local e remocao apos o ultimo uso conhecido); (2) passe
# unico entrelacado por camada: hidden base BF16 (eval) e hidden
# quantizado (cal+eval) avancam na mesma camada com os pesos ja
# carregados, segmento + manifest gravados imediatamente, sem
# passe base separado; (3) hidden base persistido no Drive
# (160 MiB, tag+SHA-256) porque nao e reconstruivel do artefato;
# hidden quantizado segue replay do artefato, sem rebaixar shards
# de camadas gravadas. Estado em pasta separada da retomavel
# (hpsi_nova_familia_sessao_curta): nao mistura corridas.
#
# Por que o entrelacamento nao muda o resultado: hidden base e
# hidden quantizado sao independentes (nenhum le o outro; a
# Hessiana de calibracao depende so do hidden quantizado, a PPL
# base so do hidden base e do lm_head BF16). Dentro de cada passe
# a ordem de operacoes e a mesma da versao em dois passes (embed,
# camadas 0..47 na ordem, norm, lm_head; mesmos sinais/seeds,
# mesma calibracao, mesmos batches). Intercalar operacoes do
# outro passe entre camadas nao altera nenhuma entrada de kernel.
# Ressalva honesta: igualdade bit a bit assume kernels
# deterministicos na mesma GPU, como ja valia p/ replay/retomada.
#
# CORRECAO DE IMPLEMENTACAO (nao e o entrelacamento): na retomavel
# e na corrida original, run_layer(capture=True) avancava o
# cal_hidden IN-PLACE pela camada BF16 e depois o passe quantizado
# avancava de novo pela camada reconstruida (duplo avanco por
# camada), enquanto o replay da retomada avancava so pela
# reconstruida: corrida fresca != retomada, e ambas != metodo
# pre-registrado ("hidden de calibracao avanca pelas camadas ja
# quantizadas"). Aqui a captura preserva a entrada
# (preserve_input: forward e hooks identicos, batch restaurado
# exato apos o forward), que e a semantica do pre-registro e do
# replay. Consequencia honesta: os codigos a partir da camada 1
# diferem dos que a retomavel fresca produziria; nenhuma corrida
# decisiva completou ate aqui, nenhum resultado medido e
# invalidado. Gate/metodo/calibracao nao mudam.
import ctypes, gc, json, math, os, shutil, struct, sys, time
from pathlib import Path

os.environ.setdefault("MALLOC_ARENA_MAX", "2")
import numpy as np
import torch

torch.set_num_threads(4)  # 8 cores ModelScope

sys.path.insert(0, str(Path(__file__).parent) if "__file__" in globals()
                else "/mnt/workspace/hpsi_code")
import lazy_shards as lz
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
SESSION_BUDGET_S = float(os.environ.get(
    "HPSI_SESSION_BUDGET_S", "0"))  # 0=sem parada suave; notebook: 480
BATCH = 4
VOCAB_CHUNK = 16384        # linhas de embed/lm_head por leitura
MAX_CHUNK_ELEMS = 1 << 23  # teto por chunk CPU->GPU (~8 MB BF16)
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj",
               "gate_proj", "up_proj", "down_proj")
H_ALIAS = {"k_proj": "q_proj", "v_proj": "q_proj", "up_proj": "gate_proj"}
_ws = Path(os.environ.get("HPSI_WORKSPACE", "/mnt/workspace"))
OUT = (_ws / "hpsi_nf_out") if _ws.exists() else Path("hpsi_nf_out")
OUT.mkdir(parents=True, exist_ok=True)
# Estado persistente ModelScope: /mnt/workspace (sobrevive a
# parada da instancia; fora dele perde). HPSI_STATE_ROOT
# sobrescreve (testes). DRIVE_ROOT mantido como nome interno.
_drive_env = os.environ.get("HPSI_STATE_ROOT") or os.environ.get("HPSI_DRIVE_ROOT")
DRIVE_ROOT = Path(_drive_env) if _drive_env else (
    _ws if _ws.exists() else None)
_SLUG = MODEL_ID.replace("/", "_")
STATE_DIR = (DRIVE_ROOT / "hpsi_nova_familia_modelscope" / _SLUG) \
    if DRIVE_ROOT else (OUT / f"state-sessao-curta-{_SLUG}")
STATE_DIR.mkdir(parents=True, exist_ok=True)
ART_PATH = STATE_DIR / "hpsi_nova_familia.packed"
MANIFEST_PATH = STATE_DIR / "manifest.json"
# Shards no cache PERSISTENTE /mnt/workspace: so os necessarios
# (lazy, eviccao apos ultimo uso), mas o que ja baixou sobrevive
# a parada/desconexao e nao rebaixa na retomada.
SHARD_CACHE = OUT / "shards"
BASE_HIDDEN_PATH = STATE_DIR / "base_hidden.bin"
print(f"estado retomavel em {STATE_DIR} "
      f"({'persistente /mnt/workspace' if DRIVE_ROOT else 'SEM persistente: so local'})",
      flush=True)
os.environ.setdefault("HF_HOME", str(OUT / "hf_home"))
torch.manual_seed(SEED)
np.random.seed(SEED)
assert torch.cuda.is_available(), \
    "GPU obrigatoria (ModelScope: instancia GPU gratuita)"
assert torch.cuda.get_device_properties(0).total_memory >= 22 * 2**30, \
    "GPU <22GiB: nao e A10 24GB do ModelScope"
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
    # Tokenizer: arquivos pequenos via HF (nao baixa shard nenhum).
    tok = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)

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


class LazyCheckpoint:
    """Checkpoint BF16 sob demanda: nenhum shard baixa antes de um
    tensor dele ser lido de verdade.

    shape(key) responde da config (shapes derivados), sem baixar;
    a primeira leitura de um tensor baixa so o shard que o contem
    (hf_hub_download, cache local da sessao, tamanho conferido) e
    confere o header safetensors contra a shape derivada. Leitura
    continua seek+read em chunks, sem mmap (fix OOM RAM do Colab).
    evict_after(segmento) fecha leitores e remove shards cujo
    ultimo uso conhecido passou (plano em lazy_shards.ShardPlan)."""

    def __init__(self, weight_map, total_size, cfg, kv_dim, qkv_bias,
                 store):
        self.weight_map = weight_map
        self.total_size = total_size
        self.store = store
        self._shapes = lz.derived_shapes(cfg, kv_dim, qkv_bias)
        self._readers = {}
        store.on_evict = self._close_reader

    def _close_reader(self, shard):
        reader = self._readers.pop(shard, None)
        if reader is not None:
            reader.close()

    def _reader(self, key):
        shard = self.weight_map[key]
        if shard not in self._readers:
            path = self.store.ensure_shard(shard)
            reader = qc.RawSafetensors(path)
            # header conferido contra a shape derivada da config
            for k, shape in self._shapes.items():
                if self.weight_map.get(k) == shard and k in reader.entries:
                    assert reader.shape(k) == shape, (k, reader.shape(k),
                                                      shape)
            self._readers[shard] = reader
        return self._readers[shard]

    def shape(self, key):
        return self._shapes[key]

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
        """Linhas [i:j) direto p/ GPU em chunks; RAM = 1 chunk.
        Baixa o shard do tensor se ainda nao estiver no cache."""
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
def run_layer(layer, hidden, ctx, capture=False,
              preserve_input=False):
    """Forward sequencial IN-PLACE por batch (sem segundo buffer de
    hidden: cal 128x512x5120 BF16 = 671 MB na GPU). Batch e
    independente, entao sobrescrever apos o forward e exato.
    capture: Hessianas acumuladas e mantidas NA GPU (down_proj
    13824^2 float32 = 764 MB; copia p/ CPU era ~1,1 GB de RAM).
    preserve_input: restaura cada batch exato apos o forward (a
    captura de Hessiana NAO avanca o hidden de calibracao; quem
    avanca e a camada reconstruida, como no pre-registro e no
    replay. Forward/hooks identicos; batch e independente)."""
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
            saved = hidden[b:b + BATCH].clone() if preserve_input else None
            out = layer(hidden_states=hidden[b:b + BATCH],
                        attention_mask=ctx["attention_mask"],
                        position_ids=ctx["position_ids"],
                        position_embeddings=ctx["position_embeddings"],
                        use_cache=False)
            hidden[b:b + BATCH].copy_(
                out[0] if isinstance(out, tuple) else out)
            if saved is not None:
                hidden[b:b + BATCH].copy_(saved)
                del saved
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
    index = json.loads(Path(idx_path).read_text())
    weight_map = index["weight_map"]
    total_size = index["metadata"]["total_size"]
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
    # total_size do indice soma so tensores; shards incluem headers
    # JSON (diferenca observada: 66.592 B). Conferencia por
    # metadados, sem baixar shard nenhum no preflight.
    assert total_size <= shard_bytes <= total_size + 16 * 1024 * 1024, \
        (shard_bytes, total_size)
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
    plan = lz.ShardPlan(weight_map, layers)
    shard_sizes = {k: v for k, v in hf_files.items()
                   if k.endswith(".safetensors")}
    # Disco local: cache de poucos shards (eviccao apos ultimo uso)
    # + margem; nunca o snapshot inteiro de uma vez.
    need = 2 * max(shard_sizes.values()) + 2e9
    if not DRIVE_ROOT:
        need += acc["artifact_bytes"]
    assert free >= need, (f"disco local livre {free/1e9:.1f} GB < "
                          f"necessario {need/1e9:.1f} GB "
                          "(cache de shards+artefato)")
    if DRIVE_ROOT:
        # Persistente guarda artefato segmentado (~7,6 GB) + hidden base
        # (160 MiB) + manifest/resultados: confere o que falta.
        done_bytes = ART_PATH.stat().st_size \
            if ART_PATH.exists() else 0
        remaining = max(0, acc["artifact_bytes"] - done_bytes) \
            + lz.base_hidden_bytes(32, SEQ_LEN, hidden)
        try:
            drive_free = shutil.disk_usage(DRIVE_ROOT).free
        except OSError:
            drive_free = None
        if drive_free is not None:
            print(f"Persistente livre {drive_free/1e9:.1f} GB; restante "
                  f"~{remaining/1e9:.1f} GB (shards ficam locais, "
                  "persistente)", flush=True)
            assert drive_free >= remaining + 2e8, (
                f"Persistente livre {drive_free/1e9:.1f} GB < artefato "
                f"restante {remaining/1e9:.1f} GB + margem; "
                "libere espaco em /mnt/workspace")
    state.update({"config": {k: cfg.get(k) for k in (
        "model_type", "hidden_size", "intermediate_size",
        "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "vocab_size", "rms_norm_eps",
        "rope_theta", "tie_word_embeddings")},
        "bf16_shard_bytes": shard_bytes, "hf_files": hf_files,
        "accounting": acc, "shard_plan": plan.describe(shard_sizes),
        "qkv_bias": qkv_bias, "kv_dim": kv_dim})
    first = plan.shards_for_segment("embed")
    print(f"preflight ok: {layers} camadas, bpw previsto "
          f"{acc['bpw']:.4f}, compressao prevista "
          f"{shard_bytes/acc['artifact_bytes']:.4f}x, disco livre "
          f"{free/1e9:.1f} GB; shards {len(shard_sizes)} "
          f"({min(shard_sizes.values())/1e9:.2f}-"
          f"{max(shard_sizes.values())/1e9:.2f} GB); primeiro "
          f"segmento (embed) baixa so {first} = "
          f"{sum(shard_sizes[x] for x in first)/1e9:.2f} GB",
          flush=True)
    return cfg, weight_map, total_size, cfg_path


def make_checkpoint(state, cfg, weight_map, total_size):
    """Checkpoint lazy: nenhum shard baixa aqui. Cada tensor baixa
    so o shard que o contem, na primeira leitura, p/ o cache local
    da sessao (hf_hub_download retomavel, tamanho conferido)."""
    from huggingface_hub import hf_hub_download
    plan = lz.ShardPlan(weight_map, cfg["num_hidden_layers"])
    shard_sizes = {k: v for k, v in state["hf_files"].items()
                   if k.endswith(".safetensors")}

    def downloader(filename, dest):
        print(f"baixando shard {filename} "
              f"({shard_sizes.get(filename, 0)/1e9:.2f} GB) sob "
              "demanda...", flush=True)
        got = hf_hub_download(MODEL_ID, filename, token=HF_TOKEN,
                              local_dir=str(SHARD_CACHE))
        assert Path(got) == dest, (got, dest)

    store = lz.ShardStore(SHARD_CACHE, plan, shard_sizes, downloader)
    ckpt = LazyCheckpoint(weight_map, total_size, cfg, state["kv_dim"],
                          state["qkv_bias"], store)
    return ckpt, plan, store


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


def decode_raw_record(path, index, name):
    """Registro cru BF16 do artefato -> tensor CPU (normas/biases/
    final_norm). Bytes identicos aos do checkpoint: replay nao
    precisa baixar shard de camada ja gravada."""
    rows, cols, kind, off = index[name]
    assert kind == 2 and cols == 1, name
    with open(path, "rb") as f:
        f.seek(off)
        raw = f.read(rows * 2)
    return torch.from_numpy(
        np.frombuffer(raw, dtype="<u2").copy()).view(torch.bfloat16)


def replay_layer_tensors(path, index, li, qkv_bias):
    """Todos os parametros da camada reconstruida, so do artefato:
    projecoes decodificadas (codes x escalas, inversa RHT) +
    normas/biases crus gravados. Nenhum download."""
    tensors = {}
    for proj in PROJECTIONS:
        sub = "self_attn" if proj in ("q_proj", "k_proj", "v_proj",
                                      "o_proj") else "mlp"
        rec = decode_record_rec(path, index, f"{li}.{proj}")
        tensors[f"{sub}.{proj}.weight"] = rec.to(torch.bfloat16)
        del rec
    tensors["input_layernorm.weight"] = decode_raw_record(
        path, index, f"{li}.input_layernorm")
    tensors["post_attention_layernorm.weight"] = decode_raw_record(
        path, index, f"{li}.post_attention_layernorm")
    if qkv_bias:
        for nm, param in (("q_bias", "self_attn.q_proj.bias"),
                          ("k_bias", "self_attn.k_proj.bias"),
                          ("v_bias", "self_attn.v_proj.bias")):
            tensors[param] = decode_raw_record(path, index,
                                               f"{li}.{nm}")
    return tensors


def load_texts_cached(state):
    """Calibracao/janelas cacheadas no persistente (ids + SHA-256):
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
             "variant": "sessao_curta_v1",
             "gate": {"min_compression": GATE_MIN_COMPRESSION,
                      "max_ppl_delta_pct": GATE_MAX_PPL_DELTA_PCT,
                      "bpw_budget": BPW_BUDGET},
             "cal_seqs": CAL_SEQS_PER_DOMAIN * len(CAL_DOMAINS),
             "hessian_mode": "sequencial_quantizado",
             "capture_preserves_cal_hidden": True,
             "session_budget_s": SESSION_BUDGET_S,
             "final_go_g0_approved": False,
             "resumable_state_dir": str(STATE_DIR)}
    cfg, weight_map, total_size, cfg_path = preflight(state)
    save_partial(state)
    # manifest: fingerprint amarra modelo/metodo/gate/calibracao/
    # janelas/config/variante; divergiu = nao mistura corridas.
    import hashlib
    finger = hashlib.sha256(json.dumps(
        [MODEL_ID, SEED, state["family"], state["variant"],
         state["gate"], CAL_DOMAINS, CAL_SEQS_PER_DOMAIN,
         EVAL_WINDOWS, state["config"], state["bf16_shard_bytes"]],
        default=str).encode()).hexdigest()
    manifest = rt.load_json(MANIFEST_PATH)
    if manifest is None:
        manifest = {"model": MODEL_ID, "fingerprint": finger,
                    "segments": [], "ppl_base": None,
                    "base_hidden": None, "diag": [],
                    "layer_times_s": [], "segment_times_s": {},
                    "phase": "inicio", "sessions": 0}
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
    layers = cfg["num_hidden_layers"]
    order = [seg for seg in lz.segment_order(layers) if seg != "final"]
    assert [seg["name"] for seg in valid] == order[:len(valid)], (
        "segmentos fora da ordem esperada", [s["name"] for s in valid])
    rt.atomic_write_json(MANIFEST_PATH, manifest)
    print(f"sessao {manifest['sessions']}: segmentos validos "
          f"{[s['name'] for s in valid]} ({valid_len} B)", flush=True)
    ckpt, plan, store = make_checkpoint(state, cfg, weight_map,
                                        total_size)
    shard_bytes = state["bf16_shard_bytes"]
    hidden_sz, inter, vocab = (cfg["hidden_size"],
                               cfg["intermediate_size"],
                               cfg["vocab_size"])
    shapes = qc.proj_shapes(hidden_sz, inter, state["kv_dim"])
    for li in (0, layers - 1):
        for proj in PROJECTIONS:
            assert ckpt.shape(proj_key(li, proj)) == shapes[proj]
    assert ckpt.shape("model.embed_tokens.weight") == (vocab, hidden_sz)
    assert ckpt.shape("lm_head.weight") == (vocab, hidden_sz)
    cal, windows = load_texts_cached(state)
    eval_seqs = [s for seqs in windows.values() for s in seqs]
    print(f"calibracao {len(cal)} seqs x {SEQ_LEN}; janelas "
          f"{[w['name'] for w in EVAL_WINDOWS]}; elapsed "
          f"{time.time()-t0:.0f}s, downloads ate aqui: "
          f"{store.downloaded()}", flush=True)
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(str(Path(cfg_path).parent))
    config._attn_implementation = "sdpa"
    config.use_cache = False
    try:
        config.torch_dtype = torch.bfloat16
    except Exception:
        pass
    _, layer_cls = arch_classes(cfg["model_type"])
    ctx = make_ctx(config)
    eps = float(cfg["rms_norm_eps"])
    base_ckpt = lz.BaseHiddenCheckpoint(BASE_HIDDEN_PATH)
    # diag/tempos so dos segmentos validos (cauda invalidada na
    # retomada nao pode duplicar entradas ao regravar a camada)
    valid_layers = sum(1 for seg in done if seg.startswith("layer"))
    diag = list(manifest.get("diag", []))[
        :valid_layers * len(PROJECTIONS)
        + (1 if "lm_head" in done else 0)]
    layer_times = list(manifest.get("layer_times_s", []))[:valid_layers]
    segment_times = {k: v for k, v in
                     manifest.get("segment_times_s", {}).items()
                     if k in done}
    segments_this_session = 0
    base_hidden = None
    cal_hidden = eval_hidden = None
    need_cal = "lm_head" not in done

    def checkpoint(phase):
        manifest["phase"] = phase
        manifest["diag"] = diag
        manifest["layer_times_s"] = layer_times
        manifest["segment_times_s"] = segment_times
        rt.atomic_write_json(MANIFEST_PATH, manifest)
        state["segments_done"] = [s["name"]
                                  for s in manifest["segments"]]
        state["phase"] = phase
        state["downloads_this_session"] = store.log
        state["shards_cached"] = store.cached()
        save_partial(state)

    def save_base_hidden(after_segment):
        """Persiste hidden base (160 MiB) apos o segmento estar no
        manifest. Se morrer entre segmento e hidden, a retomada
        faz catch-up de 1 segmento com o shard BF16."""
        t_h = time.time()
        data = base_hidden.detach().cpu().contiguous() \
            .view(torch.uint16).numpy().tobytes()
        assert len(data) == lz.base_hidden_bytes(
            len(eval_seqs), SEQ_LEN, hidden_sz)
        manifest["base_hidden"] = base_ckpt.write(data, after_segment)
        del data
        checkpoint(f"base_hidden_{after_segment}")
        print(f"hidden base salvo apos {after_segment}: "
              f"{manifest['base_hidden']['bytes']} B em "
              f"{time.time()-t_h:.1f}s", flush=True)

    def soft_stop(next_segment, est_s):
        """Parada suave de sessao curta: nao comeca segmento que
        provavelmente nao termina; checkpoint ja esta salvo.
        Garante ao menos 1 segmento por sessao."""
        if SESSION_BUDGET_S > 0 and segments_this_session >= 1 \
                and (time.time() - t0) + est_s > SESSION_BUDGET_S:
            checkpoint(f"parada_suave_antes_{next_segment}")
            raise SystemExit(
                f"PARADA SUAVE antes de {next_segment}: elapsed "
                f"{time.time()-t0:.0f}s + estimativa {est_s:.0f}s > "
                f"orcamento de sessao {SESSION_BUDGET_S:.0f}s. "
                f"{segments_this_session} segmento(s) gravado(s) "
                "nesta sessao, checkpoint persistente, sem veredito; "
                "reexecute o notebook p/ continuar")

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
        # ---- embed: base BF16 e quantizado dos mesmos chunks ----
        if "embed" in done:
            index = _record_index(ART_PATH)
            cal_hidden, eval_hidden = replay_embed_hidden(
                ART_PATH, index, cal, eval_seqs, hidden_sz)
            if not need_cal:
                del cal_hidden
                cal_hidden = None
            meta = manifest.get("base_hidden")
            if meta and meta.get("after_segment") not in done:
                # tag a frente dos segmentos validos (cauda
                # invalidada depois de salvar o hidden): descartar
                # e reconstruir via catch-up, nunca avancar 2x.
                print(f"hidden base com tag {meta.get('after_segment')} "
                      "fora dos segmentos validos: descartando",
                      flush=True)
                meta = None
            raw = base_ckpt.read(meta)
            if raw is not None:
                base_hidden = torch.from_numpy(
                    np.frombuffer(raw, dtype="<u2").copy()
                ).view(torch.bfloat16).reshape(
                    len(eval_seqs), SEQ_LEN, hidden_sz).to(DEV)
                base_tag = meta["after_segment"]
                del raw
            else:
                base_hidden, base_tag = None, None
                print("hidden base ausente/invalido: reconstruindo "
                      "via catch-up BF16 (baixa shards necessarios)",
                      flush=True)
            print(f"embed replay ok elapsed {time.time()-t0:.0f}s "
                  f"downloads {store.downloaded()}", flush=True)
        else:
            t_seg = time.time()
            writer.begin("embed")
            signs_e = signs_for("embed", hidden_sz)
            write_quant_header(writer, "embed", vocab, hidden_sz)
            ids_groups = [torch.tensor(seqs, device=DEV)
                          for seqs in (cal, eval_seqs, eval_seqs)]
            cal_hidden = torch.zeros(len(cal), SEQ_LEN, hidden_sz,
                                     device=DEV, dtype=torch.bfloat16)
            eval_hidden = torch.zeros(len(eval_seqs), SEQ_LEN,
                                      hidden_sz, device=DEV,
                                      dtype=torch.bfloat16)
            base_hidden = torch.zeros(len(eval_seqs), SEQ_LEN,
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
                    [cal_hidden, eval_hidden], ids_groups[:2],
                    rec.to(torch.bfloat16), i)
                # BF16->F32->BF16 e exato: mesmo chunk do passe base
                _accumulate_embedding_chunk(
                    [base_hidden], ids_groups[2:],
                    W.to(torch.bfloat16), i)
                del W, codes, scales, rec
            writer.write(torch.cat(scales_all).half().numpy().tobytes())
            writer.write(np.packbits(
                (signs_e.cpu().numpy() > 0)).tobytes())
            del scales_all, ids_groups, signs_e
            manifest["segments"].append(writer.end())
            done.add("embed")
            segment_times["embed"] = time.time() - t_seg
            checkpoint("embed_ok")
            save_base_hidden("embed")
            store.evict_after("embed")
            segments_this_session += 1
            release_memory()
            print(f"embed quantizado+base em "
                  f"{segment_times['embed']:.1f}s elapsed "
                  f"{time.time()-t0:.0f}s downloads "
                  f"{store.downloaded()} cache {store.cached()}",
                  flush=True)
        # ---- replay quantizado das camadas gravadas (sem download)
        t_replay = time.time()
        replayed = [li for li in range(layers)
                    if f"layer{li}" in done]
        if replayed:
            index = _record_index(ART_PATH)
            for li in replayed:
                tensors = replay_layer_tensors(
                    ART_PATH, index, li, state["qkv_bias"])
                layer = build_decoder_layer(layer_cls, config, li,
                                            tensors)
                del tensors
                if need_cal:
                    cal_hidden, _ = run_layer(layer, cal_hidden, ctx)
                eval_hidden, _ = run_layer(layer, eval_hidden, ctx)
                del layer
                release_memory()
            print(f"replay quantizado {len(replayed)} camada(s) em "
                  f"{time.time()-t_replay:.1f}s, downloads "
                  f"{store.downloaded()} (esperado: nenhum de camada "
                  "gravada)", flush=True)
        # ---- catch-up do hidden base, se atrasado/ausente ----
        base_tag = (manifest.get("base_hidden") or {}).get(
            "after_segment") if base_hidden is not None else None
        catch = lz.catch_up_segments(base_tag, done, layers)
        if catch:
            print(f"catch-up hidden base: {catch} (tag={base_tag})",
                  flush=True)
            for seg in catch:
                if seg == "embed":
                    base_hidden, = embed_hidden_streaming(
                        ckpt, [eval_seqs], hidden_sz)
                else:
                    li = int(seg[len("layer"):])
                    layer = build_decoder_layer_streaming(
                        layer_cls, config, li, ckpt)
                    base_hidden, _ = run_layer(layer, base_hidden, ctx)
                    del layer
                    release_memory()
                store.evict_after(seg)
            save_base_hidden(catch[-1])
            print(f"catch-up ok, downloads {store.downloaded()}",
                  flush=True)
        assert base_hidden is not None
        # ---- camadas novas: entrelacado base + quantizado ----
        for li in range(layers):
            seg_name = f"layer{li}"
            if seg_name in done:
                continue
            est = float(np.mean(layer_times)) if layer_times else 240.0
            soft_stop(seg_name, est)
            tl = time.time()
            writer.begin(seg_name)
            layer = build_decoder_layer_streaming(layer_cls, config,
                                                  li, ckpt)
            base_hidden, _ = run_layer(layer, base_hidden, ctx)
            _, hess = run_layer(layer, cal_hidden, ctx, capture=True,
                                preserve_input=True)
            del layer
            release_memory()
            recs = {}
            for proj in PROJECTIONS:
                W = ckpt.float_gpu(proj_key(li, proj))
                H = hess[H_ALIAS.get(proj, proj)]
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
            segment_times[seg_name] = layer_times[-1]
            segments_this_session += 1
            checkpoint(f"camada_{li}_ok")
            save_base_hidden(seg_name)
            removed = store.evict_after(seg_name)
            print(f"camada {li} {layer_times[-1]:.1f}s elapsed "
                  f"{time.time()-t0:.0f}s RSS {rss_gb():.1f} GB "
                  f"downloads {store.downloaded()} removidos "
                  f"{removed} cache {store.cached()}", flush=True)
        # ---- lm_head quantizado (ou decode do gravado) ----
        if "lm_head" in done:
            index = _record_index(ART_PATH)
            lm_rec = decode_record_rec(
                ART_PATH, index, "lm_head").to(torch.bfloat16)
            final_norm_cpu = decode_raw_record(ART_PATH, index,
                                               "final_norm")
            print("lm_head do artefato (segmento validado)",
                  flush=True)
        else:
            soft_stop("lm_head", 300.0)
            t_seg = time.time()
            writer.begin("lm_head")
            final_norm_cpu = ckpt.tensor("model.norm.weight")
            write_raw_record(writer, "final_norm", final_norm_cpu)
            norm_w = final_norm_cpu.to(DEV, dtype=torch.bfloat16)
            H_lm = torch.zeros(hidden_sz, hidden_sz, device=DEV,
                               dtype=torch.float32)
            n_tok_cal = cal_hidden.shape[0] * SEQ_LEN
            for b in range(0, cal_hidden.shape[0], BATCH):
                x = rms_norm(cal_hidden[b:b + BATCH], norm_w, eps)
                x = x.reshape(-1, hidden_sz).float()
                H_lm += (x.t() @ x) / n_tok_cal
                del x
            del norm_w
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
            segment_times["lm_head"] = time.time() - t_seg
            segments_this_session += 1
            checkpoint("lm_head_ok")
            store.evict_after("lm_head")
            print(f"lm_head em {segment_times['lm_head']:.1f}s "
                  f"downloads {store.downloaded()}", flush=True)
    finally:
        art_f.close()
    if cal_hidden is not None:
        del cal_hidden
    release_memory()
    art_bytes = ART_PATH.stat().st_size
    predicted = state["accounting"]["artifact_bytes"]
    assert art_bytes == predicted, (art_bytes, predicted)
    compression = shard_bytes / art_bytes
    bpw = art_bytes * 8 / state["accounting"]["params"]
    quant = final_ppl(eval_hidden, windows, final_norm_cpu,
                      lambda i, j: lm_rec[i:j], vocab, eps)
    del eval_hidden, lm_rec
    release_memory()
    # PPL base no fim, do hidden base persistido/entrelacado +
    # lm_head BF16 (baixa o shard dele se nao estiver no cache).
    base = final_ppl(
        base_hidden, windows, final_norm_cpu,
        lambda i, j: ckpt.rows_gpu("lm_head.weight", i, j,
                                   dtype=torch.bfloat16),
        vocab, eps)
    del base_hidden
    store.evict_after("final")
    manifest["ppl_base"] = base
    deltas = {k: (quant[k] / base[k] - 1) * 100 for k in base}
    gate = compression >= GATE_MIN_COMPRESSION and bpw <= BPW_BUDGET \
        and all(deltas[k] <= GATE_MAX_PPL_DELTA_PCT for k in deltas)
    rels = [d["rel_fro"] for d in diag]
    res = {"model": MODEL_ID, "family": state["family"],
           "variant": state["variant"],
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
           "segment_times_s": segment_times,
           "base_hidden": manifest.get("base_hidden"),
           "downloads_final_session": store.log,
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
