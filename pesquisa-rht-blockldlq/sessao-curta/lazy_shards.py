# HPSI nova familia, variante sessao-curta (21/12/2026):
# infraestrutura de download sob demanda por shard + checkpoint do
# hidden base. So infraestrutura: nao altera metodo (RHT+BlockLDLQ
# INT4 g128), gate, janelas nem calibracao.
#
# Problema: Colab gratuito caiu em 5-15 min nas duas contas (cota
# esgotada) e a versao retomavel baixava o snapshot inteiro de
# 29,6 GB e rodava o passe BF16 base inteiro ANTES do primeiro
# segmento quantizado: cada desconexao rendia zero progresso.
# Aqui: (1) so config + model.safetensors.index.json no inicio;
# cada tensor baixa apenas o shard que o contem, com cache local
# e remocao apos o ultimo uso conhecido no plano de segmentos;
# (2) passe unico entrelacado por camada (hidden base BF16 eval e
# hidden quantizado cal/eval avancam na mesma camada, com os pesos
# originais ja carregados, segmento gravado e checkpoint imediato);
# (3) o hidden base NAO e reconstruivel do artefato (depende dos
# pesos BF16), entao e persistido (160 MiB no Qwen2.5-14B:
# 32 seqs eval x 512 x 5120 x 2 B BF16) com tag do segmento e
# SHA-256; hidden quantizado cal/eval continua replay do artefato,
# sem rebaixar shards de camadas ja gravadas.
#
# Puro stdlib: testavel localmente sem GPU/torch (o teste sintetico
# usa exatamente estas classes com um downloader falso).
import hashlib
import json
import os
import time
from pathlib import Path


def segment_order(layers):
    """Ordem dos segmentos do artefato + 'final' (PPLs, sem segmento
    proprio: usa lm_head BF16 do shard e a reconstrucao gravada)."""
    return (["magic", "embed"]
            + [f"layer{li}" for li in range(layers)]
            + ["lm_head", "final"])


def key_segment(key):
    """Segmento que usa um tensor do checkpoint, ou None se a
    corrida nao usa o tensor (ex.: buffers rotary). lm_head e
    model.norm sao usados no segmento lm_head E no 'final' (PPL
    base com lm_head BF16): o plano trata o ultimo uso como final."""
    if key == "model.embed_tokens.weight":
        return "embed"
    if key in ("lm_head.weight", "model.norm.weight"):
        return "lm_head"
    parts = key.split(".")
    if len(parts) > 2 and parts[0] == "model" and parts[1] == "layers" \
            and parts[2].isdigit():
        return f"layer{parts[2]}"
    return None


class ShardPlan:
    """Plano de uso de shards derivado do weight_map do indice.

    shard_last_use: ultimo segmento (na ordem da corrida) que
    precisa de algum tensor do shard. Shards com lm_head/norm tem
    ultimo uso 'final' (PPL base no fim), mesmo que tambem contenham
    embed/camadas iniciais: ficam no cache local ate o fim ou sao
    rebaixados na sessao final se ela for outra."""

    def __init__(self, weight_map, layers):
        self.layers = layers
        self.order = segment_order(layers)
        self._pos = {name: i for i, name in enumerate(self.order)}
        self.weight_map = dict(weight_map)
        self.shard_segments = {}
        for key, shard in self.weight_map.items():
            seg = key_segment(key)
            if seg is None:
                continue
            self.shard_segments.setdefault(shard, set()).add(seg)
            if seg == "lm_head":
                self.shard_segments[shard].add("final")
        self.shard_last_use = {
            shard: max(segs, key=lambda s: self._pos[s])
            for shard, segs in self.shard_segments.items()}

    def shards_for_segment(self, segment):
        return sorted(shard for shard, segs in self.shard_segments.items()
                      if segment in segs)

    def evictable_after(self, segment):
        """Shards cujo ultimo uso conhecido e este segmento."""
        return sorted(shard for shard, last in self.shard_last_use.items()
                      if last == segment)

    def describe(self, expected_sizes=None):
        out = {}
        for shard in sorted(self.shard_segments):
            segs = sorted(self.shard_segments[shard],
                          key=lambda s: self._pos[s])
            out[shard] = {"segments": segs,
                          "last_use": self.shard_last_use[shard]}
            if expected_sizes and shard in expected_sizes:
                out[shard]["bytes"] = expected_sizes[shard]
        return out


class ShardStore:
    """Cache local de shards com download sob demanda.

    downloader(filename, dest_path): coloca o arquivo em dest_path
    (producao: hf_hub_download com local_dir, retomavel no disco da
    sessao; teste: copia de um diretorio sintetico). O tamanho e
    conferido contra expected_sizes apos cada download; arquivo ja
    valido no cache nao rebaixa. on_evict(shard) fecha leitores
    abertos antes da remocao."""

    def __init__(self, cache_dir, plan, expected_sizes, downloader,
                 on_evict=None):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.plan = plan
        self.expected_sizes = dict(expected_sizes)
        self.downloader = downloader
        self.on_evict = on_evict
        self.log = []          # downloads/eviccoes desta sessao
        self._downloaded = []  # nomes, na ordem, sem repeticao

    def path(self, shard):
        return self.cache_dir / shard

    def _ok(self, shard):
        p = self.path(shard)
        return p.is_file() and (
            shard not in self.expected_sizes
            or p.stat().st_size == self.expected_sizes[shard])

    def ensure_shard(self, shard):
        if self._ok(shard):
            return self.path(shard)
        t0 = time.time()
        self.downloader(shard, self.path(shard))
        assert self._ok(shard), (
            f"download de {shard} divergiu: esperado "
            f"{self.expected_sizes.get(shard)} B, obtido "
            f"{self.path(shard).stat().st_size if self.path(shard).exists() else None}")
        entry = {"shard": shard,
                 "bytes": self.path(shard).stat().st_size,
                 "seconds": round(time.time() - t0, 3)}
        self.log.append({"download": entry})
        if shard not in self._downloaded:
            self._downloaded.append(shard)
        return self.path(shard)

    def ensure_key(self, key):
        shard = self.plan.weight_map[key]
        return self.ensure_shard(shard)

    def ensure_segment(self, segment):
        """Baixa (so) os shards do segmento que ainda nao estao no
        cache. Retorna os baixados agora."""
        before = set(self._downloaded)
        for shard in self.plan.shards_for_segment(segment):
            self.ensure_shard(shard)
        return [s for s in self._downloaded if s not in before]

    def evict_after(self, segment):
        """Remove shards cujo ultimo uso conhecido passou. Retorna
        os removidos. Shard ausente (sessao nova) e ignorado."""
        removed = []
        for shard in self.plan.evictable_after(segment):
            p = self.path(shard)
            if p.exists():
                if self.on_evict is not None:
                    self.on_evict(shard)
                p.unlink()
                removed.append(shard)
        if removed:
            self.log.append({"evict_after": segment, "shards": removed})
        return removed

    def downloaded(self):
        return list(self._downloaded)

    def downloaded_bytes(self):
        return sum(self.expected_sizes.get(s, 0)
                   for s in self._downloaded)

    def cached(self):
        return sorted(p.name for p in self.cache_dir.glob("*.safetensors")
                      if self._ok(p.name))


class BaseHiddenCheckpoint:
    """Hidden base (eval BF16) persistido entre sessoes.

    Nao e reconstruivel do artefato quantizado (depende dos pesos
    BF16 originais) e reconstui-lo exigiria rebaixar os shards de
    todas as camadas ja gravadas a cada sessao. Persistir custa
    32 x 512 x hidden x 2 B (Qwen2.5-14B: 167.772.160 B = 160 MiB),
    um unico arquivo sobrescrito atomicamente por segmento, com
    tag do segmento apos o qual o hidden vale + SHA-256 no manifest.

    Ordem de escrita por segmento: segmento no artefato -> manifest
    -> hidden base -> manifest com a tag. Se a sessao morrer entre
    o segmento e o hidden, a tag fica um segmento atras e a
    retomada faz catch-up de no maximo esse trecho com o shard BF16
    da camada (ver catch_up_segments)."""

    def __init__(self, path):
        self.path = Path(path)

    def write(self, data, after_segment):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)
        try:
            fd = os.open(str(self.path.parent), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass  # Drive FUSE pode nao suportar fsync de diretorio
        return {"after_segment": after_segment, "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest()}

    def read(self, meta):
        """Bytes se arquivo, tamanho e SHA-256 conferem; senao None
        (ausente/corrompido: caller reconstroi do zero via catch-up,
        baixando os shards BF16 necessarios, sem inventar hidden)."""
        if not meta or not self.path.is_file():
            return None
        data = self.path.read_bytes()
        if len(data) != meta.get("bytes"):
            return None
        if hashlib.sha256(data).hexdigest() != meta.get("sha256"):
            return None
        return data


def catch_up_segments(tag, done_segments, layers):
    """Segmentos que afetam o hidden base (embed/camadas) ja gravados
    no artefato mas ainda nao refletidos no checkpoint do hidden
    (tag = segmento apos o qual o hidden vale; None = nada).
    Vazio no caminho normal; 1 segmento se a sessao morreu entre
    gravar o segmento e gravar o hidden; todos os gravados se o
    arquivo do hidden se perdeu/corrompeu."""
    order = segment_order(layers)
    pos = {name: i for i, name in enumerate(order)}
    tag_pos = pos[tag] if tag in pos else -1
    return [seg for seg in order
            if seg in done_segments and pos[seg] > tag_pos
            and (seg == "embed" or seg.startswith("layer"))]


def base_hidden_bytes(eval_seqs, seq_len, hidden):
    """Bytes BF16 do hidden base persistido (Qwen: 32x512x5120x2)."""
    return eval_seqs * seq_len * hidden * 2


def derived_shapes(cfg, kv_dim, qkv_bias):
    """Shapes de todos os tensores usados, derivados da config:
    permite responder shape(key) sem baixar o shard. Quando o shard
    baixa, o header safetensors e conferido contra isto."""
    hidden, inter = cfg["hidden_size"], cfg["intermediate_size"]
    vocab, layers = cfg["vocab_size"], cfg["num_hidden_layers"]
    shapes = {"model.embed_tokens.weight": (vocab, hidden),
              "lm_head.weight": (vocab, hidden),
              "model.norm.weight": (hidden,)}
    proj = {"q_proj": (hidden, hidden), "k_proj": (kv_dim, hidden),
            "v_proj": (kv_dim, hidden), "o_proj": (hidden, hidden),
            "gate_proj": (inter, hidden), "up_proj": (inter, hidden),
            "down_proj": (hidden, inter)}
    for li in range(layers):
        p = f"model.layers.{li}."
        shapes[p + "input_layernorm.weight"] = (hidden,)
        shapes[p + "post_attention_layernorm.weight"] = (hidden,)
        for name, shape in proj.items():
            sub = "self_attn" if name in ("q_proj", "k_proj", "v_proj",
                                          "o_proj") else "mlp"
            shapes[f"{p}{sub}.{name}.weight"] = shape
        if qkv_bias:
            shapes[p + "self_attn.q_proj.bias"] = (hidden,)
            shapes[p + "self_attn.k_proj.bias"] = (kv_dim,)
            shapes[p + "self_attn.v_proj.bias"] = (kv_dim,)
    return shapes


def plan_summary_json(plan, expected_sizes):
    return json.dumps(plan.describe(expected_sizes), indent=1)
