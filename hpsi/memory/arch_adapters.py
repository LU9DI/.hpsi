"""Architecture adapters: GPT-NeoX (Pythia) and Llama-style -> one runtime.

Both families map onto the same canonical tensor names and a unified
config, so the streaming runtime (MemoryCore blocks, layer order)
does not care which checkpoint family it was handed:

- GPT-NeoX: fused interleaved QKV (``attention.query_key_value``,
  reshaped ``(heads, 3, head_dim, hidden)``), LayerNorm with bias,
  dense MLP (``dense_h_to_4h``/``dense_4h_to_h``), parallel residual
  option, ``gpt_neox.embed_in``/``embed_out``.
- Llama-style (Llama/Qwen/Mistral dense): separate q/k/v/o with GQA
  (``num_key_value_heads`` may be < heads), RMSNorm without bias,
  SwiGLU MLP (gate/up/down), ``model.embed_tokens``/``lm_head``.

Mapping is explicit and total: unknown tensor names are reported in
``unmapped``, never silently dropped, and expected shapes are checked
against the config. Stdlib only. No gate claim.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class UnifiedConfig:
    arch: str                 # "gpt_neox" | "llama"
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int
    max_position_embeddings: int | None
    rope_theta: float | None
    norm: str                 # "layernorm" | "rmsnorm"
    norm_eps: float
    mlp: str                  # "dense" | "swiglu"
    qkv_fused: bool
    parallel_residual: bool = False

    @property
    def gqa_group(self) -> int:
        return self.heads // self.kv_heads


def detect_arch(config: dict) -> str:
    model_type = str(config.get("model_type", "")).lower()
    architectures = " ".join(config.get("architectures") or []).lower()
    if model_type == "gpt_neox" or "gptneox" in architectures:
        return "gpt_neox"
    if model_type in ("llama", "qwen2", "qwen3", "mistral") or \
            any(k in architectures for k in ("llama", "qwen", "mistral")):
        return "llama"
    raise ValueError(f"unsupported architecture: model_type={model_type!r} "
                     f"architectures={config.get('architectures')!r}")


def adapt_config(config: dict) -> UnifiedConfig:
    """HF config.json dict -> UnifiedConfig (either family)."""
    arch = detect_arch(config)
    hidden = int(config["hidden_size"])
    heads = int(config["num_attention_heads"])
    if hidden % heads:
        raise ValueError("hidden_size not divisible by num_attention_heads")
    head_dim = int(config.get("head_dim") or hidden // heads)
    if arch == "gpt_neox":
        return UnifiedConfig(
            arch=arch, hidden=hidden,
            layers=int(config["num_hidden_layers"]), heads=heads,
            kv_heads=heads, head_dim=head_dim,
            intermediate=int(config.get("intermediate_size") or 4 * hidden),
            vocab=int(config["vocab_size"]),
            max_position_embeddings=config.get("max_position_embeddings"),
            rope_theta=config.get("rotary_emb_base", 10000.0),
            norm="layernorm",
            norm_eps=float(config.get("layer_norm_eps", 1e-5)),
            mlp="dense", qkv_fused=True,
            parallel_residual=bool(
                config.get("use_parallel_residual", True)))
    kv_heads = int(config.get("num_key_value_heads") or heads)
    if heads % kv_heads:
        raise ValueError("num_attention_heads not divisible by kv heads")
    return UnifiedConfig(
        arch=arch, hidden=hidden,
        layers=int(config["num_hidden_layers"]), heads=heads,
        kv_heads=kv_heads, head_dim=head_dim,
        intermediate=int(config["intermediate_size"]),
        vocab=int(config["vocab_size"]),
        max_position_embeddings=config.get("max_position_embeddings"),
        rope_theta=config.get("rope_theta", 10000.0),
        norm="rmsnorm", norm_eps=float(config.get("rms_norm_eps", 1e-6)),
        mlp="swiglu", qkv_fused=False)


# canonical <- per-family source patterns ({i} = layer index)
_NEox = [
    (r"^gpt_neox\.embed_in\.weight$", "embed"),
    (r"^gpt_neox\.layers\.(\d+)\.input_layernorm\.(weight|bias)$",
     "layers.{i}.attn_norm.{p}"),
    (r"^gpt_neox\.layers\.(\d+)\.attention\.query_key_value\.(weight|bias)$",
     "layers.{i}.attn.qkv.{p}"),
    (r"^gpt_neox\.layers\.(\d+)\.attention\.dense\.(weight|bias)$",
     "layers.{i}.attn.o.{p}"),
    (r"^gpt_neox\.layers\.(\d+)\.post_attention_layernorm\.(weight|bias)$",
     "layers.{i}.mlp_norm.{p}"),
    (r"^gpt_neox\.layers\.(\d+)\.mlp\.dense_h_to_4h\.(weight|bias)$",
     "layers.{i}.mlp.in.{p}"),
    (r"^gpt_neox\.layers\.(\d+)\.mlp\.dense_4h_to_h\.(weight|bias)$",
     "layers.{i}.mlp.out.{p}"),
    (r"^gpt_neox\.final_layer_norm\.(weight|bias)$", "final_norm.{p}"),
    (r"^embed_out\.(weight|bias)$", "lm_head.{p}"),
]
_LLAMA = [
    (r"^model\.embed_tokens\.weight$", "embed"),
    (r"^model\.layers\.(\d+)\.input_layernorm\.weight$",
     "layers.{i}.attn_norm.weight"),
    (r"^model\.layers\.(\d+)\.self_attn\.(q|k|v|o)_proj\.(weight|bias)$",
     "layers.{i}.attn.{q}.{p}"),
    (r"^model\.layers\.(\d+)\.post_attention_layernorm\.weight$",
     "layers.{i}.mlp_norm.weight"),
    (r"^model\.layers\.(\d+)\.mlp\.(gate|up|down)_proj\.weight$",
     "layers.{i}.mlp.{q}.weight"),
    (r"^model\.norm\.weight$", "final_norm.weight"),
    (r"^lm_head\.weight$", "lm_head.weight"),
]


def map_tensor_names(names, arch: str):
    """(canonical -> source, unmapped list). Nothing dropped silently."""
    if arch not in ("gpt_neox", "llama"):
        raise ValueError(f"unsupported arch {arch!r}")
    patterns = [(re.compile(p), t) for p, t in
                (_NEox if arch == "gpt_neox" else _LLAMA)]
    mapped, unmapped = {}, []
    for name in names:
        for pattern, template in patterns:
            m = pattern.match(name)
            if not m:
                continue
            groups = m.groups()
            canonical = template
            if "{i}" in canonical:
                canonical = canonical.replace("{i}", groups[0])
                groups = groups[1:]
            if "{q}" in canonical:
                canonical = canonical.replace("{q}", groups[0])
                groups = groups[1:]
            if "{p}" in canonical:
                canonical = canonical.replace("{p}", groups[0])
            if canonical in mapped:
                raise ValueError(f"duplicate canonical tensor {canonical}")
            mapped[canonical] = name
            break
        else:
            unmapped.append(name)
    return mapped, unmapped


def expected_shapes(cfg: UnifiedConfig):
    """Canonical name -> shape for every weight the runtime requires."""
    shapes = {"embed": [cfg.vocab, cfg.hidden],
              "final_norm.weight": [cfg.hidden],
              "lm_head.weight": [cfg.vocab, cfg.hidden]}
    for i in range(cfg.layers):
        p = f"layers.{i}"
        shapes[f"{p}.attn_norm.weight"] = [cfg.hidden]
        shapes[f"{p}.mlp_norm.weight"] = [cfg.hidden]
        shapes[f"{p}.attn.o.weight"] = [cfg.hidden, cfg.heads * cfg.head_dim]
        if cfg.qkv_fused:
            shapes[f"{p}.attn.qkv.weight"] = \
                [3 * cfg.heads * cfg.head_dim, cfg.hidden]
            shapes[f"{p}.mlp.in.weight"] = [cfg.intermediate, cfg.hidden]
            shapes[f"{p}.mlp.out.weight"] = [cfg.hidden, cfg.intermediate]
        else:
            shapes[f"{p}.attn.q.weight"] = [cfg.heads * cfg.head_dim, cfg.hidden]
            shapes[f"{p}.attn.k.weight"] = [cfg.kv_heads * cfg.head_dim, cfg.hidden]
            shapes[f"{p}.attn.v.weight"] = [cfg.kv_heads * cfg.head_dim, cfg.hidden]
            shapes[f"{p}.mlp.gate.weight"] = [cfg.intermediate, cfg.hidden]
            shapes[f"{p}.mlp.up.weight"] = [cfg.intermediate, cfg.hidden]
            shapes[f"{p}.mlp.down.weight"] = [cfg.hidden, cfg.intermediate]
    return shapes


def validate_shapes(cfg: UnifiedConfig, mapped: dict, source_shapes: dict):
    """Errors list: missing required tensors and shape mismatches.
    ``source_shapes`` maps source tensor name -> shape (safetensors
    header). Tied embeddings (no lm_head) are allowed and noted."""
    errors = []
    for canonical, shape in expected_shapes(cfg).items():
        source = mapped.get(canonical)
        if source is None:
            if canonical == "lm_head.weight" and "embed" in mapped:
                continue  # tied embeddings
            errors.append(f"missing {canonical}")
        elif list(source_shapes.get(source, [])) != shape:
            errors.append(f"{canonical} ({source}): shape "
                          f"{source_shapes.get(source)} != {shape}")
    return errors


def split_neox_qkv(flat, *, heads: int, head_dim: int, hidden: int):
    """Split GPT-NeoX fused QKV weight (flat row-major) into (q, k, v).

    NeoX interleaves per head: rows are (head, q|k|v, head_dim), so a
    naive thirds split is wrong; this de-interleaves exactly."""
    rows = 3 * heads * head_dim
    if len(flat) != rows * hidden:
        raise ValueError("fused QKV size mismatch")
    parts = ([], [], [])
    for head in range(heads):
        for which in range(3):
            start_row = (head * 3 + which) * head_dim
            parts[which].extend(
                flat[start_row * hidden:(start_row + head_dim) * hidden])
    return tuple(parts)


def runtime_plan(cfg: UnifiedConfig, mapped: dict):
    """Ordered canonical tensors per layer: the streaming schedule the
    MemoryCore runtime walks, identical shape for both families."""
    plan = [{"stage": "embed", "tensors": ["embed"]}]
    for i in range(cfg.layers):
        p = f"layers.{i}"
        attn = [f"{p}.attn_norm.weight"] + (
            [f"{p}.attn.qkv.weight"] if cfg.qkv_fused else
            [f"{p}.attn.q.weight", f"{p}.attn.k.weight",
             f"{p}.attn.v.weight"]) + [f"{p}.attn.o.weight"]
        mlp = [f"{p}.mlp_norm.weight"] + (
            [f"{p}.mlp.in.weight", f"{p}.mlp.out.weight"]
            if cfg.mlp == "dense" else
            [f"{p}.mlp.gate.weight", f"{p}.mlp.up.weight",
             f"{p}.mlp.down.weight"])
        plan.append({"stage": f"layer.{i}", "tensors": attn + mlp})
    plan.append({"stage": "head",
                 "tensors": ["final_norm.weight",
                             "lm_head.weight" if "lm_head.weight" in mapped
                             else "embed"]})
    return plan
