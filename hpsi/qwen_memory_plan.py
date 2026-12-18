"""End-to-end resident-memory planner for the streamed Qwen loop.

The queued slices each bound one buffer (streamed embedding cache,
GQA KV cache f32/int8, tiled-attention score tile, streamed lm_head
tile, RoPE block cache, one streamed layer of weights), but nothing
adds them up: "runs on any PC" needs a pre-flight answer to *does
this configuration fit this RAM budget, and if not, what is the
largest sequence that does?* -- before any weight is touched.

``plan_memory`` is pure integer arithmetic over the named buffers
only.  It is a conservative co-resident sum (every component counted
at its cap simultaneously), fail-closed on invalid input, opt-in:
nothing imports it yet and no default changes.  It deliberately
excludes interpreter/allocator overhead, OS page cache for mmap'd
weights and fragmentation; callers must leave headroom for those.
No weights are downloaded (``downloaded_bytes=0``); FINAL_GO stays
BLOCKED and no quality/latency claim is made.
"""

from __future__ import annotations

from dataclasses import dataclass

_F32 = 4
_BF16 = 2
_KV_MODES = ("float32", "int8")


def _positive_int(value, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive int")
    return value


def _non_negative_int(value, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative int")
    return value


def _geometry(cfg) -> dict[str, int]:
    """Validate a QwenConfig-like object without importing NumPy."""
    geo = {}
    for name in ("hidden_size", "intermediate_size", "num_hidden_layers",
                 "num_attention_heads", "num_key_value_heads",
                 "vocab_size"):
        geo[name] = _positive_int(getattr(cfg, name, None), f"cfg.{name}")
    if geo["hidden_size"] % geo["num_attention_heads"]:
        raise ValueError("hidden_size not divisible by num_attention_heads")
    if geo["num_attention_heads"] % geo["num_key_value_heads"]:
        raise ValueError("num_attention_heads not divisible by KV heads")
    geo["head_dim"] = geo["hidden_size"] // geo["num_attention_heads"]
    geo["gqa_group"] = (geo["num_attention_heads"]
                        // geo["num_key_value_heads"])
    return geo


def layer_weight_bytes(cfg) -> int:
    """BF16 bytes of one decoder layer (mirrors layer_bytes_bf16)."""
    g = _geometry(cfg)
    h, inter = g["hidden_size"], g["intermediate_size"]
    q = g["num_attention_heads"] * g["head_dim"]
    kv = g["num_key_value_heads"] * g["head_dim"]
    params = (2 * h + q * h + q + 2 * (kv * h + kv) + h * q
              + 2 * inter * h + h * inter)
    return _BF16 * params


def kv_bytes(cfg, seq_len: int, *, mode: str = "float32") -> int:
    """K+V bytes for all layers; int8 adds one f32 scale/(head,token)."""
    g = _geometry(cfg)
    seq_len = _positive_int(seq_len, "seq_len")
    if mode not in _KV_MODES:
        raise ValueError(f"kv mode {mode!r} not in {_KV_MODES}")
    per_token = 2 * g["num_key_value_heads"] * g["head_dim"]
    if mode == "float32":
        per_token *= _F32
    else:  # int8 codes + float32 scale per (head, token), K and V
        per_token += 2 * g["num_key_value_heads"] * _F32
    return g["num_hidden_layers"] * seq_len * per_token


@dataclass(frozen=True)
class MemoryPlan:
    """Co-resident byte breakdown; ``peak_bytes`` is the plain sum."""

    components: tuple[tuple[str, int], ...]
    seq_len: int
    kv_mode: str
    dense_scores_bytes_materialized: int = 0
    downloaded_bytes: int = 0

    @property
    def peak_bytes(self) -> int:
        return sum(size for _, size in self.components)

    def component(self, name: str) -> int:
        for key, size in self.components:
            if key == name:
                return size
        raise KeyError(name)

    def largest(self) -> tuple[str, int]:
        return max(self.components, key=lambda item: item[1])

    def fits(self, budget_bytes: int) -> bool:
        return self.peak_bytes <= _positive_int(budget_bytes,
                                                "budget_bytes")

    def require_fits(self, budget_bytes: int) -> "MemoryPlan":
        """Fail closed before running if the plan exceeds the budget."""
        budget_bytes = _positive_int(budget_bytes, "budget_bytes")
        if self.peak_bytes > budget_bytes:
            name, size = self.largest()
            raise ValueError(
                f"memory plan peak {self.peak_bytes} B exceeds budget "
                f"{budget_bytes} B by {self.peak_bytes - budget_bytes} B; "
                f"largest component {name}={size} B")
        return self

    def as_dict(self) -> dict:
        return {
            "seq_len": self.seq_len,
            "kv_mode": self.kv_mode,
            "components": dict(self.components),
            "peak_bytes": self.peak_bytes,
            "dense_scores_bytes_materialized":
                self.dense_scores_bytes_materialized,
            "downloaded_bytes": self.downloaded_bytes,
        }


def plan_memory(cfg, seq_len: int, *, kv_mode: str = "float32",
                resident_layers: int = 1,
                embed_cache_bytes: int = 4 * 1024 * 1024,
                rope_cache_bytes: int = 0,
                prefill_chunk: int = 512,
                attn_q_block: int = 64, attn_kv_block: int = 64,
                lm_head_tile_rows: int = 512) -> MemoryPlan:
    """Plan the streamed loop at ``seq_len`` (prompt + generated).

    Defaults mirror the queued slices (1 resident layer, 4 MiB embed
    cache, 512 prefill chunk / lm_head tile, 64x64 attention tile).
    Activations count the widest co-resident set: hidden states plus
    gate and up projections for one prefill chunk, all float32.
    """
    g = _geometry(cfg)
    seq_len = _positive_int(seq_len, "seq_len")
    resident_layers = _positive_int(resident_layers, "resident_layers")
    if resident_layers > g["num_hidden_layers"]:
        raise ValueError("resident_layers exceeds num_hidden_layers")
    embed_cache_bytes = _non_negative_int(embed_cache_bytes,
                                          "embed_cache_bytes")
    rope_cache_bytes = _non_negative_int(rope_cache_bytes,
                                         "rope_cache_bytes")
    prefill_chunk = _positive_int(prefill_chunk, "prefill_chunk")
    attn_q_block = _positive_int(attn_q_block, "attn_q_block")
    attn_kv_block = _positive_int(attn_kv_block, "attn_kv_block")
    lm_head_tile_rows = _positive_int(lm_head_tile_rows,
                                      "lm_head_tile_rows")
    if lm_head_tile_rows > g["vocab_size"]:
        raise ValueError("lm_head_tile_rows exceeds vocab_size")
    h, inter = g["hidden_size"], g["intermediate_size"]
    components = (
        ("resident_layer_weights_bf16",
         resident_layers * layer_weight_bytes(cfg)),
        ("kv_cache", kv_bytes(cfg, seq_len, mode=kv_mode)),
        ("embed_cache", embed_cache_bytes),
        ("rope_cache", rope_cache_bytes),
        ("prefill_activations_f32",
         prefill_chunk * (h + 2 * inter) * _F32),
        ("attn_score_tile_f32",
         g["gqa_group"] * attn_q_block * attn_kv_block * _F32),
        ("lm_head_tile_bf16_plus_logits_f32",
         lm_head_tile_rows * h * _BF16 + lm_head_tile_rows * _F32),
        ("final_norm_f32", h * _F32),
    )
    return MemoryPlan(components=components, seq_len=seq_len,
                      kv_mode=kv_mode)


def max_seq_for_budget(cfg, budget_bytes: int, **plan_kwargs) -> int:
    """Largest seq_len whose plan fits; 0 if even seq_len=1 does not.

    Only the KV cache grows with seq_len, so this is closed-form;
    the result is verified against ``plan_memory`` before return.
    """
    budget_bytes = _positive_int(budget_bytes, "budget_bytes")
    base = plan_memory(cfg, 1, **plan_kwargs)
    fixed = base.peak_bytes - base.component("kv_cache")
    per_token = kv_bytes(cfg, 1, mode=base.kv_mode)
    room = budget_bytes - fixed
    if room < per_token:
        return 0
    seq = room // per_token
    plan_memory(cfg, seq, **plan_kwargs).require_fits(budget_bytes)
    if plan_memory(cfg, seq + 1, **plan_kwargs).fits(budget_bytes):
        raise AssertionError("max_seq_for_budget not maximal")
    return seq
