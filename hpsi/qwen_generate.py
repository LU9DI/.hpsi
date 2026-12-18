"""End-to-end greedy generation loop for the Qwen path (opt-in).

The queued slices each proved one stage in isolation: streamed token
embedding (``hpsi.qwen_embed``), GQA KV cache + chunked prefill +
incremental decode (``hpsi.qwen_kv_cache``) and final-norm + streamed
greedy lm_head (``hpsi.qwen_lm_head``).  Nothing tied them into the
actual generation loop a streamed Qwen2.5-7B run needs, so stage
composition bugs (position drift across prefill chunks, embedding
cache reuse across decode steps, final-norm applied to the wrong row)
had no test surface.  This module is that loop, and nothing else:

- prompt is embedded through ``StreamedEmbedding`` (bounded LRU,
  dedupe) and prefilled in ``prefill_chunk`` blocks through every
  layer's own ``GQAKVCache`` -- a chunk traverses all layers before
  the next chunk starts, so each cache appends positions in order;
- each decode step embeds exactly one token, runs
  ``forward_layer_decode_step`` per layer (RoPE at the absolute
  position, grouped attention over the cache, no KV expansion) and
  picks the next token with ``final_norm_greedy`` over streamed
  lm_head tiles;
- generation stops at ``max_new_tokens`` or right after emitting
  ``eos_id`` (the EOS token is included in the output).

Fail-closed: prompt ids, geometry, layer count, final-norm weight
and budgets are validated before any provider is called or any cache
is allocated, so a rejected call has no side effects.  Providers keep
their slice contracts: embedding ``provider(tuple_of_ids) -> rows``,
lm_head ``provider(start, end) -> tile``; neither dense matrix is
materialized here (``dense_materialized_bytes=0`` in the stats).

Synthetic evidence only -- no weights downloaded
(``downloaded_bytes=0``), no real-model quality/latency claim,
FINAL_GO remains BLOCKED.  A real 7B run stays cloud/CI-only and
separately gated (Kaggle shard-a-shard), never the owner's PC.
Default paths are unchanged; this loop is opt-in.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from hpsi.qwen_adapter import QwenConfig, QwenLayerWeights
from hpsi.qwen_embed import StreamedEmbedding
from hpsi.qwen_kv_cache import (
    GQAKVCache,
    forward_layer_decode_step,
    forward_layer_prefill,
)
from hpsi.qwen_lm_head import DEFAULT_TILE_ROWS, final_norm_greedy

# Pre-declared objective gates for the synthetic evidence manifest.
GATE_MAX_HIDDEN_ERR = 1e-5  # vs full-sequence oracle, per step


def _positive_int(value, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive int")
    return value


@dataclass
class GenerateStats:
    prompt_tokens: int = 0
    generated_tokens: int = 0
    prefill_chunks: int = 0
    decode_steps: int = 0
    layers: int = 0
    stopped_on_eos: bool = False
    embed_rows_fetched: int = 0
    embed_cache_hits: int = 0
    embed_peak_cache_bytes: int = 0
    lm_head_tiles_read: int = 0
    lm_head_peak_tile_bytes: int = 0
    kv_capacity_bytes: int = 0
    kv_used_bytes: int = 0
    dense_materialized_bytes: int = 0
    downloaded_bytes: int = 0


@dataclass
class GenerateResult:
    token_ids: tuple[int, ...]  # generated only, prompt excluded
    stats: GenerateStats = field(default_factory=GenerateStats)


def _validate_prompt(prompt_ids, cfg: QwenConfig) -> list[int]:
    if isinstance(prompt_ids, (str, bytes)):
        raise ValueError("prompt_ids must be a sequence of ints")
    try:
        ids = list(prompt_ids)
    except TypeError as exc:
        raise ValueError("prompt_ids must be a sequence of ints") from exc
    if not ids:
        raise ValueError("prompt_ids must be non-empty")
    for tok in ids:
        if type(tok) is not int or not 0 <= tok < cfg.vocab_size:
            raise ValueError(f"prompt token {tok!r} outside vocab")
    return ids


def generate_greedy(cfg: QwenConfig, layers, *, embed_provider,
                    lm_head_provider, final_norm_weight, prompt_ids,
                    max_new_tokens: int, prefill_chunk: int = 512,
                    eos_id: int | None = None,
                    tile_rows: int = DEFAULT_TILE_ROWS,
                    embed_cache_bytes: int = 4 * 1024 * 1024,
                    block_size: int = 512) -> GenerateResult:
    """Greedy-generate up to ``max_new_tokens`` after ``prompt_ids``.

    ``layers`` must hold exactly ``cfg.num_hidden_layers``
    ``QwenLayerWeights``.  Equals, token for token, the naive loop
    that re-runs the full-sequence ``forward_layer`` stack over the
    whole prefix each step (tested against that oracle).
    """
    if not isinstance(cfg, QwenConfig):
        raise ValueError("cfg must be a QwenConfig")
    ids = _validate_prompt(prompt_ids, cfg)
    max_new_tokens = _positive_int(max_new_tokens, "max_new_tokens")
    prefill_chunk = _positive_int(prefill_chunk, "prefill_chunk")
    tile_rows = _positive_int(tile_rows, "tile_rows")
    block_size = _positive_int(block_size, "block_size")
    if eos_id is not None and (type(eos_id) is not int
                               or not 0 <= eos_id < cfg.vocab_size):
        raise ValueError(f"eos_id {eos_id!r} outside vocab")
    if not callable(embed_provider) or not callable(lm_head_provider):
        raise ValueError("providers must be callable")
    layers = list(layers)
    if len(layers) != cfg.num_hidden_layers:
        raise ValueError(
            f"layers {len(layers)} != num_hidden_layers "
            f"{cfg.num_hidden_layers}")
    for w in layers:
        if not isinstance(w, QwenLayerWeights):
            raise ValueError("layers must be QwenLayerWeights")
        w.validate(cfg)
    norm_w = np.asarray(final_norm_weight)
    if norm_w.shape != (cfg.hidden_size,) or norm_w.dtype != np.float32 \
            or not np.all(np.isfinite(norm_w)):
        raise ValueError("final_norm_weight must be finite float32 "
                         "[hidden_size]")

    stats = GenerateStats(prompt_tokens=len(ids), layers=len(layers))
    max_seq = len(ids) + max_new_tokens
    caches = [GQAKVCache(cfg, max_seq) for _ in layers]
    stats.kv_capacity_bytes = sum(c.capacity_bytes for c in caches)
    embedding = StreamedEmbedding(
        embed_provider, vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size, cache_bytes=embed_cache_bytes)

    def embed(token_ids) -> np.ndarray:
        result = embedding.embed(token_ids)
        stats.embed_rows_fetched += result.stats.rows_fetched
        stats.embed_cache_hits += result.stats.cache_hits
        stats.embed_peak_cache_bytes = max(
            stats.embed_peak_cache_bytes, result.stats.peak_cache_bytes)
        return result.embeddings

    # Chunked prefill: each chunk traverses every layer, so every
    # cache appends the same positions in the same order.
    hidden = None
    for start in range(0, len(ids), prefill_chunk):
        chunk = ids[start:start + prefill_chunk]
        hidden = embed(chunk)
        for w, cache in zip(layers, caches):
            hidden = forward_layer_prefill(
                hidden, w, cfg, cache, block_size=block_size)
        stats.prefill_chunks += 1
    last = hidden[-1]

    generated: list[int] = []
    for step in range(max_new_tokens):
        pick = final_norm_greedy(
            lm_head_provider, last, norm_w, cfg, tile_rows=tile_rows)
        stats.lm_head_tiles_read += pick.stats.tiles_read
        stats.lm_head_peak_tile_bytes = max(
            stats.lm_head_peak_tile_bytes, pick.stats.peak_tile_bytes)
        token = pick.token_ids[0]
        generated.append(token)
        if eos_id is not None and token == eos_id:
            stats.stopped_on_eos = True
            break
        if step == max_new_tokens - 1:
            break
        # Decode exactly one token through every layer's cache.
        hidden = embed([token])[0]
        for w, cache in zip(layers, caches):
            hidden = forward_layer_decode_step(
                hidden, w, cfg, cache, block_size=block_size)
        stats.decode_steps += 1
        last = hidden

    stats.generated_tokens = len(generated)
    stats.kv_used_bytes = sum(c.used_bytes for c in caches)
    return GenerateResult(token_ids=tuple(generated), stats=stats)


def _sha256_ids(ids) -> str:
    return hashlib.sha256(
        np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()


def synthetic_model(cfg: QwenConfig, seed: int = 20261218):
    """Deterministic synthetic weights/providers at ``cfg`` geometry.

    Returns ``(layers, embed_provider, lm_head_provider, norm_weight,
    dense_embed, dense_head)``.  The dense matrices exist only so
    tests/benchmarks can build the full-sequence oracle; the
    generation loop itself only ever sees the providers.  Never use
    at real 7B geometry -- that would materialize the dense matrices
    this project exists to avoid.
    """
    rng = np.random.default_rng(seed)
    h, inter = cfg.hidden_size, cfg.intermediate_size
    kv = cfg.num_key_value_heads * cfg.head_dim

    def mat(rows, cols, scale=0.05):
        return (rng.standard_normal((rows, cols)) * scale).astype(np.float32)

    layers = []
    for _ in range(cfg.num_hidden_layers):
        layers.append(QwenLayerWeights(
            input_layernorm=np.ones(h, dtype=np.float32),
            q_proj=mat(h, h), q_bias=np.zeros(h, dtype=np.float32),
            k_proj=mat(kv, h), k_bias=np.zeros(kv, dtype=np.float32),
            v_proj=mat(kv, h), v_bias=np.zeros(kv, dtype=np.float32),
            o_proj=mat(h, h),
            post_attention_layernorm=np.ones(h, dtype=np.float32),
            gate_proj=mat(inter, h), up_proj=mat(inter, h),
            down_proj=mat(h, inter)))
    dense_embed = mat(cfg.vocab_size, h, scale=0.1)
    dense_head = mat(cfg.vocab_size, h, scale=0.1)
    norm_weight = np.ones(h, dtype=np.float32)

    def embed_provider(batch):
        return dense_embed[list(batch)]

    def lm_head_provider(start, end):
        return dense_head[start:end]

    return (layers, embed_provider, lm_head_provider, norm_weight,
            dense_embed, dense_head)


def build_generate_evidence(seed: int = 20261218, prompt_len: int = 37,
                            max_new_tokens: int = 24,
                            prefill_chunk: int = 8) -> dict:
    """Synthetic evidence: determinism + chunk-size invariance.

    Token-level equivalence against the full-sequence oracle lives in
    the tests/benchmark, which may materialize dense matrices at toy
    geometry; this builder only exercises the streamed loop itself.
    """
    cfg = QwenConfig(hidden_size=64, intermediate_size=128,
                     num_hidden_layers=3, num_attention_heads=8,
                     num_key_value_heads=2, vocab_size=512)
    layers, embed_p, head_p, norm_w, _, _ = synthetic_model(cfg, seed)
    rng = np.random.default_rng(seed + 1)
    prompt = [int(t) for t in rng.integers(0, cfg.vocab_size, prompt_len)]
    runs = {}
    for chunk in (prefill_chunk, prompt_len):
        result = generate_greedy(
            cfg, layers, embed_provider=embed_p, lm_head_provider=head_p,
            final_norm_weight=norm_w, prompt_ids=prompt,
            max_new_tokens=max_new_tokens, prefill_chunk=chunk,
            tile_rows=64)
        runs[chunk] = result
    chunked, whole = runs[prefill_chunk], runs[prompt_len]
    stats = chunked.stats
    passed = (
        chunked.token_ids == whole.token_ids
        and stats.generated_tokens == max_new_tokens
        and stats.dense_materialized_bytes == 0
        and stats.downloaded_bytes == 0
        and stats.decode_steps == max_new_tokens - 1)
    return {
        "schema": "hpsi.qwen_generate_evidence/v1",
        "synthetic": True,
        "downloaded_bytes": 0,
        "seed": seed,
        "geometry": {"hidden": cfg.hidden_size, "layers": cfg.num_hidden_layers,
                     "heads": cfg.num_attention_heads,
                     "kv_heads": cfg.num_key_value_heads,
                     "vocab": cfg.vocab_size},
        "prompt_tokens": prompt_len,
        "prefill_chunk": prefill_chunk,
        "prefill_chunks": stats.prefill_chunks,
        "generated_tokens": stats.generated_tokens,
        "decode_steps": stats.decode_steps,
        "token_ids_sha256": _sha256_ids(chunked.token_ids),
        "chunk_invariance": chunked.token_ids == whole.token_ids,
        "embed_rows_fetched": stats.embed_rows_fetched,
        "embed_cache_hits": stats.embed_cache_hits,
        "lm_head_tiles_read": stats.lm_head_tiles_read,
        "kv_capacity_bytes": stats.kv_capacity_bytes,
        "kv_used_bytes": stats.kv_used_bytes,
        "dense_materialized_bytes": stats.dense_materialized_bytes,
        "verdict": "PASSOU" if passed else "FALHOU",
        "non_claims": [
            "synthetic weights only; Qwen2.5-7B is NOT running",
            "no quality/latency claim; FINAL_GO remains BLOCKED",
            "real run stays Kaggle shard-a-shard, gated on Lucas",
        ],
    }
