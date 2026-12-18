"""Streamed lm_head + fused sampler for the Qwen path (opt-in).

Bottleneck after the adapter (#167), gate/up fusion (#169), shard
encode (#170) and the queued KV-cache / multi-layer stream slices:
nothing computes the final logits.  The only logits path in the repo
is the Pythia experimental pipeline, which widens the whole head to
fp32 and materializes the full ``[vocab]`` logits vector
(``h @ head_w.T``).  On Qwen2.5-7B geometry the lm_head alone is
152064 x 3584 = 545M parameters -- the single largest tensor in the
model, read in full for every generated token -- so a dense head or
dense logits vector breaks the bounded-residency, dense=0 contract
the rest of the Qwen path now keeps.

This opt-in module streams the head in vocab-row tiles from a
caller-supplied tile provider (a mmap/store view, a coded-tile
decoder, or any callable ``provider(start, end) -> [rows, hidden]``)
and fuses selection into the same pass:

- ``greedy_streamed`` / ``topk_streamed`` keep only a bounded
  candidate set (``k`` ids + logits); the full logits vector is
  never materialized (``full_logits_bytes_materialized=0``) and the
  head is never held whole (``dense_head_bytes_materialized=0``;
  peak residency is one tile, reported in the stats);
- ``sample_streamed`` draws exactly from the temperature-scaled
  distribution with two streamed passes (online log-sum-exp, then
  inverse-CDF in vocab order) -- no sort, no dense logits.  With
  ``top_k`` the draw is exact within the retained candidate set;
  with ``top_p`` the nucleus is taken over the retained candidates
  and the call fails closed if the candidate cap cannot cover the
  requested mass, instead of silently approximating;
- sparse ``logit_bias`` / ``banned`` ids are applied per tile, so
  repetition penalties and forced/forbidden tokens need no dense
  bias vector either.

Ties break toward the lower token id everywhere (greedy, top-k
ordering, sampling), matching ``np.argmax`` on the dense reference.

Fail-closed: wrong shapes/dtypes, non-finite hidden or tile values,
a provider returning the wrong row count, out-of-range bias/banned
ids, ``k`` outside ``[1, vocab]``, non-positive temperature,
``top_p`` outside ``(0, 1]`` and sampling without an explicit seed
all raise before any result is returned.  The provider must be
re-readable (sampling reads tiles twice); a provider whose tiles
change between passes is detected via the pass-1 max/log-sum-exp
and refused.

Synthetic evidence only -- no weights downloaded, no real-model
quality/latency claim, FINAL_GO remains BLOCKED, G9
PASS_WITH_RESTRICTIONS unchanged.  A real 7B run stays cloud/CI-only
and separately gated, never the owner's PC.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hpsi.qwen_adapter import QwenConfig, rms_norm

# Pre-declared objective gate for the synthetic evidence manifest.
GATE_MAX_ABS_ERR = 1e-4
GATE_MIN_LOGITS_REDUCTION_X = 16.0  # full logits bytes / peak tile logits

DEFAULT_TILE_ROWS = 1024


@dataclass(frozen=True)
class LmHeadStats:
    vocab_size: int
    hidden_size: int
    tile_rows: int
    tiles_read: int
    passes: int
    peak_tile_bytes: int
    peak_logits_bytes: int
    dense_head_bytes_materialized: int = 0
    full_logits_bytes_materialized: int = 0

    @property
    def logits_reduction_x(self) -> float:
        full = self.vocab_size * 4
        return full / self.peak_logits_bytes if self.peak_logits_bytes else 0.0


@dataclass(frozen=True)
class TopKResult:
    token_ids: tuple[int, ...]  # descending logit, ties -> lower id first
    logits: tuple[float, ...]
    stats: LmHeadStats


@dataclass(frozen=True)
class SampleResult:
    token_id: int
    logit: float
    logprob: float  # under the (possibly truncated) sampling distribution
    stats: LmHeadStats


def _positive_int(value, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive int")
    return value


def _check_hidden(hidden, hidden_size: int) -> np.ndarray:
    h = np.asarray(hidden)
    if h.shape != (hidden_size,):
        raise ValueError(f"hidden shape {h.shape} != ({hidden_size},)")
    if h.dtype != np.float32:
        raise ValueError(f"hidden dtype {h.dtype} != float32")
    if not np.all(np.isfinite(h)):
        raise ValueError("hidden contains non-finite values")
    return h


def _check_sparse(vocab_size: int, logit_bias, banned):
    bias = {}
    if logit_bias:
        for token_id, delta in logit_bias.items():
            if type(token_id) is not int or not 0 <= token_id < vocab_size:
                raise ValueError(f"logit_bias id {token_id!r} out of range")
            delta = float(delta)
            if not math.isfinite(delta):
                raise ValueError("logit_bias delta must be finite")
            bias[token_id] = delta
    banned_set = set()
    if banned:
        for token_id in banned:
            if type(token_id) is not int or not 0 <= token_id < vocab_size:
                raise ValueError(f"banned id {token_id!r} out of range")
            banned_set.add(token_id)
    if len(banned_set) >= vocab_size:
        raise ValueError("banned covers the whole vocabulary")
    return bias, banned_set


class _TileReader:
    """One streamed pass over head tiles with residency accounting."""

    def __init__(self, provider, vocab_size, hidden_size, tile_rows,
                 bias, banned):
        if not callable(provider):
            raise ValueError("provider must be callable(start, end)")
        self.provider = provider
        self.vocab_size = _positive_int(vocab_size, "vocab_size")
        self.hidden_size = _positive_int(hidden_size, "hidden_size")
        self.tile_rows = _positive_int(tile_rows, "tile_rows")
        self.bias, self.banned = bias, banned
        self.tiles_read = 0
        self.peak_tile_bytes = 0
        self.peak_logits_bytes = 0

    def logits_tiles(self, h: np.ndarray):
        """Yield (start, logits float32[rows]) tile by tile."""
        for start in range(0, self.vocab_size, self.tile_rows):
            end = min(start + self.tile_rows, self.vocab_size)
            tile = np.asarray(self.provider(start, end))
            rows = end - start
            if tile.shape != (rows, self.hidden_size):
                raise ValueError(
                    f"provider tile [{start}:{end}] shape {tile.shape} "
                    f"!= ({rows}, {self.hidden_size})")
            if tile.dtype not in (np.float32, np.float16):
                raise ValueError(
                    f"provider tile dtype {tile.dtype} not float32/float16")
            if not np.all(np.isfinite(tile)):
                raise ValueError(f"provider tile [{start}:{end}] non-finite")
            self.tiles_read += 1
            self.peak_tile_bytes = max(self.peak_tile_bytes, tile.nbytes)
            logits = tile.astype(np.float32, copy=False) @ h
            self.peak_logits_bytes = max(
                self.peak_logits_bytes, logits.nbytes)
            if self.bias or self.banned:
                logits = logits.copy()
                for token_id, delta in self.bias.items():
                    if start <= token_id < end:
                        logits[token_id - start] += delta
                for token_id in self.banned:
                    if start <= token_id < end:
                        logits[token_id - start] = -np.inf
            yield start, logits

    def stats(self, passes: int) -> LmHeadStats:
        return LmHeadStats(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            tile_rows=self.tile_rows,
            tiles_read=self.tiles_read,
            passes=passes,
            peak_tile_bytes=self.peak_tile_bytes,
            peak_logits_bytes=self.peak_logits_bytes,
        )


def topk_streamed(provider, hidden, *, vocab_size: int, k: int,
                  tile_rows: int = DEFAULT_TILE_ROWS,
                  logit_bias=None, banned=None) -> TopKResult:
    """Exact top-k logits streaming head tiles; k=1 is greedy."""
    vocab_size = _positive_int(vocab_size, "vocab_size")
    k = _positive_int(k, "k")
    if k > vocab_size:
        raise ValueError(f"k={k} > vocab_size={vocab_size}")
    h = _check_hidden(hidden, _hidden_of(hidden))
    bias, banned_set = _check_sparse(vocab_size, logit_bias, banned)
    reader = _TileReader(provider, vocab_size, h.shape[0], tile_rows,
                         bias, banned_set)
    cand_ids = np.empty(0, dtype=np.int64)
    cand_logits = np.empty(0, dtype=np.float32)
    for start, logits in reader.logits_tiles(h):
        ids = np.arange(start, start + logits.shape[0], dtype=np.int64)
        cand_ids = np.concatenate([cand_ids, ids])
        cand_logits = np.concatenate([cand_logits, logits])
        if cand_ids.shape[0] > k:
            # Keep top-k; lexsort by (-logit, id) via stable argsort on
            # negated logits with ids pre-sorted ascending.
            order = np.argsort(-cand_logits, kind="stable")[:k]
            cand_ids, cand_logits = cand_ids[order], cand_logits[order]
    order = np.lexsort((cand_ids, -cand_logits))
    cand_ids, cand_logits = cand_ids[order], cand_logits[order]
    if not np.all(np.isfinite(cand_logits)):
        raise ValueError("top-k contains only banned/non-finite logits")
    return TopKResult(
        token_ids=tuple(int(i) for i in cand_ids),
        logits=tuple(float(v) for v in cand_logits),
        stats=reader.stats(passes=1),
    )


def _hidden_of(hidden) -> int:
    shape = np.asarray(hidden).shape
    if len(shape) != 1:
        raise ValueError(f"hidden must be 1-D, got shape {shape}")
    return int(shape[0])


def greedy_streamed(provider, hidden, *, vocab_size: int,
                    tile_rows: int = DEFAULT_TILE_ROWS,
                    logit_bias=None, banned=None) -> TopKResult:
    """Greedy next token (exact argmax, ties -> lower id), streamed."""
    return topk_streamed(provider, hidden, vocab_size=vocab_size, k=1,
                         tile_rows=tile_rows, logit_bias=logit_bias,
                         banned=banned)


def sample_streamed(provider, hidden, *, vocab_size: int, seed: int,
                    temperature: float = 1.0, top_k: int | None = None,
                    top_p: float | None = None,
                    tile_rows: int = DEFAULT_TILE_ROWS,
                    logit_bias=None, banned=None) -> SampleResult:
    """Exact temperature sampling over streamed head tiles.

    Without ``top_k``/``top_p``: two passes (online log-sum-exp,
    inverse-CDF in vocab order) draw from the full distribution.
    With ``top_k`` (required when ``top_p`` is set, as the candidate
    cap): the draw is exact within the retained top-k set, narrowed
    to the top-p nucleus when requested; if the retained mass cannot
    cover ``top_p`` the call raises instead of approximating.
    """
    vocab_size = _positive_int(vocab_size, "vocab_size")
    if type(seed) is not int:
        raise ValueError("sampling requires an explicit int seed")
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    if top_p is not None:
        top_p = float(top_p)
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if top_k is None:
            raise ValueError("top_p requires top_k as the candidate cap")
    h = _check_hidden(hidden, _hidden_of(hidden))
    bias, banned_set = _check_sparse(vocab_size, logit_bias, banned)
    rng = np.random.default_rng(seed)

    if top_k is not None:
        top = topk_streamed(provider, h, vocab_size=vocab_size, k=top_k,
                            tile_rows=tile_rows, logit_bias=logit_bias,
                            banned=banned)
        scaled = np.asarray(top.logits, dtype=np.float64) / temperature
        log_z_cand = _logsumexp(scaled)
        probs = np.exp(scaled - log_z_cand)
        if top_p is not None:
            # Full-distribution mass of the candidate set needs the
            # full log-sum-exp: one extra streamed pass.
            log_z_full, reader = _full_logsumexp(
                provider, h, vocab_size, tile_rows, bias, banned_set,
                temperature)
            cand_mass = math.exp(log_z_cand - log_z_full)
            if cand_mass < top_p:
                raise ValueError(
                    f"top_k={top_k} covers mass {cand_mass:.6f} < "
                    f"top_p={top_p}; raise the candidate cap")
            cumulative = np.cumsum(probs) * cand_mass
            keep = int(np.searchsorted(cumulative, top_p)) + 1
            keep = min(keep, len(probs))
            probs = probs[:keep]
            probs = probs / probs.sum()
            ids, logits = top.token_ids[:keep], top.logits[:keep]
            stats = LmHeadStats(
                vocab_size=vocab_size, hidden_size=h.shape[0],
                tile_rows=tile_rows,
                tiles_read=top.stats.tiles_read + reader.tiles_read,
                passes=2,
                peak_tile_bytes=max(top.stats.peak_tile_bytes,
                                    reader.peak_tile_bytes),
                peak_logits_bytes=max(top.stats.peak_logits_bytes,
                                      reader.peak_logits_bytes))
        else:
            ids, logits, stats = top.token_ids, top.logits, top.stats
        draw = float(rng.random())
        idx = int(np.searchsorted(np.cumsum(probs), draw, side="right"))
        idx = min(idx, len(probs) - 1)
        return SampleResult(token_id=int(ids[idx]),
                            logit=float(logits[idx]),
                            logprob=float(math.log(probs[idx])),
                            stats=stats)

    # Full-distribution exact draw: pass 1 log-sum-exp, pass 2 CDF.
    log_z, reader = _full_logsumexp(provider, h, vocab_size, tile_rows,
                                    bias, banned_set, temperature)
    threshold = float(rng.random())
    cumulative = 0.0
    chosen = None
    for start, logits in reader.logits_tiles(h):
        scaled = logits.astype(np.float64) / temperature
        tile_probs = np.exp(scaled - log_z)
        tile_cum = np.cumsum(tile_probs)
        if cumulative + tile_cum[-1] >= threshold:
            idx = int(np.searchsorted(tile_cum, threshold - cumulative,
                                      side="left"))
            idx = min(idx, logits.shape[0] - 1)
            chosen = (start + idx, float(logits[idx]),
                      float(scaled[idx] - log_z))
            break
        cumulative += float(tile_cum[-1])
    if chosen is None:
        # Tiles changed between passes (mass no longer sums to the
        # pass-1 log-sum-exp): refuse rather than return a biased draw.
        raise ValueError("provider tiles changed between sampling passes")
    return SampleResult(token_id=int(chosen[0]), logit=chosen[1],
                        logprob=chosen[2], stats=reader.stats(passes=2))


def _logsumexp(values: np.ndarray) -> float:
    peak = float(np.max(values))
    return peak + math.log(float(np.sum(np.exp(values - peak))))


def _full_logsumexp(provider, h, vocab_size, tile_rows, bias, banned,
                    temperature):
    reader = _TileReader(provider, vocab_size, h.shape[0], tile_rows,
                         bias, banned)
    peak = -math.inf
    total = 0.0
    for _start, logits in reader.logits_tiles(h):
        scaled = logits.astype(np.float64) / temperature
        tile_peak = float(np.max(scaled))
        if tile_peak == -math.inf:
            continue
        if tile_peak > peak:
            total = total * math.exp(peak - tile_peak) if peak > -math.inf else 0.0
            peak = tile_peak
        total += float(np.sum(np.exp(scaled - peak)))
    if peak == -math.inf or total <= 0:
        raise ValueError("no finite logits to sample from")
    return peak + math.log(total), reader


def final_norm_greedy(provider, hidden, norm_weight, cfg: QwenConfig, *,
                      tile_rows: int = DEFAULT_TILE_ROWS,
                      logit_bias=None, banned=None) -> TopKResult:
    """RMSNorm (final) + streamed greedy lm_head at cfg geometry."""
    h = _check_hidden(hidden, cfg.hidden_size)
    weight = np.asarray(norm_weight)
    if weight.shape != (cfg.hidden_size,) or weight.dtype != np.float32:
        raise ValueError("norm_weight must be float32 [hidden_size]")
    if not np.all(np.isfinite(weight)):
        raise ValueError("norm_weight contains non-finite values")
    normed = rms_norm(h, weight, cfg.rms_norm_eps).astype(np.float32)
    return greedy_streamed(provider, normed, vocab_size=cfg.vocab_size,
                           tile_rows=tile_rows, logit_bias=logit_bias,
                           banned=banned)


def lm_head_bytes(cfg: QwenConfig, *, itemsize: int = 2) -> int:
    """Dense lm_head bytes at cfg geometry (bf16/fp16 default)."""
    itemsize = _positive_int(itemsize, "itemsize")
    return cfg.vocab_size * cfg.hidden_size * itemsize
