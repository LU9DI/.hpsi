"""Real MoE checkpoint adapter: safetensors experts as MemoryCore blocks.

Parses a real ``.safetensors`` file (header + raw tensor payloads, the
format Hugging Face checkpoints ship) in Mixtral or Qwen-MoE layout:

- Mixtral: ``model.layers.{L}.block_sparse_moe.experts.{E}.w1|w2|w3.weight``
  (w1=gate, w3=up, w2=down) + ``...block_sparse_moe.gate.weight`` router.
- Qwen-MoE: ``model.layers.{L}.mlp.experts.{E}.gate_proj|up_proj|down_proj.weight``
  + ``model.layers.{L}.mlp.gate.weight`` router.

Each expert tensor is chunked into blocks served by
:class:`~hpsi.memory.weights_stream.SafetensorsSource` through
:class:`~hpsi.memory.memory_core.MemoryCore`, so budget/LRU/admission/
integrity (CRC32+SHA256 pinning, or a trusted ``expected_hashes``
manifest) apply exactly as for dense weights. Only the top-k experts a
token routes to are read; routing is the checkpoint's own router matrix
(softmax over top-k, renormalized, as in Mixtral/Qwen-MoE) and the
expert MLP is SwiGLU: ``down(silu(gate(x)) * up(x))``. Matvecs stream
row tiles from blocks; a whole expert tensor is never materialized.

Scope honesty: this executes the MoE block of each layer (optionally
with residual), not attention/norms/embeddings. Qwen2-MoE shared
experts are detected and refused explicitly rather than silently
dropped. Weights may be F32/F16/BF16. No gate claim.
"""
from __future__ import annotations

import math
import re
import struct
import time

from .manifest_chain import GENESIS_SHA256, seal_manifest
from .memory_core import MemoryCore
from .weights_stream import SafetensorsSource

_EXPERT_RE = re.compile(
    r"^model\.layers\.(\d+)\.(?:block_sparse_moe|mlp)\.experts\.(\d+)\."
    r"(w1|w2|w3|gate_proj|up_proj|down_proj)\.weight$")
_ROUTER_RE = re.compile(
    r"^model\.layers\.(\d+)\.(?:block_sparse_moe|mlp)\.gate\.weight$")
_ROLE = {"w1": "gate", "gate_proj": "gate",
         "w3": "up", "up_proj": "up",
         "w2": "down", "down_proj": "down"}
_WIDTH = {"F32": 4, "F16": 2, "BF16": 2}


class MoECheckpointError(ValueError):
    pass


def _decode_row(raw: bytes, dtype: str, cols: int):
    if dtype == "F32":
        return struct.unpack(f"<{cols}f", raw)
    if dtype == "F16":
        return struct.unpack(f"<{cols}e", raw)
    if dtype == "BF16":
        ints = struct.unpack(f"<{cols}I",
                             b"".join(b"\x00\x00" + raw[i:i + 2]
                                      for i in range(0, len(raw), 2)))
        return struct.unpack(f"<{cols}f", struct.pack(f"<{cols}I", *ints))
    raise MoECheckpointError(f"unsupported dtype {dtype!r} (F32/F16/BF16)")


class MoECheckpoint:
    """Top-k MoE execution over a safetensors checkpoint under budget."""

    def __init__(self, path, *, budget_bytes: int, topk: int = 2,
                 chunk_bytes: int | None = None, expected_hashes=None):
        if topk < 1:
            raise ValueError("topk must be >= 1")
        chunk = chunk_bytes or min(1 << 20, budget_bytes)
        if chunk > budget_bytes:
            raise ValueError("chunk_bytes must be <= budget_bytes")
        self.source = SafetensorsSource(path, chunk_bytes=chunk,
                                        expected_hashes=expected_hashes)
        self.core = MemoryCore(self.source, budget_bytes)
        self.topk = topk
        self.layout = None
        self.layers = {}   # layer -> {"router": name, "experts": {e: {role: name}}}
        self._discover()
        self._validate()
        # Routers are tiny and read every token: pin them when they fit
        # in half the budget (declared in metrics, never hidden).
        self.pinned_router_bytes = 0
        for slot in self.layers.values():
            for bid in self.source.tensor_blocks(slot["router"]):
                length = self.source.blocks[bid].length
                if self.pinned_router_bytes + length <= budget_bytes // 2:
                    self.core.pin(bid)
                    self.pinned_router_bytes += length
        self.routes = []   # (layer, [(expert, weight), ...]) per token

    # -- discovery ------------------------------------------------------
    def _discover(self):
        for name in self.source.tensors:
            if "shared_expert" in name:
                raise MoECheckpointError(
                    "shared_expert present (Qwen2-MoE): not executed by "
                    "this adapter; refusing instead of silently dropping it")
            m = _EXPERT_RE.match(name)
            if m:
                layer, expert, proj = int(m[1]), int(m[2]), m[3]
                layout = "mixtral" if proj.startswith("w") else "qwen-moe"
                if self.layout and self.layout != layout:
                    raise MoECheckpointError("mixed Mixtral/Qwen-MoE layouts")
                self.layout = layout
                slot = self.layers.setdefault(layer, {"experts": {}})
                slot["experts"].setdefault(expert, {})[_ROLE[proj]] = name
                continue
            m = _ROUTER_RE.match(name)
            if m:
                self.layers.setdefault(int(m[1]), {"experts": {}})["router"] = name
        if not self.layers or self.layout is None:
            raise MoECheckpointError(
                "no MoE experts found (Mixtral/Qwen-MoE layout expected)")

    def _shape(self, name):
        info = self.source.tensors[name]
        if info["dtype"] not in _WIDTH:
            raise MoECheckpointError(f"{name}: dtype {info['dtype']}")
        return info["shape"]

    def _validate(self):
        hidden = inter = None
        for layer in sorted(self.layers):
            slot = self.layers[layer]
            if "router" not in slot:
                raise MoECheckpointError(f"layer {layer}: router missing")
            experts = slot["experts"]
            if sorted(experts) != list(range(len(experts))):
                raise MoECheckpointError(f"layer {layer}: expert ids not 0..n-1")
            if self.topk > len(experts):
                raise MoECheckpointError("topk > n_experts")
            rshape = self._shape(slot["router"])
            if len(rshape) != 2 or rshape[0] != len(experts):
                raise MoECheckpointError(f"layer {layer}: router shape {rshape}")
            for expert, roles in experts.items():
                if set(roles) != {"gate", "up", "down"}:
                    raise MoECheckpointError(
                        f"layer {layer} expert {expert}: roles {sorted(roles)}")
                g, u, d = (self._shape(roles[r]) for r in ("gate", "up", "down"))
                if g != u or len(g) != 2 or d != [g[1], g[0]]:
                    raise MoECheckpointError(
                        f"layer {layer} expert {expert}: shapes {g} {u} {d}")
                if hidden is None:
                    inter, hidden = g
                elif (inter, hidden) != tuple(g):
                    raise MoECheckpointError("inconsistent expert shapes")
            if rshape[1] != hidden:
                raise MoECheckpointError(f"layer {layer}: router hidden mismatch")
        self.hidden, self.intermediate = hidden, inter
        self.n_experts = len(next(iter(self.layers.values()))["experts"])

    # -- execution --------------------------------------------------------
    def _matvec(self, name, vec):
        """Streamed row-tile matvec over MemoryCore blocks."""
        info = self.source.tensors[name]
        rows, cols = info["shape"]
        if len(vec) != cols:
            raise ValueError(f"{name}: vec {len(vec)} != cols {cols}")
        row_bytes = cols * _WIDTH[info["dtype"]]
        out, buf, row = [0.0] * rows, b"", 0
        for bid in self.source.tensor_blocks(name):
            buf += self.core.get(bid)
            while len(buf) >= row_bytes and row < rows:
                vals = _decode_row(buf[:row_bytes], info["dtype"], cols)
                out[row] = sum(v * vec[c] for c, v in enumerate(vals))
                buf, row = buf[row_bytes:], row + 1
        if row != rows or buf:
            raise MoECheckpointError(f"{name}: streamed {row}/{rows} rows")
        return out

    def route(self, layer: int, hidden):
        """Router top-k with softmax renormalization (checkpoint router)."""
        scores = self._matvec(self.layers[layer]["router"], hidden)
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:self.topk]
        peak = max(scores[i] for i in top)
        weights = [math.exp(scores[i] - peak) for i in top]
        total = sum(weights)
        return [(expert, w / total) for expert, w in zip(top, weights)]

    def _expert(self, layer: int, expert: int, hidden):
        roles = self.layers[layer]["experts"][expert]
        gate = self._matvec(roles["gate"], hidden)
        up = self._matvec(roles["up"], hidden)
        act = [(g / (1.0 + math.exp(-g))) * u for g, u in zip(gate, up)]
        return self._matvec(roles["down"], act)

    def forward_token(self, hidden, *, residual: bool = True):
        """Run every MoE layer in order; returns the output vector."""
        if len(hidden) != self.hidden:
            raise ValueError(f"hidden {len(hidden)} != {self.hidden}")
        x = [float(v) for v in hidden]
        for layer in sorted(self.layers):
            route = self.route(layer, x)
            self.routes.append((layer, route))
            y = [0.0] * self.hidden
            for expert, weight in route:
                out = self._expert(layer, expert, x)
                for i, v in enumerate(out):
                    y[i] += weight * v
            x = [a + b for a, b in zip(x, y)] if residual else y
        return x

    def run(self, hiddens, *, residual: bool = True):
        """Process tokens; returns (outputs, measured metrics)."""
        t0 = time.perf_counter()
        outputs = [self.forward_token(h, residual=residual) for h in hiddens]
        wall = time.perf_counter() - t0
        self.core.record_tokens(len(hiddens))
        snap = self.core.telemetry.snapshot()
        metrics = {
            "layout": self.layout,
            "layers": len(self.layers),
            "n_experts": self.n_experts,
            "topk": self.topk,
            "hidden": self.hidden,
            "intermediate": self.intermediate,
            "tokens": len(hiddens),
            "wall_s": round(wall, 6),
            "tokens_per_second": round(len(hiddens) / wall, 3) if wall else None,
            "bytes_per_token": snap["bytes_per_token"],
            "bytes_read": snap["bytes_read"],
            "hits": snap["hits"], "misses": snap["misses"],
            "evictions": snap["evictions"],
            "peak_resident_bytes": snap["peak_resident_bytes"],
            "budget_bytes": self.core.budget,
            "pinned_router_bytes": self.pinned_router_bytes,
            "expert_payload_bytes": sum(
                self.source.tensors[name]["data_offsets"][1]
                - self.source.tensors[name]["data_offsets"][0]
                for slot in self.layers.values()
                for roles in slot["experts"].values()
                for name in roles.values()),
            "latency_p50_s": snap["latency_p50_s"],
            "latency_p95_s": snap["latency_p95_s"],
            "latency_p99_s": snap["latency_p99_s"],
            "integrity": "crc32+sha256 pinning (expected_hashes for "
                         "first-read proof)" ,
        }
        return outputs, metrics

    def expert_block_ids(self, layer: int, expert: int):
        """MemoryCore block ids backing one expert (gate+up+down)."""
        roles = self.layers[layer]["experts"][expert]
        return {role: self.source.tensor_blocks(name)
                for role, name in roles.items()}

    def checkpoint_manifest(self, prev_sha256: str = GENESIS_SHA256):
        """Hash-chained manifest describing this MoE checkpoint.

        Pins layout, router/expert tensor shapes+dtypes and every block
        hash pinned/expected so far (see SafetensorsSource: hashes for
        blocks never read are absent, declared via ``blocks_pinned`` --
        never fabricated). Sealed with ``prev_sha256`` via
        :mod:`hpsi.memory.manifest_chain`, so successive checkpoints
        form a verifiable chain. No gate claim.
        """
        pinned = self.source.pinned_hashes()
        tensors = {}
        for name in sorted(self.source.tensors):
            info = self.source.tensors[name]
            tensors[name] = {
                "dtype": info["dtype"], "shape": list(info["shape"]),
                "data_offsets": list(info["data_offsets"]),
                "block_ids": self.source.tensor_blocks(name),
            }
        return seal_manifest({
            "format": "HPSI-MOE-CHECKPOINT",
            "layout": self.layout,
            "layers": sorted(self.layers),
            "n_experts": self.n_experts, "topk": self.topk,
            "hidden": self.hidden, "intermediate": self.intermediate,
            "tensors": tensors,
            "blocks_total": len(self.source.blocks),
            "blocks_pinned": len(pinned),
            "block_hashes": {str(bid): {"crc32": crc, "sha256": sha}
                             for bid, (crc, sha) in sorted(pinned.items())},
            "gate_claim": None,
        }, prev_sha256)
