"""Adaptador Pythia (GPT-NeoX) real para o DNM Remote Full-Forward.

Liga um checkpoint safetensors local (draft e/ou alvo) ao
``RemoteForwardServer``/``RemoteForwardClient`` de
:mod:`hpsi.memory.dnm_remote`, sem torch/transformers: parser
safetensors proprio (memmap, F16/F32/BF16) + forward GPT-NeoX em
NumPy (extra ``memory``; import preguicoso, fail-closed sem NumPy
ou sem checkpoint -- nunca baixa pesos, nunca finge modelo).

Convencao causal identica a do dnm_remote: ``forward(tokens)``
devolve logits por posicao, ``logits[i]`` prediz o token apos
``tokens[i]``. Residual paralelo (``use_parallel_residual``) e
rotary parcial (``rotary_pct``) vem do ``config.json`` do
checkpoint; arquitetura diferente de ``gpt_neox`` e recusada.

Benchmark honesto em duas camadas, nunca misturadas:

* fim-a-fim real nesta maquina (CPU/NumPy, loopback, RTT injetado
  por ``sleep`` no servidor): mede alpha empirico, tokens/rajada e
  tok/s real -- aqui quem manda e o compute local, nao a rede;
* projecao de ciclo: ``tokens_por_rajada / (draft_s + rtt_s +
  verify_s)`` com ``verify_s`` declarado pelo chamador (ex.: GPU
  remota). E projecao, nao medicao; o relatorio rotula cada numero.

Perfis (27-28/12/2026): RTT 50 ms -> 35-49 tok/s projetado com
alpha~0,72; edge RTT<=20 ms so chega perto de 99 com alpha>=0,84
(KILL com draft generico/destilado/EAGLE curto medidos). Este
adaptador mede o par real; nao promete 99.
"""
from __future__ import annotations

import json
import math
import struct
import time
from pathlib import Path

from .dnm_remote import RemoteForwardClient, RemoteForwardServer


class PythiaAdapterError(RuntimeError):
    pass


def _numpy():
    try:
        import numpy as np
    except ImportError as exc:  # fail-closed: sem NumPy, sem forward
        raise PythiaAdapterError(
            "NumPy ausente: instale o extra 'memory' (pip install .[memory])"
        ) from exc
    return np


_DTYPES = {"F16": "<f2", "F32": "<f4", "BF16": "<u2", "F64": "<f8"}


def _load_shard(np, path: Path) -> dict:
    with open(path, "rb") as fh:
        raw = fh.read(8)
        if len(raw) < 8:
            raise PythiaAdapterError(f"safetensors truncado: {path}")
        (hlen,) = struct.unpack("<Q", raw)
        header = json.loads(fh.read(hlen))
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    base = 8 + hlen
    weights = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        dtype = entry.get("dtype")
        if dtype not in _DTYPES:
            continue  # buffers nao-float (ex.: mascara attention.bias U8)
        start, end = entry["data_offsets"]
        arr = np.frombuffer(mm[base + start:base + end],
                            dtype=_DTYPES[dtype]).reshape(entry["shape"])
        weights[name] = (arr, dtype)
    return weights


class PythiaForward:
    """Forward GPT-NeoX residente a partir de um diretorio local.

    ``model_id`` default: nome do diretorio. Pesos ficam em memmap
    no dtype do checkpoint (sem pre-conversao: RAM limitada);
    cada matmul converte o peso da camada para float32.
    """

    def __init__(self, checkpoint_dir, *, model_id=None, cache_float32=False):
        self._np = _numpy()
        root = Path(checkpoint_dir)
        if not root.is_dir():
            raise PythiaAdapterError(f"checkpoint inexistente: {root}")
        cfg_path = root / "config.json"
        if not cfg_path.is_file():
            raise PythiaAdapterError(f"config.json ausente em {root}")
        cfg = json.loads(cfg_path.read_text())
        if cfg.get("model_type") != "gpt_neox":
            raise PythiaAdapterError(
                f"model_type {cfg.get('model_type')!r} != 'gpt_neox' (recusado)")
        self.config = cfg
        self.model_id = model_id or root.name
        self.layers = int(cfg["num_hidden_layers"])
        self.hidden = int(cfg["hidden_size"])
        self.heads = int(cfg["num_attention_heads"])
        self.vocab = int(cfg["vocab_size"])
        self.rotary_pct = float(cfg.get("rotary_pct", 0.25))
        self.rotary_base = float(cfg.get("rotary_emb_base", 10000))
        self.ln_eps = float(cfg.get("layer_norm_eps", 1e-5))
        self.parallel_residual = bool(cfg.get("use_parallel_residual", True))
        shards = sorted(root.glob("model*.safetensors"))
        if not shards:
            raise PythiaAdapterError(f"nenhum model*.safetensors em {root}")
        self._weights = {}
        for shard in shards:
            self._weights.update(_load_shard(self._np, shard))
        for required in ("gpt_neox.embed_in.weight", "embed_out.weight",
                         "gpt_neox.final_layer_norm.weight"):
            if required not in self._weights:
                raise PythiaAdapterError(f"peso obrigatorio ausente: {required}")
        self.forwards = 0
        self.forward_s = 0.0
        # cache f32 acelera ~3x em CPU (sem reconverter F16 a cada
        # forward), ao custo de 4 bytes/param em RAM: opt-in.
        self._cache = {} if cache_float32 else None

    # ------------------------------------------------------------ pesos
    def _w(self, name):
        if self._cache is not None and name in self._cache:
            return self._cache[name]
        np = self._np
        try:
            arr, dtype = self._weights[name]
        except KeyError:
            raise PythiaAdapterError(f"peso ausente: {name}") from None
        if dtype == "BF16":
            out = (arr.astype(np.uint32) << 16).view(np.float32)
        else:
            out = arr.astype(np.float32)
        if self._cache is not None:
            self._cache[name] = out
        return out

    def _ln(self, x, prefix):
        np = self._np
        mu = x.mean(-1, keepdims=True)
        var = x.var(-1, keepdims=True)
        return ((x - mu) / np.sqrt(var + self.ln_eps)
                * self._w(prefix + ".weight") + self._w(prefix + ".bias"))

    # ------------------------------------------------------------ forward
    def __call__(self, tokens):
        np = self._np
        ids = [int(t) for t in tokens]
        if not ids:
            raise PythiaAdapterError("tokens vazios")
        if min(ids) < 0 or max(ids) >= self.vocab:
            raise PythiaAdapterError("token fora do vocabulario")
        t0 = time.perf_counter()
        seq, hidden, heads = len(ids), self.hidden, self.heads
        head_dim = hidden // heads
        rot = int(head_dim * self.rotary_pct)
        h = self._w("gpt_neox.embed_in.weight")[ids]
        pos = np.arange(seq)
        inv = 1.0 / (self.rotary_base ** (np.arange(0, rot, 2) / rot))
        ang = np.outer(pos, inv)
        emb = np.concatenate([ang, ang], -1)
        cos = np.cos(emb)[None].astype(np.float32)
        sin = np.sin(emb)[None].astype(np.float32)
        mask = np.triu(np.ones((seq, seq), bool), 1)

        def rotary(x):
            xr, xp = x[..., :rot], x[..., rot:]
            half = rot // 2
            r = np.concatenate([-xr[..., half:], xr[..., :half]], -1)
            return np.concatenate([xr * cos + r * sin, xp], -1)

        def gelu(x):
            return 0.5 * x * (1 + np.tanh(
                0.7978845608 * (x + 0.044715 * x ** 3)))

        for layer in range(self.layers):
            p = f"gpt_neox.layers.{layer}."
            a = self._ln(h, p + "input_layernorm")
            qkv = (a @ self._w(p + "attention.query_key_value.weight").T
                   + self._w(p + "attention.query_key_value.bias"))
            qkv = qkv.reshape(seq, heads, 3 * head_dim)
            q = rotary(qkv[:, :, :head_dim].transpose(1, 0, 2))
            k = rotary(qkv[:, :, head_dim:2 * head_dim].transpose(1, 0, 2))
            v = qkv[:, :, 2 * head_dim:].transpose(1, 0, 2)
            att = q @ k.transpose(0, 2, 1) / math.sqrt(head_dim)
            att = np.where(mask, -1e30, att)
            att -= att.max(-1, keepdims=True)
            att = np.exp(att)
            att /= att.sum(-1, keepdims=True)
            ao = (att @ v).transpose(1, 0, 2).reshape(seq, hidden)
            ao = (ao @ self._w(p + "attention.dense.weight").T
                  + self._w(p + "attention.dense.bias"))
            mlp_in = self._ln(h if self.parallel_residual else h + ao,
                              p + "post_attention_layernorm")
            m = gelu(mlp_in @ self._w(p + "mlp.dense_h_to_4h.weight").T
                     + self._w(p + "mlp.dense_h_to_4h.bias"))
            m = (m @ self._w(p + "mlp.dense_4h_to_h.weight").T
                 + self._w(p + "mlp.dense_4h_to_h.bias"))
            h = h + ao + m if self.parallel_residual else h + ao + m
        h = self._ln(h, "gpt_neox.final_layer_norm")
        logits = h @ self._w("embed_out.weight").T
        self.forwards += 1
        self.forward_s += time.perf_counter() - t0
        return logits.tolist()


def projected_tokens_per_s(tokens_per_burst: float, *, draft_s: float,
                           rtt_ms: float, verify_s: float) -> float:
    """Projecao de ciclo (nao medicao): rajada / tempo do ciclo."""
    cycle = draft_s + rtt_ms / 1000.0 + verify_s
    if tokens_per_burst <= 0 or cycle <= 0:
        raise ValueError("tokens_per_burst/ciclo devem ser > 0")
    return tokens_per_burst / cycle


def benchmark(draft_dir, target_dir, prompt_tokens, *,
              rtt_ms_list=(0, 10, 20, 25, 50), max_tokens=24,
              burst_k=8, seed=0, draft_s_assumed=0.020, verify_s_assumed=0.010) -> dict:
    """Benchmark real draft->alvo com RTT injetado + projecao rotulada.

    Cada RTT roda uma geracao fim-a-fim nova (servidor loopback com
    ``sleep(rtt)`` por rajada). ``verify_s_assumed`` so entra na
    projecao (GPU remota hipotetica declarada), nunca no medido.
    """
    draft = PythiaForward(draft_dir, cache_float32=True)
    target = PythiaForward(target_dir, cache_float32=True)
    rows = []
    for rtt_ms in rtt_ms_list:
        def forward(tokens, _rtt=rtt_ms):
            if _rtt:
                time.sleep(_rtt / 1000.0)
            return target(tokens)

        server = RemoteForwardServer(
            forward, model_id=target.model_id).start()
        try:
            with RemoteForwardClient(
                    "127.0.0.1", server.port,
                    expect_model_id=target.model_id) as client:
                t0 = time.perf_counter()
                # Benchmark explicito do draft (congelado como
                # proposer padrao): opt-in consciente.
                out = client.generate(draft, prompt_tokens,
                                      max_tokens=max_tokens,
                                      burst_k=burst_k, seed=seed,
                                      allow_frozen_draft=True)
                wall = time.perf_counter() - t0
                tel = client.telemetry.snapshot()
        finally:
            server.stop()
        rows.append({
            "rtt_injected_ms": rtt_ms,
            "measured": {
                "tokens": len(out),
                "wall_s": round(wall, 3),
                "tokens_per_s_cpu_e2e": round(len(out) / wall, 3),
                "alpha_empirical": tel["alpha_empirical"],
                "tokens_per_burst": tel["tokens_per_burst"],
                "bursts": tel["bursts"],
                "rtt_p50_ms": tel["rtt_p50_ms"],
                "bytes_sent": tel["bytes_sent"],
                "bytes_recv": tel["bytes_recv"],
            },
            "projected_tokens_per_s": round(projected_tokens_per_s(
                tel["tokens_per_burst"], draft_s=draft_s_assumed,
                rtt_ms=rtt_ms, verify_s=verify_s_assumed), 2),
        })
    return {
        "draft": draft.model_id, "target": target.model_id,
        "burst_k": burst_k, "max_tokens": max_tokens,
        "draft_s_assumed_projection_only": draft_s_assumed,
        "verify_s_assumed_projection_only": verify_s_assumed,
        "note": ("measured = CPU/NumPy local + RTT injetado (compute "
                 "domina; rtt_p50 inclui forward CPU do alvo); "
                 "projected = tokens/rajada medido / (draft assumido "
                 "+ RTT + verify assumido)"),
        "rows": rows,
    }


def _main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="dnm_pythia")
    ap.add_argument("--draft", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--prompt-tokens", default="1,2,3,4,5,6,7,8")
    ap.add_argument("--rtt-ms", default="0,10,20,25,50")
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--burst-k", type=int, default=8)
    ap.add_argument("--draft-s-assumed", type=float, default=0.020)
    ap.add_argument("--verify-s-assumed", type=float, default=0.010)
    args = ap.parse_args(argv)
    result = benchmark(
        args.draft, args.target,
        [int(t) for t in args.prompt_tokens.split(",") if t.strip()],
        rtt_ms_list=tuple(float(x) for x in args.rtt_ms.split(",")),
        max_tokens=args.max_tokens, burst_k=args.burst_k,
        draft_s_assumed=args.draft_s_assumed,
        verify_s_assumed=args.verify_s_assumed)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
