"""EXPERIMENTAL inference pipeline: encode -> .hpsi container -> decode
-> inference. Not a maturity claim and not G0 approval.

Integrates the one measured configuration that passed its pre-fixed
thresholds on pythia-70m (PR #98: all 6 query_key_value tensors kept as
fp16 residual, remaining linears scaled+calibration additive, 5 stages,
group 128; PPL +1.43%, linears compression 2.00x, 512 eval tokens).
The greedy 2.2x allocation failed (+11.57% PPL) and is NOT used here.

Encode side may materialise dense weights (it starts from them).
Inference side never decodes a coded linear to a dense tensor: coded
linears run through ``codec.scaled_additive_kernel``; only fp16
residual / passthrough tensors (embeddings, norms, biases, QKV) are
stored and used raw, exactly as measured. Container is the existing
v0 format (raw codec tensors + a JSON manifest tensor); no format
change. NumPy required, like ``hpsi.codec``; not imported by
``hpsi/__init__`` so the stdlib-only container core stays stdlib-only.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import codec, entropy, identity
from . import provenance as _provenance
from .reader import HpsiReader
from .writer import TensorInput, write_container

MANIFEST_NAME = identity.RESERVED_NAMES[0]
MANIFEST_KIND = "experimental-pipeline-v1"
MANIFEST_KIND_V2 = "experimental-pipeline-v2"
MANIFEST_KIND_V3 = "experimental-pipeline-v3"  # + rANS entropy-coded codes
MANIFEST_KIND_V4 = "experimental-pipeline-v4"  # + byte-split rANS scales/codebooks
MANIFEST_KIND_V5 = "experimental-pipeline-v5"  # + low-rank head correction
HEAD_CORRECTION_NAMES = ("hpsi.head_correction.a", "hpsi.head_correction.b")
# The manifest is JSON metadata, not payload: cap it like the CLI
# inspect --json output (16 MiB, far above any current artifact --
# the measured Pythia-70m manifest is kilobytes) and refuse by
# descriptor size before read_tensor materialises it. Reader limits
# alone allow an 8 GiB tensor, so a hostile-but-valid container
# could otherwise force that allocation + JSON parse before any
# schema check. write_encoded enforces the same cap, so it never
# writes a container load_encoded would refuse.
MAX_MANIFEST_BYTES = 16 * 1024**2
AUX_FREQ_NAMES = ("hpsi.entropy.freq.scales_lo", "hpsi.entropy.freq.scales_hi",
                  "hpsi.entropy.freq.codebooks_lo",
                  "hpsi.entropy.freq.codebooks_hi")
EMBED_NAMES = ("gpt_neox.embed_in.weight", "embed_out.weight")
EMBED_BITS = 4  # group=GROUP; head scales weighted by CAL moments
# PR #101 head with moments_power=1.0 FALHOU (PPL +16.55% at 3.40x whole);
# embed_in INT4 alone was not the damage. Candidate: smoothed CAL
# moments (Feature 028 measured power 0.5 better), same rate/thresholds.
# Experimental, not approved, not G0.
HEAD_MOMENTS_POWER = 0.5
# Approved configuration (PR #98). Changing these invalidates the
# measured numbers; they are defaults, not tuned knobs.
STAGES, GROUP, SAMPLE_SIZE, ITERATIONS = 5, 128, 32768, 10
HEAD_DIM, ROTARY_DIM = 64, 16


def linear_names(layers: int) -> list[str]:
    return [f"gpt_neox.layers.{layer}.{suffix}.weight"
            for layer in range(layers)
            for suffix in ("attention.query_key_value", "attention.dense",
                           "mlp.dense_h_to_4h", "mlp.dense_4h_to_h")]


def residual_names(layers: int) -> list[str]:
    return [f"gpt_neox.layers.{layer}.attention.query_key_value.weight"
            for layer in range(layers)]


def _layers(weights) -> int:
    layers = 0
    while f"gpt_neox.layers.{layers}.attention.query_key_value.weight" in weights:
        layers += 1
    if layers == 0:
        raise ValueError("no gpt_neox layers found in weights")
    return layers


@dataclass
class EncodedModel:
    """Encode output: coded reps + fp16 raw tensors, pre-container."""
    reps: dict = field(default_factory=dict)   # name -> ScaledAdditiveRepresentation
    embed_reps: dict = field(default_factory=dict)  # name -> IntRepresentation
    raw: dict = field(default_factory=dict)    # name -> float16 ndarray
    layers: int = 0
    stages: int = STAGES
    group: int = GROUP
    residual: tuple | None = None  # fp16 QKV names; None = all QKV
    entropy_codes: bool = False  # rANS-code code planes in container
    entropy_aux: bool = False  # + byte-split rANS scales/codebooks (v4)
    head_correction: tuple | None = None  # (A vocab x r, B r x hidden) fp16
    _entropy_cache: dict = field(default_factory=dict, repr=False)
    provenance_overhead_bytes: int = 0  # set by signed write_encoded

    @property
    def effective_residual(self) -> tuple:
        return (residual_names(self.layers) if self.residual is None
                else tuple(self.residual))

    # Round 52: cache entries were keyed by name alone, so
    # replacing a rep after linears_payload_bytes populated the
    # cache wrote the old codes/scales silently. Entries now
    # carry a content fingerprint and are recomputed on any
    # mismatch (a poisoned entry is likewise ignored).
    @staticmethod
    def _fingerprint(*arrays):
        digest = hashlib.blake2b(digest_size=16)
        for arr in arrays:
            arr = np.ascontiguousarray(arr)
            digest.update(repr((arr.shape, arr.dtype.str)).encode())
            digest.update(arr.tobytes())
        return digest.digest()

    def _cached(self, key, fingerprint, compute):
        if not isinstance(self._entropy_cache, dict):
            self._entropy_cache = {}
        entry = self._entropy_cache.get(key)
        if not (isinstance(entry, tuple) and len(entry) == 2
                and entry[0] == fingerprint):
            entry = (fingerprint, compute())
            self._entropy_cache[key] = entry
        return entry[1]

    def entropy_stream(self, name):
        codes = self.reps[name].codes
        return self._cached(name, self._fingerprint(codes),
                            lambda: entropy.encode_codes(codes))

    def _aux_fingerprint(self):
        arrays = []
        for name in sorted(self.reps):
            arrays += [self.reps[name].scales,
                       self.reps[name].codebooks]
        return self._fingerprint(*arrays)

    def aux_freqs(self):
        return self._cached(
            "_aux_freqs", self._aux_fingerprint(),
            lambda: (entropy.pooled_fp16_freq(
                [r.scales for r in self.reps.values()])
                + entropy.pooled_fp16_freq(
                    [r.codebooks for r in self.reps.values()])))

    def aux_stream(self, name, kind):
        arr = getattr(self.reps[name], kind)
        fingerprint = self._fingerprint(arr) + self._aux_fingerprint()
        def compute():
            flo, fhi = self.aux_freqs()[0:2] if kind == "scales" \
                else self.aux_freqs()[2:4]
            return entropy.encode_fp16_split(arr, flo, fhi)
        return self._cached((name, kind), fingerprint, compute)

    @property
    def linears_payload_bytes(self) -> int:
        if self.entropy_codes or self.entropy_aux:
            coded = 0
            for name, rep in self.reps.items():
                stream, freq, lengths = self.entropy_stream(name)
                coded += len(stream) + freq.nbytes + 4 * len(lengths)
                if self.entropy_aux:
                    for kind in ("scales", "codebooks"):
                        aux, aux_lengths = self.aux_stream(name, kind)
                        coded += len(aux) + 4 * len(aux_lengths)
                else:
                    coded += rep.codebooks.nbytes + rep.scales.nbytes
            if self.entropy_aux:
                coded += sum(f.nbytes for f in self.aux_freqs())
        else:
            coded = sum(rep.artifact_bytes for rep in self.reps.values())
        residual = sum(arr.nbytes for name, arr in self.raw.items()
                       if name in self.effective_residual)
        return int(coded + residual + self.provenance_overhead_bytes)

    @property
    def embeddings_payload_bytes(self) -> int:
        total = sum(_embed_payload(r) for r in self.embed_reps.values())
        if self.head_correction is not None:
            total += sum(a.nbytes for a in self.head_correction)
        return int(total)


def _ln(x, w, b):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-5) * w + b


_erf = np.vectorize(math.erf)


def _gelu(x):
    return 0.5 * x * (1 + _erf(x / math.sqrt(2)))


def _rotary(x, cos, sin):
    xr, xp = x[..., :ROTARY_DIM], x[..., ROTARY_DIM:]
    half = ROTARY_DIM // 2
    rot = np.concatenate([-xr[..., half:], xr[..., :half]], axis=-1)
    return np.concatenate([xr * cos + rot * sin, xp], axis=-1)


def _validate_ids(ids, vocab=None, min_len=1):
    """Fail closed on token ids: 1-D integers, long enough, in vocab.

    Without this, empty/short input yielded NaN perplexity and negative
    ids silently wrapped around the embedding table (wrong tokens, no
    error) -- a measured number computed on unintended input.
    """
    arr = np.asarray(ids)
    if arr.ndim != 1 or arr.size < min_len:
        raise ValueError(
            f"ids must be 1-D with >= {min_len} tokens, got shape {arr.shape}")
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"ids must have integer dtype, got {arr.dtype}")
    if vocab is not None and (int(arr.min()) < 0 or int(arr.max()) >= vocab):
        raise ValueError(f"ids out of vocabulary [0, {vocab})")
    return arr


def _forward(linear, raw, layers, ids, capture=None, embed=None, head=None):
    """GPT-NeoX forward. ``linear(name, x) -> x @ W.T`` abstracts dense
    (encode/calibration) vs kernel (inference) execution."""
    vocab = (embed.shape[0] if embed is not None
             else raw["gpt_neox.embed_in.weight"].shape[0])
    ids = _validate_ids(ids, vocab=vocab)
    seq = len(ids)
    hidden = (embed.shape[1] if embed is not None
              else raw["gpt_neox.embed_in.weight"].shape[1])
    heads = hidden // HEAD_DIM
    h = (embed.lookup(ids) if embed is not None else
         raw["gpt_neox.embed_in.weight"][ids].astype(np.float32).copy())
    pos = np.arange(seq)
    inv_freq = 1.0 / (10000 ** (np.arange(0, ROTARY_DIM, 2) / ROTARY_DIM))
    ang = np.outer(pos, inv_freq)
    emb = np.concatenate([ang, ang], axis=-1)
    cos, sin = np.cos(emb)[None], np.sin(emb)[None]
    mask = np.triu(np.ones((seq, seq), bool), 1)
    for layer in range(layers):
        p = f"gpt_neox.layers.{layer}."
        a = _ln(h, raw[p + "input_layernorm.weight"],
                raw[p + "input_layernorm.bias"])
        if capture is not None:
            capture[p + "attention.query_key_value.weight"] = a
        qkv = linear(p + "attention.query_key_value.weight", a)
        qkv = qkv + raw[p + "attention.query_key_value.bias"]
        qkv = qkv.reshape(seq, heads, 3 * HEAD_DIM)
        q = _rotary(qkv[:, :, :HEAD_DIM].transpose(1, 0, 2), cos, sin)
        k = _rotary(qkv[:, :, HEAD_DIM:2 * HEAD_DIM].transpose(1, 0, 2),
                    cos, sin)
        v = qkv[:, :, 2 * HEAD_DIM:].transpose(1, 0, 2)
        att = q @ k.transpose(0, 2, 1) / math.sqrt(HEAD_DIM)
        att = np.where(mask, -1e30, att)
        att -= att.max(-1, keepdims=True)
        att = np.exp(att)
        att /= att.sum(-1, keepdims=True)
        ao = (att @ v).transpose(1, 0, 2).reshape(seq, hidden)
        if capture is not None:
            capture[p + "attention.dense.weight"] = ao
        ao = linear(p + "attention.dense.weight", ao)
        ao = ao + raw[p + "attention.dense.bias"]
        m = _ln(h, raw[p + "post_attention_layernorm.weight"],
                raw[p + "post_attention_layernorm.bias"])
        if capture is not None:
            capture[p + "mlp.dense_h_to_4h.weight"] = m
        g = _gelu(linear(p + "mlp.dense_h_to_4h.weight", m)
                  + raw[p + "mlp.dense_h_to_4h.bias"])
        if capture is not None:
            capture[p + "mlp.dense_4h_to_h.weight"] = g
        m = linear(p + "mlp.dense_4h_to_h.weight", g) \
            + raw[p + "mlp.dense_4h_to_h.bias"]
        h = h + ao + m
    h = _ln(h, raw["gpt_neox.final_layer_norm.weight"],
            raw["gpt_neox.final_layer_norm.bias"])
    if capture is not None:
        capture["embed_out.weight"] = h
    if head is not None:
        rep, stats = head[:2]
        x = np.ascontiguousarray(h, np.float32)
        logits = (codec.int_kernel(x, rep)
                  if isinstance(rep, codec.IntRepresentation)
                  else codec.scaled_additive_kernel(x, rep, stats))
        if len(head) > 2 and head[2] is not None:
            A, B = head[2]
            logits = logits + (x @ B.T) @ A.T
        return logits
    return h @ raw["embed_out.weight"].astype(np.float32).T


def encode_model(weights, cal_ids, *, stages=STAGES, group=GROUP,
                 sample_size=SAMPLE_SIZE, iterations=ITERATIONS,
                 embedding_bits=0, coded_qkv_layers=(), qkv_stages=6):
    """Encode fp32/fp16 ``weights`` with the approved configuration.

    Calibration moments come from a dense forward over ``cal_ids``
    (disjoint from any eval text; caller's responsibility, as in the
    measured experiment). QKV tensors stay fp16 residual; every other
    linear is scaled+calibration additive; all non-linear tensors are
    stored fp16 raw (exact for an fp16 source model).
    """
    layers = _layers(weights)
    raw = {name: np.asarray(w).astype(np.float16)
           for name, w in weights.items()}
    capture: dict = {}
    _forward(lambda name, x: x @ np.asarray(weights[name], np.float32).T,
             {n: a.astype(np.float32) for n, a in raw.items()},
             layers, cal_ids, capture=capture)
    moments = {k: codec.diagonal_moments(v) for k, v in capture.items()}
    coded_qkv = {residual_names(layers)[i] for i in coded_qkv_layers}
    residual = set(residual_names(layers)) - coded_qkv
    encoded = EncodedModel(layers=layers, stages=stages, group=group,
                           residual=tuple(sorted(residual)))
    for name in linear_names(layers):
        if name in residual:
            continue  # stays in raw as fp16 residual
        encoded.reps[name] = codec.train_scaled_additive(
            np.asarray(weights[name], np.float32),
            qkv_stages if name in coded_qkv else stages, group=group,
            moments=moments.get(name), sample_size=sample_size,
            iterations=iterations, init="kmeans++")
        del raw[name]
    if embedding_bits:
        # embed_in: weight-only INT (lookup has no activation);
        # embed_out: scales weighted by CAL final-hidden moments
        # (calibration disjoint from eval). No dense copy kept.
        encoded.embed_reps[EMBED_NAMES[0]] = codec.quantize_int(
            np.asarray(weights[EMBED_NAMES[0]], np.float32),
            embedding_bits, group=group)
        # INT4 head measured catastrophic (PPL +331.84%); head uses the
        # approved scaled+calibration additive (STAGES, CAL moments).
        encoded.embed_reps[EMBED_NAMES[1]] = codec.train_scaled_additive(
            np.asarray(weights[EMBED_NAMES[1]], np.float32), STAGES,
            group=group,
            moments=codec.diagonal_moments(capture["embed_out.weight"]),
            moments_power=HEAD_MOMENTS_POWER,
            sample_size=sample_size, iterations=iterations, init="kmeans++")
        for name in EMBED_NAMES:
            del raw[name]
    encoded.raw = raw
    return encoded


def quantize_model_embeddings(model, head_moments, *, bits=EMBED_BITS,
                              group=GROUP,
                              head_moments_power=HEAD_MOMENTS_POWER):
    """Upgrade a loaded v1 model to v2 EncodedModel: INT-quantize the
    fp16 embeddings (head weighted by CAL ``head_moments``), keep the
    already-coded linears and remaining raw tensors untouched."""
    kind = model.manifest.get("kind")
    encoded = EncodedModel(
        reps=dict(model.reps), layers=model.layers,
        stages=model.manifest["stages"], group=group,
        residual=tuple(model.manifest["residual"]),
        entropy_codes=kind in (MANIFEST_KIND_V3, MANIFEST_KIND_V4) or (
            kind == MANIFEST_KIND_V5
            and model.manifest.get("entropy", {}).get("codes", False)),
        entropy_aux=kind == MANIFEST_KIND_V4 or (
            kind == MANIFEST_KIND_V5
            and model.manifest.get("entropy", {}).get("aux", False)))
    encoded.embed_reps[EMBED_NAMES[0]] = codec.quantize_int(
        model.raw[EMBED_NAMES[0]], bits, group=group)
    encoded.embed_reps[EMBED_NAMES[1]] = codec.train_scaled_additive(
        model.raw[EMBED_NAMES[1]], STAGES, group=group,
        moments=head_moments, moments_power=head_moments_power,
        sample_size=SAMPLE_SIZE,
        iterations=ITERATIONS, init="kmeans++")
    encoded.raw = {n: a.astype(np.float16) for n, a in model.raw.items()
                   if n not in EMBED_NAMES}
    return encoded


def head_lowrank_correction(weights, rep, moments, rank):
    """Weighted low-rank residual correction for the coded head.

    Encode-side only (starts from dense weights): residual
    R = W - decode(rep); minimise ||(R - A B) diag(w)||_F with
    w = sqrt(moments/mean(moments)) via SVD of R diag(w).
    Returns (A, B) fp16; inference computes logits += (h B^T) A^T
    without materialising the dense head or residual.
    """
    if type(rank) is not int or rank < 1:
        raise ValueError("head correction rank must be a positive int")
    W = np.asarray(weights, np.float32)
    if W.ndim != 2 or tuple(W.shape) != tuple(rep.shape):
        raise ValueError("head weights shape must match head rep shape")
    if rank > min(W.shape):
        raise ValueError("head correction rank exceeds head shape")
    m = np.asarray(moments, np.float64)
    if m.shape != (W.shape[1],) or not np.isfinite(m).all() or (m <= 0).any():
        raise ValueError("head moments must be positive finite per hidden unit")
    residual = W - codec.decode_scaled_additive_reference(rep)
    w = np.sqrt(m / m.mean())
    u, sv, vt = np.linalg.svd(residual * w[None, :], full_matrices=False)
    A = (u[:, :rank] * sv[:rank][None, :]).astype(np.float16)
    B = (vt[:rank] / w[None, :]).astype(np.float16)
    if not (np.isfinite(A).all() and np.isfinite(B).all()):
        raise ValueError("head correction factors are non-finite in fp16")
    return A, B


def _embed_spec(rep) -> dict:
    if isinstance(rep, codec.IntRepresentation):
        return {"kind": "int", "shape": list(rep.shape),
                "bits": rep.bits, "group": rep.group}
    return {"kind": "scaled_additive", "shape": list(rep.shape),
            "dim": rep.dim, "group": rep.group, "stages": rep.stages}


def _manifest(encoded: EncodedModel) -> dict:
    return {
        "kind": (MANIFEST_KIND_V5 if encoded.head_correction is not None
                 else MANIFEST_KIND_V4 if encoded.entropy_aux
                 else MANIFEST_KIND_V3 if encoded.entropy_codes
                 else MANIFEST_KIND_V2 if encoded.embed_reps
                 else MANIFEST_KIND),
        "layers": encoded.layers,
        "stages": encoded.stages, "group": encoded.group,
        "residual": list(encoded.effective_residual),
        "coded": {name: {"shape": list(rep.shape), "dim": rep.dim,
                         "group": rep.group, "stages": rep.stages,
                         **({"entropy_lengths":
                             encoded.entropy_stream(name)[2],
                             "codes_shape": list(rep.codes.shape)}
                            if encoded.entropy_codes
                            or encoded.entropy_aux else {}),
                         **({"aux_lengths": {
                                 kind: encoded.aux_stream(name, kind)[1]
                                 for kind in ("scales", "codebooks")},
                             "scales_shape": list(rep.scales.shape),
                             "codebooks_shape": list(rep.codebooks.shape)}
                            if encoded.entropy_aux else {})}
                  for name, rep in sorted(encoded.reps.items())},
        "embeddings": {name: _embed_spec(rep)
                       for name, rep in sorted(encoded.embed_reps.items())},
        "raw": {name: list(arr.shape)
                for name, arr in sorted(encoded.raw.items())},
        **({"entropy": {"codes": encoded.entropy_codes,
                         "aux": encoded.entropy_aux},
            "head_correction": {
            "rank": int(encoded.head_correction[0].shape[1]),
            "shape": [int(encoded.head_correction[0].shape[0]),
                      int(encoded.head_correction[1].shape[1])]}}
           if encoded.head_correction is not None else {}),
    }


_DERIVED_SUFFIXES = ("codes", "codes_rans", "codes_freq", "codebooks",
                     "codebooks_rans", "scales", "scales_rans", "packed")


def _identity_claims(coded, embeddings, raw, head_correction=False):
    """R-2 claims: reserved names + one logical name per identity
    section + derived tensor names claimed by exactly one identity."""
    claims = [(MANIFEST_NAME, "reserved:manifest"),
              (_provenance.PROVENANCE_TENSOR_NAME, "reserved:provenance")]
    sections = [("coded", coded), ("embeddings", embeddings),
                ("raw", raw)]
    if head_correction:
        sections.append(("head_correction", HEAD_CORRECTION_NAMES))
    for section, names in sections:
        for name in names:
            claims.append((name, f"{section}:{name}"))
            if section != "raw":
                for suffix in _DERIVED_SUFFIXES:
                    claims.append((f"{name}.{suffix}", f"{section}:{name}"))
    return claims


def _validate_head_correction(correction, embed_reps) -> None:
    if correction is None:
        return
    if not isinstance(correction, tuple) or len(correction) != 2:
        raise ValueError("malformed experimental manifest: "
                         "head_correction must be an (A, B) tuple")
    A, B = correction
    head = embed_reps.get(EMBED_NAMES[1]) if isinstance(embed_reps, dict) else None
    if head is None or not all(
            isinstance(a, np.ndarray) and a.dtype == np.dtype(np.float16)
            and a.ndim == 2 and np.isfinite(a).all() for a in (A, B)) \
            or A.shape[0] != head.shape[0] or B.shape[1] != head.shape[1] \
            or A.shape[1] != B.shape[0] or not 1 <= A.shape[1] <= B.shape[1]:
        raise ValueError("malformed experimental manifest: "
                         "head_correction factors must be finite fp16 "
                         "(vocab x r, r x hidden) matching the coded head")


def _validate_encoded_identity(encoded: EncodedModel) -> None:
    """R-2b/R-2c closure: write side validates the same identity
    rules admission enforces, before any file is written."""
    # Validate the raw residual value, not effective_residual: a bare
    # string would otherwise be scanned per character and a
    # non-iterable would raise TypeError (R-2 audit restriction 2).
    # Round 48: top-level stages/group were unchecked on both
    # sides (missing/-1/0/"x"/1.5/True loaded, and write emitted
    # them), though the writer always emits them and
    # quantize_model_embeddings reads manifest["stages"].
    if type(encoded.stages) is not int or encoded.stages < 1 or \
            type(encoded.group) is not int or encoded.group < 1:
        raise ValueError("malformed experimental manifest: "
                         "stages/group must be positive ints")
    # Round 55: entropy flags were truthiness-tested at several
    # sites (manifest kind, spec fields, tensor loops) with no
    # type check, unlike stages/group (round 48): a flipping
    # __bool__ wrote a v3 manifest over plain tensors, a
    # container load_encoded then refused, and non-bool truthy
    # values silently selected entropy. Pin exact bool here,
    # before any file is written.
    if type(encoded.entropy_codes) is not bool or \
            type(encoded.entropy_aux) is not bool:
        raise ValueError("malformed experimental manifest: "
                         "entropy_codes/entropy_aux must be bool")
    if encoded.residual is not None:
        identity.check_unique_names(encoded.residual)
    identity.check_identity_claims(_identity_claims(
        encoded.reps, encoded.embed_reps, encoded.raw,
        encoded.head_correction is not None))
    _validate_head_correction(encoded.head_correction, encoded.embed_reps)
    # Round 46: coded embeddings are both-or-none on load (round 44)
    # but write_encoded accepted one/foreign embedding and produced
    # a container load_encoded then refused. Mirror load here,
    # before any file is written.
    if encoded.embed_reps and \
            set(encoded.embed_reps) != set(EMBED_NAMES):
        raise ValueError("malformed experimental manifest: coded "
                         "embeddings must be exactly both EMBED_NAMES")
    # Round 49: embedding kind per name was unchecked on both
    # sides: a scaled_additive embed_in wrote/loaded, then forward
    # leaked raw AttributeError from _EmbedLookup (rep.bits).
    # Producers always emit embed_in INT (lookup has no
    # activation); _forward supports an INT or scaled head, so
    # only embed_in is pinned, plus rep types _embed_spec knows.
    if encoded.embed_reps and (
            not isinstance(encoded.embed_reps[EMBED_NAMES[0]],
                           codec.IntRepresentation) or not isinstance(
                encoded.embed_reps[EMBED_NAMES[1]],
                (codec.IntRepresentation,
                 codec.ScaledAdditiveRepresentation))):
        raise ValueError("malformed experimental manifest: embed_in "
                         "must be INT, head INT or scaled_additive")
    # Round 50: coded-rep/raw value types were unchecked on write,
    # though load constructs exactly scaled_additive coded reps
    # and f16 raw tensors: an INT/object coded rep or list raw
    # leaked raw AttributeError, and big-endian f16 raw wrote
    # silently, loading back as different values.
    if any(not isinstance(rep, codec.ScaledAdditiveRepresentation)
           for rep in encoded.reps.values()) or any(
               not isinstance(arr, np.ndarray)
               or arr.dtype != np.dtype(np.float16)
               for arr in encoded.raw.values()):
        raise ValueError("malformed experimental manifest: coded "
                         "reps must be scaled_additive, raw tensors "
                         "float16 arrays")
    # Round 51: rep type alone (round 50) does not pin internals:
    # constructors validate them and kernels re-check (a rep
    # mutated through object.__setattr__ must still fail
    # deterministically), but the writer trusted them -- big-endian
    # codebooks/scales mutated in after construction wrote
    # silently, loading back as different values, and a mutated
    # shape produced a container load refused. Revalidate every
    # coded/embedding rep here, via the base class so a subclass
    # cannot waive it.
    for rep in (*encoded.reps.values(), *encoded.embed_reps.values()):
        # Round 57: rep scalar/shape fields are normalised to
        # exact types by the constructors, but _validate reads
        # shape via __getitem__ while the manifest serialises
        # list(rep.shape) via __iter__: a tuple subclass mutated
        # in after construction (round 51 style) with a lying
        # __iter__ validated as (4, 4) yet wrote shape [999, 999],
        # a container load_encoded then refused. Pin exact
        # tuple-of-exact-ints shape and exact-int dim/group/bits
        # (the other manifest-serialised rep fields), as with
        # stages/group/layers.
        scalars = ((rep.bits, rep.group)
                   if isinstance(rep, codec.IntRepresentation)
                   else (rep.dim, rep.group))
        if type(rep.shape) is not tuple or len(rep.shape) != 2 or \
                any(type(v) is not int for v in rep.shape) or \
                any(type(v) is not int for v in scalars):
            raise ValueError(
                "malformed experimental manifest: rep shape/"
                "dim/group/bits must be exact ints")
        try:
            (codec.IntRepresentation._validate(rep)
             if isinstance(rep, codec.IntRepresentation)
             else codec.ScaledAdditiveRepresentation._validate(rep))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "malformed experimental manifest: rep internals "
                f"invalid: {exc}") from None
        # Round 58: scaled rep.stages is a derived property
        # (codes.shape[0]) serialised into the manifest, but a
        # subclass overriding it validated via the base class
        # (round 51) yet wrote stages=999 over 1-stage tensors,
        # a container load_encoded then refused. Pin it to the
        # exact validated stage count before any file is written.
        if isinstance(rep, codec.ScaledAdditiveRepresentation) and (
                type(rep.stages) is not int
                or rep.stages != int(rep.codes.shape[0])):
            raise ValueError(
                "malformed experimental manifest: rep stages "
                "must equal coded stage count")
    # R-2 audit restriction 3: validate the residual partition itself,
    # mirroring load_encoded, so write_encoded cannot produce a
    # container load_encoded rejects (reserved/out-of-QKV residual,
    # residual also coded, QKV neither residual nor coded, or
    # residual tensor absent from raw).
    # Round 56: layers was isinstance-checked only, unlike
    # stages/group (exact int, round 48) and the entropy flags
    # (exact bool, round 55): an int subclass with lying
    # __gt__/__lt__ bypassed the round-47 bound below and
    # materialised residual_names(300_000) (~1.1 s) before the
    # partition check refused it. Pin exact int, as on load
    # (_check_manifest_schema already requires type is int).
    if type(encoded.layers) is not int or encoded.layers < 0:
        raise ValueError("manifest residual/coded QKV partition invalid")
    # Round 47: load bounds layers by the container tensor count
    # (round 40), but write materialised residual_names(layers)
    # unbounded first: layers=2_000_000 with no tensors took 6.3 s
    # and 624 MiB before the partition check refused it. Every
    # layer's QKV must be coded or residual-in-raw, so layers
    # cannot exceed the coded+raw tensor count; refuse before
    # materialising any names.
    if encoded.layers > len(encoded.reps) + len(encoded.raw):
        raise ValueError("manifest residual/coded QKV partition invalid")
    qkv = set(residual_names(encoded.layers))
    residual = set(encoded.effective_residual)
    if not residual <= qkv or residual & set(encoded.reps) or \
            residual | (qkv & set(encoded.reps)) != qkv or \
            not residual <= set(encoded.raw):
        raise ValueError("manifest residual/coded QKV partition invalid")


def write_encoded(path, encoded: EncodedModel, *,
                  provenance_private_keys=None,
                  provenance_claims=None) -> Path:
    """Write ``encoded`` as a v0 .hpsi container (manifest + raw tensors).

    Opt-in provenance: with ``provenance_private_keys`` (hybrid
    Ed25519+ML-DSA by default, see ``hpsi.provenance``) a signed
    envelope tensor binding every other tensor is added; without it
    the written bytes are exactly the unsigned container as before.
    """
    # Round 54: validation reads reps/embed_reps/raw via keys/
    # values, the manifest and tensor loops via items(), and the
    # entropy paths via __getitem__ -- a dict subclass overriding
    # one view wrote different values than the model held and
    # validation saw (held scale 1.0, written 7.0, silently).
    # Snapshot plain dicts (dict() copies a subclass's underlying
    # storage, ignoring overridden views) and the residual
    # sequence once, so validation, manifest and tensors all
    # describe the same model. Encoded bytes for an unchanged
    # model are identical; no format/codec change.
    if not isinstance(encoded, EncodedModel) or not all(
            isinstance(section, dict) for section in
            (encoded.reps, encoded.embed_reps, encoded.raw)):
        raise ValueError("malformed experimental manifest: "
                         "encoded must be an EncodedModel with "
                         "dict reps/embed_reps/raw")
    caller = encoded
    encoded = EncodedModel(
        reps=dict(encoded.reps), embed_reps=dict(encoded.embed_reps),
        raw=dict(encoded.raw), layers=encoded.layers,
        stages=encoded.stages, group=encoded.group,
        residual=(tuple(encoded.residual)
                  if isinstance(encoded.residual, (list, tuple))
                  else encoded.residual),
        entropy_codes=encoded.entropy_codes,
        entropy_aux=encoded.entropy_aux,
        head_correction=encoded.head_correction,
        _entropy_cache=encoded._entropy_cache,
        provenance_overhead_bytes=encoded.provenance_overhead_bytes)
    _validate_encoded_identity(encoded)
    tensors = []
    manifest = json.dumps(_manifest(encoded), sort_keys=True).encode()
    if len(manifest) > MAX_MANIFEST_BYTES:
        raise ValueError(
            f"experimental manifest is {len(manifest)} bytes, over "
            f"the {MAX_MANIFEST_BYTES}-byte cap load_encoded enforces")
    tensors.append(TensorInput(MANIFEST_NAME, (len(manifest),), "u8",
                               manifest))
    if encoded.entropy_aux:
        for freq_name, freq in zip(AUX_FREQ_NAMES, encoded.aux_freqs()):
            tensors.append(TensorInput(freq_name, (freq.nbytes,), "u8",
                                       freq.tobytes()))
    for name, rep in sorted(encoded.reps.items()):
        if encoded.entropy_codes or encoded.entropy_aux:
            stream, freq, _ = encoded.entropy_stream(name)
            tensors.append(TensorInput(f"{name}.codes_rans",
                                       (len(stream),), "u8", stream))
            # freq table stored as raw u8 bytes (v0 format has no u16)
            tensors.append(TensorInput(f"{name}.codes_freq",
                                       (freq.nbytes,), "u8",
                                       freq.tobytes()))
        else:
            tensors.append(TensorInput(f"{name}.codes", rep.codes.shape,
                                       "u8", np.ascontiguousarray(
                                           rep.codes).tobytes()))
        if encoded.entropy_aux:
            for kind in ("codebooks", "scales"):
                aux, _ = encoded.aux_stream(name, kind)
                tensors.append(TensorInput(f"{name}.{kind}_rans",
                                           (len(aux),), "u8", aux))
        else:
            # Round 53: codebooks/scales went to tobytes() directly,
            # unlike every other tensor here; an ndarray subclass
            # with a lying tobytes() (mutated in after construction,
            # round 51 style) wrote different values than the rep
            # held. ascontiguousarray strips the subclass, as on
            # the codes/packed/raw paths.
            tensors.append(TensorInput(
                f"{name}.codebooks", rep.codebooks.shape, "f16",
                np.ascontiguousarray(rep.codebooks).tobytes()))
            tensors.append(TensorInput(
                f"{name}.scales", rep.scales.shape, "f16",
                np.ascontiguousarray(rep.scales).tobytes()))
    for name, rep in sorted(encoded.embed_reps.items()):
        if isinstance(rep, codec.IntRepresentation):
            tensors.append(TensorInput(f"{name}.packed", rep.packed.shape,
                                       "u8", np.ascontiguousarray(
                                           rep.packed).tobytes()))
        else:
            tensors.append(TensorInput(f"{name}.codes", rep.codes.shape,
                                       "u8", np.ascontiguousarray(
                                           rep.codes).tobytes()))
            tensors.append(TensorInput(
                f"{name}.codebooks", rep.codebooks.shape, "f16",
                np.ascontiguousarray(rep.codebooks).tobytes()))
        tensors.append(TensorInput(f"{name}.scales", rep.scales.shape, "f16",
                                   np.ascontiguousarray(rep.scales).tobytes()))
    if encoded.head_correction is not None:
        for name, arr in zip(HEAD_CORRECTION_NAMES,
                             encoded.head_correction):
            tensors.append(TensorInput(name, arr.shape, "f16",
                                       np.ascontiguousarray(arr).tobytes()))
    for name, arr in sorted(encoded.raw.items()):
        tensors.append(TensorInput(name, arr.shape, "f16",
                                   np.ascontiguousarray(arr).tobytes()))
    if provenance_private_keys is not None:
        tensors = _provenance.sign_container_tensors(
            tensors, provenance_private_keys, provenance_claims)
        written = write_container(path, tensors,
                                  allow_reserved_names=True)
        with HpsiReader.open(written) as reader:
            caller.provenance_overhead_bytes = (
                _provenance.provenance_overhead_bytes(reader))
        return written
    caller.provenance_overhead_bytes = 0
    return write_container(path, tensors,
                           allow_reserved_names=True)


def _embed_payload(rep) -> int:
    if isinstance(rep, codec.IntRepresentation):
        return rep.packed.nbytes + rep.scales.nbytes
    return rep.artifact_bytes


class _EmbedLookup:
    """Dequantizes only the requested embedding rows (never dense)."""
    def __init__(self, rep):
        self.rep, self.shape = rep, rep.shape

    def lookup(self, ids):
        rep, ids = self.rep, np.asarray(ids)
        per = 8 // rep.bits
        packed = rep.packed[ids]                       # (seq, n/per)
        u = np.empty((len(ids), rep.shape[1]), np.uint8)
        for i in range(per):
            u[:, i::per] = (packed >> (i * rep.bits)) & ((1 << rep.bits) - 1)
        q = u.astype(np.float32) - 2 ** (rep.bits - 1)
        scales = np.repeat(rep.scales[ids].astype(np.float32), rep.group, 1)
        return q * scales


@dataclass
class ExperimentalModel:
    """Decoded container, ready for kernel inference. Experimental."""
    reps: dict
    raw: dict          # name -> float32 ndarray (fp16 source, widened)
    layers: int
    manifest: dict
    container_bytes: int = 0
    stats: object = field(default_factory=codec.KernelStats)
    embed_reps: dict = field(default_factory=dict)
    residual: tuple | None = None  # fp16 QKV names; None = all QKV
    stored_linears_payload_bytes: int | None = None  # entropy containers
    provenance_manifest: dict | None = None  # set only when verified
    provenance_overhead_bytes: int = 0  # envelope+directory delta
    head_correction: tuple | None = None  # (A, B) float32, v5

    @property
    def linears_payload_bytes(self) -> int:
        if self.stored_linears_payload_bytes is not None:
            return int(self.stored_linears_payload_bytes
                       + self.provenance_overhead_bytes)
        coded = sum(rep.artifact_bytes for rep in self.reps.values())
        residual = sum(self.raw[n].size * 2
                       for n in (residual_names(self.layers)
                                 if self.residual is None
                                 else self.residual))
        return int(coded + residual + self.provenance_overhead_bytes)

    @property
    def embeddings_payload_bytes(self) -> int:
        if self.embed_reps:
            total = sum(_embed_payload(r)
                        for r in self.embed_reps.values())
            if self.head_correction is not None:
                total += sum(a.size * 2 for a in self.head_correction)
            return int(total)
        return int(sum(self.raw[n].size * 2 for n in EMBED_NAMES))

    def linear(self, name, x):
        rep = self.reps.get(name)
        if rep is not None:
            return codec.scaled_additive_kernel(
                np.ascontiguousarray(x, np.float32), rep, self.stats)
        return x @ self.raw[name].T

    def forward(self, ids):
        embed = self.embed_reps.get(EMBED_NAMES[0])
        head = self.embed_reps.get(EMBED_NAMES[1])
        return _forward(self.linear, self.raw, self.layers, ids,
                        embed=_EmbedLookup(embed) if embed else None,
                        head=(head, self.stats, self.head_correction) if head else None)

    def perplexity(self, ids):
        ids = _validate_ids(ids, min_len=2)
        logits = self.forward(ids)
        if logits.ndim != 2 or logits.shape[0] != len(ids):
            raise ValueError(f"logits shape {logits.shape} != ({len(ids)}, vocab)")
        if not np.isfinite(logits).all():
            raise ValueError("non-finite logits: perplexity is not measurable")
        lp = logits[:-1] - logits[:-1].max(-1, keepdims=True)
        lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
        nll = -lp[np.arange(len(ids) - 1), ids[1:]].mean()
        return float(np.exp(nll)), float(nll)


def _check_manifest_schema(manifest, tensor_count: int) -> None:
    """Fail closed (ValueError) on a structurally malformed manifest
    (round 40). Previously a non-object manifest, a missing/non-object
    section or a float ``layers`` leaked raw AttributeError/KeyError/
    TypeError past load_encoded's ValueError contract, ``layers=-1``
    loaded as a model (empty range, empty partition), and a huge
    ``layers`` made residual_names() materialise that many strings
    before the partition check could refuse it. Each layer needs at
    least one QKV tensor in the container, so ``layers`` is bounded
    by the tensor count. Parsed JSON already has exact types."""
    def bad(what):
        raise ValueError(f"malformed experimental manifest: {what}")
    if type(manifest) is not dict:
        bad("manifest must be an object")
    layers = manifest.get("layers")
    if type(layers) is not int or not 0 <= layers <= tensor_count:
        bad("layers must be an int within the container tensor count")
    # Round 48: stages/group likewise (writer always emits both;
    # quantize_model_embeddings reads manifest["stages"], so a
    # missing/invalid value leaked KeyError downstream).
    if type(manifest.get("stages")) is not int \
            or manifest["stages"] < 1 \
            or type(manifest.get("group")) is not int \
            or manifest["group"] < 1:
        bad("stages/group must be positive ints")
    for section in ("coded", "raw"):
        if type(manifest.get(section)) is not dict:
            bad(f"{section} must be an object")
    if type(manifest.get("embeddings", {})) is not dict:
        bad("embeddings must be an object")
    # Round 41: a missing residual leaked raw KeyError at the
    # partition check; non-list residual keeps check_unique_names'
    # exact IdentityError message, so only absence is schema here.
    if "residual" not in manifest:
        bad("residual must be present")


def _check_manifest_specs(manifest) -> None:
    """Spec-level schema (round 40), checked after the R-2 identity
    claims so identity collisions keep their exact D4/duplicate
    messages even when the colliding spec is also malformed."""
    def bad(what):
        raise ValueError(f"malformed experimental manifest: {what}")
    def int_list(value):
        return type(value) is list and all(type(v) is int for v in value)
    # Round 43: manifest kind and per-spec entropy flags were
    # independent on load, though the writer derives kind from them
    # (v3 = entropy codes, v4 = + aux, embeddings => v2+). A v3
    # manifest with plain (non-entropy) coded tensors loaded with
    # stored_linears_payload_bytes=0 for 12 stored bytes: the plain
    # parts are only counted under entropy, so kind/spec mismatch
    # silently undercounts the honest payload. Fail closed on any
    # mismatch (writer invariant, not a new criterion).
    kind = manifest.get("kind")
    correction = manifest.get("head_correction")
    if (correction is not None) != (kind == MANIFEST_KIND_V5):
        bad("head_correction present iff manifest kind is v5")
    entropy_flags = manifest.get("entropy")
    if (entropy_flags is not None) != (kind == MANIFEST_KIND_V5):
        bad("entropy flags present iff manifest kind is v5")
    if entropy_flags is not None and (
            type(entropy_flags) is not dict
            or set(entropy_flags) != {"codes", "aux"}
            or type(entropy_flags.get("codes")) is not bool
            or type(entropy_flags.get("aux")) is not bool
            or (entropy_flags["aux"] and not entropy_flags["codes"])):
        bad("entropy flags spec")
    if correction is not None:
        if type(correction) is not dict or set(correction) != {"rank", "shape"} \
                or type(correction.get("rank")) is not int \
                or not int_list(correction.get("shape")) \
                or len(correction["shape"]) != 2 \
                or correction["shape"][0] < 1 or correction["shape"][1] < 1 \
                or not 1 <= correction["rank"] <= correction["shape"][1]:
            bad("head_correction spec")
        head_spec = manifest.get("embeddings", {}).get(EMBED_NAMES[1])
        if not isinstance(head_spec, dict) or \
                head_spec.get("shape") != correction["shape"]:
            bad("head_correction shape must match coded head shape")
    if kind == MANIFEST_KIND and manifest.get("embeddings"):
        bad("v1 manifest must not code embeddings")
    # Round 44: the both-embeddings check sat only on v2, so a v3/v4
    # manifest coding one embedding (or a name outside EMBED_NAMES)
    # loaded with the other embedding raw yet uncounted:
    # embeddings_payload_bytes sums embed_reps alone when any exist,
    # silently undercounting the honest payload (32 raw bytes
    # dropped in the repro). Coded embeddings are both-or-none
    # under every kind (writer/quantize invariant).
    if manifest.get("embeddings") and \
            set(manifest["embeddings"]) != set(EMBED_NAMES):
        bad("coded embeddings must be exactly both EMBED_NAMES")
    for name, spec in manifest["coded"].items():
        if type(spec) is not dict or not int_list(spec.get("shape")) \
                or any(type(spec.get(k)) is not int
                       for k in ("dim", "group", "stages")):
            bad(f"coded spec for {name!r}")
        want_codes = kind in (MANIFEST_KIND_V3, MANIFEST_KIND_V4) or (
            kind == MANIFEST_KIND_V5 and entropy_flags["codes"])
        want_aux = kind == MANIFEST_KIND_V4 or (
            kind == MANIFEST_KIND_V5 and entropy_flags["aux"])
        if ("entropy_lengths" in spec) != want_codes or (
                "aux_lengths" in spec) != want_aux:
            bad(f"coded spec entropy/aux vs manifest kind for {name!r}")
        for key in ("entropy_lengths", "codes_shape",
                    "scales_shape", "codebooks_shape"):
            if key in spec and not int_list(spec[key]):
                bad(f"coded spec {key} for {name!r}")
        if "aux_lengths" in spec and (
                type(spec["aux_lengths"]) is not dict or not all(
                    int_list(spec["aux_lengths"].get(k))
                    for k in ("scales", "codebooks"))):
            bad(f"coded spec aux_lengths for {name!r}")
        # Round 42: derived entropy shapes were trusted before the
        # rep validation that would reject them, so a tiny container
        # with codes_shape=[1,10**5,10**5] forced a 9.31 GiB
        # allocation (MemoryError past the ValueError contract);
        # aux scales/codebooks shapes likewise, and a missing
        # codes_shape/scales_shape leaked raw KeyError. Derived
        # shapes must match the spec they derive from (writer
        # invariant: codes (stages,m,n/dim), scales (m,n/group),
        # codebooks (stages,K,dim), 1<=K<=256 uint8 codes; each
        # rANS plane stream is at least its 4-byte state).
        if "entropy_lengths" in spec or "aux_lengths" in spec:
            shape, dim = spec["shape"], spec["dim"]
            group, stages = spec["group"], spec["stages"]
            if len(shape) != 2 or shape[0] < 1 or shape[1] < 1 \
                    or dim < 1 or shape[1] % dim or stages < 1 \
                    or group < 1 or shape[1] % group:
                bad(f"coded spec shape/dim/group/stages for {name!r}")
            m, n = shape
            if "entropy_lengths" in spec and (
                    spec.get("codes_shape") != [stages, m, n // dim]
                    or len(spec["entropy_lengths"]) != stages
                    or any(v < 4 for v in spec["entropy_lengths"])):
                bad(f"coded spec entropy_lengths/codes_shape for {name!r}")
            if "aux_lengths" in spec:
                cb = spec.get("codebooks_shape")
                if spec.get("scales_shape") != [m, n // group] \
                        or type(cb) is not list or len(cb) != 3 \
                        or cb[0] != stages or not 1 <= cb[1] <= 256 \
                        or cb[2] != dim or any(
                            len(spec["aux_lengths"][k]) != 2 or any(
                                v < 4 for v in spec["aux_lengths"][k])
                            for k in ("scales", "codebooks")):
                    bad(f"coded spec aux_lengths/shapes for {name!r}")
    for name, spec in manifest.get("embeddings", {}).items():
        # Round 41: missing/unknown kind leaked raw KeyError (the
        # unknown-kind check sat behind tensor lookups for a kind
        # that was never validated).
        if type(spec) is not dict or spec.get("kind") not in (
                "int", "scaled_additive") \
                or not int_list(spec.get("shape")) \
                or type(spec.get("group")) is not int or (
                    spec.get("kind") == "int"
                    and type(spec.get("bits")) is not int) or (
                    spec.get("kind") == "scaled_additive" and any(
                        type(spec.get(k)) is not int
                        for k in ("dim", "stages"))):
            bad(f"embedding spec for {name!r}")
        # Round 49: scaled_additive embed_in loaded, then forward
        # leaked AttributeError from _EmbedLookup; pin embed_in to
        # INT on load as on write (head INT|scaled both supported).
        if name == EMBED_NAMES[0] and spec["kind"] != "int":
            bad("embed_in must be INT, head INT or scaled_additive")
    for name, shape in manifest["raw"].items():
        if not int_list(shape):
            bad(f"raw shape for {name!r}")


def _manifest_tensor(reader, name):
    """Round 41: a manifest referencing a tensor absent from the
    container leaked reader.tensor's raw KeyError past load_encoded's
    ValueError contract."""
    try:
        return reader.tensor(name)
    except KeyError:
        raise ValueError(
            f"manifest tensor missing from container: {name}") from None


def load_encoded(path, *, provenance_policy=None,
                 trusted_public_keys=None) -> ExperimentalModel:
    """Open + verify a container written by :func:`write_encoded` and
    decode it into reps/raw tensors. Raises ValueError on a manifest
    that does not describe the container exactly.

    Opt-in provenance: with ``provenance_policy`` the signed envelope
    must verify against pinned ``trusted_public_keys`` before any
    tensor is decoded (unsigned/downgraded/tampered artifacts are
    rejected); the verified manifest is exposed on the model and the
    envelope overhead is counted in ``linears_payload_bytes``.
    Without a policy, behaviour is as before except that a present
    envelope tensor is tolerated and its overhead counted -- it is
    NOT verified and ``provenance_manifest`` stays None.
    """
    if trusted_public_keys is not None and provenance_policy is None:
        raise ValueError(
            "trusted_public_keys requires an explicit provenance_policy")
    path = Path(path)
    with HpsiReader.open(path) as reader:
        reader.verify()
        names = {t.name for t in reader.tensors}
        provenance_manifest = None
        provenance_overhead = _provenance.provenance_overhead_bytes(reader)
        if provenance_policy is not None:
            provenance_manifest = _provenance.verify_container_reader(
                reader, trusted_public_keys, provenance_policy)
        if MANIFEST_NAME not in names:
            raise ValueError("container has no experimental manifest")
        # Refuse by descriptor size before reading (envelope class):
        # read_tensor would materialise up to the reader's 8 GiB
        # tensor limit from a hostile artifact before JSON/schema
        # checks could refuse it.
        manifest_bytes = reader.tensor(MANIFEST_NAME).logical_bytes
        if manifest_bytes > MAX_MANIFEST_BYTES:
            raise ValueError(
                f"experimental manifest is {manifest_bytes} bytes, "
                f"over the {MAX_MANIFEST_BYTES}-byte cap; "
                "refusing to load it")
        manifest = identity.strict_json_loads(
            reader.read_tensor(MANIFEST_NAME))
        _check_manifest_schema(manifest, len(reader.tensors))
        if manifest.get("kind") not in (MANIFEST_KIND, MANIFEST_KIND_V2,
                                        MANIFEST_KIND_V3, MANIFEST_KIND_V4,
                                        MANIFEST_KIND_V5):
            raise ValueError(f"unknown manifest kind {manifest.get('kind')!r}")
        # R-2 (D-15AC G2): one logical name, one identity section;
        # derived tensor names claimed by exactly one identity;
        # reserved names never a logical identity. Order-invariant.
        identity.check_identity_claims(_identity_claims(
            manifest.get("coded", {}), manifest.get("embeddings", {}),
            manifest.get("raw", {}),
            manifest.get("head_correction") is not None))
        # R-2b closure: duplicate residual entries rejected, not
        # masked by set(); exact duplicate-name whole message.
        identity.check_unique_names(manifest.get("residual", []))
        _check_manifest_specs(manifest)
        expected = {MANIFEST_NAME}
        if _provenance.PROVENANCE_TENSOR_NAME in names:
            expected.add(_provenance.PROVENANCE_TENSOR_NAME)
        reps = {}
        stored_payload = 0
        aux_freqs = None
        if manifest["kind"] == MANIFEST_KIND_V4 or (
                manifest["kind"] == MANIFEST_KIND_V5
                and manifest["entropy"]["aux"]):
            aux_freqs = []
            for freq_name in AUX_FREQ_NAMES:
                expected.add(freq_name)
                # Exact-size descriptor check before reading: the
                # table is 512 bytes by construction, so a larger
                # tensor is refused by size instead of being read
                # whole (up to the 8 GiB tensor limit) first.
                if _manifest_tensor(reader, freq_name).logical_bytes != 512:
                    raise ValueError(f"{freq_name}: bad freq table size")
                table = np.frombuffer(reader.read_tensor(freq_name),
                                      dtype=np.uint8)
                aux_freqs.append(table.view(np.uint16).copy())
                stored_payload += table.nbytes
        for name, spec in manifest["coded"].items():
            parts = {}
            suffixes = ((("codes_rans", np.uint8), ("codes_freq", np.uint8))
                        if "entropy_lengths" in spec
                        else (("codes", np.uint8),))
            aux = "aux_lengths" in spec
            aux_suffixes = ((("codebooks_rans", np.uint8),
                             ("scales_rans", np.uint8)) if aux else
                            (("codebooks", np.float16),
                             ("scales", np.float16)))
            for suffix, dtype in suffixes + aux_suffixes:
                tensor_name = f"{name}.{suffix}"
                expected.add(tensor_name)
                desc = _manifest_tensor(reader, tensor_name)
                parts[suffix] = np.frombuffer(
                    reader.read_tensor(tensor_name), dtype=dtype
                ).reshape(desc.shape).copy()
            if "entropy_lengths" in spec:
                codes = entropy.decode_codes(
                    parts["codes_rans"].tobytes(),
                    parts["codes_freq"].view(np.uint16).reshape(
                        spec["stages"], 256),
                    spec["entropy_lengths"], spec["codes_shape"])
                stored_payload += (len(parts["codes_rans"])
                                   + parts["codes_freq"].nbytes
                                   + 4 * len(spec["entropy_lengths"]))
            else:
                codes = parts["codes"]
            if aux:
                if aux_freqs is None:
                    raise ValueError("aux_lengths without v4 freq tables")
                decoded = {}
                for i, kind in enumerate(("scales", "codebooks")):
                    stream = parts[f"{kind}_rans"].tobytes()
                    lengths = spec["aux_lengths"][kind]
                    decoded[kind] = entropy.decode_fp16_split(
                        stream, lengths, aux_freqs[2 * i],
                        aux_freqs[2 * i + 1], spec[f"{kind}_shape"])
                    stored_payload += len(stream) + 4 * len(lengths)
                codebooks, scales = decoded["codebooks"], decoded["scales"]
            else:
                codebooks, scales = parts["codebooks"], parts["scales"]
                if "entropy_lengths" in spec:
                    stored_payload += codebooks.nbytes + scales.nbytes
            rep = codec.ScaledAdditiveRepresentation(
                codes, codebooks, scales,
                tuple(spec["shape"]), dim=spec["dim"], group=spec["group"])
            if rep.stages != spec["stages"]:
                raise ValueError(f"{name}: stages mismatch with manifest")
            reps[name] = rep
        embed_reps = {}
        for name, spec in manifest.get("embeddings", {}).items():
            suffixes = (("packed", np.uint8), ("scales", np.float16)) \
                if spec["kind"] == "int" else \
                (("codes", np.uint8), ("codebooks", np.float16),
                 ("scales", np.float16))
            parts = {}
            for suffix, dtype in suffixes:
                tensor_name = f"{name}.{suffix}"
                expected.add(tensor_name)
                desc = _manifest_tensor(reader, tensor_name)
                parts[suffix] = np.frombuffer(
                    reader.read_tensor(tensor_name), dtype=dtype
                ).reshape(desc.shape).copy()
            if spec["kind"] == "int":
                embed_reps[name] = codec.IntRepresentation(
                    spec["bits"], parts["packed"], parts["scales"],
                    tuple(spec["shape"]), group=spec["group"])
            elif spec["kind"] == "scaled_additive":
                embed_reps[name] = codec.ScaledAdditiveRepresentation(
                    parts["codes"], parts["codebooks"], parts["scales"],
                    tuple(spec["shape"]), dim=spec["dim"],
                    group=spec["group"])
            else:
                raise ValueError(f"{name}: unknown embedding kind")
        if manifest["kind"] == MANIFEST_KIND_V2 and \
                set(embed_reps) != set(EMBED_NAMES):
            raise ValueError("v2 manifest must code both embeddings")
        raw = {}
        for name, shape in manifest["raw"].items():
            expected.add(name)
            desc = _manifest_tensor(reader, name)
            if list(desc.shape) != list(shape) or desc.dtype != "f16":
                raise ValueError(f"{name}: shape/dtype mismatch with manifest")
            raw[name] = np.frombuffer(
                reader.read_tensor(name), dtype=np.float16
            ).reshape(desc.shape).copy().astype(np.float32)
        head_correction = None
        if manifest.get("head_correction") is not None:
            spec = manifest["head_correction"]
            vocab, hidden = spec["shape"]
            factors = []
            for name, shape in zip(HEAD_CORRECTION_NAMES,
                                   ((vocab, spec["rank"]),
                                    (spec["rank"], hidden))):
                expected.add(name)
                desc = _manifest_tensor(reader, name)
                if list(desc.shape) != list(shape) or desc.dtype != "f16":
                    raise ValueError(
                        f"{name}: shape/dtype mismatch with manifest")
                factors.append(np.frombuffer(
                    reader.read_tensor(name), dtype=np.float16
                ).reshape(desc.shape).copy().astype(np.float32))
            if not all(np.isfinite(a).all() for a in factors):
                raise ValueError("head_correction factors are non-finite")
            head_correction = tuple(factors)
        if names != expected:
            raise ValueError(
                f"container tensors != manifest: {sorted(names ^ expected)}")
        qkv = set(residual_names(manifest["layers"]))
        residual = set(manifest["residual"])
        # Round 45: residual absent from raw loaded (writer already
        # refused it): linears_payload_bytes then leaked raw KeyError
        # (v1/v2) and the v3/v4 stored-payload sum raised it during
        # load itself, past the ValueError contract.
        if not residual <= qkv or residual & set(reps) or \
                residual | (qkv & set(reps)) != qkv or \
                not residual <= set(raw):
            raise ValueError("manifest residual/coded QKV partition invalid")
        entropy_stored = manifest["kind"] in (MANIFEST_KIND_V3,
                                              MANIFEST_KIND_V4) or (
            manifest["kind"] == MANIFEST_KIND_V5
            and manifest["entropy"]["codes"])
        if entropy_stored:
            stored_payload += sum(raw[n].size * 2 for n in residual)
        return ExperimentalModel(
            reps=reps, raw=raw, embed_reps=embed_reps,
            layers=manifest["layers"], manifest=manifest,
            container_bytes=path.stat().st_size,
            residual=tuple(sorted(residual)),
            stored_linears_payload_bytes=(stored_payload
                                          if entropy_stored else None),
            head_correction=head_correction,
            provenance_manifest=provenance_manifest,
            provenance_overhead_bytes=provenance_overhead)


def input_fingerprint(text: str, ids) -> dict:
    """SHA-256 of source text and of the exact token-id sequence used,
    so calibration/evaluation disjointness is auditable, not asserted."""
    import hashlib
    ids = np.asarray(ids, dtype=np.int64)
    return {"text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "token_ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
            "tokens": int(len(ids))}


def stability_verdict(cells, *, max_degradation=0.05, max_eval_spread=0.03,
                      max_cal_sensitivity=0.02, min_compression=1.9):
    """Verdict for a calibration x evaluation stability grid.

    ``cells``: iterable of dicts with ``calibration``, ``evaluation``,
    ``ppl_degradation``, ``compression``, ``dense_bytes``. PASSOU iff
    every cell degrades <= ``max_degradation``, the degradation spread
    across evaluations (per calibration) <= ``max_eval_spread``, the
    spread across calibrations (per evaluation) <=
    ``max_cal_sensitivity``, and compression/dense hold in every cell.
    Pure function; thresholds are the caller's pre-fixed contract.
    """
    cells = list(cells)
    if not cells:
        raise ValueError("stability grid is empty")
    def spread(key, group):
        vals = {}
        for c in cells:
            vals.setdefault(c[group], []).append(c[key])
        return max(max(v) - min(v) for v in vals.values())
    eval_spread = spread("ppl_degradation", "calibration")
    cal_sens = spread("ppl_degradation", "evaluation")
    worst = max(c["ppl_degradation"] for c in cells)
    checks = dict(
        worst_cell_ok=worst <= max_degradation,
        eval_spread_ok=eval_spread <= max_eval_spread,
        cal_sensitivity_ok=cal_sens <= max_cal_sensitivity,
        compression_ok=all(c["compression"] >= min_compression
                           for c in cells),
        no_dense_ok=all(c["dense_bytes"] == 0 for c in cells))
    return dict(worst_degradation=worst, eval_spread=eval_spread,
                cal_sensitivity=cal_sens, checks=checks,
                passed=all(checks.values()))


def select_coded_subset(candidates, needed_saving):
    """Exact predictive selection (not greedy): choose the subset of
    ``candidates`` (dicts with ``name``, ``saving_bytes``,
    ``predicted_delta``) minimising total predicted delta subject to
    total saving >= ``needed_saving``; ties break to the smallest
    saving (minimal downgrade from the proven configuration, extra
    compression is not rewarded). Exact DP over subsets; raises
    ValueError if the saving is unreachable."""
    # dp[saving] = (predicted, names tuple); prune dominated states
    dp = {0: (0.0, ())}
    for cand in candidates:
        for saving, (pred, names) in list(dp.items()):
            ns = saving + int(cand["saving_bytes"])
            npred = pred + float(cand["predicted_delta"])
            cur = dp.get(ns)
            if cur is None or npred < cur[0]:
                dp[ns] = (npred, names + (cand["name"],))
        # keep only Pareto-optimal (saving, predicted) states
        best, keep = None, {}
        for saving in sorted(dp, reverse=True):
            pred, names = dp[saving]
            if best is None or pred <= best:
                keep[saving] = (pred, names)
                best = pred
        dp = keep
    feasible = [(pred, saving, names) for saving, (pred, names)
                in dp.items() if saving >= needed_saving]
    if not feasible:
        raise ValueError("needed saving unreachable from candidates")
    pred, saving, names = min(feasible)
    return dict(selected=list(names), saving_bytes=int(saving),
                predicted_delta=float(pred))
