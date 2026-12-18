"""Opt-in, fail-closed, resumable generation checkpoint (KV state codec).

Gap: streaming a heavy compressed model locally makes prefill expensive
(every prompt token touches every layer). If the process dies, the PC
sleeps, or RAM pressure forces evicting a session, today the only way
back is re-running prefill from token zero. This codec serialises the
exact decode state -- token ids, position and per-layer K/V rows -- so
generation can resume bit-identically (fp32 mode) without recomputing
the prompt, and supports append-only *delta* checkpoints so periodic
checkpointing during decode only writes the rows added since the last
checkpoint instead of the whole KV cache.

This is deliberately not compression of the KV itself (that is the
KV-int8 / latent-KV / heavy-hitter slices): it is exact state
persistence with integrity. Honest cost: a full checkpoint is as large
as the KV cache it saves (see ``byte_plan``); the win is avoiding
recompute and enabling session swap-out under RAM pressure, and deltas
make the steady-state write small. fp16 mode halves the bytes with an
exactly computed max-abs-error certificate; it is *not* bit-identical
and says so in the header.

Format (all integers little-endian):
    magic b"HPSIGCK1" | u32 header_len | header JSON (canonical)
    | payload (per layer: K rows then V rows, row-major)
    | sha256(magic..payload) 32 bytes
The header carries per-chunk sha256 digests, shapes, dtype, token ids,
position, an opaque caller ``rng_state`` int, and (for deltas) the
base fingerprint. Any corruption, truncation, trailing byte, shape
mismatch or hash mismatch raises :class:`GenerationCheckpointError`;
no partial state is ever returned.

Stdlib only. Nothing imports this module by default; construction
requires ``enabled=True`` exactly (``1`` does not count).
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass

MAGIC = b"HPSIGCK1"
_FORMAT_VERSION = 1
_DTYPES = {"fp32": ("f", 4), "fp16": ("e", 2)}
_MAX_HEADER_BYTES = 1 << 24


class GenerationCheckpointError(ValueError):
    """Raised on any invalid input or corrupt checkpoint (fail-closed)."""


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _validate_rows(rows, what):
    if not isinstance(rows, (list, tuple)):
        raise GenerationCheckpointError(f"{what} must be a list of rows")
    dim = None
    out = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or not row:
            raise GenerationCheckpointError(f"{what} rows must be non-empty lists")
        if dim is None:
            dim = len(row)
        elif len(row) != dim:
            raise GenerationCheckpointError(f"{what} is ragged")
        clean = []
        for v in row:
            if not _is_number(v) or not math.isfinite(float(v)):
                raise GenerationCheckpointError(f"{what} has a non-finite/non-numeric value")
            clean.append(float(v))
        out.append(clean)
    return out, dim


@dataclass(frozen=True)
class GenerationState:
    """Decode state: tokens so far, position, per-layer (K, V) rows."""

    token_ids: tuple
    position: int
    layers: tuple  # tuple of (k_rows, v_rows); rows are tuples of tuples
    rng_state: int = 0

    def fingerprint(self) -> str:
        """Stable identity of this exact state (for delta chaining)."""
        h = hashlib.sha256()
        h.update(json.dumps(
            {"t": list(self.token_ids), "p": self.position, "r": self.rng_state},
            sort_keys=True, separators=(",", ":")).encode())
        for k_rows, v_rows in self.layers:
            for rows in (k_rows, v_rows):
                for row in rows:
                    h.update(struct.pack(f"<{len(row)}d", *row))
        return h.hexdigest()


def _normalise_state(state) -> GenerationState:
    if not isinstance(state, GenerationState):
        raise GenerationCheckpointError("state must be a GenerationState")
    if not isinstance(state.token_ids, (list, tuple)):
        raise GenerationCheckpointError("token_ids must be a list/tuple of ints")
    tokens = []
    for t in state.token_ids:
        if not isinstance(t, int) or isinstance(t, bool) or t < 0:
            raise GenerationCheckpointError("token_ids must be non-negative ints")
        tokens.append(t)
    if (not isinstance(state.position, int) or isinstance(state.position, bool)
            or state.position != len(tokens)):
        raise GenerationCheckpointError("position must equal len(token_ids)")
    if not isinstance(state.rng_state, int) or isinstance(state.rng_state, bool):
        raise GenerationCheckpointError("rng_state must be an int")
    if not isinstance(state.layers, (list, tuple)) or not state.layers:
        raise GenerationCheckpointError("layers must be a non-empty list of (K, V)")
    layers = []
    dim = None
    for idx, layer in enumerate(state.layers):
        if not isinstance(layer, (list, tuple)) or len(layer) != 2:
            raise GenerationCheckpointError(f"layer {idx} must be a (K, V) pair")
        k_rows, k_dim = _validate_rows(layer[0], f"layer {idx} K")
        v_rows, v_dim = _validate_rows(layer[1], f"layer {idx} V")
        if len(k_rows) != len(tokens) or len(v_rows) != len(tokens):
            raise GenerationCheckpointError(
                f"layer {idx} row count must equal position ({len(tokens)})")
        if k_dim != v_dim:
            raise GenerationCheckpointError(f"layer {idx} K/V dims differ")
        if dim is None:
            dim = k_dim
        elif k_dim != dim:
            raise GenerationCheckpointError("all layers must share one dim")
        layers.append((tuple(tuple(r) for r in k_rows),
                       tuple(tuple(r) for r in v_rows)))
    return GenerationState(tuple(tokens), state.position, tuple(layers),
                           state.rng_state)


def byte_plan(num_layers, seq_len, dim, dtype="fp16") -> dict:
    """Modelled size formula (no allocation). Header excluded, labelled."""
    for name, v in (("num_layers", num_layers), ("seq_len", seq_len), ("dim", dim)):
        if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
            raise GenerationCheckpointError(f"{name} must be a positive int")
    if dtype not in _DTYPES:
        raise GenerationCheckpointError(f"dtype must be one of {sorted(_DTYPES)}")
    per_elem = _DTYPES[dtype][1]
    payload = num_layers * 2 * seq_len * dim * per_elem
    return {
        "dtype": dtype,
        "payload_bytes": payload,
        "bytes_per_token": num_layers * 2 * dim * per_elem,
        "header_and_hashes_excluded": True,
        "dense_materialized": 0,
    }


class GenerationCheckpointCodec:
    """Encode/decode full and append-only delta generation checkpoints."""

    def __init__(self, *, enabled=False, dtype="fp32"):
        if enabled is not True:
            raise GenerationCheckpointError("opt-in required: enabled=True exactly")
        if dtype not in _DTYPES:
            raise GenerationCheckpointError(f"dtype must be one of {sorted(_DTYPES)}")
        self.dtype = dtype

    def _stored_fingerprint(self, state, dtype=None):
        """Fingerprint of the state *as stored* in ``dtype``.

        A delta encoded against the live (pre-rounding) base must still
        chain onto the decoded base after a restart, so identity is
        computed over dtype-rounded values, not the caller's floats."""
        fmt, _ = _DTYPES[dtype or self.dtype]
        h = hashlib.sha256()
        h.update(json.dumps(
            {"t": list(state.token_ids), "p": state.position,
             "r": state.rng_state, "d": dtype or self.dtype},
            sort_keys=True, separators=(",", ":")).encode())
        for k_rows, v_rows in state.layers:
            for rows in (k_rows, v_rows):
                for row in rows:
                    h.update(struct.pack(f"<{len(row)}{fmt}", *row))
        return h.hexdigest()

    # -- encoding ------------------------------------------------------
    def _pack_rows(self, rows):
        fmt, _ = _DTYPES[self.dtype]
        flat = [v for row in rows for v in row]
        try:
            packed = struct.pack(f"<{len(flat)}{fmt}", *flat)
        except (struct.error, OverflowError) as exc:
            raise GenerationCheckpointError(f"value out of {self.dtype} range") from exc
        # Exact certificate: worst |stored - original| over this chunk.
        back = struct.unpack(f"<{len(flat)}{fmt}", packed) if flat else ()
        max_err = max((abs(a - b) for a, b in zip(flat, back)), default=0.0)
        return packed, max_err

    def _assemble(self, header, chunks):
        header["chunks"] = [
            {"sha256": hashlib.sha256(c).hexdigest(), "bytes": len(c)}
            for c in chunks
        ]
        header_bytes = json.dumps(
            header, sort_keys=True, separators=(",", ":")).encode()
        if len(header_bytes) > _MAX_HEADER_BYTES:
            raise GenerationCheckpointError("header too large")
        body = MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes \
            + b"".join(chunks)
        return body + hashlib.sha256(body).digest()

    def encode(self, state) -> bytes:
        """Full checkpoint. fp32 round-trips bit-identically for values
        representable in fp32; the header records the exact max error."""
        state = _normalise_state(state)
        chunks, max_err = [], 0.0
        for k_rows, v_rows in state.layers:
            for rows in (k_rows, v_rows):
                packed, err = self._pack_rows(rows)
                chunks.append(packed)
                max_err = max(max_err, err)
        header = {
            "version": _FORMAT_VERSION, "kind": "full", "dtype": self.dtype,
            "token_ids": list(state.token_ids), "position": state.position,
            "rng_state": state.rng_state, "num_layers": len(state.layers),
            "dim": len(state.layers[0][0][0]) if state.position else 0,
            "max_abs_error": max_err,
            "bit_identical": max_err == 0.0,
            "fingerprint": self._stored_fingerprint(state),
        }
        if state.position == 0:
            raise GenerationCheckpointError("cannot checkpoint an empty state")
        return self._assemble(header, chunks)

    def encode_delta(self, base, new) -> bytes:
        """Append-only delta: only rows/tokens added since ``base``.

        Fails closed if ``new`` does not extend ``base`` exactly
        (prefix tokens and existing rows must be unchanged)."""
        base = _normalise_state(base)
        new = _normalise_state(new)
        if len(new.layers) != len(base.layers):
            raise GenerationCheckpointError("delta layer count changed")
        if new.position < base.position:
            raise GenerationCheckpointError("delta cannot shrink the state")
        if new.token_ids[:base.position] != base.token_ids:
            raise GenerationCheckpointError("delta token prefix differs from base")
        if new.position == base.position:
            raise GenerationCheckpointError("delta with no new tokens is empty")
        chunks, max_err = [], 0.0
        for (bk, bv), (nk, nv) in zip(base.layers, new.layers):
            if nk[:base.position] != bk or nv[:base.position] != bv:
                raise GenerationCheckpointError(
                    "delta rewrites existing KV rows (not append-only)")
            for rows in (nk[base.position:], nv[base.position:]):
                packed, err = self._pack_rows(rows)
                chunks.append(packed)
                max_err = max(max_err, err)
        header = {
            "version": _FORMAT_VERSION, "kind": "delta", "dtype": self.dtype,
            "base_fingerprint": self._stored_fingerprint(base),
            "base_position": base.position,
            "token_ids": list(new.token_ids[base.position:]),
            "position": new.position, "rng_state": new.rng_state,
            "num_layers": len(new.layers),
            "dim": len(new.layers[0][0][0]),
            "max_abs_error": max_err, "bit_identical": max_err == 0.0,
            "fingerprint": self._stored_fingerprint(new),
        }
        return self._assemble(header, chunks)

    # -- decoding ------------------------------------------------------
    def _parse(self, blob):
        if not isinstance(blob, (bytes, bytearray)) or len(blob) < len(MAGIC) + 4 + 32:
            raise GenerationCheckpointError("checkpoint too short / not bytes")
        blob = bytes(blob)
        body, trailer = blob[:-32], blob[-32:]
        if hashlib.sha256(body).digest() != trailer:
            raise GenerationCheckpointError("trailer hash mismatch (corrupt)")
        if not body.startswith(MAGIC):
            raise GenerationCheckpointError("bad magic")
        (header_len,) = struct.unpack("<I", body[len(MAGIC):len(MAGIC) + 4])
        if header_len > _MAX_HEADER_BYTES:
            raise GenerationCheckpointError("header too large")
        start = len(MAGIC) + 4
        if start + header_len > len(body):
            raise GenerationCheckpointError("truncated header")
        try:
            header = json.loads(body[start:start + header_len].decode())
        except (ValueError, UnicodeDecodeError) as exc:
            raise GenerationCheckpointError("unparseable header") from exc
        if not isinstance(header, dict) or header.get("version") != _FORMAT_VERSION:
            raise GenerationCheckpointError("unsupported checkpoint version")
        if header.get("dtype") not in _DTYPES:
            raise GenerationCheckpointError("unknown dtype in header")
        payload = body[start + header_len:]
        chunks_meta = header.get("chunks")
        if not isinstance(chunks_meta, list) or not chunks_meta:
            raise GenerationCheckpointError("missing chunk table")
        chunks, offset = [], 0
        for meta in chunks_meta:
            if not isinstance(meta, dict):
                raise GenerationCheckpointError("bad chunk entry")
            size = meta.get("bytes")
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                raise GenerationCheckpointError("bad chunk size")
            chunk = payload[offset:offset + size]
            if len(chunk) != size:
                raise GenerationCheckpointError("truncated payload")
            if hashlib.sha256(chunk).hexdigest() != meta.get("sha256"):
                raise GenerationCheckpointError("chunk hash mismatch (corrupt)")
            chunks.append(chunk)
            offset += size
        if offset != len(payload):
            raise GenerationCheckpointError("trailing bytes after payload")
        return header, chunks

    def _unpack_rows(self, chunk, rows, dim, dtype):
        fmt, per_elem = _DTYPES[dtype]
        if len(chunk) != rows * dim * per_elem:
            raise GenerationCheckpointError("chunk size does not match shape")
        flat = struct.unpack(f"<{rows * dim}{fmt}", chunk) if rows else ()
        if any(not math.isfinite(v) for v in flat):
            raise GenerationCheckpointError("non-finite value in payload")
        return tuple(tuple(flat[i * dim:(i + 1) * dim]) for i in range(rows))

    def _header_int(self, header, key, minimum=0):
        v = header.get(key)
        if not isinstance(v, int) or isinstance(v, bool) or v < minimum:
            raise GenerationCheckpointError(f"bad header field {key}")
        return v

    def decode(self, blob) -> GenerationState:
        """Decode a full checkpoint; deltas are rejected here."""
        header, chunks = self._parse(blob)
        if header.get("kind") != "full":
            raise GenerationCheckpointError("not a full checkpoint (use apply_delta)")
        num_layers = self._header_int(header, "num_layers", 1)
        position = self._header_int(header, "position", 1)
        dim = self._header_int(header, "dim", 1)
        tokens = header.get("token_ids")
        if (not isinstance(tokens, list) or len(tokens) != position
                or any(not isinstance(t, int) or isinstance(t, bool) or t < 0
                       for t in tokens)):
            raise GenerationCheckpointError("bad token_ids in header")
        if len(chunks) != 2 * num_layers:
            raise GenerationCheckpointError("chunk count does not match layers")
        layers = []
        for i in range(num_layers):
            k = self._unpack_rows(chunks[2 * i], position, dim, header["dtype"])
            v = self._unpack_rows(chunks[2 * i + 1], position, dim, header["dtype"])
            layers.append((k, v))
        state = _normalise_state(GenerationState(
            tuple(tokens), position, tuple(layers),
            self._header_int(header, "rng_state", -(1 << 63))))
        if self._stored_fingerprint(state, header["dtype"]) != header.get("fingerprint"):
            raise GenerationCheckpointError("fingerprint mismatch (corrupt)")
        return state

    def apply_delta(self, base, blob) -> GenerationState:
        """Apply an append-only delta to ``base`` (exact base required)."""
        base = _normalise_state(base)
        header, chunks = self._parse(blob)
        if header.get("kind") != "delta":
            raise GenerationCheckpointError("not a delta checkpoint")
        if header.get("base_fingerprint") != self._stored_fingerprint(base, header["dtype"]):
            raise GenerationCheckpointError("delta base fingerprint mismatch")
        if self._header_int(header, "base_position") != base.position:
            raise GenerationCheckpointError("delta base position mismatch")
        num_layers = self._header_int(header, "num_layers", 1)
        position = self._header_int(header, "position", 1)
        dim = self._header_int(header, "dim", 1)
        if num_layers != len(base.layers) or position <= base.position:
            raise GenerationCheckpointError("delta shape mismatch")
        if dim != len(base.layers[0][0][0]):
            raise GenerationCheckpointError("delta dim mismatch")
        suffix = header.get("token_ids")
        if (not isinstance(suffix, list) or len(suffix) != position - base.position
                or any(not isinstance(t, int) or isinstance(t, bool) or t < 0
                       for t in suffix)):
            raise GenerationCheckpointError("bad delta token suffix")
        if len(chunks) != 2 * num_layers:
            raise GenerationCheckpointError("chunk count does not match layers")
        added = position - base.position
        layers = []
        for i, (bk, bv) in enumerate(base.layers):
            k_new = self._unpack_rows(chunks[2 * i], added, dim, header["dtype"])
            v_new = self._unpack_rows(chunks[2 * i + 1], added, dim, header["dtype"])
            layers.append((bk + k_new, bv + v_new))
        state = _normalise_state(GenerationState(
            base.token_ids + tuple(suffix), position, tuple(layers),
            self._header_int(header, "rng_state", -(1 << 63))))
        if self._stored_fingerprint(state, header["dtype"]) != header.get("fingerprint"):
            raise GenerationCheckpointError("delta fingerprint mismatch (corrupt)")
        return state
