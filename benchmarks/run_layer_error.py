"""Fail-closed runner for the pythia-70m layer-error probe.

Pre-registered: the probe executes ONLY after every check passes --
fixture present with exact size+SHA-256 (never downloaded), safetensors
header parsed strict (duplicate keys rejected) with the exact expected
tensor manifest (names, dtype, shapes for 6 layers/hidden 512/
intermediate 2048; vocab rows derived and shared by embed_in/embed_out),
data_offsets in-bounds, correctly sized and non-overlapping, all weights
finite, tokenizer strict JSON with unique in-range vocab ids and merges
referencing vocab tokens, encoded eval/cal ids in range. Any failure:
exit 2, probe not run, no result file written. Result JSON is written
O_NOFOLLOW with allow_nan=False and records fixture size+SHA-256.
Synthetic fixtures may inject arch/size/sha/evaluate/compress in tests
to prove the file->validation->probe->verdict path; that is labelled
synthetic and is NOT a real model, perplexity, or G0 evidence.
Usage: python3 benchmarks/run_layer_error.py --model-file PATH \
           --tokenizer-file PATH [--out-dir DIR]
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import feature027 as F
import layer_error_probe as P
from hpsi import codec

ARCH = dict(layers=6, hidden=512, intermediate=2048)  # pythia-70m


class FixtureError(ValueError):
    pass


def _strict_json(raw: bytes):
    def no_dup(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise FixtureError(f"duplicate JSON key: {k!r}")
            d[k] = v
        return d
    def no_const(c):
        raise FixtureError(f"non-finite JSON constant: {c}")
    try:
        return json.loads(raw, object_pairs_hook=no_dup,
                          parse_constant=no_const)
    except FixtureError:
        raise
    except ValueError as e:
        raise FixtureError(f"invalid JSON: {e}") from e


def expected_shapes(layers, hidden, intermediate):
    """name -> shape; None = derived vocab rows (embed_in/embed_out)."""
    s = {"gpt_neox.embed_in.weight": (None, hidden),
         "embed_out.weight": (None, hidden),
         "gpt_neox.final_layer_norm.weight": (hidden,),
         "gpt_neox.final_layer_norm.bias": (hidden,)}
    for L in range(layers):
        p = f"gpt_neox.layers.{L}."
        s[p + "input_layernorm.weight"] = (hidden,)
        s[p + "input_layernorm.bias"] = (hidden,)
        s[p + "post_attention_layernorm.weight"] = (hidden,)
        s[p + "post_attention_layernorm.bias"] = (hidden,)
        s[p + "attention.query_key_value.weight"] = (3 * hidden, hidden)
        s[p + "attention.query_key_value.bias"] = (3 * hidden,)
        s[p + "attention.dense.weight"] = (hidden, hidden)
        s[p + "attention.dense.bias"] = (hidden,)
        s[p + "mlp.dense_h_to_4h.weight"] = (intermediate, hidden)
        s[p + "mlp.dense_h_to_4h.bias"] = (intermediate,)
        s[p + "mlp.dense_4h_to_h.weight"] = (hidden, intermediate)
        s[p + "mlp.dense_4h_to_h.bias"] = (hidden,)
    return s


def expected_aux(layers, hidden):
    """Non-weight tensors in the real checkpoint: name -> (dtype, shape).
    Validated (offsets/finite) but not loaded as weights."""
    a = {}
    for L in range(layers):
        p = f"gpt_neox.layers.{L}.attention."
        a[p + "bias"] = ("U8", (1, 1, 4 * hidden, 4 * hidden))
        a[p + "masked_bias"] = ("F16", ())
        a[p + "rotary_emb.inv_freq"] = ("F16", (max(1, hidden // 64),))
    return a


def linears(layers):
    return [f"gpt_neox.layers.{L}.{s}.weight" for L in range(layers)
            for s in ("attention.query_key_value", "attention.dense",
                      "mlp.dense_h_to_4h", "mlp.dense_4h_to_h")]


def validate_fixture(model, tokenizer, *, expected_size, expected_sha256,
                     arch=ARCH):
    """Return (weights, tokenizer_dict, report) or raise FixtureError."""
    m, t = Path(model), Path(tokenizer)
    if not m.is_file():
        raise FixtureError("model fixture absent (not downloaded)")
    size = m.stat().st_size
    if size != expected_size:
        raise FixtureError(f"model size {size} != {expected_size}")
    data = m.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if sha != expected_sha256:
        raise FixtureError("model sha256 mismatch")
    if len(data) < 8:
        raise FixtureError("model too short for safetensors header")
    hl = struct.unpack("<Q", data[:8])[0]
    if hl <= 0 or 8 + hl > len(data):
        raise FixtureError("safetensors header length out of bounds")
    header = _strict_json(data[8:8 + hl])
    if not isinstance(header, dict):
        raise FixtureError("safetensors header must be an object")
    meta = header.pop("__metadata__", None)
    if meta is not None and not (isinstance(meta, dict) and all(
            isinstance(k, str) and isinstance(v, str)
            for k, v in meta.items())):
        raise FixtureError("__metadata__ must be string->string")
    want = expected_shapes(**arch)
    aux = expected_aux(arch["layers"], arch["hidden"])
    if set(header) != set(want) | set(aux):
        raise FixtureError(
            f"tensor manifest mismatch: missing={sorted(set(want)-set(header))} "
            f"extra={sorted(set(header)-set(want)-set(aux))}")
    base, spans, weights, vocab_rows = 8 + hl, [], {}, None
    for name, shape in want.items():
        e = header[name]
        if not isinstance(e, dict) or set(e) != {"dtype", "shape",
                                                  "data_offsets"}:
            raise FixtureError(f"{name}: entry must be dtype/shape/data_offsets")
        got = e["shape"]
        if e["dtype"] != "F16" or not isinstance(got, list) or \
                len(got) != len(shape) or any(
                    not isinstance(d, int) or isinstance(d, bool) or d <= 0
                    for d in got) or any(
                    w is not None and g != w for g, w in zip(got, shape)):
            raise FixtureError(f"{name}: dtype/shape {e['dtype']}/{got} "
                               f"!= F16/{shape}")
        if shape[0] is None:
            if vocab_rows is None:
                vocab_rows = got[0]
            elif got[0] != vocab_rows:
                raise FixtureError("embed_in/embed_out vocab rows differ")
        off = e["data_offsets"]
        nbytes = math.prod(got) * 2
        if not isinstance(off, list) or len(off) != 2 or any(
                not isinstance(o, int) or isinstance(o, bool) or o < 0
                for o in off) or off[1] - off[0] != nbytes or \
                base + off[1] > len(data):
            raise FixtureError(f"{name}: data_offsets {off} invalid for "
                               f"{nbytes} bytes")
        spans.append((off[0], off[1], name))
        w = np.frombuffer(data[base + off[0]:base + off[1]],
                          dtype="<f2").reshape(got).copy().astype(np.float32)
        if not np.isfinite(w).all():
            raise FixtureError(f"{name}: non-finite weights")
        weights[name] = w
    for name, (dtype, shape) in aux.items():
        e = header[name]
        if not isinstance(e, dict) or set(e) != {"dtype", "shape",
                                                  "data_offsets"} or \
                e["dtype"] != dtype or e["shape"] != list(shape):
            raise FixtureError(f"{name}: aux dtype/shape mismatch")
        off = e["data_offsets"]
        nbytes = math.prod(shape) * (1 if dtype == "U8" else 2)
        if not isinstance(off, list) or len(off) != 2 or any(
                not isinstance(o, int) or isinstance(o, bool) or o < 0
                for o in off) or off[1] - off[0] != nbytes or \
                base + off[1] > len(data):
            raise FixtureError(f"{name}: aux data_offsets invalid")
        if dtype == "F16":
            vals = np.frombuffer(data[base + off[0]:base + off[1]],
                                 dtype="<f2")
            # masked_bias is -inf by design in GPT-NeoX checkpoints.
            ok = (vals.size == 1 and vals[0] == np.float16(-np.inf)
                  if name.endswith("masked_bias")
                  else np.isfinite(vals).all())
            if not ok:
                raise FixtureError(f"{name}: non-finite aux")
        spans.append((off[0], off[1], name))
    spans.sort()
    for (_, e1, n1), (s2, _, n2) in zip(spans, spans[1:]):
        if s2 < e1:
            raise FixtureError(f"overlapping data_offsets: {n1}/{n2}")
    if not t.is_file():
        raise FixtureError("tokenizer absent (not downloaded)")
    tok = _strict_json(t.read_bytes())
    model_tok = tok.get("model") if isinstance(tok, dict) else None
    vocab = model_tok.get("vocab") if isinstance(model_tok, dict) else None
    merges = model_tok.get("merges") if isinstance(model_tok, dict) else None
    if not isinstance(vocab, dict) or not vocab or any(
            not isinstance(k, str) or not k or not isinstance(v, int)
            or isinstance(v, bool) or not 0 <= v < vocab_rows
            for k, v in vocab.items()) or \
            len(set(vocab.values())) != len(vocab):
        raise FixtureError("tokenizer vocab must be unique ids in "
                           "[0, embed rows)")
    if not isinstance(merges, list) or any(
            not isinstance(x, str) or len(x.split(" ")) != 2
            or any(part not in vocab for part in x.split(" "))
            for x in merges):
        raise FixtureError("tokenizer merges must reference vocab tokens")
    report = dict(model=str(m), tokenizer=str(t), size=size, sha256=sha,
                  vocab_rows=vocab_rows, vocab_size=len(vocab),
                  tensors=len(weights) + len(aux))
    return weights, tok, report


def run(model, tokenizer, out_dir, *, expected_size=F.EXPECTED_SIZE,
        expected_sha256=F.EXPECTED_SHA256, arch=ARCH,
        evaluate=None, compress=None):
    """Validate, then probe, then write result. Raises FixtureError
    before any measurement/output on invalid fixture. evaluate/compress
    injection is for synthetic tests only (labelled, no perplexity)."""
    W, tok, report = validate_fixture(
        model, tokenizer, expected_size=expected_size,
        expected_sha256=expected_sha256, arch=arch)
    synthetic = evaluate is not None or compress is not None
    if synthetic:
        if evaluate is None or compress is None:
            raise FixtureError("synthetic run needs evaluate and compress")
        base, rows, v = P.probe(W, linears(arch["layers"]),
                                evaluate, compress)
        result = dict(synthetic=True, scale="synthetic fixture only; "
                      "not a real model/perplexity, not G0",
                      base_nll=base, rows=rows, verdict=v, fixture=report)
    else:
        encode, _ = F.make_tokenizer(tok)
        ids = np.array(encode(F.EVAL)[:512])
        cal = np.array(encode(F.CAL)[:512])
        for label, arr in (("eval", ids), ("cal", cal)):
            if len(arr) < 2 or arr.min() < 0 or \
                    arr.max() >= report["vocab_rows"]:
                raise FixtureError(f"{label} token ids out of range")
        cap = {}
        F.forward(W, cal, capture=cap)
        if set(cap) != set(F.LINEARS) | {"embed_out.weight"}:
            raise FixtureError("calibration capture tensor set mismatch")
        moments = {k: codec.diagonal_moments(val)
                   for k, val in cap.items()}
        base, rows, v = P.probe(W, F.LINEARS,
                                lambda w: F.ppl(w, ids)[1],
                                P.compress_real(moments))
        result = dict(synthetic=False, scale="pythia-70m only, not G0",
                      eval_tokens=int(len(ids)), fp16_nll=base,
                      variant="dim2-sqrt single-tensor", rows=rows,
                      verdict=v, fixture=report)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fd = os.open(out / "layer_error_probe.json",
                 os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(result, indent=2, allow_nan=False))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    ap.add_argument("--out-dir",
                    default=str(Path(__file__).parent / "results"))
    a = ap.parse_args()
    try:
        result = run(a.model_file, a.tokenizer_file, a.out_dir)
    except FixtureError as e:
        print(json.dumps({"error": str(e), "probe_run": False}, indent=2))
        return 2
    for r in result["rows"]:
        print(r["tensor"], round(r["delta_nll"], 4), flush=True)
    print("verdict", result["verdict"])
    print("wrote", Path(a.out_dir) / "layer_error_probe.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
