"""Attack PPL +6.57% (QKV6 residual s4, 2.22x FALHOU): QKV6 residual + 5 stages rest; widen fp16 residual to ALL
6 query_key_value tensors (layers 0-5, next-largest single-tensor
delta_nll in layer_error_probe), rest scaled+calib5 linears.
Thresholds fixed BEFORE running: PASSOU iff PPL degradation <=5%
AND compression >=1.9x over linears (fp16 bytes / artifact incl. fp16
residual bytes). 70M only, not G0. Fixture outside Git, size+SHA
verified by load_weights; no download.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi import codec
RESIDUAL = [f"gpt_neox.layers.{i}.attention.query_key_value.weight"
            for i in range(6)]
MAX_PPL_DEGRADATION, MIN_COMPRESSION = 0.05, 1.9

def verdict(fp16_ppl, ppl, compression):
    deg = ppl / fp16_ppl - 1
    return deg, deg <= MAX_PPL_DEGRADATION and compression >= MIN_COMPRESSION

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    a = ap.parse_args()
    W = F.load_weights(a.model_file)
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    ids = np.array(encode(F.EVAL)[:512]); cal = np.array(encode(F.CAL)[:512])
    cap = {}; F.forward(W, cal, capture=cap)
    moments = {k: codec.diagonal_moments(v) for k, v in cap.items()}
    fp16_ppl, _ = F.ppl(W, ids)
    w2, art, t = dict(W), 0, time.perf_counter()
    for name in F.LINEARS:
        if name in RESIDUAL:
            art += W[name].size * 2; continue
        rep = codec.train_scaled_additive(W[name], 5, group=128,
            moments=moments.get(name), sample_size=F.SAMPLE_SIZE,
            iterations=F.ITERATIONS, init="kmeans++")
        w2[name] = codec.decode_scaled_additive_reference(rep)
        art += rep.artifact_bytes
    ppl, nll = F.ppl(w2, ids)
    compression = sum(W[n].size for n in F.LINEARS) * 2 / art
    deg, passed = verdict(fp16_ppl, ppl, compression)
    r = dict(experiment="all-6 QKV fp16 residual + scaled+calib5, pythia-70m, not G0",
        thresholds=dict(max_ppl_degradation=MAX_PPL_DEGRADATION,
                        min_compression=MIN_COMPRESSION),
        residual=RESIDUAL, fp16_ppl=fp16_ppl, ppl=ppl, nll=nll,
        ppl_degradation=deg, compression=compression,
        encode_s=time.perf_counter() - t,
        verdict="PASSOU" if passed else "FALHOU")
    out = Path(__file__).parent / "results/residual_qkv6_s5.json"
    out.write_text(json.dumps(r, indent=2) + "\n"); print(r)
    return 0 if passed else 1
if __name__ == "__main__":
    raise SystemExit(main())
