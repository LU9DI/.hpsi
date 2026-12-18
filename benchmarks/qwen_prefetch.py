"""Synthetic evidence for bounded layer prefetch (no weights, no download).

Two parts, both labelled synthetic:
1. Deterministic overlap proof with an event-gated provider: the
   layer-1 fetch starts while the caller still holds layer 0, peak
   residency is 2 layers, order is exact.
2. Arithmetic makespan model at Qwen2.5-7B layer geometry (hidden
   3584, intermediate 18944, 28 layers, BF16): serial streaming
   costs layers*(fetch+compute); one-lookahead pipelining costs
   fetch + (layers-1)*max(fetch, compute) + compute.  This is a
   model, NOT a measured latency: it shows prefetch hides only the
   smaller term and stays IO-bound when fetch dominates.
"""
import json
import threading
from pathlib import Path

from hpsi.qwen_prefetch import LayerPrefetcher

# BF16 bytes of one Qwen2.5-7B layer from stated geometry:
# q 3584x3584, k/v 512x3584 each, o 3584x3584,
# gate/up 18944x3584 each, down 3584x18944 (norms/biases excluded).
H, I, LAYERS = 3584, 18944, 28
LAYER_BYTES = 2 * (H * H + 2 * 512 * H + H * H + 3 * I * H)


def overlap_proof():
    started = {i: threading.Event() for i in range(LAYERS)}
    release = threading.Event()
    def provider(i):
        started[i].set()
        if i == 1:
            release.wait(timeout=10)
        return i
    pf = LayerPrefetcher(provider, LAYERS, LAYER_BYTES,
                         max_resident_bytes=2 * LAYER_BYTES)
    idx, _ = next(pf)
    overlapped = started[1].wait(timeout=10)
    release.set()
    rest = [i for i, _ in pf]
    pf.close()
    s = pf.stats
    return {
        "first_layer": idx,
        "fetch1_started_while_layer0_held": overlapped,
        "order_exact": [idx] + rest == list(range(LAYERS)),
        "peak_resident_layers": s.peak_resident_layers,
        "peak_resident_bytes": s.peak_resident_bytes,
        "overlapped_fetches": s.overlapped_fetches,
    }


def makespan_model():
    rows = []
    for disk_mbps, compute_ms in [(500, 20), (500, 100), (2000, 20),
                                  (2000, 100), (100, 20), (7000, 100)]:
        fetch_ms = LAYER_BYTES / (disk_mbps * 1e6) * 1e3
        serial = LAYERS * (fetch_ms + compute_ms)
        pipelined = fetch_ms + (LAYERS - 1) * max(fetch_ms, compute_ms) \
            + compute_ms
        rows.append({
            "disk_MB_s": disk_mbps,
            "compute_ms_per_layer": compute_ms,
            "fetch_ms_per_layer": round(fetch_ms, 2),
            "serial_ms_per_token": round(serial, 1),
            "pipelined_ms_per_token": round(pipelined, 1),
            "model_speedup": round(serial / pipelined, 3),
            "bound": "io" if fetch_ms > compute_ms else "compute",
        })
    return rows


def main():
    proof = overlap_proof()
    rows = makespan_model()
    ok = (proof["fetch1_started_while_layer0_held"]
          and proof["order_exact"]
          and proof["peak_resident_layers"] == 2
          and proof["peak_resident_bytes"] == 2 * LAYER_BYTES
          and proof["overlapped_fetches"] == LAYERS - 1
          and all(r["pipelined_ms_per_token"] < r["serial_ms_per_token"]
                  for r in rows))
    result = {
        "verdict": "PASSOU" if ok else "FALHOU",
        "synthetic": True,
        "downloaded_bytes": 0,
        "weights_loaded": 0,
        "layer_bytes_bf16_formula": LAYER_BYTES,
        "layers": LAYERS,
        "overlap_proof": proof,
        "makespan_model_not_measured": rows,
        "non_claims": "no measured latency/quality/7B claim; prefetch "
                      "hides only min(fetch,compute) and stays IO-bound "
                      "when fetch dominates",
    }
    out = Path(__file__).parent / "results" / "qwen_prefetch_20261218.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
