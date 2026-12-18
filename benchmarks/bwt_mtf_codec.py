"""Synthetic benchmark for hpsi_bwt_mtf_codec. downloaded_bytes=0.

Labelled synthetic code streams only; no model, no quality/PPL/latency
claim. Byte counts are accounting, not timings.
"""
import json
import random
import zlib

from hpsi.bwt_mtf_codec import decode_tile, encode_tile


def case(name, data):
    tile = encode_tile(data, enabled=True)
    assert decode_tile(tile.payload, enabled=True) == data
    return {
        "case": name,
        "raw_bytes": len(data),
        "payload_bytes": tile.payload_bytes,
        "ratio_vs_raw": round(tile.payload_bytes / len(data), 4),
        "zlib9_bytes_reference": len(zlib.compress(data, 9)),
        "mtf_zero_fraction": round(tile.mtf_zero_fraction, 4),
        "exact_roundtrip": True,
    }


def main():
    rng = random.Random(92)
    n = 16384
    structured = b"".join(
        bytes([i % 24]) * rng.randrange(4, 64) for i in range(600)
    )[:n]
    motif = (b"\x00\x01\x02\x03\x04\x05\x06\x07" * (n // 8 + 1))[:n]
    iid_geometric = bytes(
        min(255, int(rng.expovariate(1 / 6.0))) for _ in range(n)
    )
    uniform_random = bytes(rng.randrange(256) for _ in range(n))
    results = [
        case("structured_runs", structured),
        case("repeated_motif", motif),
        case("iid_geometric_codes", iid_geometric),
        case("uniform_random", uniform_random),
    ]
    print(json.dumps({
        "synthetic": True,
        "downloaded_bytes": 0,
        "note": "BWT+MTF+RLE preprocessing only; zlib shown as reference, "
                "not beaten on iid/random (honest negative)",
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
