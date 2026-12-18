"""Synthetic evidence: assemble 196 staged payloads, bounded chunk.

No download, no real weights. Writes benchmarks/results/
qwen_container_assembly_20261218.json and prints it.
"""

import hashlib
import json
import random
import tempfile
from pathlib import Path

from hpsi import HpsiReader, TensorInput, build_container
from hpsi.container_assembly import PayloadSource, assemble_container

SEED = 20261218
CHUNK = 64 * 1024


def main():
    rng = random.Random(SEED)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        sources, blobs = [], {}
        for i in range(196):  # Qwen2.5-7B tensor-count scale
            data = rng.randbytes(rng.randint(1_000, 120_000))
            name = f"layer{i}.weight"
            path = root / f"payload{i}.bin"
            path.write_bytes(data)
            blobs[name] = data
            sources.append(PayloadSource(
                name, (len(data),), "u8", path,
                hashlib.sha256(data).hexdigest()))
        dest = root / "model.hpsi"
        stats = assemble_container(dest, sources, chunk_bytes=CHUNK)
        identical = dest.read_bytes() == build_container(
            [TensorInput(n, (len(d),), "u8", d) for n, d in blobs.items()])
        with HpsiReader.open(dest) as reader:
            verified_blocks = reader.verify()
        result = {
            "seed": SEED, "synthetic_only": True, "downloaded_bytes": 0,
            "tensors": stats.tensors, "blocks": stats.blocks,
            "payload_bytes": stats.payload_bytes,
            "container_bytes": stats.container_bytes,
            "chunk_budget_bytes": CHUNK,
            "peak_chunk_bytes": stats.peak_chunk_bytes,
            "peak_vs_payload_ratio": round(
                stats.peak_chunk_bytes / stats.payload_bytes, 6),
            "digests_verified": stats.digests_verified,
            "byte_identical_to_build_container": identical,
            "reader_verified_blocks": verified_blocks,
            "gate": "peak_chunk<=64KiB, byte-identical, digests=196, reader verify",
            "verdict": "PASSOU" if (
                stats.peak_chunk_bytes <= CHUNK and identical
                and stats.digests_verified == 196
                and verified_blocks == stats.blocks) else "FALHOU",
        }
    out = Path(__file__).parent / "results" / "qwen_container_assembly_20261218.json"
    out.write_text(json.dumps(result, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
