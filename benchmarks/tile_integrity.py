"""Synthetic evidence for hpsi_tile_integrity (night24).

SYNTHETIC ONLY: deterministic pseudo-random tiles generated locally.
downloaded_bytes=0, no weights, no model, no quality/latency claim.
Shows: streaming build/verify with bounded chunks, corruption
localization, and exact re-download bytes vs whole-container bytes.
"""
import hashlib
import json

from hpsi.tile_integrity import (
    ManifestBuilder,
    inclusion_proof,
    redownload_plan,
    verify_proof,
    verify_tiles,
)

TILES = 512
TILE_BYTES = 64 * 1024
CHUNK = 8 * 1024
CORRUPT = (7, 200, 511)


def tile_bytes(i: int) -> bytes:
    # Deterministic synthetic payload (not model data).
    return hashlib.shake_256(f"hpsi-night24-tile-{i}".encode()).digest(TILE_BYTES)


def chunked(data: bytes):
    for off in range(0, len(data), CHUNK):
        yield data[off:off + CHUNK]


def main() -> None:
    builder = ManifestBuilder(enabled=True, max_chunk_bytes=CHUNK)
    max_stack = 0
    for i in range(TILES):
        builder.add_tile(f"tile-{i:04d}", chunked(tile_bytes(i)))
        max_stack = max(max_stack, builder.stack_depth)
    manifest = builder.finalize()

    def source(tile_id: str):
        i = int(tile_id.split("-")[1])
        data = tile_bytes(i)
        if i in CORRUPT:
            data = bytes([data[0] ^ 0xFF]) + data[1:]
        return chunked(data)

    report = verify_tiles(manifest, source, enabled=True, max_chunk_bytes=CHUNK)
    plan = redownload_plan(manifest, report)
    proof = inclusion_proof(manifest, "tile-0200", enabled=True)
    proof_ok = verify_proof(manifest.merkle_root, manifest.records[200],
                            proof, enabled=True)

    out = {
        "synthetic": True,
        "downloaded_bytes": 0,
        "tiles": TILES,
        "tile_bytes": TILE_BYTES,
        "total_bytes": manifest.total_bytes,
        "max_chunk_bytes": CHUNK,
        "max_merkle_stack_depth": max_stack,
        "merkle_root": manifest.merkle_root,
        "corrupt_ids": list(report.corrupt_ids),
        "missing_ids": list(report.missing_ids),
        "refetch_bytes": plan["refetch_bytes"],
        "saved_bytes": plan["saved_bytes"],
        "refetch_fraction": plan["refetch_bytes"] / plan["total_bytes"],
        "inclusion_proof_steps_tile_0200": len(proof),
        "inclusion_proof_ok": proof_ok,
        "verdict": "PASSOU" if (
            report.corrupt_ids == tuple(f"tile-{i:04d}" for i in CORRUPT)
            and plan["refetch_bytes"] == len(CORRUPT) * TILE_BYTES
            and proof_ok
        ) else "FALHOU",
    }
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
