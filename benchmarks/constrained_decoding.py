"""Synthetic evidence for the night-21 slice. No model, no downloads.

Numbers describe only this synthetic setup: sparse-mask storage / tile
skipping accounting, and JSON-prefix filtering cost over a synthetic
fragment vocabulary. They are not quality or latency claims for any model.
"""

import json
import random
import time

from hpsi.constrained_decoding import TileMask, build_json_tile_mask

VOCAB = 131_072
# Tile skipping depends on tile size vs. how scattered the allowed ids are:
# with this same scattered set, tile=4096 touches all 32 tiles (skip=0),
# tile=1024 skips 43/128. Reported as-is, not cherry-picked.
TILE = 1_024
ALLOWED = 128


def main() -> None:
    rng = random.Random(20261218)
    allowed_ids = sorted(rng.sample(range(VOCAB), ALLOWED))
    mask = TileMask.from_allowed_ids(allowed_ids, vocab_size=VOCAB, tile_size=TILE)

    # Synthetic fragment vocab: JSON punctuation/keywords + filler fragments.
    fragments = ['{', '}', '[', ']', '"k"', ':', ',', '1', 'true', 'null', ' ']
    fragments += [f'frag{i}' for i in range(8_192 - len(fragments))]
    start = time.perf_counter()
    json_mask = build_json_tile_mask('{"k":', fragments, tile_size=1_024)
    filter_seconds = time.perf_counter() - start

    print(json.dumps({
        "evidence": "synthetic",
        "downloaded_bytes": 0,
        "dense_mask_materialized": mask.dense_mask_materialized,
        "vocab_size": VOCAB,
        "tile_size": TILE,
        "num_tiles": mask.num_tiles,
        "allowed_count": mask.allowed_count,
        "stored_offset_count": mask.stored_offset_count,
        "dense_bool_mask_entries_avoided": VOCAB,
        "touched_tiles": mask.touched_tile_count,
        "skipped_tiles": mask.skipped_tile_count,
        "coverage": mask.coverage(),
        "json_filter_vocab": len(fragments),
        "json_filter_current": '{"k":',
        "json_filter_allowed": json_mask.allowed_count,
        "json_filter_seconds_single_run": round(filter_seconds, 6),
    }, indent=2))


if __name__ == "__main__":
    main()
