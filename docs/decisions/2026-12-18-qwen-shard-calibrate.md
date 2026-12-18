# Shard-a-shard codebook calibration (2026-12-18)

Bottleneck: `codec.train_codebook` requires a whole dense tensor and
reshapes every subvector before sampling, so calibrating a codebook on
a real Qwen2.5-7B checkpoint — let alone one shared across layers —
breaks the bounded residency of the sharded store (#168) and tiled
encode (#170). The encode checkpoint slice (#171) explicitly left
codebook calibration over shards out.

Slice: `hpsi/shard_calibrate.py` (opt-in, NumPy only). A priority
sample collector keeps an exact uniform sample of at most
`sample_size` subvectors from a tensor stream (smallest seeded keys
survive; sample is tiling-invariant and exact under full coverage),
consumed tensor-by-tensor in row tiles under a byte budget via
`calibrate_from_store` / `calibrate_from_tensors`. Deterministic
seeded Lloyd (forgy/kmeans++) trains on the bounded sample only and
returns float16 centers in `codec.encode_codebook` layout. Distortion
is reported on the retained sample only.

Evidence (synthetic, downloaded_bytes=0):
`benchmarks/results/qwen_shard_calibrate_20261218.json` — 28 fake
1024x512 tensors, 1,835,008 subvectors seen, sample kept 65,536
(2,621,440 retained bytes incl. keys), peak tile 2,097,152 B.

Not claimed: no real weights downloaded/calibrated/encoded, 7B
quality/PPL/RSS unmeasured, weighted (activation-moment) calibration
over shards not in slice, license owner decision. G9
PASS_WITH_RESTRICTIONS, FINAL_GO BLOCKED. No GO.
