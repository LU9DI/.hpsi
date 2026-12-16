# G1+ block-access slice — pre-registration (2026-12-15)

Context: G0 approved within stated scope. G1–G9, R2/R2A/R2B/R2C and
B3.6 have **no definitions in this repo** (only references in the G0
decision docs); their historical definitions must be brought in or
re-adopted by the owner before any of them can be approved. No gate
is declared here.

This slice removes one concrete blocker toward the stated end goal
(process blocks without opening the whole archive; reliable per-block
summary; mathematical block location; exact-item location;
integrity/traceability/reproducibility): the reader can open
(header+directories only), read a block by id and stream a tensor,
but has no API to (a) locate an exact item mathematically
(coords -> flat index -> byte offset -> block -> payload offset)
without scanning payloads, (b) read only the block(s) containing an
item/range, or (c) summarise one block from metadata alone.

Pre-registered acceptance (fixed before implementation):
1. `locate(tensor, coords)` / `locate_flat(tensor, flat_index)`:
   pure arithmetic on shape/dtype/directory; no payload read.
2. `read_item` / `read_range`: return exact bytes, CRC-verified,
   reading only overlapping block payloads (byte-counted in tests
   and in the evidence run on the real alloc86 container).
3. `block_summary`: metadata-only per-block summary (ids, offsets,
   lengths, CRC-32, stored/logical ratio); no payload read.
4. Bounds/type errors fail closed; corrupt neighbour block does not
   affect item read; determinism unchanged (writer untouched).
5. Evidence: `benchmarks/block_access_evidence.py` on the alloc86
   container (outside Git), JSON result with file SHA-256, bytes
   read at open vs file length, located item, bytes read for it.
No format change, no new codec/architecture, no gate weakening.
