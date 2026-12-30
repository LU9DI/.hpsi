# Feature 018 — Analyze

- Constitution: direct computation unchanged (only the encoder changes);
  measurement labeled synthetic in a separate folder; error declared and
  guarded against the input; input validated before refining;
  no new format.
- Does not duplicate: 013 re-optimizes pairs with fixed width, 017
  reallocates candidates only in the triple. None reallocates in the
  pair. Synthetic 256x256 prototype: adaptive 16 gains more than fixed
  16 at 3/4 stages and adaptive 12 ≈ fixed 16 with ~57% of the
  candidates (converge).
- Main risk: the quartile heuristic may not transfer to structured real
  weights; mitigated by default off, the FR-002 guard and an honest
  reading with no real claim (G0 blocked).
- Alternatives: 4-opt (quartic cost), beam-joint per restart
  (higher cost), continuous tiers per subvector (breaks vectorization).
  Still deferred: row-wise lookup (lineage), integrity/
  descriptor (D1–D5).
