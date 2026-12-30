# Feature 017 — Analyze

- Constitution: direct computation unchanged (only the encoder changes);
  labeled synthetic measurement in a separate folder; error declared and
  guarded against the input; input validated before refining;
  no new format.
- No duplication: 013 re-optimizes pairs, 015 triples with fixed width.
  Neither reallocates candidates by residual. Synthetic 256x256
  prototype: adaptive 8 gains more than fixed 8 at both stages
  and adaptive 6 ≈ fixed 8 with ~1/3 of the candidates (converge).
- Main risk: the quartile heuristic may not transfer to
  structured real weights; mitigated by the off-by-default setting,
  the FR-002 guard, and an honest reading with no real claim (G0 blocked).
- Alternatives: 4-opt (quartic cost), beam-joint per restart
  (higher cost), continuous tiers per subvector (breaks vectorization).
  Still deferred: row lookup (lineage), integrity/
  descriptor (D1–D5).
