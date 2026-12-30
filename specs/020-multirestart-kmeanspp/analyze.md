# Feature 020 — Analyze

- Constitution: direct computation unchanged (only the encoder changes);
  labeled synthetic measurement in a separate folder; a guard declared only
  where there is a guard (same init, FR-002); input validated before
  training; no new format.
- Does not duplicate: 014 is multi-restart, 019 is init in the trainers;
  neither composes the two — that was the open item named in 019's
  converge. No open PR in the repository this round.
- Main risk: the two mechanisms attack the same local optimum,
  so the gain may be subadditive (k-means++ may make the
  restarts redundant, or the restarts may erase the init gain);
  handled by also measuring half the restarts, with defaults
  unchanged.
- Alternatives: mixed init per restart (e.g.: restart 0 Forgy,
  the rest k-means++) would break the guard reading against a single
  baseline and remains future work if there is a signal; changing
  defaults without real evidence, no. Still deferred: row
  lookup (lineage), integrity/descriptor (D1–D5), 4-opt,
  beam-joint by restart, k-means++ under beam-joint/triple-joint.
