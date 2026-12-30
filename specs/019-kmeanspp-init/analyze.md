# Feature 019 — Analyze

- Constitution: direct computation unchanged (only the encoder changes);
  measurement labeled synthetic in a separate folder; error declared with no
  guard promised where there is no guard (FR-002); input validated
  before training; no new format.
- Does not duplicate: 014 pays for restarts against a local optimum; 018 (two
  fronts under way) touches code refinement. Neither touches
  Lloyd initialization. Prototype: k-means++ wins at 512x512
  2/4 stages and 256x256/4, loses at 256x256/2 — mixed evidence,
  handled with a Forgy default and an explicit option.
- Main risk: an initialization gain may not transfer to
  structured real weights nor survive beam-joint/triple-joint
  (refit centers erase part of the initialization); mitigated by the
  default being off and an honest reading with no real claim (G0 blocked).
- Alternatives: switching the default (insufficient evidence), exposing it in
  multi-restart already (composes cost without measuring the base), k-means++
  with oversampling/local trials (complexity without evidence).
  Still deferred: row lookup (lineage), integrity/
  descriptor (D1–D5), 4-opt, beam-joint per restart.
