# Feature 045 — batch 2–7 crossover of the hybrid selector
Origin: specs/044 ("batch 2-7 crossover not measured", parameterizable
threshold). 410m artifact outside Git and absent in this environment:
deterministic synthetic measurement at the 410m linear shapes
(1024×1024, 4096×1024, 1024×4096), dim2/group128, batch 1–8,
native (036) vs dense-chunk (041), interleaved, median.
## AC
- AC-001 native/dense rel err vs NumPy kernel < 1e-4 at every batch.
- AC-002 crossover per shape reported same-run; the selector threshold
  only changes with evidence; synthetic does not approve G0 nor replace
  measurement on the real artifact.
## Result (2026-12-12, synthetic)
Dense wins batch 2–8 at all 3 shapes; batch1 native only wins at
4096×1024 (3,56 vs 5,40 ms). Selector threshold=1 confirmed in
this slice; no change. Rel err < 4e-7. G0-09 partial: CLI exit
codes pinned in tests (0 ok / 1 error / 2 usage); T10/T15/T17/T18
do not exist on this main — explicit gap, G0 remains NOT approved.
