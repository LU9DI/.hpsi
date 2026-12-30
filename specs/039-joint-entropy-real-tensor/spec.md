# Feature 039 — Joint entropy on the canonical real tensor
Origin: open item from the 026 converge ("value on a real tensor remains
unmeasured"); 023/026 synthetic, 024 measured only the marginal on real data.
Feature 034 (calibration) and parallel 037/038 fronts — untouched.
## Scope
- `benchmarks/feature039.py`: verified canonical D-15 fixture
  (size+SHA-256), 024 512x2048 tensor, same encode protocol
  (sample 32768x10, k-means++, beam 8), 2/4 stages.
- `joint_code_usage_stats` (026) + deterministic shuffled baseline;
  credible gain = plug-in MI − shuffled MI. Read-only diagnosis:
  no new format/rate/kernel, no cost/deps.
## AC
- AC-001 MSE identical to 024 (deterministic protocol).
- AC-002 joint gain reported with bias (shuffle/MM), honestly;
  if small, declare that it does not pay for a format on its own.
- G0 NOT approved by this feature.
