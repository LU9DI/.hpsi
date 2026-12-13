# Feature 089 results (G0 kernel-speedup sensitivity)

Hypothetical compute speedup over 087 fitting rows;
analytic only; does NOT approve G0.

- fitting points: 51
- best point: {'budget_mb': 512, 'context': 1024, 'scheme': 'fp16', 'current_tokps': 0.712115398660226}
- min speedup to 1 tok/s: x1.40
- reach by speedup: {'1.0': {'1.0': 0, '2.0': 0, '5.0': 0}, '1.4': {'1.0': 0, '2.0': 0, '5.0': 0}, '2.0': {'1.0': 51, '2.0': 0, '5.0': 0}, '3.0': {'1.0': 51, '2.0': 51, '5.0': 0}, '7.0': {'1.0': 51, '2.0': 51, '5.0': 0}, '14.0': {'1.0': 51, '2.0': 51, '5.0': 51}}
