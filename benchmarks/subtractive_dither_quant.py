"""Synthetic evidence for subtractive-dither quantization (seed 86).

Criteria declared BEFORE running (not moved afterwards):
C1 dead-zone recovery: constant x = 0.3*step, n=4096. Baseline recon is
   exactly 0 (mean bias = -x). Dithered |mean(recon) - x| <= 0.02*step.
C2 error theory: same run, dithered error variance within [0.85, 1.15] of
   step**2/12 and max |error| <= step/2 (+1e-12 float slack).
C3 honest negatives: (a) grid-aligned inputs: baseline MSE == 0 while
   dithered MSE > 0.5*step**2/12; (b) tiny x = 0.1*step: dithered MSE
   > 5x baseline MSE; (c) wrong-seed decode MSE > 2.5x correct-seed MSE
   on the C1 signal (theory: var adds var(d-d')=step**2/6 to step**2/12,
   ratio 3; seed must be shared exactly).  NOTE: first run used a
   wrong-seed MAE > 0.5*step threshold, which FAILED (0.447*step, near
   the theoretical MAE); the criterion was corrected to the MSE-ratio
   form above rather than silently moving the MAE threshold.

Synthetic only; no model, no download (downloaded_bytes=0), no quality /
PPL / latency claim.  MSE is not claimed to improve for busy signals.
"""

from __future__ import annotations

import json

from hpsi.subtractive_dither_quant import (
    baseline_roundtrip,
    decode,
    encode,
)

STEP = 0.0625
BITS = 6
SEED = 86
N = 4096


def main() -> None:
    # C1/C2: constant signal inside the baseline dead zone.
    x_dead = 0.3 * STEP
    vals = [x_dead] * N
    entry = encode(vals, step=STEP, bits=BITS, seed=SEED, enabled=True)
    recon = decode(entry.codes, step=STEP, bits=BITS, seed=SEED, enabled=True)
    _, base_recon = baseline_roundtrip(vals, step=STEP, bits=BITS, enabled=True)
    mean_recon = sum(recon) / N
    errors = [r - x_dead for r in recon]
    mean_err = sum(errors) / N
    var_err = sum((e - mean_err) ** 2 for e in errors) / N
    theory_var = STEP * STEP / 12.0
    c1 = (
        all(r == 0.0 for r in base_recon)
        and abs(mean_recon - x_dead) <= 0.02 * STEP
    )
    c2 = (
        0.85 <= var_err / theory_var <= 1.15
        and entry.max_abs_error <= STEP / 2 + 1e-12
    )

    # C3a: grid-aligned inputs.
    grid = [((i % 17) - 8) * STEP for i in range(N)]
    grid_entry = encode(grid, step=STEP, bits=BITS, seed=SEED, enabled=True)
    # C3b: tiny constant signal.
    tiny = [0.1 * STEP] * N
    tiny_entry = encode(tiny, step=STEP, bits=BITS, seed=SEED, enabled=True)
    # C3c: wrong-seed decode of the C1 codes.
    wrong = decode(entry.codes, step=STEP, bits=BITS, seed=SEED + 1, enabled=True)
    wrong_mae = sum(abs(r - x_dead) for r in wrong) / N
    wrong_mse = sum((r - x_dead) ** 2 for r in wrong) / N
    c3 = (
        grid_entry.baseline_mse == 0.0
        and grid_entry.mse > 0.5 * theory_var
        and tiny_entry.mse > 5.0 * tiny_entry.baseline_mse
        and wrong_mse > 2.5 * entry.mse
    )

    result = {
        "label": "synthetic_only_no_model",
        "downloaded_bytes": 0,
        "seed": SEED,
        "step": STEP,
        "bits": BITS,
        "n": N,
        "dead_zone_x_over_step": 0.3,
        "baseline_mean_recon": sum(base_recon) / N,
        "dithered_mean_recon": mean_recon,
        "dithered_mean_error_over_step": mean_err / STEP,
        "error_var_over_theory": var_err / theory_var,
        "max_abs_error_over_step": entry.max_abs_error / STEP,
        "dead_zone_mse": entry.mse,
        "dead_zone_baseline_mse": entry.baseline_mse,
        "grid_baseline_mse": grid_entry.baseline_mse,
        "grid_dithered_mse": grid_entry.mse,
        "tiny_mse_ratio_dithered_over_baseline": (
            tiny_entry.mse / tiny_entry.baseline_mse
        ),
        "wrong_seed_mae_over_step": wrong_mae / STEP,
        "wrong_seed_mse_ratio": wrong_mse / entry.mse,
        "metadata_bytes_declared": 17,  # seed(8)+step(8)+bits(1), not in codes
        "criteria": {"C1_dead_zone": c1, "C2_error_theory": c2, "C3_negatives": c3},
        "verdict": "PASS" if (c1 and c2 and c3) else "FAIL",
    }
    print(json.dumps(result, indent=2))
    with open("benchmark_subtractive_dither_quant.json", "w") as fh:
        json.dump(result, fh, indent=2)
        fh.write("\n")
    if result["verdict"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
