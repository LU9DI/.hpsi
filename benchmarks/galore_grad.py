"""Synthetic evidence for hpsi_galore_grad. Invented matrices, fixed
seeds, downloaded_bytes=0. No quality/PPL/latency/7B claim.

Pre-declared criteria:
  C1 orthonormality: max |P^T P - I| <= 1e-9
  C2 exactness: rank-4 gradient, r=8 -> back-projection rel. Frobenius
     error <= 1e-9 and capture >= 1-1e-9
  C3 low-rank+noise (rank 4 signal, noise sigma=0.05, 64x64, r=8):
     capture >= 0.95
  C4 storage formula 3584x3584 r=128: Adam-state ratio >= 10x
Negatives measured, no pass criterion (reported as-is):
  N1 isotropic Gaussian gradient 64x64 r=8: capture (expect ~r/n=0.125)
  N2 stale projector after gradient rotates to orthogonal coordinates
  N3 one Adam step projected vs full: relative difference (Adam is
     elementwise; projection does not commute with it)
"""
import json
import math
import random

from hpsi.galore_grad import (
    adam_state_bytes, back_project, capture_ratio, compute_projector,
    project_gradient,
)


def rand_mat(rng, m, n, scale=1.0):
    return [[rng.gauss(0, scale) for _ in range(n)] for _ in range(m)]


def low_rank(rng, m, n, r):
    a, b = rand_mat(rng, m, r), rand_mat(rng, r, n)
    return [[sum(a[i][k] * b[k][j] for k in range(r)) for j in range(n)]
            for i in range(m)]


def frob(mat):
    return math.sqrt(sum(v * v for row in mat for v in row))


def adam_step(g, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    # First step from zero state: m_hat=g, v_hat=g^2.
    return [[-lr * v / (abs(v) + eps) for v in row] for row in g]


def main():
    rng = random.Random(20261218)
    out = {"synthetic": True, "downloaded_bytes": 0}

    g_lr = low_rank(rng, 64, 64, 4)
    p, capture = compute_projector(g_lr, 8, enabled=True)
    ortho = max(abs(sum(p[k][i] * p[k][j] for k in range(64))
                    - (1.0 if i == j else 0.0))
                for i in range(8) for j in range(8))
    back = back_project(project_gradient(g_lr, p, enabled=True), p, enabled=True)
    rel_err = frob([[back[i][j] - g_lr[i][j] for j in range(64)]
                    for i in range(64)]) / frob(g_lr)
    out["C1_ortho_max_dev"] = ortho
    out["C2_capture_rank4_r8"] = capture
    out["C2_backproj_rel_err"] = rel_err

    noise = rand_mat(rng, 64, 64, 0.05)
    g_noisy = [[g_lr[i][j] + noise[i][j] for j in range(64)] for i in range(64)]
    _, cap_noisy = compute_projector(g_noisy, 8, enabled=True)
    out["C3_capture_lowrank_plus_noise"] = cap_noisy

    out["C4_adam_bytes_3584_r128"] = adam_state_bytes(3584, 3584, 128, enabled=True)

    g_iso = rand_mat(rng, 64, 64)
    _, cap_iso = compute_projector(g_iso, 8, enabled=True)
    out["N1_capture_isotropic_r8_of_64"] = cap_iso

    g_old = [[rng.gauss(0, 1) if j < 32 else 0.0 for j in range(64)]
             for _ in range(64)]
    g_new = [[rng.gauss(0, 1) if j >= 32 else 0.0 for j in range(64)]
             for _ in range(64)]
    p_old, _ = compute_projector(g_old, 8, enabled=True)
    out["N2_capture_stale_rotated"] = capture_ratio(g_new, p_old, enabled=True)

    full_step = adam_step(g_noisy)
    p_n, _ = compute_projector(g_noisy, 8, enabled=True)
    proj_step = back_project(
        adam_step(project_gradient(g_noisy, p_n, enabled=True)), p_n, enabled=True)
    out["N3_adam_step_proj_vs_full_rel_diff"] = (
        frob([[proj_step[i][j] - full_step[i][j] for j in range(64)]
              for i in range(64)]) / frob(full_step))

    out["verdict"] = {
        "C1": ortho <= 1e-9,
        "C2": capture >= 1 - 1e-9 and rel_err <= 1e-9,
        "C3": cap_noisy >= 0.95,
        "C4": out["C4_adam_bytes_3584_r128"]["ratio"] >= 10,
    }
    out["passed"] = all(out["verdict"].values())
    print(json.dumps(out, indent=2))
    with open("benchmark_galore_grad.json", "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
