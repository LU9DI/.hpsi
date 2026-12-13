"""Feature 063: practical-encode G0 evidence, synthetic 410m shapes.

Times the real encoder (train_scaled_additive dim2/group128/stages2,
moments^0.5 from synthetic calibration) on the three distinct Pythia-410m
linear shapes and extrapolates to the 24-layer stack. Synthetic weights
and calibration: does NOT approve G0, does not replace the real artifact
or perplexity.
"""
import json, resource, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hpsi.codec import (decode_scaled_additive_reference, diagonal_moments,
                        train_scaled_additive)

SHAPES = {(1024, 1024): 96, (4096, 1024): 24, (1024, 4096): 24}

def encode_one(shape, rng):
    w = (rng.standard_normal(shape) * 0.02).astype(np.float32)
    x_cal = rng.standard_normal((512, shape[1]), dtype=np.float32)
    moments = diagonal_moments(x_cal)
    t = time.perf_counter()
    rep = train_scaled_additive(w, stages=2, group=128, dim=2,
                                moments=moments, moments_power=0.5)
    dt = time.perf_counter() - t
    dec = decode_scaled_additive_reference(rep)
    rel = float(np.linalg.norm(dec - w) / np.linalg.norm(w))
    return dt, rel, rep.artifact_bytes

def main():
    rng = np.random.default_rng(63)
    rows, total_s, total_bytes = {}, 0.0, 0
    for shape, count in SHAPES.items():
        dt, rel, nbytes = encode_one(shape, rng)
        rows[str(shape)] = dict(count=count, encode_s=dt, rel_err=rel,
                                artifact_bytes=nbytes)
        total_s += dt * count; total_bytes += nbytes * count
        print(shape, f"{dt:.1f}s rel={rel:.3f}")
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    row = dict(shapes=rows, extrapolated_encode_s=total_s,
               extrapolated_bytes=total_bytes, peak_rss_mb=rss_mb,
               g0_approved=False)
    out = Path(__file__).parent / "results" / "feature063.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 063 results (practical encode, synthetic 410m shapes)", "",
          "Real encoder (dim2/group128/stages2, moments^0.5 synthetic "
          "calibration), one linear per distinct shape, extrapolated to "
          "24 layers. Synthetic does NOT approve G0; real artifact and "
          "perplexity still owed.", ""]
    for shape, r in rows.items():
        md.append(f"- {shape} x{r['count']}: {r['encode_s']:.1f} s/linear, "
                  f"rel err {r['rel_err']:.3f}")
    md += [f"- extrapolated whole-model encode: {total_s/60:.1f} min",
           f"- extrapolated encoded: {total_bytes/1e6:.1f} MB",
           f"- peak RSS: {rss_mb:.0f} MB"]
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print(json.dumps(row, indent=1))

if __name__ == "__main__":
    main()
