# D-15 G0 — delegated decision (2026-12-11): NOT APPROVED

Decision delegated by the user on 2026-12-11: "If the test passed in
the results you approve it, otherwise not, but it really has to
work, after all HPSI is so we can run heavy models
locally at a very low GPU and memory cost." (translated)
A rigorous evaluation was carried out on this date. **Result: G0 not
approved** — a documented criterion without evidence and the real goal
(model speed/quality) not demonstrated. Nothing was
deleted; model outside Git; no release/visibility/force-push.

## 1. Fixture reconfirmed (passed)

Fresh download of `EleutherAI/pythia-70m-deduped` @
`e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`, verified before use:
**exactly 166.029.852 bytes** and SHA-256
`3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd`,
identical to the historical record (D-15BE/D-15AF G0-13).
Manifest regenerated on this VM: `real: 94 entradas, 34392 bytes`,
exit 0, byte-identical to the versioned one (SHA-256 `95bc7e36…`), with the
94 per-tensor digests checked (`4d482651…`).

## 2. G0 criteria one by one (D-15AF §3 / D-15BE §7)

| ID | Criterion | Evidence | Status |
|---|---|---|---|
| G0-01 | Rust alias+fuzz 5+22 | D-15BE (Windows, cargo 1.85); no cargo on this VM, not rerun here | PASS_EVIDENCE (historical) |
| G0-02 | Python alias 8 | D-15BE | PASS_EVIDENCE (historical) |
| G0-03 | Python corpus 18 | D-15BE | PASS_EVIDENCE (historical) |
| G0-04 | Rust v2 11/11 | D-15BE; not rerun here | PASS_EVIDENCE (historical) |
| G0-05 | Rust v3 13/13 | D-15BE; not rerun here (no toolchain) | PASS_EVIDENCE (historical) |
| G0-06 | Python v3 101/0/0 | D-15BE; on this VM (Feature 024) 82+2 skip and 24/1 pre-existing CRLF failure, with no pytest installed | PASS_EVIDENCE (historical), environment divergence recorded |
| G0-07 | Failures only from missing fixture → 0 | D-15BE + fixture present | RESOLVED |
| G0-08 | Skips from fixture → 0 | D-15BE | RESOLVED |
| G0-09 | T10, T15/T15-C1, T17, T18, CLI exit codes | **Never executed** (D-15AD/AF/BE: NOT_EXECUTED) | **DID NOT PASS** |
| G0-10 | Historical existence of the checkpoint | logs 16/11 | PASS_EVIDENCE |
| G0-11 | Current availability | fresh download verified today | PASS_EVIDENCE |
| G0-12 | Current cryptographic identity | size+SHA-256 measured today | PASS_EVIDENCE |
| G0-13 | Historical identity | `3da38833…` | PASS_EVIDENCE |

D-15BE itself (§7.1) records: while G0-09 is not covered,
G0 cannot be declared approved. A criterion without evidence = did not
pass. **That alone prevents approval.**

## 3. Real goal: very low memory, speed, quality

Measurement on a real weight from the fixture (Feature 024, PR #23, tensor
`layers.3.mlp.dense_4h_to_h` 512×2048, batch 64, equivalent
matvec — **not full inference nor tokens/s**;
synthetic Gaussian held-out activations; shared VM):

| Variant | Bits/weight | Weight MSE | Rel.L2 | Median latency | Kernel peak |
|---|---:|---:|---:|---:|---:|
| FP16 | 16,004 | 0 | 0 | 304 ms | 4,33 MB |
| INT2 | 2,127 | 1,2543e-4 | 0,40666 | 199 ms | 9,04 MB |
| Additive 2 (HPSI) | 2,065 | 8,3317e-5 | 0,32955 | 287 ms | 0,35 MB |
| INT4 | 4,128 | 1,0411e-5 | 0,11728 | 234 ms | 9,04 MB |
| Additive 4 (HPSI) | 4,128 | 8,5352e-6 | 0,10492 | 378 ms | 0,37 MB |

- **Memory: demonstrated very low** in the kernel (0,35–0,37 MB,
  materialized dense = 0; artifact 7,75×/3,88× smaller than FP16) and
  lower error than INT at the same rate (MSE −33,6% at ~2 bits, −18,0%
  at ~4 bits).
- **Speed: unacceptable regression today** — the Python HPSI kernel is
  slower than INT2 (+44%), INT4 (+61%) and dense FP16 at 4 bits
  (+24%); encode 55–138 s/tensor vs ~1 s for INT. Without a native
  kernel, running a heavy model locally would be slower, not viable.
- **Model quality: not demonstrated** — no perplexity/
  logits, no real activations/calibration, one tensor from a small
  model; this VM has no torch/transformers/tokenizers and the
  full encode of Pythia-70m (incl. embedding 50304×512) with the
  current encoder is infeasible in reasonable time. Perplexity not
  measured = did not pass, not presumed.

## 4. Decision and what is missing for approval

**D-15 G0 NOT APPROVED on this date** (delegated decision above).
Missing, at a minimum: (1) execute and pass G0-09 (T10, T15/T15-C1,
T17, T18, CLI exit codes) or formally remove it from the gate by
the owner's decision; (2) a native (Rust) kernel with speed ≥ INT/FP16
at the same rate and measured full-inference peak memory;
(3) perplexity on real text of the full HPSI model vs
FP16/INT4/INT2 without unacceptable regression; (4) encode in practical
time for a whole model. R2/R2A/R2B/R2C and B3.6 unchanged.
