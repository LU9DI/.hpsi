# Ideas and scaling route — 2026-12-22 (part 2)

Record without promotion. CPU proxy does not prove PPL; FINAL_GO remains false.

## Sole candidate for the 14B gate
- OWQ 0,5% + RVQ hier4: 4,2124 bpw / 3,798x, within >=3,50x and ceiling 4,25 bpw.
- Pre-declared gate: PPL <= +5% (windows and pooled), dense_bytes_materialized == 0, clean manifest, direct kernel with tok/s measured on GPU.
- Approximate QTIP lost on the proxy and was discarded; it does not refute official QTIP.
- ModelScope A10: Failed due to repeated capacity, quota 34h57m intact. Kaggle reset ~25/12. No spending/card without an order from Lucas (Vast <US$1 only as a cited option, not authorized).

## 30B-500B route (mandatory order)
1. Small irrefutable proof: 14B + real kernel tok/s.
2. Scale by grant, not captcha: Google TPU Research Cloud (TRC) 30B-70B+ open research; NVIDIA Inception / AWS Activate A100/H100 credits 70B-100B+.
3. Scale-agnostic recipe: RHT + outliers + RVQ/codebook + Hessian/Fisher allocation; larger models tend to tolerate ~4,2 bpw better.
4. Layer-by-layer compression streaming from disk, without loading the whole model; measuring PPL/tok/s still requires VRAM (~55 GB for 100B at 4,2 bpw, ~265 GB for 500B).
- TPU measures PPL with its own weights (XLA/JAX port); it does not replace CUDA tok/s. Completion APIs do not run custom quantization.
- TRC draft prepared locally, not submitted; sending requires confirmation from Lucas (sharing research, VM/storage costs).
- Zion interplay: smaller shards = less bandwidth/RAM per node; order: 14B gate and Zion soak before mesh inference.
