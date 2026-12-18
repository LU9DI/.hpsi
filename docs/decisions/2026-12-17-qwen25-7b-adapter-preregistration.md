# Qwen2.5-7B adapter — pre-registration (2026-12-17)

Next rung after Pythia-1B parity (latency 1.003x, PPL +3.38%):
Qwen2.5-7B (Apache-2.0) is the first SwiGLU/RMSNorm/GQA model.
Geometry: hidden 3584, 28 layers, 28 Q heads / 4 KV heads
(head_dim 128, GQA group 7), intermediate 18944, vocab 152064,
RoPE theta 1e6, RMSNorm eps 1e-6, QKV biases, untied embeddings.

## This slice (no download)

- `hpsi/qwen_adapter.py`: config fail-closed, HF tensor inventory,
  RMSNorm, SwiGLU, full RoPE, causal GQA attention, 1-layer forward,
  safetensors mmap store streaming one tensor at a time.
- Synthetic reduced-geometry 1-layer smoke + unit tests in CI.
- Nothing downloaded (~15 GB BF16 stays off CI and off Lucas's PC);
  no quality, latency or compression number is claimed for 7B.

## Gates for the real 7B run (fixed before measuring)

- PPL degradation <= 5.0% vs BF16 baseline, same eval tokens/seed.
- Whole-model compression >= 1.70x; linears >= 2.00x; dense = 0.
- Streaming RSS <= 12 GiB (mmap layer streaming, one layer resident).
- Latency ratio <= 1.30x and >= 2 tok/s decode on CPU, or the run
  is recorded as a negative without moving the criterion.
- Weights/container never committed; only the metrics JSON.

Abort/return-to-1B criteria: dense > 0, PPL > 8%, RSS > baseline,
or GQA/RoPE parity vs a reference implementation failing on the
synthetic layer. G9 stays PASS_WITH_RESTRICTIONS; FINAL_GO BLOCKED.
