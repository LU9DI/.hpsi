"""Feature 068: G0 time-to-first-token evidence, analytic 410m.

Combines the 062 synthetic prefill-16 measurement (linears only)
with the 064 decode-with-head latency: TTFT(prompt) is extrapolated
linearly in prompt length plus one decode step. Attention is
quadratic and ignored, so this is an optimistic floor. Analytic
only, does NOT approve G0.
"""
import json
from pathlib import Path

PROMPTS = (16, 128, 512, 1024, 2048, 4096, 8192)


def ttft_s(prompt_tokens, prefill16_s, decode1_s):
    if prompt_tokens <= 0:
        raise ValueError("prompt_tokens must be positive")
    if prefill16_s <= 0 or decode1_s <= 0:
        raise ValueError("latencies must be positive")
    return prompt_tokens / 16 * prefill16_s + decode1_s


def main():
    base062 = json.loads((Path(__file__).parent / "results" /
                          "feature062.json").read_text())
    base064 = json.loads((Path(__file__).parent / "results" /
                          "feature064.json").read_text())
    prefill16 = base062["prefill16_s"]
    decode1 = base064["decode_batch1_with_head_s"]
    rows = [dict(prompt_tokens=p,
                 ttft_s=ttft_s(p, prefill16, decode1))
            for p in PROMPTS]
    row = dict(prefill16_s=prefill16, decode1_s=decode1, prompts=rows,
               g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature068.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 068 results (G0 TTFT, analytic 410m)", "",
          "TTFT(prompt) = prompt/16 x prefill16 (062, linears only) + "
          "decode1 (064, with head). Attention quadratic ignored: "
          "optimistic floor. Analytic only; does NOT approve G0.", ""]
    for r in rows:
        md.append(f"- prompt {r['prompt_tokens']}: "
                  f"TTFT {r['ttft_s']:.2f} s")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
