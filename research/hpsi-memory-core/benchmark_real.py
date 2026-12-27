"""Real weights benchmark: python3 benchmark_real.py <model.safetensors> [tensor]"""
import json, sys
from weights_stream import run_real
if __name__ == "__main__":
    tensor = sys.argv[2] if len(sys.argv) > 2 else "gpt_neox.layers.0.attention.dense.weight"
    print(json.dumps(run_real(sys.argv[1], budget=8 << 20, tensor=tensor), indent=2))
