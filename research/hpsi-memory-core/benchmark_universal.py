"""Universal benchmark: python3 benchmark_universal.py <model.safetensors> <out_dir> [tensor]"""
import json, sys
from universal_format import run_universal
if __name__ == "__main__":
    tensor = sys.argv[3] if len(sys.argv) > 3 else \
        "gpt_neox.layers.0.attention.dense.weight"
    print(json.dumps(run_universal(sys.argv[1], sys.argv[2], tensor,
                                   budget=8 << 20), indent=2))
