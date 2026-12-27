import json, sys
from layer_stream import run_layer
if __name__ == "__main__":
    print(json.dumps(run_layer(sys.argv[1], sys.argv[2]), indent=2))
