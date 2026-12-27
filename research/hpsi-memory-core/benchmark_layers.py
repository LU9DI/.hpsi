import json,sys,os
from layer_stream import run_layers
# usage: benchmark_layers.py out.json layer0.safetensors:0 layer1.safetensors:1 ...
if __name__=="__main__":
    items=[]
    for a in sys.argv[2:]:
        path,layer=a.rsplit(":",1); layer=int(layer)
        items.append((path,f"/tmp/hpsi-layers/universal{layer}",layer))
    os.makedirs("/tmp/hpsi-layers",exist_ok=True)
    r=run_layers(items); open(sys.argv[1],"w").write(json.dumps(r,indent=2)); print(json.dumps(r,indent=2))
