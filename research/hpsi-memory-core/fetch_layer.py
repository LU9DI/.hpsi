"""Extract one Pythia layer's tensors by HTTP range into a local safetensors.

Weights stay local (never committed). Prints sha256 of the extracted file.
Usage: python3 fetch_layer.py <out.safetensors> [layer]
"""
import hashlib, json, struct, subprocess, sys
URL = "https://huggingface.co/EleutherAI/pythia-410m/resolve/main/model.safetensors"
def get(a, b):
    return subprocess.run(["curl","-sL","--max-time","120","-H",f"Range: bytes={a}-{b}",URL],
                          capture_output=True,check=True).stdout
def main(out, layer=0):
    hlen = struct.unpack("<Q", get(0, 7))[0]
    header = json.loads(get(8, 8 + hlen - 1)); base = 8 + hlen
    prefix = f"gpt_neox.layers.{layer}."
    names = sorted(n for n in header if n.startswith(prefix)
                   and not n.endswith(("attention.bias", "masked_bias")))
    new_header, blobs, pos = {}, [], 0
    for n in names:
        s, e = header[n]["data_offsets"]
        data = get(base + s, base + e - 1)
        if len(data) != e - s: raise ValueError(f"short range {n}")
        new_header[n] = {"dtype": header[n]["dtype"],
                         "shape": header[n]["shape"],
                         "data_offsets": [pos, pos + len(data)]}
        blobs.append(data); pos += len(data)
    hj = json.dumps(new_header).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    blob = struct.pack("<Q", len(hj)) + hj + b"".join(blobs)
    open(out, "wb").write(blob)
    print(json.dumps({"out": out, "tensors": names, "bytes": len(blob),
                      "sha256": hashlib.sha256(blob).hexdigest()}))
if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
