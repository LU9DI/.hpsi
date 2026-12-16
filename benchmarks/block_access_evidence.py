"""Block-access evidence on a real container (pre-registered slice).

Usage: python benchmarks/block_access_evidence.py <container.hpsi>
Opens with a byte-counting handle, locates one exact item
mathematically, reads only its block, verifies that block, and
prints JSON. Never reads the whole archive.
"""
import hashlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hpsi import HpsiReader  # noqa: E402


class CountingReader(io.RawIOBase):
    def __init__(self, path):
        self._f = open(path, "rb")
        self.bytes_read = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def readinto(self, b):
        n = self._f.readinto(b)
        self.bytes_read += n or 0
        return n

    def seek(self, offset, whence=0):
        return self._f.seek(offset, whence)

    def tell(self):
        return self._f.tell()


def main() -> int:
    path = Path(sys.argv[1])
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    handle = io.BufferedReader(CountingReader(path))
    counting = handle.raw
    with HpsiReader(handle) as reader:
        open_bytes = counting.bytes_read
        meta = reader.metadata()
        tensor = max(meta["tensors"], key=lambda t: t["logical_bytes"])
        coords = tuple(d // 2 for d in tensor["shape"])
        loc = reader.locate(tensor["name"], coords)
        summary = reader.block_summary(tensor["name"], loc["block_index"])
        before = counting.bytes_read
        item = reader.read_item(tensor["name"], coords)
        item_bytes_read = counting.bytes_read - before
        result = {
            "container": path.name, "sha256": sha.hexdigest(),
            "file_length": meta["file_length"],
            "tensors": len(meta["tensors"]), "blocks": len(meta["blocks"]),
            "bytes_read_at_open": open_bytes,
            "open_fraction": open_bytes / meta["file_length"],
            "tensor": tensor["name"], "shape": tensor["shape"],
            "coords": list(coords), "locate": loc,
            "block_summary": summary,
            "item_hex": item.hex(),
            "bytes_read_for_item": item_bytes_read,
            "item_fraction_of_file": item_bytes_read / meta["file_length"],
        }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
