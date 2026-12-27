"""CPU/file benchmark. Evidence only; no gate/G1/GPU/MoE/KV claim."""
import json, tempfile, time
from pathlib import Path
from memory_core import ExecutionCore, FileBlockSource, MemoryCore

def run(blocks=128, size=262144, budget=2097152):
    with tempfile.TemporaryDirectory() as td:
        src = FileBlockSource(Path(td)/"blocks.bin")
        for i in range(blocks):
            src.add_block(bytes([(i*37) % 251 + 1]) * size)
        out = {"blocks": blocks, "block_bytes": size, "budget_bytes": budget,
               "payload_bytes": blocks*size, "gate_claim": None}
        for name, conc in (("sequential", False), ("concurrent", True)):
            core = MemoryCore(src, budget)
            t0 = time.perf_counter()
            res = ExecutionCore.run_stream(core, range(blocks), concurrent=conc)
            wall = time.perf_counter() - t0
            out[name] = {"wall_s": round(wall, 6),
                         "checksum_xor": __import__("functools").reduce(
                             lambda a, b: a ^ b[1], res, 0),
                         "resident_bytes": core.resident_bytes,
                         **core.telemetry.snapshot()}
        out["results_identical"] = (
            out["sequential"]["checksum_xor"] == out["concurrent"]["checksum_xor"])
        src.close(); return out

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
