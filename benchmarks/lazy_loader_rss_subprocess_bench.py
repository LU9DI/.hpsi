"""Subprocess-isolated real-RSS proof: eager vs lazy loading.

Why this exists: ``lazy_loader_real_rss_bench`` reports ``ru_maxrss``
from the measuring process itself, with no eager baseline, and does
not gate on RSS -- a peak already reached before streaming hides any
saving, so it cannot evidence the central claim (compressed blocks
accessed in place, bounded RAM, identical output). Here each mode
runs in a fresh child process with identical imports, so the only
difference is residency: eager holds every payload block in a list;
lazy streams through ``LazyLoader`` with budget = payload/16.

Pre-registered gate (written before measurement, 2026-12-17):
streamed SHA-256 identical between modes (output identical by
construction), lazy peak resident cache bytes <= budget, dense
reconstructed bytes = 0, and lazy current RSS (VmRSS, payload/cache
still alive; ru_maxrss is inherited across exec on Linux and is
reported only) at least payload/4 below eager current RSS. The RSS leg is
only meaningful for payloads well above interpreter baseline; the
CI test uses a 32 MiB synthetic container. A real container stays
outside Git and is supplied on the command line; a missing file
exits 2 and prints no numbers. No G9/GO claim: synthetic-container
RSS evidences the loader mechanism, not whole-model quality.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hpsi.loader import LazyLoader
from hpsi.reader import HpsiReader


def _rss_peak_bytes() -> int:
    # ru_maxrss is KiB on Linux, bytes on macOS. NOTE: on Linux it
    # lives in signal_struct and is inherited across exec, so a
    # child of a large parent reports the parent peak -- reported
    # for information only, never gated on.
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw if sys.platform == "darwin" else raw * 1024


def _rss_current_bytes() -> int:
    # Current resident set, measured while the payload (eager) or
    # the bounded cache (lazy) is still alive. This is the gated
    # figure: unlike ru_maxrss it is not inherited across exec.
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return _rss_peak_bytes()


def _child(mode: str, path: str, budget: int) -> dict:
    digest = hashlib.sha256()
    if mode == "eager":
        with HpsiReader.open(path) as reader:
            names = [t.name for t in reader.tensors]
            # Single dense allocation, every page touched, so peak
            # RSS unambiguously includes the whole payload.
            held = bytearray()
            for name in names:
                for block in reader.iter_tensor_blocks(name):
                    held += block
            digest.update(held)
            _touch = sum(held[::4096])
            result = {
                "mode": mode,
                "sha256": digest.hexdigest(),
                "payload_bytes": len(held),
                "peak_resident_bytes": len(held),
                "dense_reconstructed_bytes": 0,
                "rss_current_bytes": _rss_current_bytes(),  # held alive
                "rss_peak_bytes": _rss_peak_bytes(),
            }
        return result
    if mode == "lazy":
        with LazyLoader.open(path, budget_bytes=budget) as loader:
            names = [t.name for t in loader.reader.tensors]
            for _name, _idx, data in loader.iter_layers(names):
                digest.update(data)
            stats = loader.stats()
            return {
                "mode": mode,
                "sha256": digest.hexdigest(),
                "payload_bytes": stats.bytes_read,
                "peak_resident_bytes": stats.peak_resident_bytes,
                "dense_reconstructed_bytes":
                    stats.dense_reconstructed_bytes,
                "rss_current_bytes": _rss_current_bytes(),
                "rss_peak_bytes": _rss_peak_bytes(),
            }
    raise ValueError(f"unknown mode {mode!r}")


def _run_child(mode: str, path: Path, budget: int) -> dict:
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()),
         "--child", mode, str(path), str(budget)],
        capture_output=True, text=True, timeout=600, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{mode} child failed ({proc.returncode}): "
            f"{proc.stderr.strip()[-500:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def measure(path: str | Path, budget_bytes: int | None = None) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"container not found: {path}")
    with LazyLoader.open(path, budget_bytes=1) as probe:
        payload = sum(b.stored_length for b in probe.reader.blocks)
        blocks = len(probe.reader.blocks)
        tensors = len(probe.reader.tensors)
    budget = budget_bytes if budget_bytes is not None else max(
        1, payload // 16)
    eager = _run_child("eager", path, budget)
    lazy = _run_child("lazy", path, budget)
    saving = (eager["rss_current_bytes"]
              - lazy["rss_current_bytes"])
    result = {
        "container": str(path),
        "container_bytes": path.stat().st_size,
        "tensors": tensors,
        "blocks": blocks,
        "payload_bytes": payload,
        "budget_bytes": budget,
        "eager": eager,
        "lazy": lazy,
        "hash_identical": eager["sha256"] == lazy["sha256"],
        "rss_saving_bytes": saving,
        "rss_saving_fraction_of_payload":
            saving / payload if payload else None,
        "platform": sys.platform,
    }
    result["gate_pass"] = bool(
        result["hash_identical"]
        and lazy["peak_resident_bytes"] <= budget
        and lazy["dense_reconstructed_bytes"] == 0
        and saving >= payload // 4)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("container", nargs="?",
                        help="path to a .hpsi container file")
    parser.add_argument("--budget-bytes", type=int, default=None,
                        help="cache budget (default: payload/16)")
    parser.add_argument("--child", nargs=3, metavar=("MODE", "PATH",
                                                     "BUDGET"),
                        help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.child:
        mode, path, budget = args.child
        print(json.dumps(_child(mode, path, int(budget)),
                         sort_keys=True))
        return 0
    if not args.container:
        parser.error("container is required")
    try:
        result = measure(args.container, args.budget_bytes)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    print("GATE:", "PASS" if result["gate_pass"] else "FAIL")
    return 0 if result["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
