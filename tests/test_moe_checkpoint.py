"""MoE checkpoint adapter over a real .safetensors file.

The file is generated locally in the exact on-disk safetensors format
(8-byte header length + JSON header + raw payloads) with Mixtral and
Qwen-MoE tensor layouts; weights are synthetic (no third-party
checkpoint downloaded), which is declared, not hidden. Reference
outputs are computed in-test from the generated weights.
"""
import json
import math
import os
import random
import shutil
import struct
import tempfile
import unittest

from hpsi.memory.memory_core import IntegrityError
from hpsi.memory.moe_checkpoint import MoECheckpoint, MoECheckpointError

HIDDEN, INTER, EXPERTS, LAYERS, TOPK = 16, 32, 8, 2, 2


def _encode(rows, dtype):
    flat = [v for row in rows for v in row]
    if dtype == "F32":
        return struct.pack(f"<{len(flat)}f", *flat)
    if dtype == "F16":
        return struct.pack(f"<{len(flat)}e", *flat)
    if dtype == "BF16":
        out = b""
        for v in flat:
            bits = struct.unpack("<I", struct.pack("<f", v))[0]
            out += struct.pack("<H", bits >> 16)
        return out
    raise AssertionError(dtype)


def _roundtrip(rows, dtype):
    """Values as the adapter will decode them (dtype precision)."""
    raw = _encode(rows, dtype)
    cols = len(rows[0])
    out = []
    for r in range(len(rows)):
        chunk = raw[r * cols * (4 if dtype == "F32" else 2):
                    (r + 1) * cols * (4 if dtype == "F32" else 2)]
        if dtype == "F32":
            out.append(list(struct.unpack(f"<{cols}f", chunk)))
        elif dtype == "F16":
            out.append(list(struct.unpack(f"<{cols}e", chunk)))
        else:
            ints = [struct.unpack("<H", chunk[i:i + 2])[0] << 16
                    for i in range(0, len(chunk), 2)]
            out.append(list(struct.unpack(f"<{cols}f",
                                          struct.pack(f"<{cols}I", *ints))))
    return out


def write_safetensors(path, tensors):
    """tensors: name -> (dtype, rows). Real safetensors container."""
    header, payload, offset = {}, b"", 0
    for name in sorted(tensors):
        dtype, rows = tensors[name]
        raw = _encode(rows, dtype)
        header[name] = {"dtype": dtype,
                        "shape": [len(rows), len(rows[0])],
                        "data_offsets": [offset, offset + len(raw)]}
        payload += raw
        offset += len(raw)
    header["__metadata__"] = {"format": "pt"}
    blob = json.dumps(header).encode()
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
        fh.write(payload)


def gen_checkpoint(layout, dtype="F32", seed=11):
    rng = random.Random(seed)

    def mat(rows, cols, scale=0.3):
        return [[rng.uniform(-scale, scale) for _ in range(cols)]
                for _ in range(rows)]

    tensors, ref = {}, {}
    for layer in range(LAYERS):
        router = mat(EXPERTS, HIDDEN, 0.8)
        ref[(layer, "router")] = _roundtrip(router, dtype)
        base = (f"model.layers.{layer}.block_sparse_moe" if layout == "mixtral"
                else f"model.layers.{layer}.mlp")
        tensors[f"{base}.gate.weight"] = (dtype, router)
        names = ({"gate": "w1", "up": "w3", "down": "w2"}
                 if layout == "mixtral" else
                 {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"})
        for expert in range(EXPERTS):
            for role, (r, c) in {"gate": (INTER, HIDDEN),
                                 "up": (INTER, HIDDEN),
                                 "down": (HIDDEN, INTER)}.items():
                w = mat(r, c)
                ref[(layer, expert, role)] = _roundtrip(w, dtype)
                tensors[f"{base}.experts.{expert}.{names[role]}.weight"] = \
                    (dtype, w)
    return tensors, ref


def reference(ref, hidden):
    x = list(hidden)
    for layer in range(LAYERS):
        scores = [sum(w * v for w, v in zip(row, x))
                  for row in ref[(layer, "router")]]
        top = sorted(range(EXPERTS), key=lambda i: -scores[i])[:TOPK]
        weights = [math.exp(scores[i] - max(scores[j] for j in top))
                   for i in top]
        weights = [w / sum(weights) for w in weights]
        y = [0.0] * HIDDEN
        for expert, weight in zip(top, weights):
            gate = [sum(w * v for w, v in zip(row, x))
                    for row in ref[(layer, expert, "gate")]]
            up = [sum(w * v for w, v in zip(row, x))
                  for row in ref[(layer, expert, "up")]]
            act = [(g / (1 + math.exp(-g))) * u for g, u in zip(gate, up)]
            out = [sum(w * v for w, v in zip(row, act))
                   for row in ref[(layer, expert, "down")]]
            for i, v in enumerate(out):
                y[i] += weight * v
        x = [a + b for a, b in zip(x, y)]
    return x


class MoECheckpointTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        rng = random.Random(4)
        self.hiddens = [[rng.uniform(-1, 1) for _ in range(HIDDEN)]
                        for _ in range(16)]

    def tearDown(self):
        shutil.rmtree(self.dir)

    def _run(self, layout, dtype="F32", budget=16 << 10):
        tensors, ref = gen_checkpoint(layout, dtype)
        path = os.path.join(self.dir, f"{layout}.safetensors")
        write_safetensors(path, tensors)
        ckpt = MoECheckpoint(path, budget_bytes=budget, topk=TOPK,
                             chunk_bytes=4 << 10)
        outputs, metrics = ckpt.run(self.hiddens)
        return ckpt, ref, outputs, metrics

    def test_mixtral_layout_matches_reference_under_budget(self):
        ckpt, ref, outputs, m = self._run("mixtral")
        self.assertEqual(m["layout"], "mixtral")
        for hidden, out in zip(self.hiddens, outputs):
            for got, want in zip(out, reference(ref, hidden)):
                self.assertAlmostEqual(got, want, places=5)
        # Expert payload >> budget, resident never exceeds it, evictions
        # happened, sparse top-k read far less than dense all-experts.
        self.assertGreater(m["expert_payload_bytes"], 4 * m["budget_bytes"])
        self.assertLessEqual(m["peak_resident_bytes"], m["budget_bytes"])
        self.assertGreater(m["evictions"], 0)
        self.assertGreater(m["tokens_per_second"], 0)
        self.assertIsNotNone(m["bytes_per_token"])
        dense = m["tokens"] * LAYERS * m["expert_payload_bytes"] // LAYERS
        self.assertLess(m["bytes_read"], dense)
        self.assertEqual(len(ckpt.routes), 16 * LAYERS)
        for _, route in ckpt.routes:
            self.assertEqual(len(route), TOPK)
            self.assertAlmostEqual(sum(w for _, w in route), 1.0, places=9)

    def test_qwen_moe_layout_bf16_matches_reference(self):
        _, ref, outputs, m = self._run("qwen-moe", dtype="BF16")
        self.assertEqual(m["layout"], "qwen-moe")
        for hidden, out in zip(self.hiddens, outputs):
            for got, want in zip(out, reference(ref, hidden)):
                self.assertAlmostEqual(got, want, places=4)

    def test_expert_blocks_mapped(self):
        ckpt, _, _, _ = self._run("mixtral")
        blocks = ckpt.expert_block_ids(0, 0)
        self.assertEqual(set(blocks), {"gate", "up", "down"})
        all_ids = [b for ids in blocks.values() for b in ids]
        self.assertEqual(len(all_ids), len(set(all_ids)))

    def test_shared_expert_refused_not_dropped(self):
        tensors, _ = gen_checkpoint("qwen-moe")
        tensors["model.layers.0.mlp.shared_expert.gate_proj.weight"] = \
            ("F32", [[0.0] * HIDDEN for _ in range(INTER)])
        path = os.path.join(self.dir, "shared.safetensors")
        write_safetensors(path, tensors)
        with self.assertRaises(MoECheckpointError):
            MoECheckpoint(path, budget_bytes=16 << 10, topk=TOPK)

    def test_dense_checkpoint_rejected(self):
        path = os.path.join(self.dir, "dense.safetensors")
        write_safetensors(path, {"model.layers.0.mlp.gate_proj.weight":
                                 ("F32", [[0.0] * HIDDEN
                                           for _ in range(INTER)])})
        with self.assertRaises(MoECheckpointError):
            MoECheckpoint(path, budget_bytes=16 << 10, topk=TOPK)

    def test_expected_hashes_catch_tampering(self):
        tensors, _ = gen_checkpoint("mixtral")
        path = os.path.join(self.dir, "tamper.safetensors")
        write_safetensors(path, tensors)
        ckpt = MoECheckpoint(path, budget_bytes=64 << 10, topk=TOPK,
                             chunk_bytes=4 << 10)
        ckpt.run(self.hiddens[:2])
        pinned = ckpt.source.pinned_hashes()
        self.assertTrue(pinned)
        with open(path, "r+b") as fh:  # flip one payload byte
            fh.seek(-1, os.SEEK_END)
            last = fh.read(1)
            fh.seek(-1, os.SEEK_END)
            fh.write(bytes([last[0] ^ 0xFF]))
        # Route every expert by using topk=EXPERTS so the tampered
        # tensor is certainly read and verified against the manifest.
        ckpt2 = MoECheckpoint(path, budget_bytes=256 << 10, topk=EXPERTS,
                              chunk_bytes=4 << 10, expected_hashes=pinned)
        with self.assertRaises(IntegrityError):
            ckpt2.run(self.hiddens[:1])


if __name__ == "__main__":
    unittest.main()
