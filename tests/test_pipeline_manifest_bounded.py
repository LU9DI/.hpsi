import json, sys, tempfile, tracemalloc, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hpsi.experimental_pipeline import (
    AUX_FREQ_NAMES, MANIFEST_KIND_V4, MANIFEST_NAME, MAX_MANIFEST_BYTES,
    load_encoded)
from hpsi.writer import TensorInput, write_container


def container(path, tensors):
    write_container(path, tensors, allow_reserved_names=True)


class TestManifestBounded(unittest.TestCase):
    def test_oversized_manifest_refused_before_materialising(self):
        # Hostile-but-valid container: manifest tensor far over the
        # cap. Refusal must come from the descriptor size, before
        # read_tensor + JSON parse allocate proportionally (reader
        # limits alone allow an 8 GiB tensor).
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.hpsi"
            big = b" " * (MAX_MANIFEST_BYTES + 1)
            container(path, [TensorInput(
                MANIFEST_NAME, (len(big),), "u8", big)])
            tracemalloc.start()
            try:
                with self.assertRaisesRegex(ValueError, "manifest.*cap"):
                    load_encoded(path)
                _cur, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertLess(peak, MAX_MANIFEST_BYTES // 2)

    def test_oversized_aux_freq_refused_before_reading(self):
        # v4 freq tables are exactly 512 bytes; a larger descriptor
        # must be refused by size, not read whole then rejected.
        manifest = json.dumps({
            "kind": MANIFEST_KIND_V4, "layers": 0, "stages": 1,
            "group": 1, "coded": {}, "raw": {}, "residual": [],
        }).encode()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.hpsi"
            big = b"\0" * (4 * 1024 * 1024)
            container(path, [
                TensorInput(MANIFEST_NAME, (len(manifest),), "u8",
                            manifest),
                TensorInput(AUX_FREQ_NAMES[0], (len(big),), "u8", big),
            ])
            tracemalloc.start()
            try:
                with self.assertRaisesRegex(ValueError, "bad freq table"):
                    load_encoded(path)
                _cur, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertLess(peak, len(big) // 2)


if __name__ == "__main__":
    unittest.main()
