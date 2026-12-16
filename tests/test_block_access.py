import io
import struct
import unittest

from hpsi import HpsiReader, TensorInput, build_container


class CountingBytesIO(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.bytes_read = 0

    def read(self, size=-1):
        data = super().read(size)
        self.bytes_read += len(data)
        return data


def sample():
    weights = struct.pack("<32f", *range(32))  # (4,8) f32, 128 B
    return build_container(
        [TensorInput("weights", (4, 8), "f32", weights),
         TensorInput("bias", (8,), "f16", b"\x01\x02" * 8)],
        block_size=32), weights


class BlockAccessTests(unittest.TestCase):
    def test_locate_math_no_payload_read(self):
        data, _ = sample()
        handle = CountingBytesIO(data)
        with HpsiReader(handle) as reader:
            after_open = handle.bytes_read
            # header+dirs only, read twice: parse + end-of-parse
            # torn-parse re-pin (no payload byte)
            self.assertEqual(after_open, 2 * sum(
                size for _, size in reader._directory_regions))
            loc = reader.locate("weights", (2, 5))  # flat 21, byte 84
            self.assertEqual(loc["flat_index"], 21)
            self.assertEqual(loc["byte_offset"], 84)
            self.assertEqual(loc["block_index"], 2)  # 84 // 32
            self.assertEqual(loc["offset_in_block"], 20)
            self.assertEqual(reader.locate_flat("weights", 21)["block_id"],
                             loc["block_id"])
            summary = reader.block_summary("weights", 2)
            self.assertEqual(summary["logical_offset"], 64)
            self.assertEqual(summary["stored_over_logical"], 1.0)
            self.assertEqual(handle.bytes_read, after_open)  # metadata only

    def test_read_item_exact_and_bounded(self):
        data, weights = sample()
        handle = CountingBytesIO(data)
        with HpsiReader(handle) as reader:
            after_open = handle.bytes_read
            self.assertEqual(reader.read_item("weights", (2, 5)),
                             struct.pack("<f", 21.0))
            # Containing 32-byte block payload plus read_block()'s
            # start/end re-pins (header+directories+padding; the
            # past-EOF probe reads 0 bytes). No other payload read.
            repin = sum(size for _, size in reader._directory_regions)
            repin += sum(stop - start
                         for start, stop in reader._padding_ranges)
            self.assertEqual(handle.bytes_read - after_open,
                             32 + 2 * repin)
            self.assertEqual(reader.read_range("weights", 30, 8),
                             weights[30:38])  # straddles two blocks
            self.assertEqual(reader.read_range("weights", 0, 0), b"")

    def test_corrupt_neighbour_does_not_block_item(self):
        data, _ = sample()
        with HpsiReader(io.BytesIO(data)) as reader:
            neighbour = reader.block_summary("bias", 0)
        mutated = bytearray(data)
        mutated[neighbour["payload_offset"]] ^= 0xFF
        with HpsiReader(io.BytesIO(bytes(mutated))) as reader:
            self.assertEqual(reader.read_item("weights", (0, 0)),
                             struct.pack("<f", 0.0))
            with self.assertRaises(Exception):
                reader.read_item("bias", (0,))

    def test_bounds_fail_closed(self):
        data, _ = sample()
        with HpsiReader(io.BytesIO(data)) as reader:
            for bad in (lambda: reader.locate("weights", (4, 0)),
                        lambda: reader.locate("weights", (0,)),
                        lambda: reader.locate_flat("weights", 32),
                        lambda: reader.locate_flat("weights", True),
                        lambda: reader.read_range("weights", 120, 9),
                        lambda: reader.read_range("weights", -1, 1),
                        lambda: reader.block_summary("weights", 99)):
                with self.assertRaises(KeyError):
                    bad()


if __name__ == "__main__":
    unittest.main()
