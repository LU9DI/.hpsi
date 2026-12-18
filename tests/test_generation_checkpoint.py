import random
import struct
import unittest

from hpsi.generation_checkpoint import (
    GenerationCheckpointCodec, GenerationCheckpointError, GenerationState,
    byte_plan,
)


def make_state(seq=40, layers=3, dim=16, seed=7, rng_state=123):
    rng = random.Random(seed)
    def rows():
        # fp32-representable values so fp32 mode is bit-identical.
        return tuple(tuple(struct.unpack("<f", struct.pack("<f", rng.gauss(0, 1)))[0]
                           for _ in range(dim)) for _ in range(seq))
    return GenerationState(
        token_ids=tuple(rng.randrange(1000) for _ in range(seq)),
        position=seq,
        layers=tuple((rows(), rows()) for _ in range(layers)),
        rng_state=rng_state)


def extend(state, extra=10, seed=99):
    rng = random.Random(seed)
    dim = len(state.layers[0][0][0])
    def more():
        return tuple(tuple(struct.unpack("<f", struct.pack("<f", rng.gauss(0, 1)))[0]
                           for _ in range(dim)) for _ in range(extra))
    return GenerationState(
        token_ids=state.token_ids + tuple(rng.randrange(1000) for _ in range(extra)),
        position=state.position + extra,
        layers=tuple((k + more(), v + more()) for k, v in state.layers),
        rng_state=456)


class TestGenerationCheckpoint(unittest.TestCase):
    def setUp(self):
        self.codec = GenerationCheckpointCodec(enabled=True, dtype="fp32")
        self.state = make_state()

    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(GenerationCheckpointError):
                GenerationCheckpointCodec(enabled=bad)
        with self.assertRaises(GenerationCheckpointError):
            GenerationCheckpointCodec(enabled=True, dtype="int4")

    def test_full_roundtrip_bit_identical(self):
        blob = self.codec.encode(self.state)
        back = self.codec.decode(blob)
        self.assertEqual(back, self.state)
        self.assertEqual(back.fingerprint(), self.state.fingerprint())

    def test_resume_next_token_identical(self):
        # Toy next-token logits from last V row of last layer: resumed
        # state must give exactly the same result as the live state.
        def logits(s):
            last = s.layers[-1][1][-1]
            return [sum(last[j] * (i + 1) for j in range(len(last))) for i in range(5)]
        back = self.codec.decode(self.codec.encode(self.state))
        self.assertEqual(logits(back), logits(self.state))

    def test_delta_roundtrip_and_smaller(self):
        new = extend(self.state, extra=10)
        delta = self.codec.encode_delta(self.state, new)
        full = self.codec.encode(new)
        self.assertLess(len(delta), len(full) // 2)
        self.assertEqual(self.codec.apply_delta(self.state, delta), new)

    def test_delta_chain(self):
        s2 = extend(self.state, 10, seed=1)
        s3 = extend(s2, 10, seed=2)
        mid = self.codec.apply_delta(self.state, self.codec.encode_delta(self.state, s2))
        end = self.codec.apply_delta(mid, self.codec.encode_delta(s2, s3))
        self.assertEqual(end, s3)

    def test_delta_rejects_wrong_base_and_rewrite(self):
        new = extend(self.state, 5)
        delta = self.codec.encode_delta(self.state, new)
        other = make_state(seed=8)
        with self.assertRaises(GenerationCheckpointError):
            self.codec.apply_delta(other, delta)
        # Rewriting an existing row is not append-only.
        k, v = new.layers[0]
        tampered = GenerationState(new.token_ids, new.position,
                                   ((( (9.0,) + k[0][1:],) + k[1:], v),)
                                   + new.layers[1:], new.rng_state)
        with self.assertRaises(GenerationCheckpointError):
            self.codec.encode_delta(self.state, tampered)
        with self.assertRaises(GenerationCheckpointError):
            self.codec.encode_delta(new, self.state)  # shrink
        with self.assertRaises(GenerationCheckpointError):
            self.codec.encode_delta(self.state, self.state)  # empty

    def test_corruption_fail_closed(self):
        blob = bytearray(self.codec.encode(self.state))
        for pos in (0, 20, len(blob) // 2, len(blob) - 1):
            bad = bytearray(blob)
            bad[pos] ^= 0xFF
            with self.assertRaises(GenerationCheckpointError):
                self.codec.decode(bytes(bad))
        with self.assertRaises(GenerationCheckpointError):
            self.codec.decode(bytes(blob[:-10]))       # truncated
        with self.assertRaises(GenerationCheckpointError):
            self.codec.decode(bytes(blob) + b"x")      # trailing
        with self.assertRaises(GenerationCheckpointError):
            self.codec.decode(b"not a checkpoint")
        with self.assertRaises(GenerationCheckpointError):
            self.codec.decode("string, not bytes")

    def test_kind_confusion_rejected(self):
        new = extend(self.state, 5)
        with self.assertRaises(GenerationCheckpointError):
            self.codec.decode(self.codec.encode_delta(self.state, new))
        with self.assertRaises(GenerationCheckpointError):
            self.codec.apply_delta(self.state, self.codec.encode(new))

    def test_fp16_certificate_honest(self):
        codec16 = GenerationCheckpointCodec(enabled=True, dtype="fp16")
        blob = codec16.encode(self.state)
        back = codec16.decode(blob)
        observed = max(abs(a - b)
                       for (k1, v1), (k2, v2) in zip(self.state.layers, back.layers)
                       for r1, r2 in zip(k1 + v1, k2 + v2) for a, b in zip(r1, r2))
        self.assertGreater(observed, 0.0)          # not bit-identical
        self.assertLess(observed, 0.01)            # but small for unit gauss
        self.assertEqual(back.token_ids, self.state.token_ids)

    def test_fp16_delta_chains_onto_decoded_base(self):
        # Restart flow: full fp16 checkpoint, process dies, base is the
        # *decoded* (rounded) state; a delta encoded against the live
        # base must still apply to it.
        codec16 = GenerationCheckpointCodec(enabled=True, dtype="fp16")
        new = extend(self.state, 8)
        delta = codec16.encode_delta(self.state, new)
        decoded_base = codec16.decode(codec16.encode(self.state))
        resumed = codec16.apply_delta(decoded_base, delta)
        self.assertEqual(resumed.token_ids, new.token_ids)
        self.assertEqual(resumed.position, new.position)

    def test_invalid_states_fail_closed(self):
        s = self.state
        bad_states = [
            GenerationState(s.token_ids, s.position + 1, s.layers),       # pos mismatch
            GenerationState((-1,) + s.token_ids[1:], s.position, s.layers),
            GenerationState((True,) + s.token_ids[1:], s.position, s.layers),
            GenerationState((), 0, s.layers),                              # empty
            GenerationState(s.token_ids, s.position, ()),                  # no layers
            GenerationState(s.token_ids, s.position,
                            ((s.layers[0][0][:-1], s.layers[0][1]),) + s.layers[1:]),
        ]
        for bad in bad_states:
            with self.assertRaises(GenerationCheckpointError):
                self.codec.encode(bad)
        nan_layer = (((float("nan"),) * 16,) + s.layers[0][0][1:], s.layers[0][1])
        with self.assertRaises(GenerationCheckpointError):
            self.codec.encode(GenerationState(s.token_ids, s.position,
                                              (nan_layer,) + s.layers[1:]))

    def test_byte_plan_formula(self):
        plan = byte_plan(28, 8192, 512, "fp16")
        self.assertEqual(plan["payload_bytes"], 28 * 2 * 8192 * 512 * 2)
        self.assertEqual(plan["bytes_per_token"], 28 * 2 * 512 * 2)
        self.assertEqual(plan["dense_materialized"], 0)
        for args in ((0, 10, 8), (2, -1, 8), (2, 10, True)):
            with self.assertRaises(GenerationCheckpointError):
                byte_plan(*args)
        with self.assertRaises(GenerationCheckpointError):
            byte_plan(2, 10, 8, "bf16")


if __name__ == "__main__":
    unittest.main()
