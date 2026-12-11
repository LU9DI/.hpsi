"""Feature 011: beam-search additive encoding.

Origem: follow-up fora de escopo nas specs 003/008 ("beam-search
AQ"). Sintético apenas; nenhum fixture real (D-15 G0 bloqueado),
nenhuma mudança de formato ou de taxa.
"""

from __future__ import annotations

import unittest

try:
    import numpy as np
    from hpsi import codec
except ImportError:  # NumPy is an optional bench dependency
    np = None


def _mse(w, rep) -> float:
    return float(((codec.decode_additive_reference(rep) - w) ** 2).mean())


@unittest.skipIf(np is None, "numpy not installed")
class BeamAdditiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = codec.generate_matrix(128, 256, seed=7)
        cls.x = codec.generate_inputs(8, 256, seed=9)
        cls.codebooks = {
            stages: codec.train_additive_codebooks(
                cls.w, stages=stages, sample_size=4096, iterations=5)
            for stages in (1, 2, 4)
        }

    def test_beam_never_worse_and_same_rate(self):
        for stages in (2, 4):
            cb = self.codebooks[stages]
            greedy = codec.encode_additive(self.w, cb)
            beam = codec.encode_additive_beam(self.w, cb, beam_width=8)
            self.assertLessEqual(_mse(self.w, beam), _mse(self.w, greedy))
            self.assertEqual(beam.codes.shape, greedy.codes.shape)
            self.assertEqual(beam.codes.nbytes, greedy.codes.nbytes)
            self.assertEqual(beam.codebooks.nbytes, greedy.codebooks.nbytes)
            self.assertEqual(beam.shape, greedy.shape)
            self.assertEqual(beam.dim, greedy.dim)

    def test_beam_actually_improves_on_synthetic(self):
        cb = self.codebooks[2]
        greedy = codec.encode_additive(self.w, cb)
        beam = codec.encode_additive_beam(self.w, cb, beam_width=8)
        # Ganho medido ~4% neste tamanho; exige só melhora estrita
        # para não transformar ruído de plataforma em flake.
        self.assertLess(_mse(self.w, beam), _mse(self.w, greedy))

    def test_beam_width_one_degenerates_to_greedy(self):
        cb = self.codebooks[2]
        greedy = codec.encode_additive(self.w, cb)
        beam1 = codec.encode_additive_beam(self.w, cb, beam_width=1)
        self.assertAlmostEqual(
            _mse(self.w, beam1), _mse(self.w, greedy),
            delta=_mse(self.w, greedy) * 1e-5)

    def test_single_stage_matches_greedy(self):
        cb = self.codebooks[1]
        greedy = codec.encode_additive(self.w, cb)
        beam = codec.encode_additive_beam(self.w, cb, beam_width=8)
        self.assertAlmostEqual(
            _mse(self.w, beam), _mse(self.w, greedy),
            delta=_mse(self.w, greedy) * 1e-5)

    def test_no_refinement_still_guarded(self):
        cb = self.codebooks[2]
        greedy = codec.encode_additive(self.w, cb, refinement_passes=0)
        beam = codec.encode_additive_beam(
            self.w, cb, beam_width=8, refinement_passes=0)
        self.assertLessEqual(_mse(self.w, beam), _mse(self.w, greedy))

    def test_weighted_beam_never_worse_in_weighted_distortion(self):
        rng = np.random.default_rng(1)
        moments = np.exp(rng.standard_normal(256))
        cb = self.codebooks[2]
        greedy = codec.encode_additive_weighted(self.w, cb, moments)
        beam = codec.encode_additive_beam(
            self.w, cb, beam_width=8, moments=moments)
        self.assertLess(
            codec._additive_weighted_distortion(self.w, beam, moments),
            codec._additive_weighted_distortion(self.w, greedy, moments))
        self.assertEqual(beam.codes.nbytes, greedy.codes.nbytes)

    def test_deterministic(self):
        cb = self.codebooks[2]
        a = codec.encode_additive_beam(self.w, cb, beam_width=8)
        b = codec.encode_additive_beam(self.w, cb, beam_width=8)
        self.assertTrue(np.array_equal(a.codes, b.codes))
        self.assertTrue(np.array_equal(a.codebooks, b.codebooks))

    def test_kernel_matches_decoded_reference(self):
        beam = codec.encode_additive_beam(
            self.w, self.codebooks[2], beam_width=8)
        y = codec.additive_lookup_kernel(self.x, beam)
        y_ref = self.x @ codec.decode_additive_reference(beam).T
        np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-5)

    def test_validation(self):
        cb = self.codebooks[2]
        for bad_beam in (0, -1, codec.MAX_BEAM_WIDTH + 1, 1.5, True):
            with self.assertRaises((ValueError, TypeError)):
                codec.encode_additive_beam(
                    self.w, cb, beam_width=bad_beam)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            codec.encode_additive_beam(self.w, cb, refinement_passes=-1)
        with self.assertRaises(ValueError):
            codec.encode_additive_beam(self.w, cb.astype(np.float32))
        with self.assertRaises(ValueError):
            codec.encode_additive_beam(self.w, cb[:, :, :4])
        with self.assertRaises(ValueError):
            codec.encode_additive_beam(
                self.w, cb, moments=np.ones(128))
        with self.assertRaises(ValueError):
            codec.encode_additive_beam(
                self.w, cb, moments=-np.ones(256))
        nan_w = self.w.copy()
        nan_w[0, 0] = np.nan
        with self.assertRaises(ValueError):
            codec.encode_additive_beam(nan_w, cb)


if __name__ == "__main__":
    unittest.main()
