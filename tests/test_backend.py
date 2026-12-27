"""Backend interface: CPU exact, GPU only when a CUDA device is real.

On a machine without torch/CUDA the GPU tests skip honestly and the
explicit-GPU request must raise; nothing may pretend to be a GPU.
"""
import random
import unittest

from hpsi.memory.backend import (BackendUnavailableError, CpuBackend,
                                 TorchCudaBackend, benchmark_matvec,
                                 get_backend)


def _cuda_available():
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


class BackendTest(unittest.TestCase):
    def setUp(self):
        rng = random.Random(6)
        self.rows, self.cols = 24, 16
        self.flat = [rng.uniform(-1, 1)
                     for _ in range(self.rows * self.cols)]
        self.vec = [rng.uniform(-1, 1) for _ in range(self.cols)]
        self.ref = tuple(
            sum(self.flat[r * self.cols + c] * self.vec[c]
                for c in range(self.cols)) for r in range(self.rows))

    def test_cpu_matvec_exact_and_described(self):
        backend = get_backend("cpu")
        self.assertIsInstance(backend, CpuBackend)
        self.assertEqual(
            backend.matvec(self.flat, self.rows, self.cols, self.vec),
            self.ref)
        desc = backend.describe()
        self.assertEqual(desc["device"], "cpu")
        self.assertFalse(desc["gpu"])

    def test_cpu_shape_validation(self):
        with self.assertRaises(ValueError):
            CpuBackend().matvec([1.0], 2, 2, [1.0, 2.0])

    def test_unknown_backend_rejected(self):
        with self.assertRaises(ValueError):
            get_backend("tpu")

    @unittest.skipIf(_cuda_available(), "CUDA present: GPU path tested below")
    def test_gpu_request_without_cuda_raises_never_fakes(self):
        with self.assertRaises(BackendUnavailableError):
            get_backend("cuda")
        with self.assertRaises(BackendUnavailableError):
            TorchCudaBackend()
        auto = get_backend("auto")
        self.assertIsInstance(auto, CpuBackend)
        desc = auto.describe()
        self.assertFalse(desc["gpu"])
        self.assertIn("auto_fallback_reason", desc)

    @unittest.skipUnless(_cuda_available(),
                         "no torch/CUDA on this machine: GPU not claimed")
    def test_gpu_matvec_matches_cpu(self):
        backend = get_backend("cuda")
        self.assertIsInstance(backend, TorchCudaBackend)
        self.assertTrue(backend.describe()["gpu"])
        out = backend.matvec(self.flat, self.rows, self.cols, self.vec)
        for got, want in zip(out, self.ref):
            self.assertAlmostEqual(got, want, places=9)
        auto = get_backend("auto")
        self.assertIsInstance(auto, TorchCudaBackend)

    def test_benchmark_reports_real_backend(self):
        m = benchmark_matvec(get_backend("cpu"), rows=32, cols=32,
                             repeats=5)
        self.assertEqual(m["backend"], "cpu")
        self.assertFalse(m["gpu"])
        self.assertGreater(m["gflops"], 0)


if __name__ == "__main__":
    unittest.main()
