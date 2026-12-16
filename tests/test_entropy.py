import time

import numpy as np
import unittest

from hpsi import entropy


def test_roundtrip_skewed_and_edge():
    rng = np.random.default_rng(7)
    cases = [
        np.zeros((3, 17), np.uint8),
        rng.integers(0, 256, (4, 1000), dtype=np.uint8),
        rng.choice(256, (6, 5000), p=np.exp(-np.arange(256) / 30)
                   / np.exp(-np.arange(256) / 30).sum()).astype(np.uint8),
        np.array([[5]], np.uint8),
        np.tile(np.arange(256, dtype=np.uint8), (2, 3)),
    ]
    for codes in cases:
        stream, freq, lengths = entropy.encode_codes(codes[:, None, :]
                                                     if codes.ndim == 2
                                                     else codes)
        back = entropy.decode_codes(stream, freq, lengths,
                                    (codes.shape[0], 1, codes.shape[1])
                                    if codes.ndim == 2 else codes.shape)
        assert np.array_equal(back.reshape(codes.shape), codes)


def test_freq_quantization():
    counts = np.zeros(256, int)
    counts[[0, 1, 255]] = [100000, 3, 1]
    freq = entropy.quantize_freq(counts)
    assert freq.sum() == entropy.FREQ_TOTAL
    assert (freq[[0, 1, 255]] >= 1).all() and freq[2] == 0


def test_skewed_plane_shrinks_and_bad_stream_rejected():
    rng = np.random.default_rng(1)
    plane = rng.choice(256, (512, 64),
                       p=np.exp(-np.arange(256) / 40)
                       / np.exp(-np.arange(256) / 40).sum()).astype(np.uint8)
    stream, freq = entropy.encode_plane(plane)
    assert len(stream) < plane.size * 0.85
    assert np.array_equal(
        entropy.decode_plane(stream, freq, plane.size).reshape(plane.shape),
        plane)
    with unittest.TestCase().assertRaises(ValueError):
        entropy.decode_plane(stream[:-1], freq, plane.size)
    with unittest.TestCase().assertRaises(ValueError):
        entropy.decode_plane(stream + b"\x00", freq, plane.size)


def test_encode_speed_smoke():
    rng = np.random.default_rng(2)
    plane = rng.integers(0, 256, (1536, 64), dtype=np.uint8)
    t = time.perf_counter()
    stream, freq = entropy.encode_plane(plane)
    back = entropy.decode_plane(stream, freq, plane.size)
    assert np.array_equal(back.reshape(plane.shape), plane)
    print(f"plane {plane.size} symbols enc+dec "
          f"{time.perf_counter() - t:.2f}s stream={len(stream)}")


def test_fp16_split_shared_freq_roundtrip():
    rng = np.random.default_rng(3)
    arrays = [(rng.standard_normal((512, 4)) * 0.01).astype(np.float16),
              (rng.standard_normal((4, 256, 8)) * 0.01).astype(np.float16)]
    flo, fhi = entropy.pooled_fp16_freq(arrays)
    for arr in arrays:
        stream, lengths = entropy.encode_fp16_split(arr, flo, fhi)
        back = entropy.decode_fp16_split(stream, lengths, flo, fhi, arr.shape)
        assert np.array_equal(back, arr)
        assert len(stream) < arr.nbytes
