import unittest
import numpy as np

from knotstega import KNOTConfig, KNOTStega
from knotstega.dataset import procedural_images
from knotstega.ecc import SparseSystematicCodec
from knotstega.wavelet import haar2d, ihaar2d


class KNOTTests(unittest.TestCase):
    def setUp(self):
        self.cfg = KNOTConfig()
        self.rng = np.random.default_rng(7)

    def test_haar_inverse(self):
        x = self.rng.random((64, 64))
        bands = haar2d(x)
        restored = ihaar2d(*bands)
        self.assertLess(float(np.max(np.abs(x - restored))), 1e-12)

    def test_sparse_code_clean_llr(self):
        codec = SparseSystematicCodec(48, 128, "test")
        payload = self.rng.integers(0, 2, 48, dtype=np.uint8)
        code = codec.encode(payload)
        report = codec.decode(np.where(code == 0, 8.0, -8.0))
        self.assertTrue(np.array_equal(payload, report.payload))
        self.assertTrue(report.crc_ok)
        self.assertEqual(report.syndrome_weight, 0)

    def test_embed_preserves_pair_energy(self):
        model = KNOTStega(self.cfg)
        cover = procedural_images(1, self.cfg.image_size, 3)[0]
        payload = self.rng.integers(0, 2, self.cfg.payload_bits, dtype=np.uint8)
        result = model.embed(cover, payload)
        self.assertLess(result.pair_energy_error, 1e-12)

    def test_clean_roundtrip(self):
        model = KNOTStega(self.cfg)
        cover = procedural_images(1, self.cfg.image_size, 5)[0]
        payload = self.rng.integers(0, 2, self.cfg.payload_bits, dtype=np.uint8)
        received = model.embed(cover, payload).stego
        decoded = model.decode(received)
        self.assertTrue(np.array_equal(payload, decoded.payload))
        self.assertTrue(decoded.crc_ok)


if __name__ == "__main__":
    unittest.main()
