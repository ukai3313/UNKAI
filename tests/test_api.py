import os
import tempfile
import unittest

import numpy as np
import torch

from unkai import UNKAI
from unkai.api import build_model


def _model(variant):
    torch.manual_seed(0)
    return UNKAI(build_model(variant), variant, device="cpu")


def _emb(length, seed):
    return np.random.default_rng(seed).normal(size=(length, 2560)).astype(np.float32)


class APITest(unittest.TestCase):
    def test_batch_matches_single_with_padding(self):
        for variant in ("original", "seen_unseen"):
            model = _model(variant)
            pairs = [(_emb(30, 1), _emb(50, 2)), (_emb(70, 3), _emb(10, 4)), (_emb(5, 5), _emb(5, 6))]
            batch = model.predict_batch(pairs, batch_size=3)
            single = [model.predict(a, b) for a, b in pairs]
            np.testing.assert_allclose(batch, single, rtol=1e-5, atol=1e-6)
            self.assertTrue(((batch >= 0) & (batch <= 1)).all())

    def test_swap_symmetry(self):
        model = _model("seen_unseen")
        a, b = _emb(40, 7), _emb(60, 8)
        self.assertAlmostEqual(model.predict(a, b), model.predict(b, a), places=5)

    def test_accepts_paths_and_leading_axis(self):
        model = _model("original")
        a, b = _emb(20, 9), _emb(25, 10)
        with tempfile.TemporaryDirectory() as d:
            np.save(os.path.join(d, "P1_embedding.npy"), a[None])
            np.save(os.path.join(d, "P2_embedding.npy"), b)
            from_files = model.predict_accessions("P1", "P2", d)
            many = model.predict_pairs([("P1", "P2"), ("P2", "P1")], d, batch_size=1)
        self.assertAlmostEqual(from_files, model.predict(a, b), places=5)
        np.testing.assert_allclose(many, [from_files, from_files], rtol=1e-5)

    def test_missing_embedding(self):
        model = _model("original")
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                model.predict_accessions("NOPE", "NOPE2", d)


if __name__ == "__main__":
    unittest.main()
