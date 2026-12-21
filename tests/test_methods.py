"""Small independent numerical checks. Only NumPy is required."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from maskmean import aggregate, attribution, evaluate, maskmean, partition
from maskmean.bootstrap import exact, histogram, load_draws
from maskmean.core import dense, weighted_mean
from maskmean.diagnostics import distance_summary, fraction_histogram, sos_counts
from maskmean.io import Sample, normalize
from maskmean.risk import mixed, risk_auc


class Regions(unittest.TestCase):
    def setUp(self):
        self.s = np.array([[1, 3, 9, 7, 11]], dtype=np.float32)
        self.m = np.array([[[1, 1, 1, 1, 0]], [[1, 0, 1, 0, 0]], [[0, 1, 1, 0, 0]]], bool)

    def test_order(self):
        np.testing.assert_array_equal(partition(self.m), [[2, 3, 2, 1, 0]])
        np.testing.assert_array_equal(partition(self.m, "large"), [[1, 1, 1, 1, 0]])
        np.testing.assert_array_equal(
            partition(self.m, "quality", [0.3, 0.8, 0.9]), [[2, 3, 3, 1, 0]]
        )
        np.testing.assert_array_equal(
            partition(self.m, "quality", [0.9, 0.9, 0.9]), [[1, 1, 1, 1, 0]]
        )
        np.testing.assert_array_equal(maskmean(self.s, self.m), [[5, 3, 5, 7, 11]])
        np.testing.assert_array_equal(maskmean(self.s, []), self.s)
        with self.assertRaises(ValueError):
            partition(self.m, "quality")
        with self.assertRaises(ValueError):
            maskmean(self.s, np.full((1, 1, 5), 2))

    def test_controls_and_affine(self):
        lab = partition(self.m)
        for k, v in [
            ("median", 5),
            ("maximum", 9),
            ("q75", 7),
            ("q90", 8.2),
            ("blend_0.25", 2),
            ("blend_0.5", 3),
            ("blend_0.75", 4),
            ("add", 6),
            ("base", 1),
        ]:
            out = aggregate(self.s, lab, k)
            self.assertAlmostEqual(out[0, 0], v, places=5)
            self.assertEqual(out[0, -1], 11)
        np.testing.assert_array_equal(weighted_mean(self.s, lab), aggregate(self.s, lab))
        np.testing.assert_allclose(
            aggregate(2 * self.s - 7, lab), 2 * aggregate(self.s, lab) - 7
        )
        np.testing.assert_allclose(
            aggregate(self.s + 1, lab, "add") - aggregate(self.s, lab, "add"), 1 + (lab != 0)
        )
        s = np.array([[1.0, 1.0, 1.0, 4.0, 100.0]])
        np.testing.assert_array_equal(
            aggregate(s, np.ones_like(s, int), "mode20"), [[1, 1, 1, 4, 1.75]]
        )

    def test_dense(self):
        x = np.array([[1, 3, 9, 3, 11]], dtype=np.float32)
        instance, fused = dense(x, self.m[:2])
        np.testing.assert_allclose(instance, [[9, 4, 9, 4, 0]])
        np.testing.assert_allclose(fused, [[10, 7, 18, 7, 10]])

    def test_empty_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            sample = Sample(Path(temp), "FS_Static", dict(image="2"))
            sample.save_masks("h32", np.empty((0, 4, 5), bool))
            self.assertEqual(sample.load_masks("h32")[0].shape, (0, 4, 5))
            sample.save_masks("h32", self.m, [1, 2, 3])
            m, q = sample.load_masks("h32")
            np.testing.assert_array_equal(m, self.m)
            np.testing.assert_array_equal(q, [1, 2, 3])

    def test_gt_independence(self):
        g = np.array([[1, 0, 255, 1, 0]])
        self.assertEqual(
            maskmean(self.s, self.m)[0, 0], 5
        )  # the ignored pixel still contributes
        np.testing.assert_array_equal(normalize(np.array([[0, 2, 255]]), "RA"), [[0, 1, 255]])
        np.testing.assert_array_equal(
            normalize(np.array([[0, 254, 255]]), "SOS"), [[0, 1, 255]]
        )
        self.assertEqual(evaluate(self.s, g)["n_valid"], 4)


class Ranking(unittest.TestCase):
    def test_ties(self):
        m = evaluate([3, 2, 2, 0, 900], [1, 0, 1, 0, 255], curve=True)
        self.assertAlmostEqual(m["AP"], 100 * (1 + 2 / 3) / 2)
        self.assertEqual((m["FPR95"], m["recall"], m["unique"]), (50, 100, 3))
        self.assertEqual(len(m["curve"]), 201)
        self.assertEqual(m["curve"][100]["threshold"], 2)
        self.assertEqual((m["prev_recall"], m["block_pos"], m["block_neg"]), (50, 1, 1))
        self.assertEqual(evaluate([1, 1, 1], [1, 0, 0], matched_to=[1, 2, 3])["FPR95"], 100)
        exact95 = evaluate([1] * 19 + [0, 0], [1] * 20 + [0])
        self.assertEqual((exact95["recall"], exact95["FPR95"]), (95, 0))
        with self.assertRaises(ValueError):
            evaluate([1, 2], [0, 0])

    def test_ap_identity_and_exact_resampling(self):
        rng = np.random.default_rng(125)
        for i in range(10):
            s = rng.integers(-4, 5, size=(5, 50))
            g = rng.choice([0, 1, 255], size=s.shape)
            g[0] = 0
            result = attribution(s, g)
            self.assertEqual(len(result["images"]), 4)
            self.assertAlmostEqual(result["AP"], evaluate(s, g)["AP"])
            weights = np.array([[1, 1, 1, 1, 1], [0, 1, 2, 0, 2], [2, 0, 0, 3, 0]])
            draws = exact(s, g, weights, chunk=2)
            for w, row in zip(weights, draws):
                arr = np.repeat(np.arange(5), w)
                m = evaluate(s[arr], g[arr])
                np.testing.assert_allclose(row, [m["AP"], m["FPR95"]], atol=1e-10)
            approx, n = histogram(s, g, weights, bins=2000)
            self.assertTrue((approx >= 0).all() and (approx <= 100.000001).all())
            self.assertLessEqual(n, 9)

    def test_multiplicities(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "draws.csv"
            p.write_text("a,b\n1,1\n2,0\n")
            with self.assertRaises(ValueError):
                load_draws(p, ["b", "a"])
            self.assertEqual(load_draws(p, ["a", "b"]).shape, (2, 2))

    def test_mixed_and_sos(self):
        counts = fraction_histogram([dict(nA=i, nN=10 - i) for i in [0, 1, 5, 9, 10]])
        np.testing.assert_array_equal(counts[:, 0], [1, 1, 1, 1, 0, 1])
        row = next(
            mixed(np.array([[1.0, 0.0, 0.0]]), np.ones((1, 3), int), np.array([[1, 0, 255]]))
        )
        self.assertAlmostEqual(row["anomaly_shift_z"], -4 / 3)
        ids = np.array([1, 255, 255])
        records = [
            ("s", str(j), np.ones(3), np.array([1, 0, 0]), ids, np.array([z, 0, 0]))
            for j, z in enumerate([10, 10, 9, 8, 7, 7])
        ]
        rows, th, share = sos_counts(records)
        self.assertEqual(th, 1)
        self.assertAlmostEqual(share, 0.01)
        out = distance_summary([dict(variant="mean", **r) for r in rows], {"mean": share})
        for key in ("far", "middle", "near"):
            self.assertEqual(out[key]["observations"], 2)
            self.assertAlmostEqual(out[key]["recall"], 1)
        scores = [
            dict(sequence="s", dispersion=x, anomaly_shift_z=v)
            for x, v in [(2, -1), (2, 1), (1, 1)]
        ]
        self.assertAlmostEqual(risk_auc(scores, ["s"], np.ones((5, 1)))["auc"], 0.75)


if __name__ == "__main__":
    unittest.main()
