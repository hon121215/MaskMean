"""End-to-end CLI smoke test with a tiny, generated input bundle."""

import hashlib
import importlib.util
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np

from maskmean import evaluate, maskmean
from maskmean.__main__ import parser
from maskmean.io import FOLDERS, read, samples, write


def invoke(*args):
    q = parser().parse_args([str(x) for x in args])
    with redirect_stdout(StringIO()):
        q.run(q)


@unittest.skipUnless(
    all(importlib.util.find_spec(m) for m in ["PIL", "cv2", "skimage"]),
    "requires vision extras",
)
class Pipeline(unittest.TestCase):
    def test_apply_bootstrap_geometry(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            d = "SMIYC_AT"
            folder = root / FOLDERS[d]
            for name in ["images", "labels_masks"]:
                (folder / name).mkdir(parents=True)
            rng = np.random.default_rng(252)
            y, x = np.indices((18, 23))
            masks = np.array([x < 12, (x > 5) & (y > 7), y < 17])
            rows = []
            for i in range(3):
                image = root / FOLDERS[d] / "images" / f"{i}.png"
                Image.fromarray(rng.integers(0, 255, (18, 23, 3), dtype=np.uint8)).save(image)
                gt = ((x - 9 - i) ** 2 + (y - 10) ** 2 < 16).astype(np.uint8)
                gt[0, :] = 255
                Image.fromarray(gt).save(folder / "labels_masks" / image.name)
                rows.append(
                    dict(
                        dataset=d,
                        image=i,
                        source=image.name,
                        height=18,
                        width=23,
                        image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                        gt_array_sha256=hashlib.sha256(gt.tobytes()).hexdigest(),
                        n_pos=(gt == 1).sum(),
                        n_neg=(gt == 0).sum(),
                        n_ignore=(gt == 255).sum(),
                    )
                )
            write(root / "primary.csv", rows)
            (root / f"{d}_draws.csv").write_text("0,1,2\n1,1,1\n2,1,0\n0,2,1\n")
            predicted, truth = [], []
            for item in samples(root, root, d):
                s = rng.integers(0, 10, gt.shape).astype(np.float32)
                item.save_score("rba", s)
                item.save_masks("h32", masks, [0.8, 0.9, 0.7])
                predicted.append(maskmean(s, masks))
                truth.append(item.gt())
            np.savez(root / "input.npz", score=s, gt=gt, masks=masks)
            invoke("apply", root / "input.npz", "--out", root / "output.npz")
            with np.load(root / "output.npz", allow_pickle=False) as f:
                np.testing.assert_array_equal(f["score"], predicted[-1])
            args = ("--root", root, "--dataset", d, "--protocol", root)
            invoke("verify", *args)
            invoke(
                "evaluate",
                *args,
                "--provider",
                "rba",
                "--out",
                root / "first",
                "--attribution",
                "--bootstrap",
                "exact",
                "--leave-one-out",
            )
            row = read(root / "first/metrics.csv")[1]
            self.assertAlmostEqual(
                float(row["AP"]), evaluate(np.array(predicted), np.array(truth))["AP"]
            )
            self.assertEqual(len(read(root / "first/mean_curve.csv")), 201)
            invoke("geometry", *args, "--out", root / "geo")
            self.assertEqual(len(read(root / "geo/components.csv")), 12)
            invoke("mixed", *args, "--provider", "rba", "--out", root / "mix")
            self.assertGreater(len(read(root / "mix/mixed.csv")), 0)
            invoke(
                "evaluate",
                *args,
                "--provider",
                "rba",
                "--out",
                root / "second",
                "--operators",
                "add64",
                "mean64",
                "slic",
                "slic_matched",
                "slic_covered",
                "gaussian",
                "ties",
                "mode20",
            )
            self.assertEqual(len(read(root / "second/metrics.csv")), 8)

    def test_sequence_units(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                dict(sequence=k, image=str(i), gt_member=f"{k}/{i}_semantic_ood.png")
                for k in ("A", "B")
                for i in range(6)
            ]
            write(root / "sos.csv", rows)
            (root / "SOS_draws.csv").write_text("A,B\n1,1\n2,0\n0,2\n")
            rng = np.random.default_rng(11)
            for s in samples(root, root, "SOS"):
                (root / s.unit).mkdir(exist_ok=True)
                mask = np.zeros((9, 14), bool)
                mask[2:6, 3:8] = True
                for kind, c, v in [
                    ("semantic_ood", 254, 0),
                    ("instance_ood", 1, 255),
                    ("depth_ood", int(s.key.name) + 1, 0),
                ]:
                    Image.fromarray(np.where(mask, c, v).astype(np.uint8)).save(
                        root / s.unit / (s.key.name + "_" + kind + ".png")
                    )
                s.save_score("rba", rng.random(mask.shape, dtype=np.float32))
                s.save_masks("h32", np.ones((1, *mask.shape), bool))
            args = (
                "--root",
                root,
                "--protocol",
                root,
                "--provider",
                "rba",
                "--out",
                root / "results",
            )
            invoke("distance", *args)
            self.assertEqual(len(read(root / "results/distance.csv")), 3)
            invoke("evaluate", *args, "--dataset", "SOS", "--bootstrap", "exact")
            arr = np.load(root / "results/base_draws.npy", allow_pickle=False)
            self.assertEqual(arr.shape, (3, 2))
