"""Regression coverage for clean runs and previously generated proposals."""

import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from maskmean.inference import RBA, verify_layout, verify_weights
from maskmean.io import Sample, align_guided, digest, write
from paper import check_run, preflight
from paper.tables import ROOT


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_checkpoints(self):
        first = {p for p, *_ in preflight.required_files(False)}
        full = {p for p, *_ in preflight.required_files(True)}
        self.assertEqual(
            first, {RBA / "model_final.pth", RBA / "config.yaml", Path("sam_vit_h_4b8939.pth")}
        )
        self.assertTrue(first < full)
        self.assertEqual(len(full), 17)
        self.assertIn(Path("uem/d_d.ckpt"), full)
        self.assertIn(Path("uem/linear-segmentor.ckpt"), full)
        text = (ROOT / "README.md").read_text(encoding="utf8")
        for path in full:
            self.assertIn(path.name, text)

    def test_canonical_location_and_config(self):
        weight = self.root / "model_final.pth"
        weight.write_bytes(b"test")
        write(
            self.root / "weights.csv", [dict(file=weight.name, size=4, sha256=digest(weight))]
        )
        with self.assertRaisesRegex(ValueError, "missing .*rba.*model_final"):
            verify_weights(self.root, self.root)
        (self.root / RBA).mkdir(parents=True)
        weight.rename(self.root / RBA / weight.name)
        config = self.root / RBA / "config.yaml"
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "missing .*config.yaml"):
                verify_weights(self.root, self.root)
            config.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "wrong size"):
                verify_weights(self.root, self.root, require_all=True)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_layout(self.root, [(RBA / "config.yaml", 5, "0" * 64)])

    def test_primary_zip_only_extracts_required_pairs(self):
        from hashlib import sha256
        from zipfile import ZipFile

        from PIL import Image
        from paper import prepare_primary

        sample = Sample(
            self.root,
            "SMIYC_AT",
            dict(
                image="0",
                source="0.png",
                height="1",
                width="2",
                n_pos="1",
                n_neg="1",
                n_ignore="0",
            ),
        )
        rgb = io.BytesIO()
        label = io.BytesIO()
        Image.new("RGB", (2, 1)).save(rgb, format="PNG")
        gt = np.array([[0, 1]], dtype=np.uint8)
        Image.fromarray(gt).save(label, format="PNG")
        sample.row["image_sha256"] = sha256(rgb.getvalue()).hexdigest()
        sample.row["gt_array_sha256"] = sha256(gt.tobytes()).hexdigest()
        archive = self.root / "Validation_Dataset.zip"
        with ZipFile(archive, "w") as f:
            f.writestr("Validation_Dataset/RoadAnomaly21/images/0.png", rgb.getvalue())
            f.writestr("Validation_Dataset/RoadAnomaly21/labels_masks/0.png", label.getvalue())
            f.writestr("Validation_Dataset/unused/extra.txt", "extra")
        with patch.object(prepare_primary, "samples", return_value=[sample]) as get:
            with contextlib.redirect_stdout(io.StringIO()):
                prepare_primary.extract(archive, self.root, "first")
                self.assertEqual(get.call_count, 1)
                prepare_primary.extract(archive, self.root, "first")
            self.assertFalse((self.root / "unused").exists())
            self.assertEqual(sample.rgb_path.read_bytes(), rgb.getvalue())
            sample.rgb_path.write_bytes(b"existing file")
            with self.assertRaises(FileExistsError):
                prepare_primary.extract(archive, self.root, "first")
            self.assertEqual(sample.rgb_path.read_bytes(), b"existing file")

    def test_pos_rejects_wrong_inputs_before_loading_torch(self):
        from paper import prepare_pos

        source = self.root / prepare_pos.SOURCE
        output = self.root / prepare_pos.TARGET
        with self.assertRaises(FileNotFoundError):
            prepare_pos.convert(source, self.root)
        source.write_bytes(b"wrong source")
        with self.assertRaisesRegex(ValueError, "Unexpected OpenCLIP input"):
            prepare_pos.convert(source, self.root)
        output.write_bytes(b"existing file")
        with self.assertRaises(FileExistsError):
            prepare_pos.convert(source, self.root)
        self.assertEqual(output.read_bytes(), b"existing file")

    def test_legacy_guided(self):
        sample = Sample(self.root, "SMIYC_AT", dict(image="0", height="2", width="4"))
        masks = np.zeros((1, 1024, 2048), dtype=bool)
        masks[0, :512, :1024] = True
        sample.save_masks("guided", masks)
        before = digest(sample.path("masks", "guided"))
        with self.assertWarnsRegex(UserWarning, "in memory"):
            ids = sample.region_ids("guided", shape=(2, 4))
        np.testing.assert_array_equal(ids, [[1, 1, 0, 0], [0, 0, 0, 0]])
        self.assertEqual(before, digest(sample.path("masks", "guided")))
        with self.assertRaisesRegex(ValueError, "RGB size"):
            sample.region_ids("guided", shape=(4, 2))
        sample.save_masks("h32", masks)
        with self.assertRaisesRegex(ValueError, "input resolution"):
            sample.region_ids("h32", shape=(2, 4))
        sample.save_masks("guided", masks[:, :128, :128])
        with self.assertRaisesRegex(ValueError, "input resolution"):
            sample.region_ids("guided", shape=(2, 4))

    def test_guided_inputs(self):
        self.assertEqual(align_guided([], (2, 3)).shape, (0, 2, 3))
        masks = np.array([[[1, 0]], [[0, 1]]], dtype=bool)
        self.assertIs(align_guided(masks, (1, 2)), masks)
        np.testing.assert_array_equal(
            align_guided(masks, (2, 4)), masks.repeat(2, 1).repeat(2, 2)
        )
        with self.assertRaisesRegex(ValueError, "binary"):
            align_guided(np.array([[[2]]]), (1, 2))

    def test_printed_and_strict_metrics(self):
        pairs = [("rba/SMIYC_AT/base", [81.391, 31.67, 95, 89], [81.39, 31.70, 95, 90])]
        entries = list(check_run.metric_rows(pairs, 1e-7))
        self.assertEqual([r["display_match"] for r in entries], [True, False, True, False])
        self.assertEqual([r["outside_tolerance"] for r in entries], [True, True, False, True])
        self.assertEqual(entries[-1]["unit"], "scores")
        self.assertAlmostEqual(entries[1]["delta"], -0.03)
        pairs[0][1][0] = float("nan")
        with self.assertRaises(ValueError):
            list(check_run.metric_rows(pairs, 1e-7))

    def test_incomplete_audit_invalidates_previous_result(self):
        path = self.root / "summary.json"
        path.write_text(json.dumps({"status": "match"}))
        with patch.object(
            sys, "argv", ["audit", "--primary", str(self.root), "--out", str(self.root)]
        ):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(check_run.main(), 2)
            self.assertIn("Audit incomplete", err.getvalue())
        self.assertFalse(path.exists())

    @unittest.skipUnless(
        sys.platform.startswith("linux") and shutil.which("bash"),
        "Linux runner requires Bash and symlinks",
    )
    def test_stage_dispatch(self):
        # Exercise the launcher without downloading models or running real workloads.
        script = self.root / "scripts/run.sh"
        script.parent.mkdir()
        shutil.copyfile(ROOT / "scripts/run.sh", script)
        for name in ("sam", "rba", "uem", "pos", "flow"):
            stub = self.root / "vendor/env" / name / "bin/python"
            stub.parent.mkdir(parents=True)
            stub.write_text(
                f'#!/bin/bash\necho "{name} $*" >> calls\n'
                "if [[ $3 == audit ]]; then exit 1; fi\n"
            )
            stub.chmod(0o755)

        def run(*args):
            return subprocess.run(
                ["bash", str(script), *args],
                cwd=self.root,
                capture_output=True,
                text=True,
                env=os.environ,
            )

        self.assertEqual(run("full", "../oops").returncode, 2)
        result = run("full", "check")
        self.assertEqual(result.returncode, 1, result.stderr)
        calls = (self.root / "calls").read_text().splitlines()
        self.assertTrue(calls[0].startswith("sam -m paper.preflight full"))
        for name, op in (
            ("rba", "mobile"),
            ("uem", "scores --provider uem_dd"),
            ("pos", "transfer-scores --provider pos"),
            ("flow", "transfer-scores --provider flowclas"),
            ("rba", "measure-guided"),
        ):
            self.assertTrue(any(r.startswith(f"{name} -m paper.pipeline {op} ") for r in calls))
        self.assertIn("pipeline tables", calls[-2])
        self.assertIn("pipeline audit", calls[-1])
        self.assertTrue((self.root / "runs/check/inputs/RoadObsticle21").is_symlink())
        self.assertEqual(run("generate", "check").returncode, 2)
        self.assertEqual(run("audit", "absent").returncode, 2)
        self.assertEqual(run("evaluate", "check").returncode, 0)
