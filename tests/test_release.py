"""Integration tests for local reporting, using archived rows as offline fixtures."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from maskmean.generate import SAM, SETTINGS
from maskmean.inference import verify_weights
from maskmean.io import PRIMARY, PROVIDERS, Sample, digest, read, write
from paper.check_run import keyed
from paper.intervals import comparison_intervals, rebuild
from paper.local_tables import collect, report
from paper.pipeline import STAGES, commands
from paper.tables import ROOT, distance, rows, table3


def fixture(folder):
    """Convert individual archived measurements to the schemas written by the CLIs."""

    def save(name, data):
        write(folder / name, data)

    def as_run(row, ds):
        return dict(
            provider=row["provider"],
            dataset=ds,
            operator=row["method"].replace("MaskMean", "mean"),
            AP=row["AP"],
            FPR95=row["FPR95"],
            recall=row["recall"],
            unique=row["unique"],
            masks="h32",
            order="small",
            shift="False",
        )

    def control(suite, case, op, record, model=None):
        buckets.setdefault(suite, []).append(
            dict(
                case=case,
                operator=op,
                provider=model or record["provider"],
                dataset=record["dataset"],
                AP=record["AP"],
                FPR95=record["FPR95"],
            )
        )

    save(
        "primary/pooled.csv",
        [
            as_run(r, r["dataset"])
            for r in rows("FPR95_tie_diagnostics")
            if r["method"] in ("base", "mean")
        ],
    )
    fields = ("base", "mean", "delta_W", "delta_C_A", "delta_C_N", "delta_AP")
    save(
        "primary/decomposition.csv",
        [
            dict(dataset=k.split("/")[0], provider=k.split("/")[1], **dict(zip(fields, values)))
            for k, _, values in table3()
        ],
    )
    buckets = {}
    for r in rows("generator_performance"):
        control("sensitivity", r["config"], "mean", r)
    for r in rows("spatial"):
        key = r["method"]
        if key == "add":
            control("spatial", "addition", "add64", r)
        elif key != "add_shifted":
            control("spatial", "filters", key, r)
    for r in rows("slic1000_metrics"):
        control("spatial", "filters", "slic", r, r["model"])
    for r in rows("regional_operators"):
        control(
            "operators",
            "operators",
            r["method"].replace("flowclas_mode20_fixed_regions", "mode20"),
            r,
        )
    for r in rows("assignment_detection_exact_archived"):
        control("overlap", r["method"][2:], "mean", r)
    mapping = {
        "auto_small_mean": ("h32", "mean", "rba"),
        "auto_small_add": ("h32", "add", "rba"),
        "guided_small_mean": ("guided", "mean", "rba"),
        "guided_small_add": ("guided", "add", "rba"),
        "guided_official": ("ugains_rba", "base", "ugains_rba"),
        "dense_native_instance_only": ("reconstructions", "dense", "rba"),
        "dense_native_guided_fusion": ("reconstructions", "fused", "rba"),
        "ugains_maskmean": ("nls", "mean64", "nls"),
        "ugains_released": ("ugains_nls", "base", "ugains_nls"),
    }
    for r in rows("matched_ugains_dense") + rows("nls"):
        if r["method"] in mapping:
            case, op, provider = mapping[r["method"]]
            control("matched", case, op, r, provider)
    for r in rows("transfer"):
        for key, op in (("reference", "base"), ("method", "mean")):
            control(
                "transfer",
                "transfer",
                op,
                dict(dataset="RA", AP=r["AP_" + key], FPR95=r["FPR95_" + key]),
                r["model"].replace("_release", ""),
            )
    for suite, records in buckets.items():
        save(f"{suite}/scores.csv", records)

    for m in PROVIDERS:
        for tag in ("base", "h32", "mobile", "ugains"):
            if tag == "ugains" and m != "rba":
                continue
            runs = rows("timing_all_fresh" if tag != "ugains" else "ugains_separate_runs")
            save(
                f"timing/{m}/{tag}/timings.csv",
                [r for r in runs if r["provider"] == m and r["method"] == tag],
            )
    save("sos/pooled.csv", [as_run(r, "SOS") for r in rows("sos_point_and_threshold_check")])
    save("sos/intervals.csv", [dict(dataset="SOS", **r) for r in rebuild()[1]])
    bands = list(distance())
    for m in PROVIDERS:
        save(f"distance/{m}/distance.csv", [r for r in bands if r["provider"] == m])


class Release(unittest.TestCase):
    def test_local_report(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            fixture(folder)
            with contextlib.redirect_stdout(io.StringIO()):
                result = report(collect(folder), folder / "local")
            self.assertEqual(len(result), 600)
            self.assertTrue(all(x["match"] for x in result))
            self.assertEqual(sum(r["source"] == "published" for r in result), 4)
            path = folder / "spatial/scores.csv"
            data = read(path)
            sample = next(r for r in data if r["operator"] == "slic")
            sample["AP"] = "0"
            write(path, data)
            with contextlib.redirect_stdout(io.StringIO()):
                result = report(collect(folder), folder / "changed")
            self.assertEqual([r["row"] for r in result if not r["match"]], ["slic"])
            data.remove(sample)
            write(path, data)
            with self.assertRaises(KeyError):
                collect(folder)

    def test_paired_archive(self):
        primary, sos = rebuild()
        matched, transfer = comparison_intervals()
        self.assertEqual((len(primary), len(sos), len(matched), len(transfer)), (50, 8, 70, 4))
        self.assertEqual(
            len(keyed(primary, ("provider", "dataset", "comparator", "metric"))), 50
        )

    def test_resolved_masks(self):
        with tempfile.TemporaryDirectory() as td:
            s = Sample(Path(td), "RA", {"image": "3"})
            f = s.path("masks", "h32")
            f.parent.mkdir(parents=True)
            ids = np.array([[1, 0, 2]], np.int32)
            np.savez(f, ids=ids)
            np.testing.assert_array_equal(s.region_ids("h32", shape=ids.shape), ids)
            with self.assertRaises(ValueError):
                s.load_masks("h32")
            for order in ("large", "quality"):
                with self.assertRaises(ValueError):
                    s.region_ids("h32", order, shape=ids.shape)
            for bad in [
                dict(ids=-ids),
                dict(ids=ids.T),
                dict(ids=ids * 0.5),
                dict(ids=ids, masks=np.stack([ids == 1, ids == 2])),
            ]:
                np.savez(f, **bad)
                with self.assertRaises(ValueError):
                    s.region_ids("h32", shape=ids.shape)

    def test_weights_and_splits(self):
        self.assertEqual(SAM["h32"], ("vit_h", 32, 0.88, 0.95))
        self.assertEqual((SETTINGS["points_per_batch"], len(SAM)), (32, 9))
        self.assertEqual(len(read(ROOT / "protocol/weights.csv")), 16)
        for r in read(ROOT / "protocol/sos.csv"):
            for k in ("semantic_ood", "instance_ood", "depth_ood"):
                self.assertRegex(r[k + "_sha256"], "^[a-f0-9]{64}$")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            file = path / "a.pth"
            file.write_bytes(b"data")
            write(
                path / "weights.csv",
                [dict(file=x, size=4, sha256=digest(file)) for x in ("a.pth", "b.pth")],
            )
            with contextlib.redirect_stdout(io.StringIO()):
                verify_weights(path, path)
                with self.assertRaisesRegex(ValueError, "b.pth"):
                    verify_weights(path, path, require_all=True)
            file.write_bytes(b"fail")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                verify_weights(path, path)

    def test_pipeline(self):
        from maskmean.__main__ import parser

        p = parser()
        for stage in STAGES:
            name = {"scores": "rba", "measure": "m2a", "transfer-scores": "pos"}.get(stage)
            jobs = list(commands(stage, ROOT, ROOT, ROOT, name))
            self.assertTrue(jobs)
            for module, *args in jobs:
                if module == "maskmean":
                    p.parse_args(list(map(str, args)))
                else:
                    self.assertTrue(
                        (ROOT / Path(*module.split("."))).with_suffix(".py").is_file()
                    )
        with self.assertRaises(ValueError):
            list(commands("scores", ROOT, ROOT, ROOT))
        self.assertEqual(len(list(commands("masks", ROOT, ROOT, ROOT))), len(PRIMARY) + 1)
