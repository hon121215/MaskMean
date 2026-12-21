"""Verify the printed manuscript independently of the input tables."""

import tempfile
import unittest
from pathlib import Path

from maskmean.io import read
from paper.analysis import checks
from paper.reproduce import compare, verify_files
from paper.secondary import secondary
from paper.tables import distance, tables


class Archive(unittest.TestCase):
    def test_tables(self):
        verify_files()
        bands = list(distance())
        results = tables(bands)
        data = compare(results)
        self.assertEqual(len(data), 600)
        self.assertEqual(
            sum(row["source"].startswith(("reported", "published")) for row in data), 4
        )
        self.assertEqual(sum(r["source"] == "slic1000_metrics.csv" for r in data), 8)
        self.assertTrue(
            all(
                r["table"] == 4 and r["row"] == "s2m"
                for r in data
                if r["source"].startswith(("reported", "published"))
            )
        )
        self.assertEqual(checks(results)["FPR95_decreases"], 16)
        self.assertEqual([r["views"] for r in bands[:3]], [78, 103, 78])
        self.assertTrue(all(r["objects"] == 26 for r in bands))
        self.assertTrue(all(r["delta"] < 0 for r in bands if r["band"] == "far"))
        with self.assertRaises(ArithmeticError):
            results[0][0][2][0] += 1
            compare(results)

    def test_secondary(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t)
            secondary(path)
            components = read(path / "component_summary.csv")
            fs = next(
                r
                for r in components
                if r["dataset"] == "FS_Static"
                and r["rule"] == "small"
                and float(r["max_inclusive"]) == 1
                and float(r["min_exclusive"]) == 0
            )
            self.assertEqual((fs["eligible"], fs["n"]), ("13", "111"))
            stats = read(path / "sos_dispersion.csv")
            uem = next(r for r in stats if r["provider"] == "uem_dd")
            self.assertAlmostEqual(float(uem["auc"]), 0.72281628, places=6)
