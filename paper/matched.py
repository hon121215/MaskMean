"""Paired RbA 2 x 2 experiment. Keep identical draws for every fusion rule."""

import argparse
from pathlib import Path

import numpy as np

from maskmean.__main__ import parser
from maskmean.bootstrap import interval
from maskmean.io import PRIMARY, read, write

from .tables import ROOT, rows


def changes(a, b, c, d, u):
    return {
        "auto_replace_minus_add": a - b,
        "guided_replace_minus_add": c - d,
        "guided_minus_auto_replacement": c - a,
        "guided_minus_auto_addition": d - b,
        "interaction_auto_minus_guided_replacement_effect": (a - b) - (c - d),
        "guided_replacement_minus_official": c - u,
        "auto_replacement_minus_official": a - u,
    }


def audit():
    records = rows("matched_ugains_dense")
    ref = rows("matched_2x2_exact_CI")
    order = (
        "auto_small_mean",
        "auto_small_add",
        "guided_small_mean",
        "guided_small_add",
        "guided_official",
    )
    out = []
    for d in PRIMARY:
        values = {
            r["method"]: [float(r["AP"]), float(r["FPR95"])]
            for r in records
            if r["dataset"] == d
        }
        out.append(np.array([values[m] for m in order]))
    for d, x in zip((*PRIMARY, "Average"), [*out, np.mean(out, axis=0)]):
        by = changes(*x)
        for r in ref:
            if r["dataset"] == d:
                j = 0 if r["metric"] == "AP" else 1
                np.testing.assert_allclose(by[r["contrast"]][j], float(r["delta"]), atol=1e-8)
    return len(ref)


def paired(data):
    output = []
    for d, values in zip((*PRIMARY, "Average"), [*data, np.mean(data, axis=0)]):
        for name, x in changes(*values).items():
            for k, j in [("AP", 0), ("FPR95", 1)]:
                lo, hi = interval(x[1:, j])
                output.append(
                    dict(
                        dataset=d,
                        contrast=name,
                        metric=k,
                        delta=x[0, j],
                        low=lo,
                        high=hi,
                        draws=len(x) - 1,
                    )
                )
    return output


def run(args):
    cli = parser()
    data = []
    for d in PRIMARY:
        values = []
        for tag, provider, ops in [
            ("h32", "rba", ["mean", "add"]),
            ("guided", "rba", ["mean", "add"]),
            ("official", "ugains_rba", ["base"]),
        ]:
            dest = args.out / d / tag
            cmd = [
                "evaluate",
                "--root",
                str(args.root),
                "--dataset",
                d,
                "--provider",
                provider,
                "--out",
                str(dest),
                "--protocol",
                str(ROOT / "protocol"),
                "--masks",
                tag,
                "--operators",
                *ops,
                "--bootstrap",
                "exact",
            ]
            a = cli.parse_args(cmd)
            a.run(a)
            for r in read(dest / "metrics.csv"):
                points = np.array([float(r["AP"]), float(r["FPR95"])])
                draws = np.load(dest / (r["operator"] + "_draws.npy"), allow_pickle=False)
                values.append(np.vstack((points, draws)))
        data.append(np.stack(values))
    write(args.out / "matched.csv", paired(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
