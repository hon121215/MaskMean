"""Recompute the primary or held-out comparison from local, full-resolution caches."""

import argparse
from pathlib import Path

import numpy as np

from maskmean.__main__ import parser
from maskmean.bootstrap import interval
from maskmean.io import PRIMARY, PROVIDERS, read, write

from .tables import ROOT


def run(args):
    cli = parser()
    sets = PRIMARY if args.split == "primary" else ("SOS",)
    results, ci, terms = [], [], []
    for model in args.providers:
        draws = []
        for ds in sets:
            path = args.out / model / ds
            cmd = [
                "evaluate",
                "--root",
                str(args.root),
                "--protocol",
                str(ROOT / "protocol"),
                "--provider",
                model,
                "--dataset",
                ds,
                "--out",
                str(path),
            ]
            if args.bootstrap:
                cmd += ["--bootstrap", args.bootstrap]
            if args.split == "primary":
                cmd += ["--attribution"]
            current = cli.parse_args(cmd)
            current.run(current)
            pair = read(path / "metrics.csv")
            results.extend(pair)
            base, mm = pair

            def change(k):
                return float(mm[k]) - float(base[k])

            if args.split == "primary":
                terms.append(
                    dict(
                        provider=model,
                        dataset=ds,
                        base=base["image_AP"],
                        mean=mm["image_AP"],
                        **{"delta_" + key: change(key) for key in ("W", "C_A", "C_N", "AP")},
                    )
                )
            if args.bootstrap:
                delta = np.load(path / "mean_draws.npy", allow_pickle=False) - np.load(
                    path / "base_draws.npy", allow_pickle=False
                )
                draws.append(delta)
                ci.extend(intervals(model, ds, delta))
        if len(draws) > 1:
            ci.extend(intervals(model, "Average", np.mean(draws, axis=0)))
    write(args.out / "pooled.csv", results)
    if terms:
        write(args.out / "decomposition.csv", terms)
    if ci:
        write(args.out / "intervals.csv", ci)
    fields = ["AP", "FPR95", "recall", "unique"]
    check = []
    for r in results:
        ds = r["dataset"]
        if ds == "SOS":
            ref = read(ROOT / "results/sos_point_and_threshold_check.csv")
        else:
            ref = read(ROOT / "results/FPR95_tie_diagnostics.csv")
        key = (r["provider"], ds, r["operator"])
        expected = next(
            t
            for t in ref
            if (t["provider"], t.get("dataset", "SOS"), t["method"].replace("MaskMean", "mean"))
            == key
        )
        check.append(
            dict(
                provider=key[0],
                dataset=ds,
                method=key[2],
                **{"difference_" + k: float(r[k]) - float(expected[k]) for k in fields},
            )
        )
    write(args.out / "differences.csv", check)
    if args.split == "primary":
        write(
            args.out / "averages.csv",
            [
                dict(
                    provider=m,
                    method=op,
                    **{
                        k: np.mean(
                            [
                                float(r[k])
                                for r in results
                                if r["provider"] == m and r["operator"] == op
                            ]
                        )
                        for k in ("AP", "FPR95")
                    },
                )
                for m in args.providers
                for op in ("base", "mean")
            ],
        )
    print(f"Computed metrics saved in {args.out}. Inspect differences.csv for deviations.")


def intervals(model, dataset, delta):
    for k, (lo, hi) in zip(("AP", "FPR95"), interval(delta).T):
        yield dict(provider=model, dataset=dataset, metric=k, low=lo, high=hi)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--providers", nargs="+", choices=PROVIDERS, default=PROVIDERS)
    p.add_argument("--split", choices=("primary", "SOS"), default="primary")
    p.add_argument("--bootstrap", choices=("exact", "histogram"))
    run(p.parse_args())
