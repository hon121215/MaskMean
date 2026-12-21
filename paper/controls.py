"""Run the paper's detector controls on existing full-resolution caches."""

import argparse
from pathlib import Path

import numpy as np

from maskmean.__main__ import parser
from maskmean.generate import SAM
from maskmean.io import PRIMARY, PROVIDERS, read, write

from .tables import ROOT

CONFIGS = ("spatial", "operators", "overlap", "sensitivity", "matched", "transfer")


def jobs(suite):
    if suite == "spatial":
        yield "filters", ["--operators", "gaussian", "slic", "slic_covered", "slic_matched"]
        yield "addition", ["--operators", "add64"]
        yield "offset", ["--shift", "--operators", "add64"]
    elif suite == "operators":
        yield (
            "operators",
            [
                "--operators",
                "base",
                "mean",
                "median",
                "maximum",
                "q75",
                "q90",
                "blend_0.25",
                "blend_0.5",
                "blend_0.75",
                "mode20",
                "ties",
            ],
        )
    elif suite == "overlap":
        for mode in ("small", "large", "quality"):
            yield mode, ["--order", mode, "--operators", "mean"]
    elif suite == "sensitivity":
        for tag in SAM:
            yield tag, ["--masks", tag, "--operators", "mean"]
    elif suite == "matched":
        for name in ("h32", "guided"):
            yield name, ["--masks", name, "--operators", "mean", "add"]
        yield "reconstructions", ["--operators", "dense", "fused"]
        yield "ugains_rba", ["--provider", "ugains_rba", "--operators", "base"]
        yield "nls", ["--provider", "nls", "--operators", "mean64"]
        yield "ugains_nls", ["--provider", "ugains_nls", "--operators", "base"]
    elif suite == "transfer":
        yield "transfer", ["--operators", "base", "mean"]


def run(args):
    models = {"matched": ("rba",), "transfer": ("pos", "flowclas")}.get(args.suite, PROVIDERS)
    if args.provider:
        if args.provider not in models:
            raise ValueError(f"Select one of {models} for {args.suite}")
        models = [args.provider]
    datasets = ("RA",) if args.suite == "transfer" else PRIMARY
    table = []
    cli = parser()
    for m in models:
        for d in datasets:
            for case, opts in jobs(args.suite):
                dest = args.out / m / d / case
                cmd = [
                    "evaluate",
                    "--root",
                    str(args.root),
                    "--dataset",
                    d,
                    "--out",
                    str(dest),
                    "--protocol",
                    str(ROOT / "protocol"),
                ]
                if "--provider" not in opts:
                    cmd.extend(["--provider", m])
                a = cli.parse_args(cmd + opts)
                a.run(a)
                for row in read(dest / "metrics.csv"):
                    table.append(
                        dict(
                            case=case,
                            provider=row["provider"],
                            dataset=d,
                            operator=row["operator"],
                            AP=row["AP"],
                            FPR95=row["FPR95"],
                        )
                    )
    write(args.out / "scores.csv", table)
    if len(datasets) > 1:
        means = []
        for key in sorted({(r["provider"], r["case"], r["operator"]) for r in table}):
            records = [r for r in table if (r["provider"], r["case"], r["operator"]) == key]
            if {r["dataset"] for r in records} != set(PRIMARY):
                raise ValueError("Incomplete split coverage")
            means.append(
                dict(
                    provider=key[0],
                    case=key[1],
                    operator=key[2],
                    **{k: np.mean([float(r[k]) for r in records]) for k in ("AP", "FPR95")},
                )
            )
        write(args.out / "averages.csv", means)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=CONFIGS)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--provider", choices=(*PROVIDERS, "pos", "flowclas"))
    run(p.parse_args())
