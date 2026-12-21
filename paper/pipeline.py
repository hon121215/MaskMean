"""Execute one reproducible stage at a time in the active Python environment."""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from maskmean.generate import SAM
from maskmean.io import PRIMARY, PROVIDERS

from .controls import CONFIGS
from .tables import ROOT

STAGES = (
    "verify",
    "masks",
    "extra-masks",
    "mobile",
    "scores",
    "guided",
    "transfer-scores",
    "measure",
    "measure-guided",
    "primary",
    "sos",
    "distance",
    "risk",
    "figures",
    "controls",
    "intervals",
    "diagnostics",
    "audit",
    "tables",
)
DATASETS = (*PRIMARY, "SOS")


def commands(stage, root, vendor, out, provider=None):
    data = ["--root", root]
    model = [*data, "--vendor", vendor]
    if stage in ("scores", "measure"):
        if provider not in PROVIDERS:
            raise ValueError(f"{stage} needs one primary --provider")
    elif stage == "transfer-scores":
        if provider not in ("pos", "flowclas"):
            raise ValueError("transfer-scores needs --provider pos or flowclas")
    elif provider:
        raise ValueError(f"{stage} does not take --provider")
    if stage == "verify":
        for ds in DATASETS:
            yield ["maskmean", "verify", *data, "--dataset", ds]
    elif stage in ("masks", "extra-masks", "mobile"):
        tags = {
            "masks": ["h32"],
            "extra-masks": [k for k in SAM if k not in ("mobile", "h32")],
            "mobile": ["mobile"],
        }[stage]
        for tag in tags:
            for ds in DATASETS if tag == "h32" else PRIMARY:
                yield [
                    "maskmean",
                    "masks",
                    *data,
                    "--weights",
                    vendor / "weights",
                    "--dataset",
                    ds,
                    "--masks",
                    tag,
                ]
    elif stage in ("scores", "guided", "transfer-scores"):
        choices = {
            "scores": ([provider], DATASETS),
            "guided": (["ugains_rba", "ugains_nls"], PRIMARY),
            "transfer-scores": ([provider], ["RA"]),
        }
        names, datasets = choices[stage]
        for m in names:
            for ds in datasets:
                yield ["maskmean", "infer", *model, "--provider", m, "--dataset", ds]
    elif stage == "measure":
        for tag in ("base", "h32", "mobile"):
            yield [
                "maskmean",
                "time",
                *model,
                "--provider",
                provider,
                "--masks",
                tag,
                "--out",
                out / "timing" / provider / tag,
            ]
    elif stage == "primary":
        yield ["paper.rerun", *data, "--split", "primary", "--out", out / "primary"]
    elif stage == "sos":
        yield [
            "paper.rerun",
            *data,
            "--split",
            "SOS",
            "--bootstrap",
            "exact",
            "--out",
            out / "sos",
        ]
    elif stage in ("distance", "risk"):
        for m in PROVIDERS:
            op = ["distance"] if stage == "distance" else ["mixed", "--dataset", "SOS"]
            yield ["maskmean", *op, *data, "--provider", m, "--out", out / stage / m]
    elif stage == "figures":
        for fig in ("2", "3"):
            yield ["paper.examples", *data, "--figure", fig, "--out", out / "examples"]
    elif stage == "controls":
        for suite in CONFIGS:
            yield ["paper.controls", suite, *data, "--out", out / suite]
    elif stage == "intervals":
        for mode in ("exact", "histogram"):
            yield [
                "paper.rerun",
                *data,
                "--split",
                "primary",
                "--bootstrap",
                mode,
                "--out",
                out / mode,
            ]
            for ds in PRIMARY:
                yield [
                    "maskmean",
                    "evaluate",
                    *data,
                    "--dataset",
                    ds,
                    "--provider",
                    "uem_dd",
                    "--operators",
                    "gaussian",
                    "mean",
                    "--bootstrap",
                    mode,
                    "--out",
                    out / "gaussian" / mode / ds,
                ]
        yield ["paper.matched", *data, "--out", out / "matched-exact"]
        for m in ("pos", "flowclas"):
            yield [
                "maskmean",
                "evaluate",
                *data,
                "--dataset",
                "RA",
                "--provider",
                m,
                "--bootstrap",
                "exact",
                "--out",
                out / "transfer-ci" / m,
            ]
    elif stage == "diagnostics":
        for ds in PRIMARY:
            yield [
                "maskmean",
                "geometry",
                *data,
                "--dataset",
                ds,
                "--out",
                out / "geometry" / ds,
            ]
            for m in PROVIDERS:
                yield [
                    "maskmean",
                    "evaluate",
                    *data,
                    "--dataset",
                    ds,
                    "--provider",
                    m,
                    "--leave-one-out",
                    "--out",
                    out / "loo" / m / ds,
                ]
                if ds == "FS_Static":
                    yield [
                        "maskmean",
                        "mixed",
                        *data,
                        "--dataset",
                        ds,
                        "--provider",
                        m,
                        "--out",
                        out / "fs_mixed" / m,
                    ]
    elif stage == "audit":
        yield [
            "paper.check_run",
            *data,
            "--primary",
            out / "primary",
            "--sos",
            out / "sos",
            "--distance",
            out / "distance",
            "--risk",
            out / "risk",
            "--plots",
            "--out",
            out / "audit",
        ]
    elif stage == "tables":
        yield ["paper.local_tables", "--runs", out, "--out", out / "local_tables"]
    elif stage == "measure-guided":
        yield [
            "maskmean",
            "time",
            *model,
            "--provider",
            "rba",
            "--masks",
            "ugains",
            "--out",
            out / "timing" / "rba" / "ugains",
        ]
    else:
        raise ValueError(stage)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--provider", choices=(*PROVIDERS, "pos", "flowclas"))
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--vendor", type=Path, default=Path("vendor"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    try:
        plan = list(
            commands(a.stage, a.root.resolve(), a.vendor.resolve(), a.out.resolve(), a.provider)
        )
    except ValueError as error:
        p.error(str(error))
    for task in plan:
        cmd = [sys.executable, "-m", *map(str, task)]
        print(shlex.join(cmd), flush=True)
        if not a.dry_run:
            if a.stage == "audit":
                # Preserve 1 for a completed comparison and 2 for input errors.
                raise SystemExit(subprocess.run(cmd, cwd=ROOT).returncode)
            subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
