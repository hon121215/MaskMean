"""Optional helper to fetch specific public, pinned inference sources. Never runs installers."""

import argparse
import subprocess
from pathlib import Path

from maskmean.io import read

from .tables import ROOT

FOLDERS = {"POS": "PanOoS", "DINOv2-FlowCLAS": "dinov2", "SAM2": "sam2"}


def checkout(base, entry):
    name = entry["repository"]
    dst = base / FOLDERS.get(name, name)
    version = entry["commit"]
    if not dst.exists():
        if not entry["origin"].startswith("https://github.com/"):
            raise ValueError("Unexpected upstream")
        subprocess.run(
            ["git", "clone", "--filter=blob:none", "--no-checkout", entry["origin"], str(dst)],
            check=True,
        )
        subprocess.run(["git", "-C", str(dst), "checkout", "--detach", version], check=True)
    current = subprocess.check_output(
        ["git", "-C", str(dst), "rev-parse", "HEAD"], text=True
    ).strip()
    if current != version:
        raise RuntimeError(
            f"{dst} already exists at {current}, expected {version}. Choose a clean vendor folder."
        )
    print(name, current, flush=True)


def main():
    records = {r["repository"]: r for r in read(ROOT / "protocol/upstream.csv")}
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", choices=sorted(records), nargs="+")
    p.add_argument("--vendor", type=Path, default=Path("vendor"))
    args = p.parse_args()
    base = args.vendor.resolve() / "src"
    base.mkdir(exist_ok=True, parents=True)
    for name in args.names:
        checkout(base, records[name])


if __name__ == "__main__":
    main()
